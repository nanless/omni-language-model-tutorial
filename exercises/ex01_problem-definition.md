# 配套纯题解 · 第 1 章 · 问题定义、速率失配、级联信息瓶颈与六类全模态范式

🌐 **简体中文** ｜ [English](../exercises_en/ex01_problem-definition.md)

> 本分册为 [第 1 章 · 问题定义、速率失配、级联信息瓶颈与六类全模态范式](../chapters/01_problem-definition.md) 的独立配套纯题解（归属卷七），完整收录本章注册的 **10** 道零 GPU 练习与分层解析（`E01-01`～`E01-10`），覆盖五类系统边界、模态速率阶梯、离散码率压缩、二次自注意力算力、GQA KV 显存账本、六大架构范式、帧移 RTF 陷阱、因果前瞻延迟与端到端 V2V 延迟瀑布。全部编号公式均使用独立题解命名空间 `S1-k`，不与正文式号混淆。
>
> - **返回主干正文**：[第 1 章 · 问题定义、速率失配、级联信息瓶颈与六类全模态范式](../chapters/01_problem-definition.md) ｜ **卷七总目录**：[独立题解总目录](README.md)
> - **运行全章实验核**：`.venv/bin/python scripts/omni_lab.py run ch01 --list`（单题分步追踪：`.venv/bin/python scripts/omni_lab.py run E01-08 --trace`）
> - **一键核验学生填空**：`.venv/bin/python scripts/omni_lab.py check ch01`（覆盖 `E01-02` 与 `E01-04`）

## 本章题解核心关系与速查表

本章 10 道题围绕“系统边界划分 → 序列速率与码率压缩 → 注意力算力与 KV 显存墙 → 实时帧移 RTF 与端到端 V2V 延迟”四条计算主线展开。先列出贯通速率阶梯与多码本序列展开的基础关系式：

$$
T_{\mathrm{aud}} = \lfloor f_r D \rfloor, \qquad
N_{\mathrm{flat}} = T_{\mathrm{aud}} \cdot Q, \qquad
N_{\mathrm{delay}} = T_{\mathrm{aud}} + Q - 1
\tag{S1-1}
$$

式中：$f_r$ 为帧率或采样率（单位 $\mathrm{Hz}$），$D$ 为音频时长（单位 $\mathrm{s}$），$Q$ 为并行码本层数，$T_{\mathrm{aud}}$ 为并行时间步数，$N_{\mathrm{flat}}$ 为全展平单流长度，$N_{\mathrm{delay}}$ 为码本交错延迟模式步数。

| 题号 | 难度与类型 | 核心主题 | 对应正文小节 | CLI 复现 ID | 学生填空校验 |
|---|---|---|---|---|---|
| [`E01-01`](#e01-01) | `T1` 热身 · 判定 | 五类语音与全模态系统的严格边界判定 | [§1.1.1](../chapters/01_problem-definition.md#sec-1-1-1) | `E01-01` | — |
| [`E01-02`](#e01-02) | `T1` 热身 · 算账 | 音频到文本的模态速率阶梯（60 秒与 10 分钟） | [§1.2.1](../chapters/01_problem-definition.md#sec-1-2-1) | `E01-02` | `omni_lab.py check E01-02` |
| [`E01-03`](#e01-03) | `T2` 推导 · 算账 | 多码本序列展开与 128k 上下文临界时长 | [§1.2.1](../chapters/01_problem-definition.md#sec-1-2-1) | `E01-03` | — |
| [`E01-04`](#e01-04) | `T2` 推导 · 算账 | 二次自注意力算力爆炸与帧率平方缩减 | [§1.2.3](../chapters/01_problem-definition.md#sec-1-2-3) | `E01-04` | `omni_lab.py check E01-04` |
| [`E01-05`](#e01-05) | `T1` 热身 · 算账 | 2025–2026 离散音频 Tokenizer 码率与 PCM 压缩比 | [§1.2.2](../chapters/01_problem-definition.md#sec-1-2-2) | `E01-05` | — |
| [`E01-06`](#e01-06) | `T2` 推导 · 预算 | 长上下文 GQA 模型的 KV 缓存显存预算 | [§1.2.3](../chapters/01_problem-definition.md#sec-1-2-3) | `E01-06` | — |
| [`E01-07`](#e01-07) | `T3` 实验 · 对比 | 六大架构范式的 10 分钟步数与首包延迟对照 | [§1.3.2](../chapters/01_problem-definition.md#sec-1-3-2) | `E01-07` | — |
| [`E01-08`](#e01-08) | `T3` 实验 · 诊断 | 帧移归一化 RTF 与分析窗长陷阱 | [§1.4.1](../chapters/01_problem-definition.md#sec-1-4-1) | `E01-08` | — |
| [`E01-09`](#e01-09) | `T3` 实验 · 预算 | 严格因果与 3 帧前瞻的算法延迟和 TTFA 核算 | [§1.4.1](../chapters/01_problem-definition.md#sec-1-4-1) | `E01-09` | — |
| [`E01-10`](#e01-10) | `T3` 实验 · 预算 | 级联与原生全双工 V2V 延迟及端点等待敏感度 | [§1.4.2](../chapters/01_problem-definition.md#sec-1-4-2) | `E01-10` | — |

### 正文章尾核心题干与本册题解双向导航

| 正文章尾题号 | 正文核心主题 | 对应独立题解 | 导航说明 |
|---|---|---|---|
| [`q-e01-01`](../chapters/01_problem-definition.md#q-e01-01) | 速率阶梯（`60 s` 与 `600 s`） | [`E01-02`](#e01-02) | 本册完整推导与数值验算，支持填空校验 |
| [`q-e01-02`](../chapters/01_problem-definition.md#q-e01-02) | GQA KV 缓存显存预算与 24 GiB 续航 | [`E01-06`](#e01-06) | 本册按二进制单位 `KiB/MiB/GiB` 逐项验算 |
| [`q-e01-03`](../chapters/01_problem-definition.md#q-e01-03) | 帧移 RTF、窗长陷阱与交替排队序列 | [`E01-08`](#e01-08) | 本册给出 `60 s` 滞后与 6 步递推检验 |
| [`q-e01-04`](../chapters/01_problem-definition.md#q-e01-04) | 级联与原生全双工 V2V 延迟瀑布 | [`E01-10`](#e01-10) | 本册核对提速比与 `650 ms` 端点占比 |
| [`q-e01-05`](../chapters/01_problem-definition.md#q-e01-05) | DPI 反讽信道与纯文本 `81.13%` 损失 | [`ex11 · E11-01`](ex11_paralinguistics-emotion-asa.md#e11-01) | 归口第 11 章副语言专题，同册含 VERA 语音税题 [`E11-02`](ex11_paralinguistics-emotion-asa.md#e11-02) |

---

<a id="e01-01"></a>

### E01-01：五类语音与全模态系统的严格边界判定

- **题型 / 难度**：概念判定（`T1` 热身）
- **复现命令**：`.venv/bin/python scripts/omni_lab.py run E01-01 --trace`

**题干**：依据 [§1.1.1](../chapters/01_problem-definition.md#sec-1-1-1) 的输入输出模态域契约与 [§1.1.2](../chapters/01_problem-definition.md#sec-1-1-2) 的 L0～L3 双工等级，判定以下五套系统的归属：（1）输入环境声与文本、离线输出文本的问答系统；（2）输入纯口语波形、离线输出纯口语波形的续写模型；（3）接收连续双向口语流、单模型按固定帧时钟同步追踪双轨并同时输出文本与语音的对话系统；（4）接收文本、音频、图像与视频四模态、同步输出文本与语音并配备 L1 双工头的模型；（5）在双向语音通路外挂 L0 外部 VAD 与航班改签 API 回调的端到端服务。

<details><summary>展开参考解答与判定依据</summary>

1. **三步判定尺子**：依次核对声学域是否越过纯口语 $\mathcal{S}$ 覆盖广义音频 $\mathcal{A}$；是否纳入视觉 $\mathcal{I}/\mathcal{V}$ 或内置 L0～L3 同步双流控制；以及是否接入外部工具 $\mathcal{U}_{\mathrm{tool}}$ 执行真实世界状态变更。
2. **五套系统归属**：
    - （1）**ALM**：输入覆盖广义环境声 $\mathcal{A}$ 与文本，仅离线输出文本，不含实时双工或工具闭环。
    - （2）**SLM**：输入与输出均限定在纯口语域 $\mathcal{S}$，不涉及跨视觉模态或双向对话时钟。
    - （3）**SDM（Full-Duplex L2）**：单模型按固定帧时钟同步追踪用户与系统双轨并输出文本与语音，满足原生时间-深度全双工契约。
    - （4）**OLM**：同时原生承接文、音、图、视四模态输入并输出多模态流，附带 L1 双工头。
    - （5）**Voice Agent**：即使底层仅用外部 L0 VAD，但语音闭环外挂航班改签 API 回调，具备外部工具状态变更能力，归属 Voice Agent。

</details>

> **易错提示**：不要把“能语音对话”等同于 Voice Agent，也不要把“只处理人声”与广义音频 ALM 混为一谈；若把（5）的外部工具开关置为关闭，其系统类别会立刻退回 SDM。

---

<a id="e01-02"></a>

### E01-02：音频到文本的模态速率阶梯（60 秒与 10 分钟）

- **题型 / 难度**：速率算账 + 填空校验（`T1` 热身）
- **复现命令**：`.venv/bin/python scripts/omni_lab.py run E01-02 --trace` ｜ **填空校验**：`.venv/bin/python scripts/omni_lab.py check E01-02`

**题干**：以自然口语文本速率 `4 tok/s` 为基准，按式 `(S1-1)`（正文式 `1-1`）计算时长 $D = 60\ \mathrm{s}$ 与 $D = 600\ \mathrm{s}$（10 分钟）音频在六种表征下的单元总数：`24 kHz` 原始 PCM、`100 Hz` 对数梅尔谱、`50 Hz` 自监督特征、`75 Hz × 8` 码本展平 EnCodec、`12.5 Hz × 8` 码本 Mimi（区分时间步与展平总量）以及文本 token，并求 `24 kHz` PCM、展平 EnCodec 与 Mimi 时间步相对文本的倍率。

<details><summary>展开参考解答与数值验算</summary>

1. **逐档计算 `60 s` 单元数**：代入 $T_{\mathrm{aud}} = \lfloor f_r D \rfloor$ 与 $N_{\mathrm{flat}} = T_{\mathrm{aud}} \cdot Q$，得 `24 kHz` PCM 为 `1,440,000` 点，`100 Hz` 梅尔谱为 `6,000` 帧，`50 Hz` SSL 为 `3,000` 帧，展平 EnCodec 为 `75 × 60 × 8 = 36,000` token，Mimi 时间步为 `12.5 × 60 = 750` 步（展平为 `6,000` token），文本为 `4 × 60 = 240` token。
2. **`600 s`（10 分钟）单元数**：时长放大 10 倍，六档依次为 `14,400,000`、`60,000`、`30,000`、`360,000`、`7,500`（展平 `60,000`）与 `2,400`。
3. **相对文本倍率**：倍率仅取决于每秒速率之比 $f_r Q / 4$（与时长 $D$ 无关），因此 `24 kHz` PCM 为 **`6,000.0×`**，展平 EnCodec 为 **`150.0×`**，Mimi 主干时间步压缩至 **`3.125×`**。

</details>

> **易错提示**：多码本离散表示必须区分“主干并行时间步”（Mimi `12.5 Hz`）与“展平总 token 数”（`100 tok/s`）；将 8 层码本直接展平会使 `75 Hz` EnCodec 的序列长度反超 `100 Hz` 梅尔谱整整 6 倍。

---

<a id="e01-03"></a>

### E01-03：多码本序列展开与 128k 上下文临界时长

- **题型 / 难度**：序列展开推导 + 上下文预算（`T2` 推导）
- **复现命令**：`.venv/bin/python scripts/omni_lab.py run E01-03 --trace`

**题干**：考虑 EnCodec（$f_r = 75\ \mathrm{Hz}, Q = 8$）与 Mimi（$f_r = 12.5\ \mathrm{Hz}, Q = 8$）。按式 `(S1-1)`（正文式 `1-1` 与 `1-2`）分别计算 `60 s`、`600 s` 与 `3,600 s`（1 小时）下 EnCodec 的展平长度与延迟模式步数，以及 Mimi 的展平长度与并行时间步数；再求二进制 `128k`（`131,072` token）上下文窗口下展平 EnCodec 与时间步 Mimi 的最长连续音频分钟数。

<details><summary>展开参考解答与数值验算</summary>

1. **三档时长步数对照**：
    - **EnCodec**：展平总量 $N_{\mathrm{flat}} = 600 D$ 依次为 **`36,000`**、**`360,000`** 与 **`2,160,000`** token；延迟模式步数 $N_{\mathrm{delay}} = 75 D + 7$ 依次为 **`4,507`**、**`45,007`** 与 **`270,007`** 步。
    - **Mimi**：展平总量 $N_{\mathrm{flat}} = 100 D$ 依次为 **`6,000`**、**`60,000`** 与 **`360,000`** token；并行时间步 $T_{\mathrm{aud}} = 12.5 D$ 依次为 **`750`**、**`7,500`** 与 **`45,000`** 步。
2. **二进制 `128k`（`131,072`）临界时长**：展平 EnCodec 每分钟消耗 `36,000` token，上限为 $131{,}072 / 36{,}000 \approx \mathbf{3.6409}$ 分钟；时间步 Mimi 每分钟仅消耗 `750` 步，上限为 $131{,}072 / 750 \approx \mathbf{174.7627}$ 分钟（约 `2.91` 小时）。

</details>

> **易错提示**：计算 `128k` 上下文上限时须先确认二进制 `131,072` 口径，并看清延迟模式只多出固定常数 $Q - 1 = 7$ 步，远比乘以 $Q$ 倍的展平排布节省窗口。

---

<a id="e01-04"></a>

### E01-04：二次自注意力算力爆炸与帧率平方缩减

- **题型 / 难度**：算力缩放推导 + 填空校验（`T2` 推导）
- **复现命令**：`.venv/bin/python scripts/omni_lab.py run E01-04 --trace` ｜ **填空校验**：`.venv/bin/python scripts/omni_lab.py check E01-04`

**题干**：设输入为 10 分钟（$D = 600\ \mathrm{s}$）音频，隐藏维度 $d_{\mathrm{model}} = 4{,}096$。分别计算 `100 Hz` 梅尔谱、`50 Hz` SSL、`12.5 Hz` Mimi 与 `4 tok/s` 文本的序列长度 $N$、注意力配对数 $N^2$ 与单层核心计算量 $C_{\mathrm{attn}}$（单位 `GFLOPs`），并验证从 `100 Hz` 降频的平方缩减比。

$$
C_{\mathrm{attn}} = 4 N^2 d_{\mathrm{model}}, \qquad
\frac{C_{\mathrm{attn}}(f_{r,1})}{C_{\mathrm{attn}}(f_{r,2})} = \left(\frac{f_{r,1}}{f_{r,2}}\right)^2
\tag{S1-2}
$$

式中：$N = \lfloor f_r D \rfloor$ 为主干序列长度，$d_{\mathrm{model}}$ 为模型隐藏维度，系数 `4` 来自 $QK^\top$ 打分与 $AV$ 加权求和两次矩阵乘（每次乘加计 `2 FLOPs`），$f_{r,1}, f_{r,2}$ 为待对比的两个帧率。

<details><summary>展开参考解答与数值验算</summary>

1. **四档序列长度与单层核心算力**：代入 $d_{\mathrm{model}} = 4{,}096$ 及 $4 d_{\mathrm{model}} = 16{,}384$，再除以 $10^9$ 换算为 `GFLOPs`：
    - `100 Hz` 梅尔谱：$N = 60{,}000$，$N^2 = 3.6 \times 10^9$，$C_{\mathrm{attn}} = \mathbf{58,982.4\ \mathrm{GFLOPs}}$。
    - `50 Hz` SSL：$N = 30{,}000$，$N^2 = 9.0 \times 10^8$，$C_{\mathrm{attn}} = \mathbf{14,745.6\ \mathrm{GFLOPs}}$。
    - `12.5 Hz` Mimi：$N = 7{,}500$，$N^2 = 5.625 \times 10^7$，$C_{\mathrm{attn}} = \mathbf{921.6\ \mathrm{GFLOPs}}$。
    - `4 tok/s` 文本：$N = 2{,}400$，$N^2 = 5.76 \times 10^6$，$C_{\mathrm{attn}} = \mathbf{94.3718\ \mathrm{GFLOPs}}$（约 `94.37 GFLOPs`）。
2. **帧率平方缩减比**：从 `100 Hz` 分别降至 `50 Hz`、`12.5 Hz` 与 `4 tok/s` 时，步数缩小 `2×`、`8×` 与 `25×`，二次自注意力算力随之缩减 **`4.0×`**、**`64.0×`** 与 **`625.0×`**。

</details>

> **易错提示**：单层注意力核心矩阵乘包含 $QK^\top$ 与 $AV$ 两步，每步含乘与加两次浮点运算，合计系数为 `4` 而非 `2`；且帧率每降 `8×`，全局注意力算力按平方节省 `64×`。

---

<a id="e01-05"></a>

### E01-05：2025–2026 离散音频 Tokenizer 码率与 24 kHz PCM 压缩比

- **题型 / 难度**：信息论码率算账（`T1` 热身）
- **复现命令**：`.venv/bin/python scripts/omni_lab.py run E01-05 --trace`

**题干**：计算三款离散音频 Tokenizer 的十进制码率（`bps`）及相对 `24 kHz / 16-bit` 单声道 PCM（`384,000 bps`）的压缩比：（1）**MOSS-Audio-Tokenizer 16 码本档**（$f_r = 12.5\ \mathrm{Hz}, Q = 16, V_q = 1{,}024$）；（2）**WavTokenizer 单码本档**（$f_r = 40\ \mathrm{Hz}, Q = 1, V_1 = 4{,}096$）；（3）**DualCodec 6 码本非对称档**（$f_r = 12.5\ \mathrm{Hz}, V_1 = 16{,}384$，第 `2..6` 层 $V_q = 1{,}024$）；再对比 WavTokenizer 与 DualCodec 在 60 秒上的时间步差异。

$$
R = f_r \sum_{q=1}^{Q} \log_2 V_q \quad [\mathrm{bps}], \qquad
\rho_{\mathrm{comp}} = \frac{f_s \cdot B_{\mathrm{bit}}}{R}
\tag{S1-3}
$$

式中：$V_q$ 为第 $q$ 层码本词表大小，$R$ 为十进制码率（单位 $\mathrm{bps}$），$f_s = 24{,}000\ \mathrm{Hz}$ 与 $B_{\mathrm{bit}} = 16\ \mathrm{bit}$ 分别为原始 PCM 的采样率与位深，$\rho_{\mathrm{comp}}$ 为压缩比。

<details><summary>展开参考解答与数值验算</summary>

1. **逐层比特深度与码率**：由 $1{,}024 = 2^{10}$、$4{,}096 = 2^{12}$ 与 $16{,}384 = 2^{14}$，三款模型单帧比特数依次为 `16 × 10 = 160 bit`、`12 bit` 与 `14 + 5 × 10 = 64 bit`。乘以各自帧率 $f_r$ 再用 `384,000 bps` 除之：
    - **MOSS-Audio-Tokenizer（16-cb）**：$R = 12.5 \times 160 = \mathbf{2,000.0\ \mathrm{bps}}$（`2.0 kbps`），压缩比 $\rho_{\mathrm{comp}} = \mathbf{192.0\times}$。
    - **WavTokenizer（40 Hz 单码本）**：$R = 40 \times 12 = \mathbf{480.0\ \mathrm{bps}}$，压缩比 $\rho_{\mathrm{comp}} = \mathbf{800.0\times}$。
    - **DualCodec（12.5 Hz 6-cb）**：$R = 12.5 \times 64 = \mathbf{800.0\ \mathrm{bps}}$，压缩比 $\rho_{\mathrm{comp}} = \mathbf{480.0\times}$。
2. **60 秒时间步权衡**：尽管 WavTokenizer 码率更低，但 `60 s` 需要 `2,400` 步，而 DualCodec 仅需 `750` 步，后者将主干自注意力二次计算量缩减 $(40 / 12.5)^2 = \mathbf{10.24\times}$。

</details>

> **易错提示**：选型时不能只盯着更低的比特率（`bps`），还要同时核算主干帧率 $f_r$——单码本高帧率方案虽然省带宽，却会在长上下文里成倍放大自注意力与 KV 显存负担。

---

<a id="e01-06"></a>

### E01-06：长上下文 GQA 模型的 KV 缓存显存预算

- **题型 / 难度**：显存预算推导（`T2` 推导）
- **复现命令**：`.venv/bin/python scripts/omni_lab.py run E01-06 --trace`

**题干**：给定采用分组查询注意力的主干模型：$L_{\mathrm{lyr}} = 32$ 层、$n_{\mathrm{kv}} = 8$ 个键值头、单头维 $d_k = 128$、并发路数 $B = 1$、FP16 精度（$b_{\mathrm{elem}} = 2\ \mathrm{B}$）。按二进制单位（`KiB / MiB / GiB`，底数 `1,024`）求：（1）单 token KV 占用；（2）10 分钟音频在 `4 tok/s`、`12.5 Hz`、`50 Hz`、`600 tok/s` 及 1 小时 `12.5 Hz` 的显存；（3）纯 KV 预算 `24 GiB` 在 `12.5 Hz` 与 `600 tok/s` 下的最长连续分钟数。

$$
\mathrm{VRAM}_{\mathrm{KV}} = 2 L_{\mathrm{lyr}} B n_{\mathrm{kv}} N d_k b_{\mathrm{elem}} \quad [\mathrm{bytes}]
\tag{S1-4}
$$

式中：$L_{\mathrm{lyr}}$ 为 Transformer 层数，$B$ 为并发路数，$n_{\mathrm{kv}}$ 为 GQA 键值头数，$N$ 为缓存总步数，$d_k$ 为单头维度，$b_{\mathrm{elem}}$ 为单元素字节数，常数 `2` 对应 Key 与 Value 两份缓存。

<details><summary>展开参考解答与数值验算</summary>

1. **单 token KV 单价**：代入 $N = 1$ 得 $2 \times 32 \times 1 \times 8 \times 128 \times 2 = 131{,}072\ \mathrm{B} = \mathbf{128.0\ \mathrm{KiB/token}}$（恰好每 8 步占 `1 MiB`）。
2. **不同时长与速率显存**：
    - 10 分钟 `4 tok/s`（`2,400` 步）：`2,400 / 8 =` **`300.0 MiB`**。
    - 10 分钟 `12.5 Hz`（`7,500` 步）：`7,500 / 8 =` **`937.5 MiB`**。
    - 10 分钟 `50 Hz`（`30,000` 步）：`3,750 MiB / 1,024 =` **`3.6621 GiB`**。
    - 10 分钟 `600 tok/s`（`360,000` 步）：`45,000 MiB / 1,024 =` **`43.9453 GiB`**。
    - 1 小时 `12.5 Hz`（`45,000` 步）：`5,625 MiB / 1,024 =` **`5.4932 GiB`**。
3. **`24 GiB` 纯 KV 续航**：总容量可装 $24 \times 1{,}024 \times 8 = 196{,}608$ 步；在 `12.5 Hz`（`750` 步/分）下可撑 **`262.14` 分钟**，在 `600 tok/s`（`36,000` 步/分）下仅撑 **`5.46` 分钟**。

</details>

> **易错提示**：KV 显存必须乘入 Key 与 Value 双份因子 `2`，且须用二进制 `1,024` 进位换算 `MiB / GiB`；单张 `24 GiB` 显卡连 6 分钟的 `600 tok/s` 展平音频都装不下，直观解释了为何流式系统普遍锁定低帧率主干。

---

<a id="e01-07"></a>

### E01-07：六大架构范式的 10 分钟步数与首包延迟对照

- **题型 / 难度**：架构权衡实验（`T3` 实验）
- **复现命令**：`.venv/bin/python scripts/omni_lab.py run E01-07 --trace`

**题干**：在 10 分钟（$600\ \mathrm{s}$）连续音频输入下，对比范式 A（`4 tok/s` 文本入模）与范式 B～F（均按 `12.5 Hz` 主干步频入模）的主干步数与典型冷启动首包音频延迟（TTFA）区间，指出最稳定控制在 `250 ms` 以内的两类范式并说明结构成因。

<details><summary>展开参考解答与数值验算</summary>

1. **10 分钟步数与典型冷启动 TTFA 对照**：
    - **范式 A（级联）**：主干仅 **`2,400`** 步，但串行 VAD、ASR、LLM 与 TTS 排队等待使 TTFA 落在 **`700–1,500 ms`**。
    - **范式 B（连续编码器 + 适配）**：主干 **`7,500`** 步，仅输出文本理解结果（无音频 TTFA）。
    - **范式 C（单流离散交错）**：主干 **`7,500`** 步，典型 TTFA 约 **`300–800 ms`**。
    - **范式 D（时间-深度全双工）**：主干 **`7,500`** 步，典型 TTFA **`160–250 ms`**。
    - **范式 E（Thinker–Talker 双脑解耦）**：主干 **`7,500`** 步，典型 TTFA **`210–250 ms`**。
    - **范式 F（连续潜块与离散扩散）**：主干 **`7,500`** 步，随块长与去噪步数变化，TTFA 跨度 **`150–1,000 ms`**。
2. **稳定亚 `250 ms` 的两类范式**：**范式 D**（固定时钟双轨消除整句 VAD 停顿等待）与**范式 E**（小块流式编码衔接轻量流式 Talker 并发吐帧）。

</details>

> **易错提示**：不要把“输入步数最少”等同于“首包响应最快”——范式 A 虽只占 `2,400` 步，却因等完说话人停顿并串联三套模型而在交互延迟上落后最多。

---

<a id="e01-08"></a>

### E01-08：帧移归一化 RTF 与分析窗长陷阱

- **题型 / 难度**：实时性诊断与排队递推（`T3` 实验）
- **复现命令**：`.venv/bin/python scripts/omni_lab.py run E01-08 --trace`

**题干**：某流式听觉前端分析窗长 $D_{\mathrm{win}} = 25\ \mathrm{ms}$、帧移 $D_{\mathrm{hop}} = 10\ \mathrm{ms}$，实测单步计算耗时 $T_{\mathrm{proc}} = 12\ \mathrm{ms}$。计算：（1）帧移口径真实 $\mathrm{RTF}_{\mathrm{true}}$ 与 $\mathrm{RTFx}$；（2）误除窗长得到的虚假 $\mathrm{RTF}_{\mathrm{fake}}$ 与低估倍数；（3）持续推流 `60 s` 后的队列积压；再检验若每帧耗时在 `15 ms` 与 `4 ms` 间交替（到达间隔 `10 ms`），前 6 步排队等待序列如何变化。

$$
\mathrm{RTF}_{\mathrm{true}} = \frac{T_{\mathrm{proc}}}{D_{\mathrm{hop}}}, \qquad
\mathrm{RTFx} = \frac{1}{\mathrm{RTF}_{\mathrm{true}}}, \qquad
\Delta_{\mathrm{q}}(D) = D \cdot \max\!\left(0,\; \mathrm{RTF}_{\mathrm{true}} - 1\right)
\tag{S1-5}
$$

式中：$T_{\mathrm{proc}}$ 为单步实测耗时，$D_{\mathrm{hop}}$ 为每步新推进的帧移时长，$D_{\mathrm{win}}$ 为重叠分析窗长，$D$ 为持续推流总时长，$\Delta_{\mathrm{q}}(D)$ 为累计队列滞后时长。

<details><summary>展开参考解答与数值验算</summary>

1. **真实帧移口径**：代入式 `(S1-5)` 得 $\mathrm{RTF}_{\mathrm{true}} = 12 / 10 = \mathbf{1.20} > 1.0$，$\mathrm{RTFx} = 10 / 12 \approx \mathbf{0.8333\times}$，系统**无法实时运行**。
2. **窗长陷阱与低估倍数**：误以窗长作分母得 $\mathrm{RTF}_{\mathrm{fake}} = 12 / 25 = \mathbf{0.48} < 1.0$，造成“余量充裕”的假象，系统性低估真实负载 $D_{\mathrm{win}} / D_{\mathrm{hop}} = 25 / 10 = \mathbf{2.5\times}$。
3. **60 秒积压与交替排队递推**：持续推流 `60 s` 累积滞后 $\Delta_{\mathrm{q}}(60) = 60 \times (1.20 - 1) = \mathbf{12.0\ \mathrm{s}}$。对交替耗时 `15 / 4 ms`，按 $Q_{i+1} = \max(0, Q_i + T_{\mathrm{proc},i} - 10)$ 逐拍递推，前 6 步等待序列为 **`[0.0, 5.0, 0.0, 5.0, 0.0, 5.0] ms`**；由于两步均摊耗时 `9.5 ms <= 10 ms`（均摊负载 `0.95 <= 1`），队列保持有界抖动而不发散。

</details>

> **易错提示**：无论分析窗重叠多宽，上游传送带每 `10 ms` 都会送来一个新任务，因此实时性红线只认帧移 $D_{\mathrm{hop}}$；单帧瞬时超过帧移只要均摊负载不超 `1.0` 且缓冲够用仍可稳态有界。

---

<a id="e01-09"></a>

### E01-09：严格因果与 3 帧前瞻的算法延迟和 TTFA 核算

- **题型 / 难度**：因果延迟核算（`T3` 实验）
- **复现命令**：`.venv/bin/python scripts/omni_lab.py run E01-09 --trace`

**题干**：某 `12.5 Hz` 流式系统帧移 $D_{\mathrm{hop}} = 80\ \mathrm{ms}$、单步计算耗时 $T_{\mathrm{proc}} = 35\ \mathrm{ms}$、网络与抖动缓冲 $L_{\mathrm{net}} = 60\ \mathrm{ms}$。对比严格因果（$N_{\mathrm{look}} = 0$）与 3 帧右前瞻（$N_{\mathrm{look}} = 3$）的算法延迟、总冷启动 TTFA 及纯前瞻额外开销。

$$
L_{\mathrm{alg}} = (1 + N_{\mathrm{look}})\, D_{\mathrm{hop}}, \qquad
L_{\mathrm{TTFA}} = L_{\mathrm{alg}} + T_{\mathrm{proc}} + L_{\mathrm{net}}
\tag{S1-6}
$$

式中：$N_{\mathrm{look}}$ 为右前瞻未来帧数，$D_{\mathrm{hop}}$ 为单步帧移，$L_{\mathrm{alg}}$ 为收齐所需波形的算法等待延迟，$T_{\mathrm{proc}}$ 为单步推理耗时，$L_{\mathrm{net}}$ 为往返网络与抖动缓冲，$L_{\mathrm{TTFA}}$ 为端到端首包音频延迟。

<details><summary>展开参考解答与数值验算</summary>

1. **严格因果（$N_{\mathrm{look}} = 0$）**：即便不看未来帧，仍须等齐当前第 1 帧，故 $L_{\mathrm{alg}} = 1 \times 80 = \mathbf{80.0\ \mathrm{ms}}$，总 TTFA 为 $80 + 35 + 60 = \mathbf{175.0\ \mathrm{ms}}$。
2. **3 帧右前瞻（$N_{\mathrm{look}} = 3$）**：须凑齐当前帧与后续 3 帧，故 $L_{\mathrm{alg}} = 4 \times 80 = \mathbf{320.0\ \mathrm{ms}}$，总 TTFA 升至 $320 + 35 + 60 = \mathbf{415.0\ \mathrm{ms}}$。
3. **纯前瞻额外代价**：仅 3 帧右前瞻就净增 $3 \times 80 = \mathbf{240.0\ \mathrm{ms}}$，单项开销已超过严格因果下的全链路总延迟，直接跨过 `200 ms` 人类自然停顿节拍。

</details>

> **易错提示**：算法延迟公式中括号内是 `1 + N_look` 而不是 `N_look`——任何基于帧块的流式模型在 $N_{\mathrm{look}} = 0$ 时都至少背负 `1` 个帧移的攒帧等待，切不可误算成 `0 ms`。

---

<a id="e01-10"></a>

### E01-10：级联与原生全双工 V2V 延迟及端点等待敏感度

- **题型 / 难度**：端到端链路延迟预算（`T3` 实验）
- **复现命令**：`.venv/bin/python scripts/omni_lab.py run E01-10 --trace`

**题干**：给定典型端到端分段预算：级联流水线的 VAD/EOT、ASR、LLM 首字、TTS 首包与网络依次为 `300 / 200 / 350 / 220 / 80 ms`；原生全双工的编解码缓冲、双流推理、声码器与网络依次为 `80 / 100 / 60 / 80 ms`。参照人类自然话轮间隙 `200 ms`，求两者总 V2V 延迟、端到端加速比与超出人类间隙余量；再算嘈杂环境下级联 VAD/EOT 拉长至 `650 ms` 时的总延迟与端点占比。

$$
L_{\mathrm{V2V}}^{\mathrm{casc}} = L_{\mathrm{VAD/EOT}} + L_{\mathrm{ASR}} + L_{\mathrm{LLM}} + L_{\mathrm{TTS}} + L_{\mathrm{net}}
\tag{S1-7}
$$

式中：$L_{\mathrm{VAD/EOT}}$ 为端点静音判停等待，$L_{\mathrm{ASR}}$ 为流式识别尾延迟，$L_{\mathrm{LLM}}$ 为语言模型首字时间，$L_{\mathrm{TTS}}$ 为语音合成首包耗时，$L_{\mathrm{net}}$ 为网络与传输缓冲，$L_{\mathrm{V2V}}^{\mathrm{casc}}$ 为传统级联端到端往返延迟。

<details><summary>展开参考解答与数值验算</summary>

1. **基准延迟与加速比**：
    - 级联总延迟：$300 + 200 + 350 + 220 + 80 = \mathbf{1,150.0\ \mathrm{ms}}$，超出人类 `200 ms` 间隙 **`950.0 ms`**。
    - 原生全双工总延迟：$80 + 100 + 60 + 80 = \mathbf{320.0\ \mathrm{ms}}$（机内 `240 ms`），仅超出人类间隙 **`120.0 ms`**。
    - 端到端提速比：$1{,}150 / 320 = \mathbf{3.5938\times}$。
2. **嘈杂环境端点等待敏感度**：VAD/EOT 从 `300 ms` 保守升至 `650 ms` 后，级联总延迟净增 `+350 ms` 达 **`1,500.0 ms`**，单静音判停一项即独占 $650 / 1{,}500 = \mathbf{43.33\%}$。

</details>

> **易错提示**：级联链路优化往往只盯着压榨 LLM 首字耗时，却忽视端点判停在嘈杂环境下动辄吃掉四成以上总延迟；要真正逼近人类 `200 ms` 节拍，必须转向语义判停抢跑或原生全双工双轨架构。

---

> **本章核心复盘与后续阅读导航**
>
> 1. **速率与显存共同锁定 `12.5 Hz` 甜点**：帧率压缩 8 倍可砍掉 64 倍注意力算力与 8 倍 KV 显存（式 `S1-2`、`S1-4`），使 `12.5 Hz`（`80 ms`/步）成为流式全模态系统的主流平衡点。
> 2. **实时性只认帧移，不认重叠窗长**：帧移口径 $\mathrm{RTF}_{\mathrm{true}}$ 决定队列是否发散（式 `S1-5`），而严格因果与消除 VAD 串行等待是将 V2V 延迟从 `1,150 ms` 压至 `320 ms` 的关键（式 `S1-6`、`S1-7`）。
> 3. **副语言反讽与语音税专项衔接**：反讽数据处理不等式（DPI `81.13%` 信息损失）与 VERA“语音税”定量选型题解统一收录于 [第 11 章配套题解（`ex11_paralinguistics-emotion-asa.md` · `E11-01` / `E11-02`）](ex11_paralinguistics-emotion-asa.md#e11-01)。
> - **下一章与总目录**：继续学习 [第 2 章 · 数字音频封装、硬件时钟漂移与经典声学特征](../chapters/02_audio-io-physics-classical-features.md) 与 [配套纯题解 `ex02`](ex02_audio-io-physics-classical-features.md)，或返回 [卷七独立题解总目录](README.md) 与 [16 道综合系统设计大题](capstones.md)。
