# 配套纯题解 · 第 3 章 · 语音系统前端门控：降噪、回声消除双路分叉、唤醒与多级端点检测

🌐 **简体中文** ｜ [English](../exercises_en/ex03_front-end-enhancement-aec-kws-vad.md)

> 本分册为 [第 3 章 · 语音系统前端门控：降噪、回声消除双路分叉、唤醒与多级端点检测](../chapters/03_front-end-enhancement-aec-kws-vad.md) 的独立配套纯题解（归属卷七），完整收录本章注册的 **12** 道零 GPU 练习（`E03-01`～`E03-12`），涵盖声学前端探针、排障定位、维纳降噪与音乐噪声、AEC 双路门控、Pre-roll 唤醒缓冲及施密特滞回 VAD 状态机。全部编号公式均使用独立题解命名空间 `S3-k`。
>
> - **返回主干正文**：[第 3 章 · 语音系统前端门控：降噪、回声消除双路分叉、唤醒与多级端点检测](../chapters/03_front-end-enhancement-aec-kws-vad.md)
> - **批量复现命令**：`python3 scripts/omni_lab.py run <cli_spec_id> --trace`（`E03-03`、`E03-06` 另配填空校验 `omni_lab.py check`）

## 本章题解核心关系与速查表

本章 12 道题贯通“降噪增益与音乐噪声 → AEC 回声衰减与双路分叉 → Pre-roll 环形缓冲与 KWS 工作点 → 施密特四态 VAD 与长阻塞救援”四道前端门控。先给出频域维纳增益与回声衰减 ERLE 的基础定义：

$$
G_{\mathrm{Wiener}}(\xi) = \frac{\xi}{1 + \xi}, \qquad
\mathrm{ERLE}_{\mathrm{dB}} = 10\log_{10}\!\left(\frac{P_{\mathrm{echo,in}}}{P_{\mathrm{echo,res}}}\right)
\tag{S3-1}
$$

式中：$\xi = P_s / P_n$ 为先验信噪比（线性功率比），$P_{\mathrm{echo,in}}$ 与 $P_{\mathrm{echo,res}}$ 分别为进入 AEC 前的扬声器回声功率与消除后的残余回声功率。

| 题号 | 难度与类型 | 核心主题 | CLI 复现 ID | 学生填空校验 |
|---|---|---|---|---|
| `E03-01` | `T1` 热身 · 实验 | 正交 DCT-II 与 39 维 MFCC 去相关验证 | `E02-03` | — |
| `E03-02` | `T1` 热身 · 实验 | 帧能量、自相关基频追踪与梅尔反演探针 | `E02-04` | — |
| `E03-03` | `T2` 推导 · 算账 | AuT 四级二维卷积 16x 下采样与波形感受野 | `E02-05` | `omni_lab.py check E02-05` |
| `E03-04` | `T1` 热身 · 排障 | 排障卡 C01（L1）：AEC 旁路自打断与 3.4 kHz 擦音墙 | `E22-01`（`C01`） | — |
| `E03-05` | `T2` 推导 · 排障 | 排障卡 C02（L2）：单码本声调坍塌与声码器 OLA 消爆音 | `E22-02`（`C02`） | — |
| `E03-06` | `T2` 推导 · 仿真 | 口吃静默阻塞默认 VAD 误截与自适应挂起救援 | `E20-01` | `omni_lab.py check E20-01` |
| `E03-07` | `T1` 热身 · 审计 | 四态 VAD 事件日志合法转移与时间单调性检验 | `V3-E03-07` | — |
| `E03-08` | `T2` 推导 · 算账 | Pre-roll 环形缓冲（300 ms）与首字截断防线 | `V3-E03-08` | — |
| `E03-09` | `T2` 推导 · 实验 | 维纳滤波增益闭式验证与谱减音乐噪声峰度 | `V3-E03-09` | — |
| `E03-10` | `T3` 实验 · 状态机 | 四态施密特滞回 VAD 与单帧毛刺拒识 | `V3-E03-10` | — |
| `E03-11` | `T3` 实验 · 仿真 | AEC 双路残余回声分叉与 ERLE < 12 dB 警报 | `V3-E03-11` | — |
| `E03-12` | `T4` 系统 · 权衡 | KWS 唤醒双阈值 FRR 与每小时误唤醒扫频 | `V3-E03-12` | — |

### 正文章尾思考题 ↔ 本册 CLI 题解双向导航

| 正文章尾题号 | 正文核心题干 | 本册对应 CLI 题解 | 覆盖说明 |
|---|---|---|---|
| [`q-e03-01`](../chapters/03_front-end-enhancement-aec-kws-vad.md#q-e03-01) | 维纳增益与信噪比单调性口算 | [`E03-09`](#e03-09) | 文末补全 $\xi \in \{0, 9\}$ 与对应输入分贝值 |
| [`q-e03-02`](../chapters/03_front-end-enhancement-aec-kws-vad.md#q-e03-02) | 过减音乐噪声峰度与判决引导平滑对照 | [`E03-09`](#e03-09) | 文末补充 $\beta_{\mathrm{fl}} = 0.02$ 长尾权衡要点 |
| [`q-e03-03`](../chapters/03_front-end-enhancement-aec-kws-vad.md#q-e03-03) | 车载 AEC 后 A/B 双路分叉与混湿比设计 | [`E03-11`](#e03-11) | 文末补充 A/B 双路架构与证伪对照实验设计 |
| [`q-e03-04`](../chapters/03_front-end-enhancement-aec-kws-vad.md#q-e03-04) | 24 h 唤醒误报折算与双通道 Pre-roll 容量 | [`E03-08`](#e03-08)、[`E03-12`](#e03-12) | 文末补算 `24 h` `FA/h` 与 `1.9 s` 双通道 `KiB` |
| [`q-e03-05`](../chapters/03_front-end-enhancement-aec-kws-vad.md#q-e03-05) | `G07` 四态施密特滞回机对比单阈值追踪 | [`E03-10`](#e03-10) | 文末按正文 12 帧概率序列给出双模式逐帧对照 |
| [`q-e03-06`](../chapters/03_front-end-enhancement-aec-kws-vad.md#q-e03-06) | 三层端点联防延迟预算与四款 VAD 合规审计 | 见文末补充点拨 | 独立于 CLI 题，文末给出精确算术与 L08 合规建议 |

---

<a id="e03-01"></a>

### E03-01：正交 DCT-II 矩阵与 39 维 MFCC 协方差去相关验证

- **题型 / 难度**：特征变换与数值核验（`T1` 热身）
- **复现命令**：`python3 scripts/omni_lab.py run E02-03 --trace`

**题干**：在 `80` 帧元音语音的 `40` 通道对数梅尔谱上构造 `40 × 40` 正交 DCT-II 矩阵，保留前 `13` 维静态倒谱并拼接一阶与二阶差分（$W_\Delta = 2$）组成 `39` 维 MFCC。核验矩阵正交误差、MFCC 形状及非对角协方差范数比 $\rho_{\mathrm{off}}$ 变化。

<details><summary>展开参考解答与数值验算</summary>

1. **正交变换与协方差去相关原理**：正交矩阵 $\mathbf{C}$ 满足 $\mathbf{C}\mathbf{C}^\top = \mathbf{I}_{40}$，变换前后协方差矩阵的弗罗贝尼乌斯范数严格守恒，而能量会向低阶倒谱主轴集中，显著压缩通道间相关性：
   $$
   \rho_{\mathrm{off}}(\boldsymbol{\Sigma}) = \frac{\|\boldsymbol{\Sigma} - \operatorname{diag}(\boldsymbol{\Sigma})\|_F}{\|\boldsymbol{\Sigma}\|_F}
   \tag{S3-2}
   $$
   式中：$\boldsymbol{\Sigma}$ 为特征通道协方差矩阵，$\|\cdot\|_F$ 为弗罗贝尼乌斯范数。
2. **数值核验**：正交误差 $\max|\mathbf{C}\mathbf{C}^\top - \mathbf{I}_{40}| = 5.0636 \times 10^{-15}$；静态 + $\Delta$ + $\Delta^2$ 拼接后特征形状为 `(39, 80)`；非对角协方差范数比由对数梅尔谱的 `0.9225` 降至全维 DCT 后的 `0.7821`。

</details>

> **易错提示**：MFCC 丢弃了第 `13` 维之后的高阶倒谱（主要承载基频谐波精细结构），适合传统声学模型与轻量化 KWS，但不宜作为端到端神经声码器或全模态模型的唯一输入。

---

<a id="e03-02"></a>

### E03-02：帧能量、自相关基频追踪与 40/8 通道梅尔反演探针

- **题型 / 难度**：声学诊断实验（`T1` 热身）
- **复现命令**：`python3 scripts/omni_lab.py run E02-04 --trace`

**题干**：在 `16 kHz`、`0.815 s` 四元音浊音信号（$f_0(t) = 150 + 25\sin(2\pi\cdot 1.2 t)\ \mathrm{Hz}$）上测量三项指标：帧 RMS 能量（$N_{\mathrm{win}}=400, H=160$）、自相关加抛物线插值基频误差（$N_{\mathrm{win}}=512$），以及 `40` 与 `8` 通道梅尔伪逆配 `16` 轮 Griffin-Lim 重建的对数谱距离（LSD）。

<details><summary>展开参考解答与数值验算</summary>

1. **三项探针实测结果**：
    - **帧能量**：平均帧 RMS 能量为 `-12.56 dB`，全段浊音占比 `1.0`；
    - **基频追踪**：自相关峰值配三点抛物线插值突破了整数滞后网格限制，实测 $f_0$ 平均绝对误差仅 `0.092 Hz`；
    - **梅尔信息瓶颈**：`40` 通道伪逆重建 LSD 为 `26.428 dB`；把通道强压至 `8` 维后，共振峰谷被抹平，LSD 恶化为 `47.777 dB`（净退化 `+21.349 dB`）。

</details>

> **易错提示**：梅尔通道压缩属于不可逆有损投影；当音频通道过窄或过度降噪抹去共振峰结构后，下游再强的解码器也无法无中生有地恢复原始频谱细节。

---

<a id="e03-03"></a>

### E03-03：Qwen3.5-Omni AuT 四级二维梅尔卷积 16x 下采样与波形感受野

- **题型 / 难度**：多级下采样推导（`T2` 推导）
- **复现命令**：`python3 scripts/omni_lab.py run E02-05 --trace` ｜ **填空校验**：`python3 scripts/omni_lab.py check E02-05`

**题干**：前端接收 `100 Hz` 梅尔谱（`16 kHz` PCM，$N_{\mathrm{win}}=400, H=160$），串联 `4` 层居中二维卷积 `Conv2D(k=(3,3), s=(2,2), d=(1,1))`。计算总下采样步幅 $S_4$、输出帧率与帧移、梅尔双轴感受野 $(R_{4,t}, R_{4,f})$，以及折合原始波形的感受野 $R_{\mathrm{wav}}$ 与相邻 token 重叠时长。

<details><summary>展开参考解答与数值验算</summary>

1. **梅尔轴递推与波形换算公式**：4 层 `k=3, s=2` 的前缀步幅依次为 `1, 2, 4, 8`，时间与频率两轴对称满足：
   $$
   R_{4,t} = R_{4,f} = 1 + 2(1 + 2 + 4 + 8) = 31, \qquad
   R_{\mathrm{wav}} = N_{\mathrm{win}} + (R_{4,t} - 1)\,H
   \tag{S3-3}
   $$
   式中：$N_{\mathrm{win}} = 400$ 为首帧窗口长度，$H = 160$ 为帧移，$(R_{4,t} - 1)H$ 为跨帧步移增量。
2. **数值核验**：
    - 总步幅 $S_4 = 2^4 = 16$，输出帧率 $100 / 16 = 6.25\ \mathrm{Hz}$，帧移 `160.0 ms`（`2,560` 点）；
    - 原始波形感受野 $R_{\mathrm{wav}} = 400 + 30 \times 160 = 5{,}200$ 样点，折合 `325.0 ms`；
    - 相邻输出 token 的视野重叠时长为 $325.0 - 160.0 = 165.0\ \mathrm{ms}$。

</details>

> **易错提示**：把梅尔帧感受野换算为原始波形长度时，若误写为 $R_{\mathrm{mel}} \cdot H = 4{,}960$ 点，会恰好漏掉首帧比帧移多出的 $N_{\mathrm{win}} - H = 240$ 点（`15 ms`）。

---

<a id="e03-04"></a>

### E03-04：排障卡 C01（L1 物理采集优先）· 客户端 AEC 旁路自打断与 3.4 kHz 擦音墙联合隔离

- **题型 / 难度**：故障排查算账（`T1` 热身）
- **复现命令**：`python3 scripts/omni_lab.py run C01 --trace`（排障卡 `C01` 联跑；拆分单题可分别执行 `omni_lab.py run E22-01 --trace` 与 `E22-02 --trace`）

**题干**：（1）下行播音参考功率 $P_{\mathrm{ref}} = 1.0$（`0 dB`），上行 VAD 能量门限 $\theta_{\mathrm{vad}} = 0.05$（`-13 dB`），对比健康 AEC（`ERLE = 24 dB`）与浏览器旁路（`ERLE = 3 dB`）的残余回声功率 $P_{\mathrm{echo}}$ 及误打断触发状态；（2）在含 `400 / 1,200 Hz` 元音峰与 `5,200 / 6,400 Hz` 清擦音峰的 `24 kHz` 测试语音上，核算 `[4.0, 7.5] kHz` 清擦音带经 WebRTC（`24 kHz`）、蓝牙 mSBC（`16 kHz`）与蓝牙 HFP / PSTN（有效带宽 `3.4 kHz`）后的能量保留比 $\eta_{\mathrm{fric}}$；当两类现象并发且误打断达 `65%` 时，归因引擎应锁定哪一层？

<details><summary>展开参考解答与数值验算</summary>

1. **残余回声功率换算（AEC 旁路）**：由式 `(S3-1)` 反解得 $P_{\mathrm{echo}} = P_{\mathrm{ref}} \cdot 10^{-\mathrm{ERLE}/10}$：
    - **健康 AEC（`24 dB`）**：$P_{\mathrm{echo}} = 10^{-2.4} \approx 0.003981 < 0.05$（`healthy_triggers_vad = False`），不触发误打断；
    - **AEC 旁路（`3 dB`）**：$P_{\mathrm{echo}} = 10^{-0.3} \approx 0.501187 > 0.05$（`bypass_triggers_vad = True`），超出门限逾 `10` 倍，持续触发自激打断。
2. **传输链路 `3.4 kHz` 擦音能量墙**：

| 传输链路 | 有效通带上限 | `4.0～7.5 kHz` 擦音保留比 | 识别与听感后果 |
|---|---|---|---|
| WebRTC 全宽带（`24 kHz`） | `12.0 kHz` | `1.0000`（`100.00%`） | 清擦音完整无损 |
| 蓝牙 mSBC（`16 kHz`） | `7.0～8.0 kHz` | `0.9994`（`99.94%`） | 高频擦音近乎完整 |
| HFP / PSTN（`8 kHz`） | `3.4 kHz` | `0.0000`（`0.00%`） | `/s, f, sh/` 能量彻底归零 |

3. **联合归因结论**：因 `3.4 kHz` 截止线低于擦音下界 `4.0 kHz`，高频擦音在进入编码器前即被切净（`HFP_OR_PSTN_NARROWBAND`）；复合工况遵循 L1 物理采集优先原则，主归因直接锁定 `L1_ACOUSTIC_CLIENT / AEC_REFERENCE_BYPASS`。

</details>

> **易错提示**：线上遇到高比例自打断与清擦音集体丢失时，先排查客户端 AEC 参考回环与蓝牙/电话链路带宽，切忌在 L1 物理层未修好前盲调后端 VAD 或对话模型阈值。

---

<a id="e03-05"></a>

### E03-05：排障卡 C02（L2 编解码与声码器）· 单码本声调基频坍塌与流式块边界咔哒声 OLA 修复

- **题型 / 难度**：L2 声学前端机理排障（`T2` 推导）
- **复现命令**：`python3 scripts/omni_lab.py run C02 --trace`（排障卡 `C02` 联跑；拆分单题可分别执行 `omni_lab.py run E22-03 --trace` 与 `E22-04 --trace`）

**题干**：（1）在普通话四声基频轨迹上，对比极低码率单语义码本（1-CB）与解耦声学残差量化（Split-RVQ）重构后的基频均方根音分误差（`cents`）及坍塌误差倍率；（2）在流式声码器硬拼接块边界处（朴素硬接跳变 `1.70`），对比朴素硬拼接的边界爆音功率（`dB`）与采用互补 Hann 窗重叠相加（OLA）后的超额阶跃功率（`dB`）及跃变降幅倍率，并给出 L2 归因码。

<details><summary>展开参考解答与数值验算</summary>

1. **普通话四声 $f_0$ 音分坍塌核验（`CODEC_TONAL_F0_COLLAPSE`）**：音分误差定义为 $1{,}200\log_2(\hat{f}_0 / f_0)$。单语义码本仅保音素粗类别而丢失连续基频细节，实测四声 $f_0$ RMSE 高达 **`357.96 cents`**（超过三个半音，声调辨识崩溃）；切换 Split-RVQ 保留浅层声学残差后，误差骤降至 **`21.31 cents`**，坍塌误差倍率达 **`16.8×`**。
2. **流式块边界爆音与互补 Hann OLA 修复（`VOCODER_CHUNK_BOUNDARY_CLICK`）**：

| 流式声码器拼接策略 | 边界最大阶跃 / 爆音指标 | 听感与工程判定 |
|---|---|---|
| 朴素硬拼接（Naive hard-splice） | 边界跃变 `1.70`，爆音功率 **`+4.61 dB`** | 周期性金属咔哒声，不可上线 |
| 互补 Hann 窗 OLA 重叠相加 | 最大单步 `0.04697`，超额阶跃 **`-54.04 dB`** | 跃变幅值压低 **`36.19×`**，边界无缝平滑 |

3. **L2 归因结论**：两项病灶共同归属 `L2_FRONTEND_CODEC_VOCODER`（故障码 `CODEC_TONAL_F0_COLLAPSE` 与 `VOCODER_CHUNK_BOUNDARY_CLICK`），必须在编解码与流式合成边界层直接治理。

</details>

> **易错提示**：流式合成中哪怕单个模型块内部音质极高，只要块与块之间直接做无窗硬拼接，相位不连续就会在每帧边界制造 `+4.61 dB` 爆音；同时声调语言不可仅靠单语义码本重建音高。

---

<a id="e03-06"></a>

### E03-06：口吃静默阻塞默认 VAD 误截与自适应宽容挂起救援

- **题型 / 难度**：概率推导 + 蒙特卡洛核验（`T2` 推导）
- **复现命令**：`python3 scripts/omni_lab.py run E20-01 --trace` ｜ **填空校验**：`python3 scripts/omni_lab.py check E20-01`

**题干**：口吃 `200` 次句中静默阻塞服从对数正态分布 $\ln T_{\mathrm{block}} \sim \mathcal{N}(6.75, 0.45^2)$（单位 `ms`，中位数约 `854 ms`）。求固定 `600 ms` 与 `1,800 ms` 门限的理论截断概率；再按动态挂起式取 $T_{\mathrm{base}} = 600\ \mathrm{ms}$、$\Delta T_{\max} = 1{,}400\ \mathrm{ms}$、$\alpha_{\mathrm{sed}} = 0.5$，在句中（$p_{\mathrm{cont}} \in [0.68, 0.96], s_{\mathrm{disf}} \in [0.55, 0.95]$）与流利句尾（$p_{\mathrm{cont}} = 0.05, s_{\mathrm{disf}} = 0$）核验实测截断率与挂起时长。

<details><summary>展开参考解答与数值验算</summary>

1. **对数正态尾概率与自适应挂起公式**：
   $$
   P(T_{\mathrm{block}} > \tau) = \frac{1}{2}\operatorname{erfc}\!\left(\frac{\ln\tau - \mu}{\sigma\sqrt{2}}\right), \qquad
   T_{\mathrm{hang}} = T_{\mathrm{base}} + \Delta T_{\max}\!\left(p_{\mathrm{cont}} + \alpha_{\mathrm{sed}}\,s_{\mathrm{disf}}\right)
   \tag{S3-4}
   $$
   式中：$\mu = 6.75, \sigma = 0.45$ 为阻塞时长对数参数，$p_{\mathrm{cont}}$ 为语义未完结概率，$s_{\mathrm{disf}}$ 为不流畅阻塞得分（挂起总和按上限截断至 $T_{\mathrm{base}} + \Delta T_{\max}$）。
2. **精确数值核验**：
    - **理论截断概率**：`600 ms` 处为 `78.37%`，`1,500 ms` 处为 `10.5358%`，放宽至 `1,800 ms` 后骤降至 `4.88%`；
    - **200 次仿真对比**：固定 `600 ms` 误截 `75.0%`（`150/200`），固定 `1,500 ms` 误截 `10.0%`；自适应策略平均挂起 `1,989.18 ms`，实测截断率降至 `4.5%`（仅 `9/200`），挽救了 `94.0%` 的过早抢话；同时流利句尾挂起仅 $600 + 1{,}400 \times 0.05 = 670.0\ \mathrm{ms}$。

</details>

> **易错提示**：单纯全局拉长固定 VAD 静默阈值会拖慢所有正常对话响应；将声学 VAD 与句中语义续写概率联合调制，才能在救回口吃停顿的同时守住流利句尾低延迟。

---

<a id="e03-07"></a>

### E03-07：四态 VAD 事件日志合法转换与时间戳单调性检查

- **题型 / 难度**：状态机契约审计（`T1` 热身）
- **复现命令**：`python3 scripts/omni_lab.py run V3-E03-07 --trace`

**题干**：四态声学 VAD 定义状态集合 `{SILENCE, MAYBE_SPEECH, SPEECH, HANGOVER}`，合法转移边限定为 `SILENCE -> {SILENCE, MAYBE_SPEECH}`、`MAYBE_SPEECH -> {MAYBE_SPEECH, SPEECH, SILENCE}`、`SPEECH -> {SPEECH, HANGOVER}` 与 `HANGOVER -> {HANGOVER, SPEECH, SILENCE}`，且事件时间戳须严格递增。审计合法日志 `[(0,SILENCE),(20,MAYBE_SPEECH),(40,SPEECH),(60,HANGOVER),(80,SILENCE)]` 与异常日志 `[(0,SILENCE),(20,SPEECH),(40,SILENCE),(30,MAYBE_SPEECH)]` 中的违例边数与时间倒流数。

<details><summary>展开参考解答与数值验算</summary>

1. **合法日志逐边核查**：4 条连续转移边均为合法状态机边，时间戳 `0 < 20 < 40 < 60 < 80` 严格递增，违例边数为 `0`，非单调时间为 `0`，审计通过。
2. **异常日志逐边核查**：
    - `(0, SILENCE) -> (20, SPEECH)`：跳过起音确认态 `MAYBE_SPEECH`，违例边 `+1`；
    - `(20, SPEECH) -> (40, SILENCE)`：跳过尾挂态 `HANGOVER`，违例边 `+1`；
    - `(40, SILENCE) -> (30, MAYBE_SPEECH)`：边本身合法，但时间戳 `30 <= 40` 发生倒流，非单调时间 `+1`。
   总计捕获 `2` 条非法转移边与 `1` 处时间戳倒流，审计明确拒收。

</details>

> **易错提示**：多路异步采集线程共用回调时极易出现时间戳回退与状态越级，上线前应对 VAD 事件总线接入单调时钟与状态机断言守卫。

---

<a id="e03-08"></a>

### E03-08：Pre-roll 环形缓冲（`300 ms @ 16 kHz`）与首字截断防线

- **题型 / 难度**：实时内存与能量核算（`T2` 推导）
- **复现命令**：`python3 scripts/omni_lab.py run V3-E03-08 --trace`

**题干**：设前端采样率 `16 kHz`、帧移 `20 ms`，为应对 `120 ms` 的起音确认滞后配置 `300 ms` Pre-roll 环形缓冲。计算环形缓冲样点容量与帧数；并在 `[0, 120 ms]` 爆破音幅值 `0.45`（`600 Hz`）接 `[120, 420 ms]` 元音幅值 `0.70`（`240 Hz`）的 `420 ms` 合成语段上，核算关闭 Pre-roll 时首字丢失的能量百分比。

<details><summary>展开参考解答与数值验算</summary>

1. **环形缓冲容量**：
    - 样点数 $N_{\mathrm{pre}} = 16{,}000 \times 0.300 = 4{,}800$ 样点（若为 `16-bit` 单声道占 `9,600 B = 9.375 KiB`）；
    - 帧数 $4{,}800 / 320 = 15$ 帧（按 `20 ms` 帧移计）。
2. **能量截断比例推导与核验**：两段正弦信号均包含整数周期，能量按 $A^2 \cdot T$ 分配：
   $$
   \eta_{\mathrm{loss}} = \frac{0.45^2 \times 0.12}{0.45^2 \times 0.12 + 0.70^2 \times 0.30} \times 100\% = \frac{0.0243}{0.1713} \times 100\% \approx 14.1856\%
   \tag{S3-5}
   $$
   式中：分子为 `[0, 120 ms]` 起音爆破段能量代理，分母为整段 `420 ms` 语音总能量代理。开启 `300 ms` Pre-roll（覆盖 `120 ms` 滞后）后起音保留率为 `100.0%`，关闭则损失 `14.1856%` 首字能量。

</details>

> **易错提示**：Pre-roll 环形缓冲应当缓存 AEC 后的洁净 A 路直通音频而非强降噪 B 路，确保唤醒交接给全模态编码器时不丢失首字清辅音和环境声线索。

---

<a id="e03-09"></a>

### E03-09：维纳滤波增益闭式验证与谱减法音乐噪声峰度对比

- **题型 / 难度**：统计信号推导 + 实验（`T2` 推导）
- **复现命令**：`python3 scripts/omni_lab.py run V3-E03-09 --trace`

**题干**：按式 `(S3-1)` 手算先验信噪比 $\xi \in \{3, 1, 0.25\}$ 时的维纳增益，并运行 `g06_spectral_wiener_se.py` 对比过减谱减（$\alpha_{\mathrm{os}} = 3.0, \beta_{\mathrm{fl}} = 0$）与判决引导维纳滤波在纯噪区的残余谱峰度及输出语音 SNR。

<details><summary>展开参考解答与数值验算</summary>

1. **闭式增益手算**：
    - $\xi = 3$（`+4.77 dB`）：$G = 3 / (1 + 3) = 0.75$；
    - $\xi = 1$（`0 dB`）：$G = 1 / (1 + 1) = 0.50$（能量各半时仅温和衰减 `6 dB`，避免一刀切损伤语音）；
    - $\xi = 0.25$（`-6.02 dB`）：$G = 0.25 / 1.25 = 0.20$。
2. **音乐噪声峰度实测**：过减谱减把大量随机噪点粗暴截零，仅剩孤立尖峰（听感如金属水滴声），纯噪区残余谱峰度高达 `150.3582`；判决引导维纳滤波通过时间递归平滑先验信噪比，将残余噪声峰度压低至 `55.1608`，同时实现 `18.7574 dB` 的增强输出信噪比。

</details>

> **易错提示**：谱减法把过减系数调大、谱下限设为零时，看似背景更安静，实则用极端尖锐的孤立谱峰换取抑噪深度，极易诱发音乐噪声并破坏 ASR 特征分布。

---

<a id="e03-10"></a>

### E03-10：四态施密特滞回 VAD 状态机与毛刺抑制验证

- **题型 / 难度**：状态机走查 + 内核核验（`T3` 实验）
- **复现命令**：`python3 scripts/omni_lab.py run V3-E03-10 --trace`

**题干**：给定 12 帧人声概率序列 `[0.1, 0.2, 0.7, 0.8, 0.9, 0.4, 0.7, 0.8, 0.2, 0.1, 0.1, 0.1]`，在双门限 $\theta_{\mathrm{on}} = 0.6, \theta_{\mathrm{off}} = 0.3$、最短语音 `2` 帧、最短静音 `3` 帧、`pad_frames = 0` 下逐帧追踪输出区间；并核验 `g07_vad_schmitt_fsm.py` `32` 帧标准演示中的单帧毛刺拒识与短停顿桥接行为。

<details><summary>展开参考解答与数值验算</summary>

1. **12 帧逐帧状态追踪**：
    - `t = 0, 1`（`0.1, 0.2 < 0.6`）：维持 `SILENCE`；
    - `t = 2`（`0.7 >= 0.6`）：进入 `MAYBE_SPEECH`（计 1 帧，记录起点 `2`）；
    - `t = 3`（`0.8 >= 0.6`）：满 `2` 帧确认转入 `SPEECH`；`t = 4`（`0.9`）保持 `SPEECH`；
    - `t = 5`（`0.4`）：位于死区 `[0.3, 0.6)`，因不低于 $\theta_{\mathrm{off}} = 0.3$，继续维持 `SPEECH` 不误切；
    - `t = 6, 7`（`0.7, 0.8`）：保持 `SPEECH`；
    - `t = 8, 9, 10`（`0.2, 0.1, 0.1 < 0.3`）：连续 `3` 帧低于下限进入并结束 `HANGOVER`，回切 `SILENCE`，输出唯一完整半开区间 `[2, 8]`（`worked_12frame_segment_count = 1`）。
2. **32 帧标准演示核验**：输出原始语音区间 `[8, 22]`，孤立单帧高概率毛刺被拒识（`demo_spike_rejected = True`），句中短低谷被完整桥接为单段（`demo_pause_bridged = True`）。

</details>

> **易错提示**：单阈值 VAD 在概率沿阈值上下抖动时会把一句话切碎成多段碎片；施密特滞回死区 $[\theta_{\mathrm{off}}, \theta_{\mathrm{on}})$ 与起止计数器缺一不可。

---

<a id="e03-11"></a>

### E03-11：AEC 双路残余回声分叉与 `ERLE < 12 dB` 门控警报

- **题型 / 难度**：机理仿真与路由策略（`T3` 实验）
- **复现命令**：`python3 scripts/omni_lab.py run V3-E03-11 --trace`

**题干**：设定 AEC 门控警报阈值为 `ERLE < 12.0 dB`，当残余回声功率（相对 `0 dB` 输入回声）分别处于收敛房间 `-18.5 dB`、双讲未冻结 `-7.2 dB` 与 SRO 失锁 `-4.0 dB` 三种工况时，计算各场景 ERLE、触发警报数、路由选择及代理维纳残余抑制增益（$\xi_{\mathrm{proxy}} = 10^{(\mathrm{ERLE}-12)/10}$）。

<details><summary>展开参考解答与数值验算</summary>

| 工况场景 | ERLE（`dB`） | 警报状态 | 路由决策 | 维纳代理增益 |
|---|---|---|---|---|
| 收敛房间（`converged_room`） | `18.5` | 未触发（`False`） | `wiener_residual_suppressor` | `0.8171` |
| 双讲未冻结（`double_talk_unfrozen`） | `7.2` | 触发（`True`） | `conservative_doubletalk_gate` | `0.2488` |
| SRO 失锁（`sro_unlocked`） | `4.0` | 触发（`True`） | `conservative_doubletalk_gate` | `0.1368` |

由式 `(S3-1)` 代入 $\xi_{\mathrm{proxy}}$ 得：`18.5 dB` 处 $\xi = 10^{0.65} \approx 4.4668 \Rightarrow G = 0.8171$；`7.2 dB` 处 $\xi = 10^{-0.48} \approx 0.3311 \Rightarrow G = 0.2488$；`4.0 dB` 处 $\xi = 10^{-0.8} \approx 0.1585 \Rightarrow G = 0.1368$。三场景中共 `2` 个触发回声门控警报并切入保守双讲保护支路。

</details>

> **易错提示**：当 ERLE 跌破 `12 dB` 时，线性 AEC 已失去回声压制能力，此时继续让 B 路常规 VAD 放行必然诱发循环自打断，必须切入保守门控并同时保留 A 路免受过度涂抹。

---

<a id="e03-12"></a>

### E03-12：KWS 关键词唤醒双阈值漏检率（FRR）与误唤醒率扫频

- **题型 / 难度**：ROC 工作点权衡（`T4` 系统）
- **复现命令**：`python3 scripts/omni_lab.py run V3-E03-12 --trace`

**题干**：在 `2.0 h` 唤醒评测集上，正样本（`10` 条）得分为 `[0.48, 0.62, 0.71, 0.78, 0.84, 0.88, 0.91, 0.94, 0.96, 0.98]`，负样本（`10` 次高分候选）得分为 `[0.05, 0.12, 0.18, 0.25, 0.31, 0.42, 0.55, 0.68, 0.74, 0.82]`。扫描阈值 $\theta \in \{0.40, 0.65, 0.85\}$，求各工作点的漏检率 `FRR`、误唤醒次数及每小时误唤醒率 `FA/h`，并验证单调权衡律。

<details><summary>展开参考解答与数值验算</summary>

1. **指标定义**：
   $$
   \mathrm{FRR}(\theta) = \frac{1}{N_{+}}\sum_{i=1}^{N_{+}} \mathbb{I}(s_i^{+} < \theta), \qquad
   \mathrm{FA/h}(\theta) = \frac{1}{T_{\mathrm{hr}}}\sum_{j=1}^{N_{-}} \mathbb{I}(s_j^{-} \ge \theta)
   \tag{S3-6}
   $$
   式中：$s_i^{+}, s_j^{-}$ 分别为正负样本得分，$N_{+}=10$ 为正样本数，$T_{\mathrm{hr}} = 2.0\ \mathrm{h}$ 为评测时长，$\mathbb{I}(\cdot)$ 为示性函数。
2. **三工作点精确扫描结果**：

| 阈值 $\theta$ | 漏检正样本数 | 漏检率 `FRR` | 误唤醒数 `FA` | 每小时误唤醒 `FA/h` |
|---|---|---|---|---|
| `0.40` | `0 / 10` | `0.0` | `5` | `2.5` |
| `0.65` | `2 / 10` | `0.2` | `3` | `1.5` |
| `0.85` | `5 / 10` | `0.5` | `0` | `0.0` |

随着阈值升高，`FRR` 严格单调不减（`0.0 <= 0.2 <= 0.5`），而 `FA/h` 严格单调不增（`2.5 >= 1.5 >= 0.0`）。工程落地常采用“端侧低阈值初筛（如 `0.40` 保召回）+ 云端二次精检（高阈值压 `FA/h`）”的双级级联破局。

</details>

> **易错提示**：衡量常开唤醒系统切忌使用帧级准确率（负帧占比超 `99.9%` 会掩盖大量误唤醒），必须采用事件级 `FRR @ FA/h` 曲线联合选定工作点。

---

## 正文章尾思考题补充点拨

本节面向 [第 3 章章尾习题](../chapters/03_front-end-enhancement-aec-kws-vad.md#q-e03-01) 中存在参数扩展或独立于 CLI 题的 6 道思考题，给出精确验算与工程方案要点。

- **[`q-e03-01`](../chapters/03_front-end-enhancement-aec-kws-vad.md#q-e03-01) 与 [`q-e03-02`](../chapters/03_front-end-enhancement-aec-kws-vad.md#q-e03-02)（维纳增益全点表与谱下限权衡补充）**：
  <details><summary>展开补充点拨与数值验算</summary>

  1. **五点维纳增益与分贝值**：$\xi = 0 \Rightarrow G = 0.00$；$\xi = 0.25$（`-6.02 dB`）$\Rightarrow G = 0.20$；$\xi = 1$（`0.00 dB`）$\Rightarrow G = 0.50$；$\xi = 3$（`+4.77 dB`）$\Rightarrow G = 0.75$；$\xi = 9$（`+9.54 dB`）$\Rightarrow G = 0.90$。在 $\xi = 1$ 时信号与噪声功率各占一半，按均方误差最优只需衰减至 `0.5`，强置为 `0` 会同步销毁等量语音能量。
  2. **谱下限 $\beta_{\mathrm{fl}} = 0.02$ 的峰度权衡**：抬高 $\beta_{\mathrm{fl}}$ 相当于在纯噪段保留柔和底噪垫层，避免绝大多数频点被截零而只剩少数随机尖峰，从而明显压低残余谱峰度并缓解金属水滴感，代价是纯噪段绝对抑噪深度略降。

  </details>

- **[`q-e03-03`](../chapters/03_front-end-enhancement-aec-kws-vad.md#q-e03-03)（车载 AEC 后 A/B 双路分叉与对照证伪设计）**：
  <details><summary>展开补充点拨</summary>

  AEC 出口分叉为两路：**A 路（语义与全模态通路）**保持直通或极轻度混湿（$\eta_{\mathrm{wet}} = 0$ 或 DeepFilterNet3 限制 `atten_lim_db = 6～12 dB`）直供 ASR 与警笛检测；**B 路（门控触发通路）**接强降噪供远场 KWS 与 VAD 决策。证伪“单路强降噪无损”的最简实验：在同一批车载含警笛与人声录音上，对比 A 路直通与 B 路强降噪输出，分别测量警笛事件召回率与 ASR 词错率——若强降噪将警笛滤掉导致召回暴跌或令清辅音 WER 上升，即可直接证伪。

  </details>

- **[`q-e03-04`](../chapters/03_front-end-enhancement-aec-kws-vad.md#q-e03-04)（`24 h` 误唤醒折算与 `1.9 s` 双通道 Pre-roll 容量）**：
  <details><summary>展开补充点拨与数值验算</summary>

  1. **事件级误唤醒率上限**：`24` 小时至多 `2` 次对应 $\mathrm{FA/h} \le 2 / 24 \approx 0.0833\ \mathrm{FA/h}$。
  2. **环形预缓冲精确容量**：覆盖 `1.2 s` 唤醒词 + `0.20 s` 确认滞后 + `0.5 s` 连读 Pre-roll 合计 $T_{\mathrm{buf}} = 1.90\ \mathrm{s}$（若仅计 `0.5 s` 纯 Pre-roll，单/双通道分别为 `15.625 KiB` / `31.250 KiB`）。按 `16 kHz × 2 B/sample = 32,000 B/s` 算，全窗 `1.90 s` 单通道需 `60,800 B = 59.375 KiB`，双通道需 `121,600 B = 118.750 KiB`。Pre-roll 必须缓存 A 路以保住连读首字清辅音和环境声。

  </details>

- **[`q-e03-05`](../chapters/03_front-end-enhancement-aec-kws-vad.md#q-e03-05)（`G07` 正文 12 帧序列双模式逐帧对照）**：
  <details><summary>展开补充点拨与数值验算</summary>

  对 `[0.10, 0.72, 0.12, 0.65, 0.78, 0.42, 0.20, 0.68, 0.55, 0.15, 0.10, 0.08]` 逐帧追踪如下：

  1. **四态施密特滞回**（$\theta_{\mathrm{on}}=0.50, \theta_{\mathrm{off}}=0.35, N_{\mathrm{sp}}=2, N_{\mathrm{sil}}=2, N_{\mathrm{pad}}=1$）：`t=1` 单帧毛刺 `0.72` 在 `t=2` 回落被拒识；`t=3, 4` 确认进入 `SPEECH`；`t=5` 处于死区保持、`t=6`（`0.20`）仅 1 帧低谷进入 `HANGOVER` 并在 `t=7` 恢复桥接；`t=9, 10` 连续低于 `0.35` 退出，原始段 `[3, 9]` 加 `1` 帧保护带输出单段 **`[(2, 10)]`**。

  2. **单阈值模式**（$\theta_{\mathrm{on}}=\theta_{\mathrm{off}}=0.50, N_{\mathrm{sp}}=1, N_{\mathrm{sil}}=1, N_{\mathrm{pad}}=0$）：直接把 `t=1` 毛刺误报成语音并在 `t=5, 6` 处将主句劈断，碎裂为 **`[(1, 2), (3, 5), (7, 9)]`** 共 **`3`** 段。

  </details>

- **[`q-e03-06`](../chapters/03_front-end-enhancement-aec-kws-vad.md#q-e03-06)（三层端点联防延迟预算与四款 VAD 合规审计）**：
  <details><summary>展开补充点拨与数值验算</summary>

  1. **式 `(3-11)` 动态挂起计算**：$p_{\mathrm{eou}} = 0.4\,p_{\mathrm{turn}}^{\mathrm{ac}} + 0.6\,p_{\mathrm{turn}}^{\mathrm{sem}}$，$T_{\mathrm{hang,dyn}} = 160 + (1 - p_{\mathrm{eou}})\times(1{,}400 - 160)$。
     - **干脆指令**（`0.90, 0.95`）：$p_{\mathrm{eou}} = 0.36 + 0.57 = 0.93 \Rightarrow T_{\mathrm{hang,dyn}} = 160 + 0.07\times 1{,}240 = \mathbf{246.8\ \mathrm{ms}}$；
     - **思考卡壳**（`0.25, 0.10`）：$p_{\mathrm{eou}} = 0.10 + 0.06 = 0.16 \Rightarrow T_{\mathrm{hang,dyn}} = 160 + 0.84\times 1{,}240 = \mathbf{1{,}201.6\ \mathrm{ms}}$。

  2. **开源商用选型与合规建议（约 120 字）**：优先选用 **Silero-VAD**（`MIT`）或 **FSMN-VAD**（FunASR `MIT`）作通用无纠纷基线；若涉车载歌声干扰，选用 **FireRedVAD**（`Apache-2.0`，支持 mVAD 三分类）。**不可将 TEN-VAD 当作纯 Apache-2.0 直接上线**——其附带 `L08` 非 OSI 限制条款（禁止终端/端侧设备部署且禁止与声网 Agora 竞争），使用前须经法务独立审查。

  </details>
