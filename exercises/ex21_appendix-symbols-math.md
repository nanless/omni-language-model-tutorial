# 配套习题册 · 附录 A · 全局符号基准、张量轴序桥接、术语速查与数值陷阱

🌐 **简体中文** ｜ [English](../exercises_en/ex21_appendix-symbols-math.md)

> 本文档为 [附录 A · 全局符号基准、张量轴序桥接、术语速查与数值陷阱](../chapters/21_appendix-symbols-math.md) 的独立配套习题与零 GPU 分层解析（共 **15** 道题：E21-01 ～ E21-15）。在 2.0 三卷结构中，全部章末练习已与主干正文物理分离，正文聚焦原理与直觉，本册统一归入《卷三：习题解析、微玩具与速查手册》。
>
> - **返回主干正文**：[附录 A · 全局符号基准、张量轴序桥接、术语速查与数值陷阱](../chapters/21_appendix-symbols-math.md)
> - **一键核验填空**：`.venv/bin/python scripts/omni_lab.py check appendix_a`
> - **运行全章实验核**：`.venv/bin/python scripts/omni_lab.py run appendix_a --list`

---

## 21.5 十五道数值与工程口径陷阱复算题（E21-01～E21-15）

理论公式落成代码时，最昂贵的故障往往是**半精度溢出、静音下溢、标度偏移、轴序误改、符号反转与评测口径错配**。本节精选全模态与语音工程中复发率最高的 15 类真实陷阱，每道题均提供错误写法与规范写法的定量对照，并由 [`verify_appendix_a.py`](../codes/chapters/appendix_a/verify_appendix_a.py) 确定性验证。

![图83 十五类高频音频与全模态数值/约定陷阱的误差量级对比](../figures/fig83_appa_numerical_traps_error.png)

**三步读图 83**：

1. **先看左图 `(a)` 三色分层全景**：锈红组（`E21-01–05`）覆盖前端、量化与张量内存（`NaN` 崩溃、梯度 $10^{12}$、`68.4%` 死码、`-2.2 dB`）；土金组（`E21-06–10`）覆盖流匹配、RTF、单位与 `SIM`（`2×` 弦长反冲 `7.21`、`10 s` 积压 `2500 ms`）；深蓝组（`E21-11–15`）覆盖 CTC、因果卷积、RoPE、GQA 与 WER（`100 pp` 幽灵波动）。
2. **再看右图 `(b)` 排队曲线**：`E21-08` 新增帧移 `80 ms`，单步耗时 `100 ms` 误除 `320 ms` 窗长得虚假 `0.31`，真实 $\mathrm{RTF}_{\mathrm{hop}}=1.25$ 令红线 `10 s` 内积压 $125\times 20=2500\ \mathrm{ms}$；单步 `64.8 ms` 时 $\mathrm{RTF}_{\mathrm{hop}}=0.81$，绿虚线积压恒为零。
3. **最后放大左上角嵌入式柱图（`E21-04`）**：偶数级 FSQ 漏预平移时单维损失 $1/4$ 码点，随维度从 `1D` 增至 `6D`，死码率按 $1-(3/4)^D$ 在 `4D` 即飙升至 `68.4%`。

作为**查阅型附录**，以下 15 张核对卡（稳定锚点 `E21-01`～`E21-15`）供跨仓移植或复核榜单时按需翻查；执行 `.venv/bin/python scripts/omni_lab.py run appendix_a`（或 `run E21-01 --trace` 单卡排查）即可全量复算：

| 练习阶梯 | 题号范围 | 核心排查主题与跨章螺旋回链 |
|---|---|---|
| **[T1 热身] 热身直觉** | [E21-01](#e21-01)、[E21-09](#e21-09)、[E21-11](#e21-11)、[E21-15](#e21-15) | 半精度上溢、`GiB/GB` 与 `kbps`、CTC 折叠次序、WER 归一化（回链 `E04-01` / `E15-01`） |
| **[T2 推导] 手算推导** | [E21-04](#e21-04)、[E21-06](#e21-06)、[E21-07](#e21-07)、[E21-08](#e21-08)、[E21-10](#e21-10)、[E21-12](#e21-12) | 偶数 FSQ 死码、OT-CFM 符号、CFG 换算、帧移 RTF（回链 `E15-09`）、`SIM-o/r`、因果卷积 |
| **[T3 实验] 代码实验** | [E21-02](#e21-02)、[E21-03](#e21-03)、[E21-05](#e21-05)、[E21-14](#e21-14) | Log-Mel 静音梯度、HTK vs Slaney、`(B,Q,T)` `reshape` 负 SNR、GQA `tile` 错配 |
| **[T4 系统] 系统设计** | [E21-13](#e21-13) | 长上下文 RoPE 基数混用与高频退相干错相 |

<a name="sec-21-5-1"></a>

### 21.5.1 前端数值稳定性、量化与张量轴序陷阱（E21-01～E21-05）

<a id="e21-01"></a>

#### E21-01：`[T1 热身]` 半精度 Softmax 指数上溢与对数和指数稳定化

**题目**：设对数几率 $\mathbf{z} = [2.0, 1.0, 0.0]^\top$，在混合精度中残差平移为 $\mathbf{z} + 100$（`float16`）与 $\mathbf{z} + 1000$（`float64`）。已知 `float16` 最大有限数为 $65{,}504$，求指数安全上限、朴素求值故障以及最大值平移稳定化后的概率与最大绝对误差。

<details>
<summary>提示</summary>

- **解题要点**：`float16` 安全上限为 $\ln 65504$；Softmax 对常数平移具有精确不变性。
- **常见误区**：以为切换到 `bfloat16` 就可省去最大值平移——大对数几率下两步 `log(softmax)` 仍会下溢。

</details>

<details>
<summary>关键一步</summary>

`float16` 指数临界上限为 $\ln 65504 \approx 11.0899$，`float64` 上限为 $\ln(1.7977\times 10^{308}) \approx 709.78$，朴素求值在两组平移输入上均溢成 `inf/inf = NaN`。

</details>

<details>
<summary>最终答案</summary>

减去最大值 $m = \max_j z_j$ 并在高精度归约：

$$
\mathrm{softmax}(\mathbf{z})_i = \frac{e^{z_i - m}}{\sum_j e^{z_j - m}} \approx [0.665241,\; 0.244728,\; 0.090031].
$$

稳定实现在两精度上最大误差均为 $0.0$。同理，单精度两步式 $\ln(\mathrm{softmax}(z)_i)$ 在 $z_i - m < -87.34$ 触及正规数下界，在 $-103.97$（$\ln 2^{-150}$）舍入为 `0` 得 $-\infty$，须用融合式 $\operatorname{log\_softmax}(z)_i = (z_i - m) - \ln\sum_j e^{z_j - m}$。

```python
# 错误：直接求指数，float16 下超过 11.09 即溢出为 NaN
probs_bad = np.exp(z_fp16) / np.sum(np.exp(z_fp16))
# 正确：升精度并减去每行最大值，平移不变且零误差
z64 = z_fp16.astype(np.float64); ex = np.exp(z64 - z64.max(axis=-1, keepdims=True))
probs_ok = ex / ex.sum(axis=-1, keepdims=True)
```

</details>

<a id="e21-02"></a>

#### E21-02：`[T3 实验]` Log-Mel 静音零点对数下溢与梯度爆炸

**题目**：设梅尔帧能量 $\mathbf{E} = [1.0, 0.25, 10^{-4}, 0.0]$（尾帧精确数字静音），比较（a）$\ln E$、（b）$\ln(E + 10^{-12})$ 与（c）$\ln\max(E, 10^{-5})$ 的静音对数值、动态范围、$E=0$ 导数及对前 3 语音帧 CMVN 的 $L_2$ 偏移。

<details>
<summary>提示</summary>

- **解题要点**：比较 $\frac{\mathrm{d}}{\mathrm{d}E}\ln(E+\varepsilon)=1/(E+\varepsilon)$ 在 $E=0$ 处的爆炸导数与钳位死区的零导数。
- **常见误区**：误以为加性常数越小越精确——越小反而越拉偏整句 CMVN 统计量。

</details>

<details>
<summary>关键一步</summary>

直接取 $\ln 0$ 得 $-\infty$。两种防下溢策略对比如下：

| 保护写法 | 静音帧对数值 | 帧内动态范围 | $E=0$ 处梯度 | 训练影响 |
|---|---|---|---|---|
| 加常数 $\ln(E + 10^{-12})$ | $-27.6310\ \mathrm{nats}$ | $27.6310\ \mathrm{nats}$ | $1.0 \times 10^{12}$ | 拉偏均值方差，反向梯度爆炸 |
| 钳位 $\ln\max(E, 10^{-5})$ | $-11.5129\ \mathrm{nats}$ | $11.5129\ \mathrm{nats}$ | $0.0$ | 跨度缩至约 $1/2.4$，静音零梯度 |

</details>

<details>
<summary>最终答案</summary>

极小加性常数将有效语音帧经 CMVN 后的特征拉偏 $0.825242$（$L_2$ 范数）。声学前端应使用下限钳位 `max(E, 1e-5)` 兼顾动态范围收敛与零梯度保护。

```python
# 错误：log(0) 得 -inf，加 1e-12 则静音梯度爆至 1e12 且拉偏 CMVN
log_bad = np.log(mel_energy + 1e-12)
# 正确：能量下限钳位，收窄动态范围且静音死区导数为 0
log_ok = np.log(np.maximum(mel_energy, 1e-5))
```

</details>

<a id="e21-03"></a>

#### E21-03：`[T3 实验]` HTK 与 Slaney 梅尔滤波器组混用偏移

**题目**：在 $f_s = 16\ \mathrm{kHz}$、$N_{\mathrm{fft}} = 512$、$B_{\mathrm{mel}} = 80$ 下，对含三组共振峰（$700 / 1{,}200 / 2{,}500\ \mathrm{Hz}$、$f_0 = 140\ \mathrm{Hz}$）的合成浊音帧分别计算 HTK 与 Slaney（含面积归一化）对数梅尔谱，对比第 10 频带中心、最大频差、$F_1$ 峰位及全谱 MAE。

<details>
<summary>提示</summary>

- **解题要点**：按式 `(21-1)`，Slaney 在 $1\ \mathrm{kHz}$ 以下线性等距并乘面积因子 $2/(f_r-f_l)$，导致频点与幅值双偏移。
- **常见误区**：只核对 `n_mels=80` 和 `n_fft=512`，漏查 `htk=False` 与 `norm="slaney"` 默认开关。

</details>

<details>
<summary>关键一步</summary>

第 10 频带中心由 HTK 的 $285.65\ \mathrm{Hz}$ 跳升至 Slaney 的 $409.63\ \mathrm{Hz}$；最大中心频差出现在第 63 频带，达 $262.15\ \mathrm{Hz}$。

</details>

<details>
<summary>最终答案</summary>

$700\ \mathrm{Hz}$ 的 $F_1$ 主峰由第 21 频带滑移至第 18 频带；叠加面积归一化缩放后，两者对数梅尔谱 MAE 达 $3.4452\ \mathrm{nats}$。对接预训练编码器必须锁死同一标度与面积归一化约定。

</details>

<a id="e21-04"></a>

#### E21-04：`[T2 推导]` ★ 偶数级 FSQ 先取整后平移导致的 68.36% 死码陷阱

**题目**：在 $z \in [-6, 6]$ 上实现偶数级 $L = 4$（半宽 $h = 1.5$）FSQ，对比（a）$\operatorname{round}(1.5\tanh z)$、（b）$\operatorname{round}(2.0\tanh z)$、（c）预平移取整与（d）Mentzer 偏移的量化级数、四维 `[4,4,4,4]` 死码率、对称误差及 $z=0$ 输出。

<details>
<summary>提示</summary>

- **解题要点**：$\tanh(z)\in(-1,1)$ 使 $1.5\tanh(z)$ 达不到 $\pm 1.5$，单维仅得 3 级，$D$ 维可达比为 $(3/4)^D$（对照图 83(b) 插图与第 3 章 §3.2.4）。
- **常见误区**：随手改乘 $L/2 = 2.0$ 凑级数，反而产出 5 级击穿词表上界。

</details>

<details>
<summary>关键一步</summary>

实现（a）仅产出 $\{-1, 0, +1\}$ 共 3 级，四维有效码字从 $256$ 萎缩至 $81$，死码率为：

$$
R_{\mathrm{dead}} = \left(1 - \frac{3^4}{4^4}\right)\times 100\% = \frac{175}{256}\times 100\% = 68.3594\%.
$$

</details>

<details>
<summary>最终答案</summary>

实现（b）产出 5 级越界；按式 `(21-2)` 采用预平移或 Mentzer 偏移均精确覆盖 4 级：前者在 $\{-1.5,-0.5,+0.5,+1.5\}$ 上对称均值误差为 $0.0$，后者在 $z=0$ 精确输出 $0.0$。

```python
# 错误：对 (-1.5, +1.5) 直接取整仅得 {-1, 0, +1}，4D 死码率 68.36%
q_bad = np.round(1.5 * np.tanh(z))
# 正确：先加半宽 h=1.5 平移到 (0, 3) 再取整，完整覆盖 4 级码点
q_ok = np.clip(np.round(1.5 * np.tanh(z) + 1.5), 0, 3) - 1.5
```

</details>

<a id="e21-05"></a>

#### E21-05：`[T3 实验]` `(B, Q, T)` 与 `(B, T, Q)` 误用 `reshape` 触发静默负信噪比

**题目**：设 `EnCodec/Mimi` 输出形状 $(B, Q, T) = (2, 8, 8)$（$Q=8$ 级 RVQ 按 $0.65^q$ 衰减），下游解码器期望 $(B, T, Q)$。对比误用 `reshape` 与规范 `swapaxes` 的错配率、重建 SNR 与往返还原误差。

<details>
<summary>提示</summary>

- **解题要点**：`reshape` 不换步幅，$Q=T$ 时形状完全相同却把不同时刻的语义拼进同一帧的粗细层。
- **常见误区**：单测用 $Q=T=8$ 仅校验形状，漏查真实元素配对；接口测试应使用 $Q\ne T$ 并断言元素值。

</details>

<details>
<summary>关键一步</summary>

在 $(2, 8, 8)$ 边界上，`reshape` 静默通过且错配了 `106 / 128` 个 token（错配率 $82.81\%$），重建特征 SNR 跌至 $-2.23\ \mathrm{dB}$。

</details>

<details>
<summary>最终答案</summary>

改用 `np.swapaxes(codes, 1, 2)`（或 `transpose(0, 2, 1)`）精确交换码本轴与时间轴，往返还原误差严格为 $0.0$。

```python
# 错误：Q=T=8 时 reshape 静默通过，错配率 82.81%，SNR 跌至 -2.23 dB
bad_btq = codes_bqt.reshape(B, T, Q)
# 正确：swapaxes 显式交换 Q 与 T 轴，无损还原误差为 0.0
ok_btq = np.swapaxes(codes_bqt, 1, 2)
```

</details>

<a name="sec-21-5-2"></a>

### 21.5.2 流匹配、CFG、实时率、存储单位与音色基准陷阱（E21-06～E21-10）

<a id="e21-06"></a>

#### E21-06：`[T2 推导]` OT-CFM $\tau:0\to 1$ 与 DDPM $s:1\to 0$ 速度符号反转

**题目**：设初始噪声 $\mathbf{x}_0 = [-1.0, 0.5]^\top$、目标特征 $\mathbf{x}_1 = [2.0, -1.5]^\top$（弦长 $\|\mathbf{x}_1 - \mathbf{x}_0\|_2 = \sqrt{13} \approx 3.605551$），在 4 步正向欧拉循环（$\Delta\tau = 0.25$）中按式 `(21-3)` 对比传入正向速度 $\mathbf{x}_1 - \mathbf{x}_0$ 与误传逆向速度 $\mathbf{x}_0 - \mathbf{x}_1$ 的终点误差。

<details>
<summary>提示</summary>

- **解题要点**：常速度直线路径单步步长无关，正向到达 $\mathbf{x}_1$，反号则从 $\mathbf{x}_0$ 背向走完整弦长到 $2\mathbf{x}_0 - \mathbf{x}_1$。
- **常见误区**：把逆向扩散网络直接塞进 `x = x + dt * v` 循环，误以为只是步长没调好。

</details>

<details>
<summary>关键一步</summary>

正向速度精确抵达 $[2.0, -1.5]^\top$（终点误差 $0.0$）；误传逆向速度后落到 $2\mathbf{x}_0 - \mathbf{x}_1 = [-4.0, 2.5]^\top$。

</details>

<details>
<summary>最终答案</summary>

反冲终点距目标误差精确等于 2 倍弦长：$2\sqrt{13} \approx 7.211103$。移植流匹配权重务必核实时间零点定义。

```python
# 错误：逆向速度 v_rev = x0 - x1 直接加进正向 +dt 循环，终点反冲 2 倍弦长
x_bad = x_bad + dt * v_rev
# 正确：正向 OT-CFM 加 (x1 - x0)，接入逆向速度场则取负号相减
x_ok = x_ok - dt * v_rev
```

</details>

<a id="e21-07"></a>

#### E21-07：`[T2 推导]` ★ CFG 形式 A（$w$）与形式 B（$\alpha = w - 1$）错配过引导

**题目**：设 $\mathbf{v}_u = [0.4, -0.2]^\top$、$\mathbf{v}_c = [1.6, 0.8]^\top$，目标 $w_{\mathrm{cfg}} = 3.0$。形式 A 为 $\mathbf{v}_u + w(\mathbf{v}_c - \mathbf{v}_u)$，形式 B 为 $\mathbf{v}_c + \alpha(\mathbf{v}_c - \mathbf{v}_u)$。按式 `(21-4)` 验证换算精度，并求错传 `3.0` 及误传 `1.0` 试图关引导时的生效权重与 $L_2$ 误差。

<details>
<summary>提示</summary>

- **解题要点**：把 $\mathbf{v}_c$ 改写为 $\mathbf{v}_u + (\mathbf{v}_c - \mathbf{v}_u)$，可得 $w_{\mathrm{eff}} = \alpha + 1$。
- **常见误区**：消融关 CFG 时习惯性传 `1.0`，在形式 B 下其实施加了 2 倍引导，须传 `0.0`。

</details>

<details>
<summary>关键一步</summary>

差向量 $\Delta\mathbf{v} = \mathbf{v}_c - \mathbf{v}_u = [1.2, 1.0]^\top$，模长 $\|\Delta\mathbf{v}\|_2 = \sqrt{2.44} \approx 1.562050$。

</details>

<details>
<summary>最终答案</summary>

- **规范换算**：按式 `(21-4)` 传 $\alpha = 2.0$，与形式 A 均得 $[4.0, 2.8]^\top$（范数 $4.882622$），数值误差为零（机器精度级）。
- **直接错传 `3.0`**：形式 B 生效 $w_{\mathrm{eff}} = 4.0$，输出膨胀至 $[5.2, 3.8]^\top$（范数 $6.440497$），$L_2$ 误差 $1.562050$。
- **误关引导**：传 `1.0` 仍触发 $2\times$ 引导，产生相同 $1.562050$ 误差。

```python
# 错误：直接把形式 A 的 w=3.0 传给形式 B，实际变成 w_eff=4.0 过引导
v_bad = v_c + w_target * (v_c - v_u)
# 正确：按式 (21-4) 换算 alpha = w - 1，与形式 A 精度偏差仅 8.88e-16
v_ok = v_c + (w_target - 1.0) * (v_c - v_u)
```

</details>

<a id="e21-08"></a>

#### E21-08：`[T2 推导]` 流式实时率误除重叠窗长而非新增帧移时长

**题目**：某流式模块分析窗长 $D_{\mathrm{win}} = 320\ \mathrm{ms}$，帧移 $D_{\mathrm{hop}} = 80\ \mathrm{ms}$，单步耗时 $T_{\mathrm{comp}} = 100\ \mathrm{ms}$（回链第 15 章 `E15-09`）。按式 `(21-5)` 对比误除窗长与除帧移的 $\mathrm{RTF}/\mathrm{RTFx}$，并求持续推流 $10\ \mathrm{s}$ 的积压延迟。

<details>
<summary>提示</summary>

- **解题要点**：每 $80\ \mathrm{ms}$ 来一帧新音频、耗时 $100\ \mathrm{ms}$，每步净欠 $20\ \mathrm{ms}$，10 秒共 125 步（见图 83(b)）。
- **常见误区**：误把 $\mathrm{RTF}_{\mathrm{win}} = 0.3125$ 当作 3 倍实时，忽略了相邻窗共享 `240 ms` 历史。

</details>

<details>
<summary>关键一步</summary>

误除窗长算出虚假乐观值 $\mathrm{RTF}_{\mathrm{win}} = 100/320 = 0.3125$（$\mathrm{RTFx}_{\mathrm{win}} = 3.20$）。

</details>

<details>
<summary>最终答案</summary>

按规范 `N7` 除以新增帧移得真实 $\mathrm{RTF}_{\mathrm{hop}} = 100/80 = 1.2500 > 1$（$\mathrm{RTFx}_{\mathrm{hop}} = 0.80$）。持续 $10\ \mathrm{s}$ 后积压队列死延迟达：

$$
L_{\mathrm{queue}}(10\ \mathrm{s}) = (1.25 - 1.0) \times 10{,}000 = 2{,}500.0\ \mathrm{ms}.
$$

```python
# 错误：除以重叠窗长 320 ms，虚报 RTF=0.3125（假 3.2x 实时）
rtf_bad = t_comp_ms / d_win_ms
# 正确：除以新增帧移 80 ms，如实暴露 RTF=1.25 > 1（10 s 积压 2500 ms）
rtf_ok = t_comp_ms / d_hop_ms
```

</details>

<a id="e21-09"></a>

#### E21-09：`[T1 热身]` 二进制 `MiB/GiB` 与十进制 `MB/GB` 显存及码率换算失算

**题目**：（1）按式 `(21-6)` 核算 `GiB/GB` 与 `MiB/MB` 差额；若分配 $23.0\ \mathrm{GiB}$ 显存却误装入十进制 $24\ \mathrm{GB}$ 池，求溢出赤字（$\mathrm{MiB}$），并换算 $24.5\ \mathrm{GB}$ 对应的 `GiB`。（2）把 `Mimi` $1.1\ \mathrm{kbps}$ 换算为字节速率，求误作 $1.1\ \mathrm{KiB/s}$ 的放大倍数。

<details>
<summary>提示</summary>

- **解题要点**：$1\ \mathrm{GiB} = 1024^3 \approx 1.07374\times 10^9\ \mathrm{B}$；小写 `b` 为 bit、大写 `B` 为 Byte（$1\ \mathrm{B}=8\ \mathrm{b}$）。
- **常见误区**：把 `kbps` 当 `KiB/s` 瞬间将带宽预算算错 $8.192\times$。

</details>

<details>
<summary>关键一步</summary>

`GiB` 高出 `GB` $7.3742\%$，`MiB` 高出 `MB` $4.8576\%$。$24.5\ \mathrm{GB} \approx 22.8174\ \mathrm{GiB}$；而 $23.0\ \mathrm{GiB} \approx 24.6961\ \mathrm{GB}$，放入 $24\ \mathrm{GB}$ 池直接溢出 $-663.82\ \mathrm{MiB}$。

</details>

<details>
<summary>最终答案</summary>

$1.1\ \mathrm{kbps}$ 真实字节流为 $1.1\times 1000 / 8 = 137.50\ \mathrm{B/s}$；若误作 $1.1\ \mathrm{KiB/s} = 1{,}126.4\ \mathrm{B/s}$，预算被系统性放大 $8.192\times$。

</details>

<a id="e21-10"></a>

#### E21-10：`[T2 推导]` ★ `SIM-o` 与 `SIM-r` 说话人参考基准错配虚增相似度

**题目**：在 $192$ 维单位声纹空间中，原始音色 $\mathbf{e}_o$、编解码正交染色 $\alpha_{\mathrm{codec}}\mathbf{u}_c$（$\alpha_{\mathrm{codec}}=0.55$）与合成正交误差 $\beta_{\mathrm{syn}}\mathbf{u}_s$（$\beta_{\mathrm{syn}}=0.40$）两两正交。重建参考 $\mathbf{e}_r \propto \mathbf{e}_o + \alpha_{\mathrm{codec}}\mathbf{u}_c$，合成向量 $\mathbf{e}_g \propto \mathbf{e}_o + \alpha_{\mathrm{codec}}\mathbf{u}_c + \beta_{\mathrm{syn}}\mathbf{u}_s$。求 $\mathrm{SIM\text{-}o}$、$\mathrm{SIM\text{-}r}$ 及虚增幅度。

<details>
<summary>提示</summary>

- **解题要点**：三基底两两正交，模长由勾股定理给出，内积仅留同基底系数乘积之和。
- **常见误区**：拿一篇论文的 `SIM-r` 去和另一篇的 `SIM-o` 直接比高低，把编解码染色项 $\alpha_{\mathrm{codec}}^2$ 错当加分项。

</details>

<details>
<summary>关键一步</summary>

闭式求得：

$$
\mathrm{SIM\text{-}o} = \frac{1}{\sqrt{1 + 0.55^2 + 0.40^2}} \approx 0.826898, \qquad
\mathrm{SIM\text{-}r} = \sqrt{1 + 0.55^2}\,\mathrm{SIM\text{-}o} \approx 0.943715.
$$

</details>

<details>
<summary>最终答案</summary>

仿真与解析值严格一致（机器精度级）。同源染色项将分数凭空虚抬 $+0.116817$；跨模型对比音色克隆必须统一锁定原声参考 $\mathrm{SIM\text{-}o}$。

</details>

<a name="sec-21-5-3"></a>

### 21.5.3 CTC 折叠、因果卷积、RoPE 基数、GQA 广播与 WER 归一化陷阱（E21-11～E21-15）

<a id="e21-11"></a>

#### E21-11：`[T1 热身]` CTC 空白折叠顺序颠倒吞噬全部双写字母

**题目**：给定四条 CTC 路径（`_` 为 $\varnothing$）：`["a","a","_"]`、`["a","_","a"]`、`["h","e","l","l","_","l","o"]`、`["b","o","_","o","k"]`。对比规范顺序（先合并重复、再去空白）与错误逆序的解码结果及错条数。

<details>
<summary>提示</summary>

- **解题要点**：盯住 `l, l, _, l` 与 `o, _, o` 中的下划线——先合并时它充当分隔同字母的挡板。
- **常见误区**：把 $\varnothing$ 误当普通静音，以为先删后删结果一致。

</details>

<details>
<summary>关键一步</summary>

| 原始对齐路径 | 规范顺序（先合并再去空白） | 逆序写法（先去空白再合并） | 是否一致 |
|---|---|---|---|
| `["a","a","_"]` | `"a"` | `"a"` | 一致 |
| `["a","_","a"]` | `"aa"` | `"a"` | 错误（吞双字母） |
| `["h","e","l","l","_","l","o"]` | `"hello"` | `"helo"` | 错误（漏 `l`） |
| `["b","o","_","o","k"]` | `"book"` | `"bok"` | 错误（漏 `o`） |

</details>

<details>
<summary>最终答案</summary>

先滤除空白符会使相邻同字母紧贴而被误合并，4 条中多达 3 条漏字。手写解码器须严格先去重、后删空。

```python
# 错误：先去空白再合并重复，"book" 的 ["b","o","_","o","k"] 坍缩成 "bok"
no_b = [x for x in path if x != "_"]
bad = "".join(c for i, c in enumerate(no_b) if i == 0 or c != no_b[i - 1])
# 正确：先合并相邻重复字符，再移除空白符 "_"
dedup = [c for i, c in enumerate(path) if i == 0 or c != path[i - 1]]
ok = "".join(c for c in dedup if c != "_")
```

</details>

<a id="e21-12"></a>

#### E21-12：`[T2 推导]` 对称 Same 填充 1D 卷积引发 7 采样点未来泄漏

**题目**：三层膨胀 1D 卷积参数 $(3,1),(3,2),(3,4)$，种子 `2026` 生成长度 40 的标准正态输入及三个均值为零、标准差 `0.5` 的卷积核。在 $t_0=20$ 后单点 $t_0+1$ 加 `5.0`（或从 $t_0+1$ 至末尾持续加 `5.0`），按式 `(21-9)` 对比对称 `same` 填充与严格因果左填充在 $t \le t_0$ 的泄漏步数与峰值。

<details>
<summary>提示</summary>

- **解题要点**：单层对称填充向右借用 $(k_l-1)d_l/2$ 点，三层直接相加。
- **常见误区**：图省事直接写 `padding="same"`，上线逐块流式拿不到未来帧导致音质暴跌。

</details>

<details>
<summary>关键一步</summary>

对称填充三层累计向右前瞻 $L_{\mathrm{right}} = 1 + 2 + 4 = 7$ 个未来采样点。

</details>

<details>
<summary>最终答案</summary>

对称填充下，单点脉冲污染 $t\le t_0$ 的 7 个位置、泄漏峰值 $1.410685$；持续阶跃同样污染 7 个位置、峰值 $5.450844$。改按式 `(21-9)` 施加严格左填充 $P_{\mathrm{left}}^{(l)}=(k_l-1)d_l$、右侧零填充后，最大泄漏严格为 $0.0$。

```python
# 错误：左右对称填充，三层膨胀卷积偷偷前瞻 7 个未来采样点
x_bad = np.pad(x, (pad // 2, pad // 2))
# 正确：严格因果左填充 P_left = (k - 1) * d、右侧零填充，未来泄漏为 0.0
x_ok = np.pad(x, ((k - 1) * d, 0))
```

</details>

<a id="e21-13"></a>

#### E21-13：`[T4 系统]` ★ 长上下文 RoPE 基数混用与高频退相干错相

**题目**：在 $d = 64$ 维头与 $25\ \mathrm{Hz}$ 长上下文（$m = 4{,}000$）中，用 `q = np.random.default_rng(2026).normal(size=64) / 8` 且 `k = q.copy()`，按相邻坐标两两旋转计算未缩放点积。（1）比较 $\theta_{\mathrm{base}}=10^6$ 与 $10^4$ 在滞后 `1,024` 与 `3,000` 步的自点积；（2）比较同基数与混基数（查 $10^6$、键 $10^4$）在位置 `100` 与 `500` 的零滞后点积绝对差。

<details>
<summary>提示</summary>

- **解题要点**：角频率 $\omega_i = \theta_{\mathrm{base}}^{-2i/d}$；同基数点积仅依赖相对距离 $m-n$，混基数则残留绝对位置项 $(\omega_i^{(q)}-\omega_i^{(k)})m$。
- **常见误区**：仅取首对坐标非零时角频率恒为 `1`，会掩盖混基数错相缺陷。

</details>

<details>
<summary>关键一步</summary>

| 相对滞后步数 | 长窗基数 $\theta_{\mathrm{base}} = 10^6$ | 旧默认基数 $\theta_{\mathrm{base}} = 10^4$ | 物理表现 |
|---|---|---|---|
| 滞后 $1{,}024$ 步 | $+0.703245$ | $+0.382638$ | 低基数高频分量快速失相 |
| 滞后 $3{,}000$ 步 | $+0.635807$ | $-0.164554$ | 低基数远程自相关翻负 |

</details>

<details>
<summary>最终答案</summary>

同基数在位置 `100` 与 `500` 的零滞后点积差严格为 $0.0$；混用两套基数时两点积分别为 `0.568470` 与 `0.607666`，未舍入绝对差保留六位小数为 $0.039195$。推理引擎必须与权重逐字锁死 `rope_theta`。

</details>

<a id="e21-14"></a>

#### E21-14：`[T3 实验]` ★ GQA 键值头展开误用 `tile` 替代 `repeat` 导致半数头错配

**题目**：某 GQA 层含 $n_h = 8$ 查询头与 $n_{\mathrm{kv}} = 2$ 键值头（值特征恒为 $+1.0$ 与 $-3.0$）。对比 `np.repeat` 与误用 `np.tile` 的头映射序列、被污染头索引、查询头 1 输出及最大绝对误差。

<details>
<summary>提示</summary>

- **解题要点**：写出两个长度为 8 的索引序列——`repeat([0,1], 4)` 连续分块，`tile([0,1], 4)` 周期交错。
- **常见误区**：两者输出张量形状一致且无运行时报错，须写单测断言每个头的分组映射。

</details>

<details>
<summary>关键一步</summary>

`repeat` 产出 `[0,0,0,0,1,1,1,1]`（查询头 1 输出 `+1.0`）；`tile` 产出 `[0,1,0,1,0,1,0,1]`，污染索引 `{1,3,4,6}` 共 4 个查询头（50%），令查询头 1 翻转为 `-3.0`，最大绝对误差达 `4.0`。

</details>

<details>
<summary>最终答案</summary>

导出 ONNX 或手写注意力核时必须按组使用 `repeat` 展开键值头并对各头索引做显式断言。

```python
# 错误：np.tile 周期交错 [0,1,0,1,0,1,0,1]，静默污染 50% 查询头
kv_bad = np.tile(kv_heads, (1, n_h // n_kv, 1, 1))
# 正确：np.repeat 按组连续复制 [0,0,0,0,1,1,1,1]，各查询头精确对齐
kv_ok = np.repeat(kv_heads, n_h // n_kv, axis=1)
```

</details>

<a id="e21-15"></a>

#### E21-15：`[T1 热身]` 自定义正则与通用规则：高达 100 pp 的幽灵 WER 波动

**题目**：考察读音等价的英文参考句 `"In 2026, Dr. Lee is going to buy the color kit for $20."`（$N=13$ 词）与转写 `"in two thousand twenty six uh doctor lee is gonna buy the colour kit for twenty dollars"`（承接 `E04-01` 与 `E15-01`）。对比原始比对、去标点小写、定制 7 条正则与第 15 章通用 `whisper_style_normalize` 的 WER，说明口径切换如何制造高达 `100 pp` 波动。

<details>
<summary>提示</summary>

- **解题要点**：逐项清点大小写、数字 `2026`、称谓 `Dr.`、连读 `gonna`、填充词 `uh`、拼写 `colour` 与货币 `$20`。
- **常见误区**：跨论文直接拼表比 WER，却未锁定同一版本归一化脚本。

</details>

<details>
<summary>关键一步</summary>

| 文本归一化流水线 | 替换 / 删除 / 插入（$N$） | 实测 WER | 误差根源 |
|---|---|---|---|
| 原始逐词比对 | $S=9,\ D=0,\ I=4$（$N=13$） | $100.00\%$ | 大小写、标点、数字、货币、缩写与英美拼写全判错 |
| 基础去标点小写 | $S=5,\ D=1,\ I=5$（$N=13$） | $84.62\%$ | 仍将 `2026`、`Dr.`、`$20`、`colour`、`gonna` 与 `uh` 判错 |
| 定制 7 条正则（仅作反例） | $S=0,\ D=0,\ I=0$（$N=13$） | $0.00\%$ | 为单句写死去 `uh`、展 `gonna` 与 `Dr.`，不可跨题复用 |
| 第 15 章通用 `whisper_style_normalize` | $S=2,\ D=1,\ I=1$（$N=14$） | $28.57\%$ | 归一了年份、货币（`$20` 展为两词故 $N=14$）与拼写，保留 `uh/gonna/Dr.` 差异 |

</details>

<details>
<summary>最终答案</summary>

相对原始 `100.00%`，定制 7 条正则制造 `100.00 pp` 幽灵波动，通用规则亦差 `71.43 pp`（实测 `28.57%`）。跨模型比 WER 必须锁定并披露同一归一化脚本版本，禁止单句定制规则。

</details>

下表汇总全部 15 道复算题的核验指标：

| 练习编号 | 陷阱类别 | 错用基线实测结果 | 规范修正实测结果 | 关联章节 |
|---|---|---|---|---|
| `E21-01` | Softmax 上溢 | `fp16/fp64` 均 `NaN`（上限 `11.09/709.78`） | 误差 `0.0`，`[0.6652, 0.2447, 0.0900]` | Ch 0 §0.1 |
| `E21-02` | Log-Mel 静音下溢 | `log(0)=-inf`；`+1e-12` 导数 `1e12` | `max(E,1e-5)` 静区 `-11.51`，导数 `0.0` | Ch 0 §0.2, Ch 2 |
| `E21-03` | HTK vs. Slaney | 最大频差 `262.15 Hz`，MAE `3.45 nats` | 统一标度与面积归一化，峰位对齐 | Ch 0 §0.2, Ch 2 |
| `E21-04` | 偶数 FSQ 取整 | 仅 3 级（4D 死码 `68.36%`）或 5 级越界 | 预平移 / Mentzer 精确 4 级，误差 `0.0` | Ch 3 §3.2 |
| `E21-05` | `(B,Q,T)` `reshape` | 静默错配 `82.81%`，SNR `-2.23 dB` | `swapaxes(1, 2)` 零误差还原（`0.0`） | Ch 3, Ch 6 |
| `E21-06` | OT-CFM 符号反转 | 终点反冲，误差 `7.2111`（$2\times$ 弦长） | 统一 $\tau:0\to 1$ 方向，误差 `0.0` | Ch 5, Ch 8 |
| `E21-07` | CFG $w$ vs. $w-1$ | 隐式放大至 $w=4$，误差 `1.5621` | 换算 $\alpha=w-1$，机器精度等价 | Ch 5, Ch 8 |
| `E21-08` | RTF 除窗长 vs. 帧移 | 虚报 `0.3125`（`3.2×` 实时） | 真实 `1.2500`，10 s 积压 `2500 ms` | Ch 1, 14, 15 |
| `E21-09` | `GiB` vs. `GB` / `kbps` | `23 GiB` 装 `24 GB` 爆 `-663.82 MiB`；`8.192×` 错 | 二进制算显存、十进制算码率 | Ch 3, Ch 14 |
| `E21-10` | `SIM-o` vs. `SIM-r` | `SIM-r = 0.9437` 虚高 `+0.1168` | 统一锁定原声参考 `SIM-o = 0.8269` | Ch 3, 5, 15 |
| `E21-11` | CTC 折叠顺序 | 错删双字母（`"book"→"bok"`，`3/4` 错） | 先合并重复后去空白，`4/4` 精确 | Ch 4 §4.1 |
| `E21-12` | 因果 vs. 对称卷积 | 对称填充泄漏 7 步未来，幅值 `1.4107` | 严格左填充，未来泄漏 `0.0` | Ch 0 §0.2, Ch 2–3 |
| `E21-13` | RoPE 基数混用 | 滞后 3000 翻负 `-0.1646`，失平移不变 | 同用 $\theta_{\mathrm{base}}=10^6$，误差 `0.0` | Ch 0 §0.2, Ch 6, 14 |
| `E21-14` | GQA `tile` vs. `repeat` | 污染 4/8 查询头，误差 `4.0` | `np.repeat` 精确分组配对 | Ch 0 §0.2, Ch 6, 14 |
| `E21-15` | WER 归一化陷阱 | 原始 `100.0%` vs. 基本 `84.62%` | 通用 `28.57%`；定制 7 正则 `0.0%`（反例） | Ch 4, Ch 15 |

<a name="sec-21-5-4"></a>

### 21.5.4 四条音频评测红线与八要素定量口径速查卡

所有跨章论文表格与线上验收主张须同时满足全书统一的**四条音频评测红线**与**八要素口径检查单**（详案见[第 15 章](../chapters/15_evaluation-benchmarks-selection.md)）：

| 核查项目 | 强制验收标准 | 典型违规反例 |
|---|---|---|
| **红线 1：听测面板边界** | 仅在同组盲听、CMOS、MUSHRA 或 Bradley-Terry 置信区间内比较主观分 | 把不同论文、不同听众面板的绝对 MOS 直接相减宣称领先 |
| **红线 2：代理指标边界** | 将 UTMOS、FAD、Whisper 裁判视作趋势辅助而非真人盲听替代 | 只看 UTMOS 上涨或混用 `SIM-r` 宣称音色克隆优于真人 |
| **红线 3：流式实时口径** | 明确标注前瞻帧数、硬件型号、并发路数与按帧移归一化之 $\mathrm{RTF}_{\mathrm{hop}}$ | 把带 $320\ \mathrm{ms}$ 前瞻且按窗长算出的 $\mathrm{RTF}_{\mathrm{win}}$ 标为严格因果实时 |
| **红线 4：伪影探针放行** | 降噪、低比特量化与低码率编解码同步核查情感、声调与高频擦音 | 仅凭文本翻译 chrF 或干净集 WER 放行量化模型，忽略情感暴跌 |
| **八要素完整度** | 齐备数据集划分、声学条件、因果前瞻、指标方向、同条件基线、统计聚合、算力延迟与一手出处 | 仅给出单一裸分且省略文本归一化版本、采样率或置信区间 |

在仓库根目录运行以下任一零 GPU 命令，即可在 0.1 秒内输出全部 15 项陷阱的断言核验结果：

```bash
.venv/bin/python scripts/omni_lab.py run appendix_a
.venv/bin/python -m codes.chapters.appendix_a.verify_appendix_a --json
```
