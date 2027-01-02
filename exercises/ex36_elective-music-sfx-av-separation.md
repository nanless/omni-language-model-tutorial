# 卷七独立题解 · 第 36 章 · 音乐生成、音效拟音与多模态声源分离专题

🌐 **简体中文** ｜ [English](../exercises_en/ex36_elective-music-sfx-av-separation.md)

> 本册为[第 36 章 · 音乐生成、音效拟音与多模态声源分离专题](../chapters/59_elective-broadband-sfx-longform-music.md#sec-59-1)独立纯题解，覆盖全部 **11** 题（`E36-01` ～ `E36-11`），对齐正文章尾 `q-e36-01` ～ `q-e36-11` 与 `codes/chapters/ch08/chapter08_experiments.py`。
>
> - **返回正文**：[第 36 章正文](../chapters/59_elective-broadband-sfx-longform-music.md) ｜ **实验入口**：`python3 scripts/omni_lab.py run <cli_spec_id> --trace`

## 题号与 CLI 复现索引

> **CLI 兼容映射注记**：下表 `E36-01` ～ `E36-11` 绑定的 `E08-*` 均为历史兼容 `cli_spec_id`，其 CLI 兼容读数来自 `schema/exercise_registry_v3.json` 绑定的基准回归套件（保留向后兼容），手算推导与正文 `q-e36-01` ～ `q-e36-11` 一一对应。

| 题号 | 难度 / 题型 | CLI ID | 关联正文与核验核心 |
|---|---|---|---|
| [`E36-01`](#e36-01) | T3 · 证明手算 | `E08-01` | [`q-e36-01`](../chapters/59_elective-broadband-sfx-longform-music.md#sec-59-1) `AdaLN-Zero` 死锁反证与手算 |
| [`E36-02`](#e36-02) | T3 · 无奇点 | `E08-03` | [`q-e36-02`](../chapters/59_elective-broadband-sfx-longform-music.md#sec-59-1) `v`-预测无除法反演与流曲率 |
| [`E36-03`](#e36-03) | T1 · 收缩边界 | `E08-05` | [`q-e36-03`](../chapters/59_elective-broadband-sfx-longform-music.md#sec-59-1) Dual-CFG 收缩、排序与削波悬崖 |
| [`E36-04`](#e36-04) | T2 · 切向证明 | `E08-08` | [`q-e36-04`](../chapters/59_elective-broadband-sfx-longform-music.md#sec-59-1) 同雾度掩码、REPA 切向与漂移 |
| [`E36-05`](#e36-05) | T1 · 漂移分解 | `E08-09` | [`q-e36-05`](../chapters/59_elective-broadband-sfx-longform-music.md#sec-59-1) 四分钟步数账本与 96 小节漂移 |
| [`E36-06`](#e36-06) | T2 · 碰撞归中 | `E08-10` | [`q-e36-06`](../chapters/59_elective-broadband-sfx-longform-music.md#sec-59-1) `180 BPM` 碰撞与 `<120 Hz` 归中 |
| [`E36-07`](#e36-07) | T1 · 亚帧插值 | `E08-12` | [`q-e36-07`](../chapters/59_elective-broadband-sfx-longform-music.md#sec-59-1) ITU-R 非对称窗、亚帧与 FAD |
| [`E36-08`](#e36-08) | T2 · 锁相汇聚 | `E08-13` | [`q-e36-08`](../chapters/59_elective-broadband-sfx-longform-music.md#sec-59-1) `Scaled-RoPE` 锁相与 Audio Sink |
| [`E36-09`](#e36-09) | T4 · 张量核算 | `E08-14` | [`q-e36-09`](../chapters/59_elective-broadband-sfx-longform-music.md#sec-59-1) JAVG `54×` 失衡与 `SAM 464d` |
| [`E36-10`](#e36-10) | T1 · 相移守恒 | `E08-15` | [`q-e36-10`](../chapters/59_elective-broadband-sfx-longform-music.md#sec-59-1) `500 Hz` 相移归零与混音平分 |
| [`E36-11`](#e36-11) | T4 · 极值选型 | `E08-16` | [`q-e36-11`](../chapters/59_elective-broadband-sfx-longform-music.md#sec-59-1) `Best-of-k` 拐点、失配与实时界 |

---

> **CLI 兼容提示（`E36-01` ～ `E36-11`）**：以下 11 题的 CLI 兼容读数来自 `schema/exercise_registry_v3.json` 绑定的基准回归套件（保留向后兼容），手算推导与正文 `q-e36-01` ～ `q-e36-11` 一一对应。

<a id="e36-01"></a>

### E36-01 · AdaLN-Zero 死锁反证与手算

- **题型**：T3 证明手算 ｜ **CLI（历史兼容）**：`python3 scripts/omni_lab.py run E08-01 --trace` ｜ **正文**：[`q-e36-01`](../chapters/59_elective-broadband-sfx-longform-music.md#sec-59-1)
- **题干**：证裸写 $\boldsymbol{\gamma}_1$ 令第 0 步 $\partial\mathcal{L}/\partial\boldsymbol{\alpha}_1$ 与 $\partial\mathcal{L}/\partial\boldsymbol{\gamma}_1$ 同零；对 $\mathbf{x}=[2,6]^\top, \boldsymbol{\gamma}_1=[0.25,-0.25]^\top, \boldsymbol{\beta}_1=[1,-1]^\top$ 算 $\mathbf{H}_1$ 并对拍 `E08-01`。

$$\frac{\partial \mathcal{L}}{\partial \boldsymbol{\alpha}_1} = \frac{\partial \mathcal{L}}{\partial \mathbf{Y}} \odot \mathrm{Attn}(\mathbf{0}) = \mathbf{0}, \qquad \frac{\partial \mathcal{L}}{\partial \boldsymbol{\gamma}_1}\Big|_{\boldsymbol{\alpha}_1=\mathbf{0}} = \mathbf{0} \tag{S36-1}$$

式中 $\mathbf{Y}$ 为残差输出，$\boldsymbol{\alpha}_1, \boldsymbol{\gamma}_1$ 为零初始化残差门控与归一化缩放向量，$\mathcal{L}$ 为训练损失。

<details><summary>展开详解与数值验算</summary>

1. **死锁与解除**：裸写 $\boldsymbol{\gamma}_1 \odot \mathrm{LN}(\mathbf{X})$ 在第 0 步输出全零，致 $\mathrm{Attn}(\mathbf{0})=\mathbf{0}$ 且门控 $\boldsymbol{\alpha}_1=\mathbf{0}$，形成双向零梯度死锁；改写为 $(\mathbf{1}+\boldsymbol{\gamma}_1)\odot\mathrm{LN}(\mathbf{X})+\boldsymbol{\beta}_1$ 后第 0 步非零激活立即唤醒 $\partial\mathcal{L}/\partial\boldsymbol{\alpha}_1$。
2. **手算验算**：$\mathrm{LN}([2,6]^\top)=[-1,+1]^\top$，得 $\mathbf{H}_1 = [1.25,0.75]^\top\odot[-1,1]^\top + [1,-1]^\top = \mathbf{[-0.25, -0.25]^\top}$。
3. **CLI 兼容读数（`E08-01`，基准回归套件）**：恒等映射误差 `0.0`、雅可比误差 `1.40e-10`、激活扰动 `1.7913`、首步门控梯度 `0.4108`。

</details>

**易错点**：手算二维 `LayerNorm` 须用总体方差（除以 $d=2$），用样本方差（除以 $d-1$）会算错归一值。

---

<a id="e36-02"></a>

### E36-02 · v-预测高噪声无奇点推导与流曲率对比

- **题型**：T3 推导 ｜ **CLI（历史兼容）**：`python3 scripts/omni_lab.py run E08-03 --trace` ｜ **正文**：[`q-e36-02`](../chapters/59_elective-broadband-sfx-longform-music.md#sec-59-1)
- **题干**：由 $\alpha_\tau=\sin(\tfrac{\pi}{2}\tau), \sigma_\tau=\cos(\tfrac{\pi}{2}\tau)$ 推无除法反演，比 $\tau=0.01$ 时 $\epsilon$-预测与 `v`-预测误差放大倍数并结合 `E08-03`。

$$\mathbf{z}_1 = \alpha_\tau\mathbf{z}_\tau - \sigma_\tau\mathbf{v}_\tau, \qquad \frac{\|\Delta\mathbf{z}_1^{(\epsilon)}\|}{\|\Delta\boldsymbol{\epsilon}\|} = \frac{\sigma_\tau}{\alpha_\tau}, \qquad \frac{\|\Delta\mathbf{z}_1^{(v)}\|}{\|\Delta\mathbf{v}\|} = \sigma_\tau \tag{S36-2}$$

式中 $\alpha_\tau, \sigma_\tau$ 为三角调度系数，$\mathbf{z}_\tau, \mathbf{z}_1$ 为带噪与干净潜码，$\Delta\boldsymbol{\epsilon}, \Delta\mathbf{v}$ 为单位预测误差。

<details><summary>展开详解与数值验算</summary>

1. **无奇点对比**：因 $\alpha_\tau^2+\sigma_\tau^2\equiv 1$，旋转矩阵转置即逆，免除法。在 $\tau=0.01$ 时 $\alpha_{0.01}=\mathbf{0.015707},\ \sigma_{0.01}=\mathbf{0.999877}$：$\epsilon$-预测把误差放大 **`63.66×`**，而 `v`-预测仅 **`0.9999×`**。
2. **CLI 兼容读数（`E08-03`，基准回归套件）**：OT-CFM 弯曲度 `1.0`、曲率 `0.0`、1 步 Euler 误差 `0.0`；弯曲 VP 曲率 `0.4624`，4 步 Euler 误差 `0.2895`，16 步中点法压至 `0.00139`。

</details>

**易错点**：$\epsilon$-预测的高噪爆炸源于反推干净态的 $1/\alpha_\tau$ 除法，单纯压低学习率无法消除。

---

<a id="e36-03"></a>

### E36-03 · Dual-CFG 退化收缩、条件排序与削波边界

- **题型**：T1 代数实验 ｜ **CLI（历史兼容）**：`python3 scripts/omni_lab.py run E08-05 --trace` ｜ **正文**：[`q-e36-03`](../chapters/59_elective-broadband-sfx-longform-music.md#sec-59-1)
- **题干**：证 $w_1=w_2=w_{\mathrm{cfg}}$ 精确收缩为单 CFG；构反例说明条件排序不可交换，并在 `E08-05` 定位削波临界权重和。

$$\tilde{\mathbf{v}}_\theta = \mathbf{v}(\varnothing,\varnothing) + w_{\mathrm{cfg}}\Bigl(\mathbf{v}(\mathbf{c}_1,\varnothing)-\mathbf{v}(\varnothing,\varnothing)+\mathbf{v}(\mathbf{c}_1,\mathbf{c}_2)-\mathbf{v}(\mathbf{c}_1,\varnothing)\Bigr) = \mathbf{v}(\varnothing,\varnothing) + w_{\mathrm{cfg}}\bigl(\mathbf{v}(\mathbf{c}_1,\mathbf{c}_2)-\mathbf{v}(\varnothing,\varnothing)\bigr) \tag{S36-3}$$

式中 $\mathbf{c}_1, \mathbf{c}_2$ 为先后注入条件，$w_{\mathrm{cfg}}$ 为共享权重，$\tilde{\mathbf{v}}_\theta$ 为合成速度。

<details><summary>展开详解与数值验算</summary>

1. **不可交换反例**：设 $\mathbf{v}(\varnothing,\varnothing)=[0,0]^\top, \mathbf{v}(\mathbf{c}_{\mathrm{vid}},\varnothing)=[2,0]^\top, \mathbf{v}(\varnothing,\mathbf{c}_{\mathrm{txt}})=[1,1]^\top, \mathbf{v}(\mathbf{c}_{\mathrm{vid}},\mathbf{c}_{\mathrm{txt}})=[3,2]^\top$，取 $(4, 2)$。视频居首得 **`[10, 4]`**，文本居首得 **`[8, 6]`**，故时序锚定条件须居首。
2. **CLI 兼容读数（`E08-05`，基准回归套件）**：望远镜误差与无引导还原误差均处于机器精度级（$< 10^{-12}$）、双条件 NFE 比 `1.5×`；扫描 $w_2=1/3/6/10$ 削波距离为 `0.0 / 0.3360 / 2.8083 / 6.3790`，须守 $w_1+w_2 \le 9$。

</details>

**易错点**：$w_1 \neq w_2$ 时交换条件顺序会改写共同分量的放大倍率，削弱音画踩点。

---

<a id="e36-04"></a>

### E36-04 · 同雾度掩码 ODE 与 REPA 切向梯度证明

- **题型**：T2 证明 ｜ **CLI（历史兼容）**：`python3 scripts/omni_lab.py run E08-08 --trace` ｜ **正文**：[`q-e36-04`](../chapters/59_elective-broadband-sfx-longform-music.md#sec-59-1)
- **题干**：说明 $\tau=0.3$ 硬拼干净 $\mathbf{z}_{\mathrm{known}}$ 为何诱发爆音；推式 `(36-9)` 证 $\langle\nabla_{\mathbf{p}}\mathcal{L}_{\mathrm{REPA}},\mathbf{p}\rangle=0$，解释为何不宜挂 DiT 最末层。

$$\nabla_{\mathbf{p}}\mathcal{L}_{\mathrm{REPA}}^{(t)} = -\frac{1}{\|\mathbf{p}\|_2}\left(\mathbf{I} - \frac{\mathbf{p}\mathbf{p}^\top}{\|\mathbf{p}\|_2^2}\right)\hat{\mathbf{y}}_t^*, \qquad \bigl\langle\nabla_{\mathbf{p}}\mathcal{L}_{\mathrm{REPA}}^{(t)},\; \mathbf{p}\bigr\rangle \equiv 0 \tag{S36-4}$$

式中 $\mathbf{p}=h_\phi(\mathbf{h}_t^{(l)})$ 为投影向量，$\hat{\mathbf{y}}_t^*$ 为归一化教师特征，$\mathcal{L}_{\mathrm{REPA}}^{(t)}$ 为余弦对齐损失。

<details><summary>展开详解与数值验算</summary>

1. **同雾度机理**：$\tau=0.3$ 时生成区含 `70%` 噪声，硬拼零噪已知区会造能量方差阶跃，经声码器放大为接缝爆音；须按 $(1-\tau)\mathbf{z}_0 + \tau\mathbf{z}_{\mathrm{known}}$ 同步加噪。
2. **切向正交与挂载层**：商法则直接导出切空间投影阵，与 $\mathbf{p}$ 内积恒零（纯调方向）。因语义教师缺乏高频瞬态，挂 DiT 最末层会迫使输出发闷糊边，应仅挂前中 `1/3` 层且推理拆除。
3. **CLI 兼容读数（`E08-08`，基准回归套件）**：4 分钟四档总步数 `48,000 / 5,160 / 3,000 / 1,200`；96 小节开环理论漂移 `276.43 ms`（实测 `262.61 ms`），混合分块 DiT 压至 `12.33 ms`。

</details>

**易错点**：REPA 投影头仅用于训练加速，推理时务必拆除，也不可拿它替代主观听感指标。

---

<a id="e36-05"></a>

### E36-05 · 四分钟全曲预算与 96 小节漂移分解

- **题型**：T1 核算 ｜ **CLI（历史兼容）**：`python3 scripts/omni_lab.py run E08-09 --trace` ｜ **正文**：[`q-e36-05`](../chapters/59_elective-broadband-sfx-longform-music.md#sec-59-1)
- **题干**：核算 `240 s` 曲目四档帧率总步数；取 $\mu_{\mathrm{bias}}=2.5\ \mathrm{ms}, \sigma_{\mathrm{jit}}=14\ \mathrm{ms}$，手算第 `48 / 96` 小节理论 RMS 漂移及 $\mu_{\mathrm{bias}}=0$ 退化值。

$$L_{\mathrm{seq}} = D \cdot f_r \cdot Q_{\mathrm{eff}}, \qquad \mathrm{RMS}(E_b) = \sqrt{b^2\mu_{\mathrm{bias}}^2 + b\sigma_{\mathrm{jit}}^2} \tag{S36-5}$$

式中 $D=240\ \mathrm{s}$ 为时长，$f_r, Q_{\mathrm{eff}}$ 为帧率与码本流数，$b$ 为小节号，$\mu_{\mathrm{bias}}, \sigma_{\mathrm{jit}}$ 为单小节偏置与抖动。

<details><summary>展开详解与数值验算</summary>

1. **四档步数**：`MusicGen 50Hz×4` 为 **`48,000`**，`Stable Audio 2 21.5Hz` 为 **`5,160`**，`HeartCodec 12.5Hz` 为 **`3,000`**，`DiffRhythm 2 5Hz` 为 **`1,200`**。
2. **第 `48 / 96` 小节漂移**：$b=48$ 得 $\sqrt{120^2 + 48\times 196} = \mathbf{154.30\ \mathrm{ms}}$（无偏置 `96.99 ms`）；$b=96$ 得 $\sqrt{240^2 + 96\times 196} = \mathbf{276.43\ \mathrm{ms}}$（无偏置 `137.17 ms`）。
3. **CLI 兼容读数（`E08-09`，基准回归套件）**：`160 BPM` 三十二分音符间距 `46.875 ms`，8 音落入 `12.5 Hz` 仅占 `5` 帧（碰撞率 `37.5%`），符号大三和弦半音程精确 `[4, 7]`。

</details>

**易错点**：单小节 `2.5 ms` 偏置按 $b$ 线性累积、方差按 $b^2$ 增长，长曲后半段会迅速压倒 $\sqrt{b}$ 随机抖动。

---

<a id="e36-06"></a>

### E36-06 · 高 BPM 碰撞率与低频单声道化

- **题型**：T2 核算 ｜ **CLI（历史兼容）**：`python3 scripts/omni_lab.py run E08-10 --trace` ｜ **正文**：[`q-e36-06`](../chapters/59_elective-broadband-sfx-longform-music.md#sec-59-1)
- **题干**：求 `180 BPM` 连续 8 个三十二分音符在 `12.5 Hz` 与 `25 Hz` 网格的碰撞率；对 `60 Hz` 反相底鼓 $L=+1, R=-1$ 做 `<120 Hz` 归中，验单声道求和能量变化。

$$\Delta t_{32} = \frac{60{,}000}{8\cdot\mathrm{BPM}}, \qquad \begin{bmatrix}M\\S\end{bmatrix} = \frac{1}{\sqrt{2}}\begin{bmatrix}1 & 1\\1 & -1\end{bmatrix}\begin{bmatrix}L\\R\end{bmatrix} \tag{S36-6}$$

式中 $\Delta t_{32}$ 为三十二分音符间距（`ms`），$M, S$ 为中侧声道分量，$L, R$ 为左右声道。

<details><summary>展开详解与数值验算</summary>

1. **碰撞率**：`180 BPM` 下 $\Delta t_{32} = \mathbf{41.667\ \mathrm{ms}}$。`12.5 Hz`（帧宽 `80 ms`）按 `E08-09` 向下取整分桶落入 `4` 帧，碰撞率 **`50.0%`**（四舍五入占 `5` 帧，碰撞 `37.5%`）；`25 Hz`（帧宽 `40 ms`）因 $41.667 > 40$，8 音全落不同帧，碰撞 **`0.0%`**。
2. **反相底鼓归中**：原始能量 $|L|^2+|R|^2=2$，变换得 $M=0, S=\sqrt{2}$；滤除 `<120 Hz` 侧声道（$\tilde{S}=0$）后能量直跌至 **`0`**，验证低频反相在单声道归中下完全抵消。
3. **CLI 兼容读数（`E08-10`，基准回归套件）**：音画亚帧互相关最大估计误差 `0.0112 ms`，准确拦截 `-80 ms` 与 `+200 ms` 越界点。

</details>

**易错点**：`<120 Hz` 归中无法挽救已完全反相的底鼓，而是用于发行前暴露并剔除危险侧向低频。

---

<a id="e36-07"></a>

### E36-07 · 非对称 ITU-R 窗与抛物线亚帧互相关

- **题型**：T1 插值 ｜ **CLI（历史兼容）**：`python3 scripts/omni_lab.py run E08-12 --trace` ｜ **正文**：[`q-e36-07`](../chapters/59_elective-broadband-sfx-longform-music.md#sec-59-1)
- **题干**：仅查 $|\Delta_{\mathrm{AV}}|\le 100\ \mathrm{ms}$ 会漏放哪类穿帮；在 `100 Hz` 测得 $k^*=2,\ R[1]=0.78, R[2]=0.94, R[3]=0.88$，手算亚帧偏移 $\hat{\Delta}_{\mathrm{AV}}$。

$$\delta^* = \frac{R[k^*-1]-R[k^*+1]}{2\bigl(R[k^*-1]-2R[k^*]+R[k^*+1]\bigr)}, \qquad \hat{\Delta}_{\mathrm{AV}} = (k^* + \delta^*)\Delta t \tag{S36-7}$$

式中 $k^*$ 为离散峰索引，$\delta^*$ 为亚帧偏移，$\Delta t$ 为网格步长，$\hat{\Delta}_{\mathrm{AV}}$ 为带符号音画偏移。

<details><summary>展开详解与数值验算</summary>

1. **漏放区域**：ITU-R 窗为 `[-125, +45] ms`，对称阈值 $|\Delta_{\mathrm{AV}}|\le 100\ \mathrm{ms}$ 会漏放 **`(+45, +100] ms` 的“声音提前于画面”穿帮样本**，同时误杀 `[-125, -100) ms` 合法微滞后样本。
2. **亚帧手算**：$\delta^* = (0.78-0.88)/[2(0.78-1.88+0.88)] = -0.10/(-0.44) = \mathbf{+0.2273}$ 帧，乘 `10 ms` 得 $\hat{\Delta}_{\mathrm{AV}} = \mathbf{+22.27\ \mathrm{ms}}$（落入安全窗）。
3. **CLI 兼容读数（`E08-12`，基准回归套件）**：同分布 FAD 处于机器精度级（$< 10^{-12}$）、平移样本 FAD `0.46`，CLAP 匹配/失配余弦 `+0.9947 / -0.1940`。

</details>

**易错点**：只报无符号 `|DeSync|` 会掩盖“声超前”致命穿帮，必须带符号按非对称窗验收。

---

<a id="e36-08"></a>

### E36-08 · Scaled-RoPE 锁相与 Audio Sink 抑串扰

- **题型**：T2 推导 ｜ **CLI（历史兼容）**：`python3 scripts/omni_lab.py run E08-13 --trace` ｜ **正文**：[`q-e36-08`](../chapters/59_elective-broadband-sfx-longform-music.md#sec-59-1)
- **题干**：$r_v=24\ \mathrm{FPS}, r_a=12.5\ \mathrm{Hz}$ 时求音频角频率缩放因子，验 $t_v=t_a=3.5\ \mathrm{s}$ 相位差；说明零值 Audio Sink 如何在保 Softmax 归一化前提下砍串扰范数。

$$\theta_j^{(\mathrm{aud})} = \theta_j^{(\mathrm{vid})}\,\frac{r_v}{r_a}, \qquad \Delta\varphi_j = \theta_j^{(\mathrm{vid})}\,r_v\,(t_v - t_a) \tag{S36-8}$$

式中 $r_v, r_a$ 为视音频帧率，$\theta_j^{(\mathrm{vid})}, \theta_j^{(\mathrm{aud})}$ 为第 $j$ 对旋转基频，$t_v, t_a$ 为物理时刻。

<details><summary>展开详解与数值验算</summary>

1. **缩放与锁相**：缩放因子 $r_v/r_a = 24/12.5 = \mathbf{1.92}$。在 $3.5\ \mathrm{s}$ 处视频索引 `84`、音频索引 `43.75`，缩放后音频等效坐标 $43.75\times 1.92 = \mathbf{84.0}$，相位差精确 **`0.0 rad`**。
2. **Audio Sink 机理**：增设固定零值向量 $\mathbf{v}_{\mathrm{sink}}=\mathbf{0}$ 的键槽后，Softmax 分母纳入 $\exp(s_{\mathrm{sink}})$ 仍归一为 `1`，静音/黑屏时把冗余注意力质量泄入零槽，直接压低跨模态输出范数。
3. **CLI 兼容读数（`E08-13`，基准回归套件）**：`SAM Audio` 压缩比 `1,920×`、帧宽 `40 ms`、`1 s` 形状 `[25, 256]`、解包误差 `0.0`；16 步中点法（`32 NFE`）RMSE `0.000571`，较 4 步 Euler（`0.021608`）降 `37.8×`。

</details>

**易错点**：直接混用不同帧率的离散索引做跨模态 RoPE，几秒后视音频时钟即彻底错拍。

---

<a id="e36-09"></a>

### E36-09 · JAVG 体量失衡与 SAM Audio 464d 张量核算

- **题型**：T4 架构核算 ｜ **CLI（历史兼容）**：`python3 scripts/omni_lab.py run E08-14 --trace` ｜ **正文**：[`q-e36-09`](../chapters/59_elective-broadband-sfx-longform-music.md#sec-59-1)
- **题干**：算 `4.0 s` `24 FPS`（`8×` 时域压缩、每帧 `448` 块）视频配 `25 Hz` 音频的 token 比并说明 $\lambda_a$ 作用；写出该 `4.0 s` 音频进 `SAM Audio 464d` 的入口形状与 `Best-of-4` 总 NFE。

$$N_v = \frac{D f_v}{R_t}\,P_{\mathrm{spatial}}, \qquad N_a = D f_a, \qquad C_{\mathrm{in}} = 256 + 128 + 64 + 16 = 464 \tag{S36-9}$$

式中 $D=4\ \mathrm{s}$ 为时长，$f_v, f_a$ 为视频帧率与音频特征帧率，$N_v, N_a$ 为视频与音频 token 总数，$R_t=8$ 为视频时域压缩比，$P_{\mathrm{spatial}}=448$ 为每帧块数，$C_{\mathrm{in}}$ 为 `SAM Audio` 拼接通道宽。

<details><summary>展开详解与数值验算</summary>

1. **体量失衡**：$N_v = (4\times 24/8)\times 448 = \mathbf{5{,}376}$，$N_a = 4\times 25 = \mathbf{100}$，比值 **`53.76 : 1`**。不设 $\lambda_a > 1$ 时音频梯度占比不足 `2%` 而被视觉淹没。
2. **`SAM Audio` 形状与 NFE**：`4.0 s @ 25 Hz` 为 `100` 帧，拼接双轨带噪 `256d` + 混音 `128d` + 视觉掩码 `64d` + 跨度提示 `16d` 得 **`(100, 464)`**；16 步中点法每候选 `32 NFE`，`Best-of-4` 共 **`128 NFE`**。
3. **CLI 兼容读数（`E08-14`，基准回归套件）**：尺度不变误差 `0.0 dB`，守恒投影相对误差由 `0.0985` 压至机器精度级（$< 10^{-12}$），目标 SI-SDR `16.618 dB`（净增 `+15.611 dB`）。

</details>

**易错点**：中点法每步需 2 次前向，`16` 步对应 `32 NFE`，切忌误算成 `16 × 4 = 64 NFE`。

---

<a id="e36-10"></a>

### E36-10 · 4 数字证毕 SI-SDR 相移陷阱与混音守恒

- **题型**：T1 优化证明 ｜ **CLI（历史兼容）**：`python3 scripts/omni_lab.py run E08-15 --trace` ｜ **正文**：[`q-e36-10`](../chapters/59_elective-broadband-sfx-longform-music.md#sec-59-1)
- **题干**：构造 `500 Hz` 四点序列求令 SI-SDR 投影归零的最小延迟；设原混音 `12`、目标 `5`、残余 `3`，算平分结果并证平分总修改平方代价最小。

$$\delta_1^2 + \delta_2^2 = \frac{(\delta_1+\delta_2)^2 + (\delta_1-\delta_2)^2}{2} \ge \frac{e_{\mathrm{cons}}^2}{2} \iff \delta_1 = \delta_2 = \frac{e_{\mathrm{cons}}}{2} \tag{S36-10}$$

式中 $e_{\mathrm{cons}} = y - (\hat{s}_{\mathrm{tgt}}+\hat{s}_{\mathrm{res}})$ 为守恒缺口，$\delta_1, \delta_2$ 为分配给两轨的修正量。

<details><summary>展开详解与数值验算</summary>

1. **`500 Hz` 四点陷阱**：周期 `2.0 ms`，每 `0.5 ms` 采一点得 $\mathbf{s}=[1,0,-1,0]$。仅延迟四分之一周期 **`0.5 ms`** 即变为 $\hat{\mathbf{s}}=[0,1,0,-1]$，内积归零、SI-SDR 跌至 $-\infty\ \mathrm{dB}$。
2. **平分最优性**：缺口 $e_{\mathrm{cons}} = 12 - 8 = \mathbf{4}$，各补 `2` 得目标 **`7`**、残余 **`5`**，总平方修改代价 $2^2+2^2 = \mathbf{8}$ 达式 `(S36-10)` 唯一全局下界。
3. **CLI 兼容读数（`E08-15`，基准回归套件）**：`3 s @ 25 Hz` 共 `75` 帧、活跃 `30` 帧（`40%`），四路拼接总宽精确 `464d`。

</details>

**易错点**：生成式分轨对亚毫秒相移极度敏感，评测时须联报多分辨率 STFT 幅度谱与感知指标。

---

<a id="e36-11"></a>

### E36-11 · Best-of-k 拐点、裁判失配与实时工程边界

- **题型**：T4 系统选型 ｜ **CLI（历史兼容）**：`python3 scripts/omni_lab.py run E08-16 --trace` ｜ **正文**：[`q-e36-11`](../chapters/59_elective-broadband-sfx-longform-music.md#sec-59-1)
- **题干**：比较 `k=8 → 16` 边际增益，对比 $\rho=0.85$ 与 `0.05` 的真实收益，并论证 `<50 ms` 实时通话不宜直套 `SAM Audio Best-of-8`。

$$\Delta Q_{\mathrm{Bo}k} \approx \rho\,\sigma_Q\,\mathbb{E}\!\left[\max_{1 \le j \le k} Z_j\right], \qquad \frac{\Delta Q(0.85)}{\Delta Q(0.05)} = 17.0\times \tag{S36-11}$$

式中 $\rho$ 为裁判与真人听感相关系数，$\sigma_Q$ 为单次采样标准差，$Z_j \sim \mathcal{N}(0,1)$。

<details><summary>展开详解与数值验算</summary>

1. **拐点与失配**：`k=1 → 8` 极值因子由 `0` 升至 **`1.42`**（`E08-16` 基准回归套件实测增 `+2.902 dB`）；扩至 `k=16` 算力翻倍至 `512 NFE`，因子仅增 **`+0.35`**（`1.77`），性价比陡降。若 $\sigma_Q=2\ \mathrm{dB}$、取 `k=8`，$\rho=0.85$ 得 **`+2.41 dB`**，裁判失配至 $\rho=0.05$ 则塌至 **`+0.14 dB`**（缩水 `17×`；`E08-16` 基准回归套件无相关实测仅 `+0.291 dB`）。
2. **实时通话不可用**：`Best-of-8` 需非因果整段编码加 `256 NFE` 与重排裁判，远破 `50 ms` 实时红线且违背严格因果约束，通话降噪应走因果阵列或低延迟前端。

</details>

**易错点**：在未校验裁判相关性 $\rho$ 的冷门声学域里盲目拉大 `k`，只会导致过拟合裁判偏置而无真实听感增益。
