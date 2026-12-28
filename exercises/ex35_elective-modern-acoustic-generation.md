# 卷七独立题解 · 第 35 章 · 现代声学生成专题

🌐 **简体中文** ｜ [English](../exercises_en/ex35_elective-modern-acoustic-generation.md)

> 本册为[第 35 章 · 现代声学生成专题](../chapters/35_elective-modern-acoustic-generation.md#q-e35-01)独立纯题解，覆盖全部 **12** 题（`E35-01` ～ `E35-12`），对齐正文章尾 `q-e35-01` ～ `q-e35-12` 新参数与注册表 `E05/E17/V3-E35` CLI 基准核。
>
> - **返回正文**：[第 35 章正文](../chapters/35_elective-modern-acoustic-generation.md) ｜ **实验入口**：`python3 scripts/omni_lab.py run <cli_spec_id> --trace`

## 题号与 CLI 复现索引

> **CLI 兼容映射注记**：下表 `E35-01` ～ `E35-10` 绑定的 `E05-*` / `E17-*` 为历史兼容 `cli_spec_id`，其 CLI 兼容读数来自 `schema/exercise_registry_v3.json` 绑定的冻结物理基线套件（保留向后兼容），手算推导与正文 `q-e35-01` ～ `q-e35-10` 一一对应；`E35-11` 与 `E35-12` 直接运行新版 `V3-E35-11` / `V3-E35-12` 内核。

| 题号 | 难度 / 题型 | CLI ID | 关联正文与核验核心 |
|---|---|---|---|
| [`E35-01`](#e35-01) | T2 · 手算 | `E05-01` | [`q-e35-01`](../chapters/35_elective-modern-acoustic-generation.md#q-e35-01) 帧率前缀账本与熵/RAS |
| [`E35-02`](#e35-02) | T1 · 手算 | `E05-04` | [`q-e35-02`](../chapters/35_elective-modern-acoustic-generation.md#q-e35-02) 步级香农熵、RAS 与 TTFA |
| [`E35-03`](#e35-03) | T2 · 核算 | `E05-05` | [`q-e35-03`](../chapters/35_elective-modern-acoustic-generation.md#q-e35-03) 双向起播 TTFA 与掩码 OT-CFM |
| [`E35-04`](#e35-04) | T3 · 推导 | `E05-07` | [`q-e35-04`](../chapters/35_elective-modern-acoustic-generation.md#q-e35-04) 双峰 `±6` 速度场与 Sway 密度 |
| [`E35-05`](#e35-05) | T3 · 阶验算 | `E05-08` | [`q-e35-05`](../chapters/35_elective-modern-acoustic-generation.md#q-e35-05) 等 NFE Euler/Heun 与 CFG 扫描 |
| [`E35-06`](#e35-06) | T2 · 分析 | `E05-09` | [`q-e35-06`](../chapters/35_elective-modern-acoustic-generation.md#q-e35-06) Sway 倒流区间与余弦解蔽 |
| [`E35-07`](#e35-07) | T3 · 证明 | `E17-03` | [`q-e35-07`](../chapters/35_elective-modern-acoustic-generation.md#q-e35-07) Dual-CFG 抵消律与连续漂移 |
| [`E35-08`](#e35-08) | T1 · 核算 | `E17-04` | [`q-e35-08`](../chapters/35_elective-modern-acoustic-generation.md#q-e35-08) 棋盘整除判据、iSTFT 与步幅链 |
| [`E35-09`](#e35-09) | T1 · 极限 | `E17-07` | [`q-e35-09`](../chapters/35_elective-modern-acoustic-generation.md#q-e35-09) 少步蒸馏、SDE 奇异与 AudioVAE |
| [`E35-10`](#e35-10) | T2 · 定界 | `E17-08` | [`q-e35-10`](../chapters/35_elective-modern-acoustic-generation.md#q-e35-10) 噪声稳定走廊与掩码调度 |
| [`E35-11`](#e35-11) | T3 · 实验 | `V3-E35-11` | [`q-e35-11`](../chapters/35_elective-modern-acoustic-generation.md#q-e35-11) 余弦配重、BD3-LM 与 `G39` 对拍 |
| [`E35-12`](#e35-12) | T3 · 实验 | `V3-E35-12` | [`q-e35-12`](../chapters/35_elective-modern-acoustic-generation.md#q-e35-12) VRPO 琴生界与 `G39` 单调/CFG |

---

> **CLI 兼容提示（`E35-01` ～ `E35-10`）**：以下 10 题的 CLI 兼容读数来自 `schema/exercise_registry_v3.json` 绑定的冻结物理基线套件（保留向后兼容），手算推导与正文 `q-e35-01` ～ `q-e35-10` 一一对应。

<a id="e35-01"></a>

### E35-01 · 零样本续写帧率与全局前缀账本

- **题型**：T2 手算 ｜ **CLI（历史兼容）**：`python3 scripts/omni_lab.py run E05-01 --trace` ｜ **正文**：[`q-e35-01`](../chapters/35_elective-modern-acoustic-generation.md#q-e35-01)
- **题干**：参考文本 `12` 词、目标 `28` 词，参考音 `6 s`、目标 `5 s`。求 `50 Hz` 拼接、`12.5 Hz` 拼接与 `24` 步全局音色前缀总步数及相对 `50 Hz` 的二次注意力节约率。

$$L_{\mathrm{cat}}(f_r) = L_{\mathrm{txt}}^{(p)} + L_{\mathrm{txt}}^{(y)} + (D_p + D_y)f_r, \qquad R_{\mathrm{save}} = 1 - (L_{\mathrm{new}}/L_{50})^2 \tag{S35-1}$$

式中 $L_{\mathrm{txt}}^{(p)}, L_{\mathrm{txt}}^{(y)}$ 为参考与目标词数，$D_p, D_y$ 为参考与目标时长，$f_r$ 为帧率，$R_{\mathrm{save}}$ 为二次注意力节约率。

<details><summary>展开详解与数值验算</summary>

1. **`50 Hz` 拼接**：$12 + 28 + 11 \times 50 = \mathbf{590}$ 步（参考段 `312` 步占 `52.88%`）。
2. **`12.5 Hz` 拼接**：$40 + 11 \times 12.5 = \mathbf{177.5}$ 步（取整 `178` 步），节约率 $1 - (177.5/590)^2 = \mathbf{90.95\%}$。
3. **`24` 步全局音色前缀**：略去参考字与参考声，配 `12.5 Hz` 目标音总计 $24 + 28 + 62.5 = \mathbf{114.5}$ 步，节约 **`96.23%`**（若目标保持 `50 Hz` 为 `302` 步，节约 `73.80%`）。
4. **CLI 兼容读数（`E05-01`，冻结基线套件）**：$V=16$ 健康步熵 `1.3512 nats`、跳词峰 `2.7339 nats`（步 `[4]`）、循环熵 `0.2763 nats`（步 `[8..11]`），硬屏蔽后复读码概率 `0.7305 → 0.0`。

</details>

**易错点**：全局前缀既替换参考音也替换参考文本，且二次注意力节约率须按步数平方比而非线性比计算。

---

<a id="e35-02"></a>

### E35-02 · 步级香农熵与 RAS 联合核算

- **题型**：T1 手算 ｜ **CLI（历史兼容）**：`python3 scripts/omni_lab.py run E05-04 --trace` ｜ **正文**：[`q-e35-02`](../chapters/35_elective-modern-acoustic-generation.md#q-e35-02)
- **题干**：$V = 32$，最高码占 `92%` 其余 31 码均分 `8%`，求 $H_t, \tilde{H}_t$；又 $z_1=6.2, z_2=4.4$，码 1 出现 `3` 次且 $\lambda_{\mathrm{rep}}=1.5, T_{\mathrm{temp}}=0.8$，求 $\tilde{p}_{t,2}/\tilde{p}_{t,1}$。

$$H_t = -p_{\max}\ln p_{\max} - (1-p_{\max})\ln\frac{1-p_{\max}}{V-1}, \qquad \frac{\tilde{p}_{t,2}}{\tilde{p}_{t,1}} = \exp\!\left(\frac{\tilde{z}_{t,2}-\tilde{z}_{t,1}}{T_{\mathrm{temp}}}\right) \tag{S35-2}$$

式中 $p_{\max}$ 为峰值概率，$V$ 为词表规模，$\tilde{z}_{t,1}, \tilde{z}_{t,2}$ 为扣分后 logits，$T_{\mathrm{temp}}$ 为采样温度。

<details><summary>展开详解与数值验算</summary>

1. **香农熵**：$H_t = -0.92\ln 0.92 - 0.08\ln(0.08/31) = \mathbf{0.5535\ \mathrm{nats}}$；因 $\ln 32 = 3.4657\ \mathrm{nats}$，得 $\tilde{H}_t = \mathbf{0.1597}$（`15.97%`），落入低熵复读预警带。
2. **RAS 软惩罚**：码 1 扣分至 $\tilde{z}_{t,1} = 6.2 - 1.5\times 3 = \mathbf{1.7}$，分差 $4.4 - 1.7 = 2.7$，除以 $T_{\mathrm{temp}} = 0.8$ 得指数 `3.375`，故 $\tilde{p}_{t,2}/\tilde{p}_{t,1} = e^{3.375} = \mathbf{29.224}$。
3. **CLI 兼容读数（`E05-04`，冻结基线套件）**：`Qwen3-TTS-12Hz`、`FireRedTTS-2`、`CosyVoice 2` 教学 TTFA 为 `97.0 / 140.0 / 150.0 ms`，较离线 NAR（`1,060.0 ms`）快 `10.93×`。

</details>

**易错点**：RAS 必须先扣分再除以温度 $T_{\mathrm{temp}}$，顺序反了会把等效惩罚缩错 $1/T_{\mathrm{temp}}$ 倍。

---

<a id="e35-03"></a>

### E35-03 · 双向交错起播与标点切分 TTFA

- **题型**：T2 核算 ｜ **CLI（历史兼容）**：`python3 scripts/omni_lab.py run E05-05 --trace` ｜ **正文**：[`q-e35-03`](../chapters/35_elective-modern-acoustic-generation.md#q-e35-03)
- **题干**：`20 Hz` TTS 单帧 LM `12 ms`、首块 `3` 帧加 `1` 帧前瞻、解码 `35 ms`、淡化 `10 ms`，上游 `30 tok/s`。对比攒 `3` 词双向流式与等 `12` 词标点切分的 `TTFA` 与稳态 $\mathrm{RTF}_{\mathrm{steady}}$。

$$\mathrm{TTFA} = 1000\,\frac{N_{\mathrm{txt}}^{\mathrm{wait}}}{R_{\mathrm{txt}}} + (N_{\mathrm{chunk}}+N_{\mathrm{la}})\,t_{\mathrm{LM}} + t_{\mathrm{dec}} + t_{\mathrm{ola}}, \qquad \mathrm{RTF}_{\mathrm{steady}} = \frac{f_r(t_{\mathrm{LM}} + t_{\mathrm{dec}}/N_{\mathrm{chunk}})}{1000} \tag{S35-3}$$

式中 $N_{\mathrm{txt}}^{\mathrm{wait}}$ 为起播攒词数，$R_{\mathrm{txt}}$ 为上游吐字率，$N_{\mathrm{chunk}}, N_{\mathrm{la}}$ 为块帧数与前瞻帧数，$t_{\mathrm{LM}}, t_{\mathrm{dec}}, t_{\mathrm{ola}}$ 为各段耗时。

<details><summary>展开详解与数值验算</summary>

1. **TTFA 对比**：LM 首块 $(3+1)\times 12 = 48\ \mathrm{ms}$，解码加淡化 `45 ms`。攒 `3` 词等文本 `100 ms`，$\mathrm{TTFA}_{\mathrm{bi}} = \mathbf{193.0\ \mathrm{ms}}$；等 `12` 词标点等文本 `400 ms`，$\mathrm{TTFA}_{\mathrm{punc}} = \mathbf{493.0\ \mathrm{ms}}$，双向流式直省 **`300.0 ms`**。
2. **稳态实时率**：每块 `3` 帧新增可播时长 `150 ms`，计算耗时 $3\times 12 + 35 = 71\ \mathrm{ms}$，得 $\mathrm{RTF}_{\mathrm{steady}} = 71/150 = \mathbf{0.4733} < 1$。
3. **CLI 兼容读数（`E05-05`，冻结基线套件）**：掩码 OT-CFM 帧 2 插值 `[0.80001, 0.09997]`、损失 `0.024993`、提示帧扰动差 `0.0`、梯度差分误差 `3.24e-12`。

</details>

**易错点**：稳态 $\mathrm{RTF}_{\mathrm{steady}}$ 须按每块新增可播时长归一化，不能把一次性前瞻帧混入稳态分母。

---

<a id="e35-04"></a>

### E35-04 · 一维双峰 `±6` 闭式速度场验算

- **题型**：T3 推导 ｜ **CLI（历史兼容）**：`python3 scripts/omni_lab.py run E05-07 --trace` ｜ **正文**：[`q-e35-04`](../chapters/35_elective-modern-acoustic-generation.md#q-e35-04)
- **题干**：式 `(35-7)` 取 $\mu=6.0, \sigma_0=1.0, \sigma_1=0$，证 $u_\tau(0)=0$，并求 $(\tau=0.4, x=0.5)$ 处 $m_{\mathrm{post}}$ 与 $u_{0.4}(0.5)$，说明早期加密原因。

$$m_{\mathrm{post}}(x,\tau) = \mu\tanh\!\left(\frac{\tau\mu x}{(1-\tau)^2\sigma_0^2}\right), \qquad u_\tau(x) = \frac{m_{\mathrm{post}}(x,\tau) - x}{1 - \tau} \tag{S35-4}$$

式中 $m_{\mathrm{post}}$ 为给定中间态 $x$ 的端点后验期望，$u_\tau(x)$ 为边缘速度场，$\mu$ 为双峰半间距，$\sigma_0$ 为先验标准差。

<details><summary>展开详解与数值验算</summary>

1. **原点归零**：$x=0$ 时 $\tanh(0)=0 \implies m_{\mathrm{post}}(0,\tau)=0 \implies u_\tau(0) \equiv \mathbf{0}$，分水岭两侧等大反向牵引精确抵消。
2. **数值代入**：$\tau=0.4, x=0.5$ 时 $\sigma_\tau^2 = 0.36$，自变量 $0.4\times 6\times 0.5 / 0.36 = 10/3$，得 $m_{\mathrm{post}} = 6\tanh(10/3) = \mathbf{5.9847}$，$u_{0.4}(0.5) = (5.9847 - 0.5)/0.6 = \mathbf{9.1412}$。早期分叉区 $\tanh$ 曲率剧烈，加密前段步长可压低截断误差。
3. **CLI 兼容读数（`E05-07`，冻结基线套件）**：8 步 Sway（$s=-1.0$）首步由 `0.125` 压至 `0.01921`，早期节点占比由 `28.57%` 翻倍至 `57.14%`，误差由 `0.36503` 降至 `0.33934`（降 `7.04%`）。

</details>

**易错点**：条件 OT 路径是直线不代表边缘速度场是常数；双峰交汇区在早期存在强弯折。

---

<a id="e35-05"></a>

### E35-05 · 三次曲线上 Euler 与 Heun 等 NFE 对拍

- **题型**：T3 数值阶 ｜ **CLI（历史兼容）**：`python3 scripts/omni_lab.py run E05-08 --trace` ｜ **正文**：[`q-e35-05`](../chapters/35_elective-modern-acoustic-generation.md#q-e35-05)
- **题干**：对 $x'(\tau)=3\tau^2, x(0)=0$（真解 `1.0`），手算 `2` 步 Euler 与 `1` 步 Heun（同为 `2 NFE`）的终点与绝对误差，结合 `G39` 解释二阶优势。

$$x_{k+1}^{\mathrm{Eu}} = x_k + h\,f(\tau_k), \qquad x_{k+1}^{\mathrm{Heun}} = x_k + \frac{h}{2}\bigl(f(\tau_k) + f(\tau_k + h)\bigr) \tag{S35-5}$$

式中 $h$ 为步长，$f(\tau)=3\tau^2$ 为右端速度函数，$x_k$ 为第 $k$ 步状态。

<details><summary>展开详解与数值验算</summary>

1. **`2` 步 Euler（$h=0.5$）**：$x_1 = 0 + 0.5\times 0 = 0$，$x_2 = 0 + 0.5\times 0.75 = \mathbf{0.375}$，绝对误差 **`0.625`**。
2. **`1` 步 Heun（$h=1.0$）**：$k_1 = f(0) = 0, k_2 = f(1) = 3$，$x_1^{\mathrm{Heun}} = \frac{1}{2}(0+3) = \mathbf{1.500}$，绝对误差 **`0.500 < 0.625`**。Heun 具 $O(h^2)$ 二阶精度，对 $x'=2\tau$ 精确零误差，在 `G39` 全部 NFE 预算下均领先 Euler。
3. **CLI 兼容读数（`E05-08`，冻结基线套件）**：CFG 扫描于 $w_{\mathrm{cfg}}=2$ 达谷底误差 `0.0179`，$w_{\mathrm{cfg}}=8$ 反弹至 `0.4990`（削波 `47.06%`）；多条件基准输出 `[2.7, -2.2]`。

</details>

**易错点**：评测求解器应当对齐相同 **NFE**（网络前向次数）而非步数，因为 Heun 每步需 2 次前向。

---

<a id="e35-06"></a>

### E35-06 · Sway 节点分布与越界倒流定位

- **题型**：T2 分析 ｜ **CLI（历史兼容）**：`python3 scripts/omni_lab.py run E05-09 --trace` ｜ **正文**：[`q-e35-06`](../chapters/35_elective-modern-acoustic-generation.md#q-e35-06)
- **题干**：取 $N=4$，按式 `(35-9)` 算 $s \in \{0, -0.8, 2.0\}$ 在 $u \in \{0, 0.25, 0.5, 0.75, 1\}$ 的映射时刻与步长，定位 $s=2.0$ 非法倒流区间。

$$f_{\mathrm{sway}}(u; s) = u + s\left(\cos\!\left(\frac{\pi}{2}u\right) - 1 + u\right), \qquad -1 \le s \le \frac{2}{\pi - 2} \approx 1.7519 \tag{S35-6}$$

式中 $u \in [0,1]$ 为均匀参数，$s$ 为偏斜系数，$f_{\mathrm{sway}}$ 为映射时刻。

<details><summary>展开详解与数值验算</summary>

| $s$ | 映射时刻 $[t_0 \dots t_4]$ | 各步步长 $[\Delta t_1 \dots \Delta t_4]$ | 判定 |
|---:|---|---|---|
| `0.0` | `[0.000, 0.250, 0.500, 0.750, 1.000]` | `[0.250, 0.250, 0.250, 0.250]` | 均匀合法 |
| `-0.8` | `[0.000, 0.111, 0.334, 0.644, 1.000]` | `[0.111, 0.223, 0.310, 0.356]` | 前密合法 |
| `2.0` | `[0.000, 0.598, 0.914, 1.015, 1.000]` | `[0.598, 0.316, 0.101, -0.015]` | 末段倒流 |

1. **倒流区间**：$s=2.0 > 1.7519$ 在 $u=0.75$ 越界至 `1.0154`，在 $u \in [0.75, 1.00]$ 出现负步长 **`-0.0154`**。
2. **CLI 兼容读数（`E05-09`，冻结基线套件）**：8 轮余弦解蔽掩码数为 `[100, 98, 92, 83, 71, 56, 38, 20, 0]`，前 2 轮仅揭 `8` 词、末 2 轮揭 `38` 词。

</details>

**易错点**：仅看端点 $f(0)=0, f(1)=1$ 查不出倒流，必须核验全区间导数非负（$s \in [-1, 1.7519]$）。

---

<a id="e35-07"></a>

### E35-07 · Dual-CFG 望远镜抵消律验证

- **题型**：T3 证明 ｜ **CLI（历史兼容）**：`python3 scripts/omni_lab.py run E17-03 --trace` ｜ **正文**：[`q-e35-07`](../chapters/35_elective-modern-acoustic-generation.md#q-e35-07)
- **题干**：$\mathbf{v}(\varnothing,\varnothing)=[-0.5, 0.5]^\top$、$\mathbf{v}(\mathbf{c}_{\mathrm{txt}},\varnothing)=[1.5, 1.5]^\top$、$\mathbf{v}(\mathbf{c}_{\mathrm{txt}},\mathbf{c}_{\mathrm{spk}})=[2.5, 4.0]^\top$。求 $(2.0, 1.5)$ 合成速度并证第二项误减双无条件导致文本双倍叠加。

$$\tilde{\mathbf{v}}_{\mathrm{dual}} = \mathbf{v}(\varnothing,\varnothing) + w_{\mathrm{txt}}\bigl(\mathbf{v}(\mathbf{c}_{\mathrm{txt}},\varnothing)-\mathbf{v}(\varnothing,\varnothing)\bigr) + w_{\mathrm{spk}}\bigl(\mathbf{v}(\mathbf{c}_{\mathrm{txt}},\mathbf{c}_{\mathrm{spk}})-\mathbf{v}(\mathbf{c}_{\mathrm{txt}},\varnothing)\bigr) \tag{S35-7}$$

式中 $w_{\mathrm{txt}}, w_{\mathrm{spk}}$ 为文本与音色独立引导强度，$\tilde{\mathbf{v}}_{\mathrm{dual}}$ 为链式解耦速度。

<details><summary>展开详解与数值验算</summary>

1. **正确合成**：文本增量 $[2.0, 1.0]^\top$、音色增量 $[1.0, 2.5]^\top$，得 $\tilde{\mathbf{v}}_{\mathrm{dual}} = [-0.5, 0.5]^\top + 2[2, 1]^\top + 1.5[1, 2.5]^\top = \mathbf{[5.00, 6.25]^\top}$。
2. **误减证明**：若第二项错减 $\mathbf{v}(\varnothing,\varnothing)$，展开比正解多出 $w_{\mathrm{spk}}(\mathbf{v}(\mathbf{c}_{\mathrm{txt}},\varnothing)-\mathbf{v}(\varnothing,\varnothing)) = [3.00, 1.50]^\top$，等效把文本权重抬至 $w_{\mathrm{txt}}+w_{\mathrm{spk}}=3.5$，错误速度飙至 `[8.00, 7.75]` 引发过冲。
3. **CLI 兼容读数（`E17-03`，冻结基线套件）**：无 $\sigma$-VAE 闭环增益 `1.04` 致终态 RMS 发散至 `12.6183`；注入最优噪声后增益降为 `0.8353`、RMS 稳态 `0.0944`。

</details>

**易错点**：Dual-CFG 音色项必须减中间态 $\mathbf{v}(\mathbf{c}_{\mathrm{txt}},\varnothing)$ 才能满足等权望远镜收缩。

---

<a id="e35-08"></a>

### E35-08 · 棋盘伪影整除判据与 iSTFT 尾缓存

- **题型**：T1 核算 ｜ **CLI（历史兼容）**：`python3 scripts/omni_lab.py run E17-04 --trace` ｜ **正文**：[`q-e35-08`](../chapters/35_elective-modern-acoustic-generation.md#q-e35-08)
- **题干**：对 $S=3$ 算 $K=7$ 与 $K=6$ 在 `n=6..11` 的覆盖重数 $m[n]$ 及 `24 kHz` 伪影基频；求 $N_{\mathrm{fft}}=2{,}048, H=512$ 的流式 iSTFT 尾缓存点数与时长。

$$m[n] = \sum_t \mathbb{I}(tS \le n < tS + K), \qquad f_{\mathrm{art}} = \frac{f_s}{S}, \qquad L_{\mathrm{tail}} = N_{\mathrm{fft}} - H \tag{S35-8}$$

式中 $S, K$ 为步幅与核宽，$f_s$ 为采样率，$f_{\mathrm{art}}$ 为伪影基频，$L_{\mathrm{tail}}$ 为流式尾缓存点数。

<details><summary>展开详解与数值验算</summary>

1. **覆盖重数**：$K=7$（$3 \nmid 7$）得 $m[6..11] = \mathbf{[3, 2, 2, 3, 2, 2]}$，在 `24 kHz` 注入 $f_{\mathrm{art}} = 24{,}000/3 = \mathbf{8{,}000\ \mathrm{Hz}}$ 棋盘嗡鸣；$K=6$（$3 \mid 6$）恒为 **`[2, 2, 2, 2, 2, 2]`**，彻底消噪。
2. **尾缓存**：$L_{\mathrm{tail}} = 2{,}048 - 512 = \mathbf{1{,}536}$ 点，在 `24 kHz` 下为 **`64.0 ms`**。
3. **CLI 兼容读数（`E17-04`，冻结基线套件）**：`VibeVoice` 总步幅 `3,200×`、帧率 `7.5 Hz`，`64k` 上下文续航 **`116.51 min`**（`90 min` 占 `40,500` 帧）。

</details>

**易错点**：流式 iSTFT 跨块尾缓存长 $N_{\mathrm{fft}} - H$ 而非帧移 $H$，截短缓存会触发块边界咔哒声。

---

<a id="e35-09"></a>

### E35-09 · 少步蒸馏差异与 FlowTTS-GRPO 奇异边界

- **题型**：T1 极限 ｜ **CLI（历史兼容）**：`python3 scripts/omni_lab.py run E17-07 --trace` ｜ **正文**：[`q-e35-09`](../chapters/35_elective-modern-acoustic-generation.md#q-e35-09)
- **题干**：对比 `IntMeanFlow` 与 `Kyutai LSD` 的 JVP 显存与教师依赖；验式 `(35-13)` 取 $\sigma_{\tau_{\mathrm{rev}}}=a\sqrt{\tau_{\mathrm{rev}}/(1-\tau_{\mathrm{rev}})}$ 时 $\tau_{\mathrm{rev}}\to 0^+$ 极限并解释为何末步须截断。

$$\lim_{\tau_{\mathrm{rev}} \to 0^+} \frac{\sigma_{\tau_{\mathrm{rev}}}^2}{2\tau_{\mathrm{rev}}} = \lim_{\tau_{\mathrm{rev}} \to 0^+} \frac{a^2\tau_{\mathrm{rev}}}{2\tau_{\mathrm{rev}}(1-\tau_{\mathrm{rev}})} = \frac{a^2}{2} < \infty \tag{S35-9}$$

式中 $\sigma_{\tau_{\mathrm{rev}}}$ 为扩散强度，$a > 0$ 为探索标尺，$\tau_{\mathrm{rev}} \in (0, 1)$ 为反向去噪时刻。

<details><summary>展开详解与数值验算</summary>

1. **少步蒸馏对比**：`IntMeanFlow` 用区间积分平均速度替代显式 JVP，免教师可从头训练；`Kyutai LSD` 靠自身流场一致性做 1 步拉格朗日自蒸馏，同样无外部教师与 JVP 显存开销，适配纯 CPU 实时合成。
2. **奇异极限与末步截断**：虽然 $\tau_{\mathrm{rev}} \to 0^+$ 时漂移因子有限收敛至 $a^2/2$，但另一端 $\tau_{\mathrm{rev}} \to 1^-$ 仍存在 $1/(1-\tau_{\mathrm{rev}})$ 发散，且末步继续注入随机噪声会给清音叠嘶嘶底噪，故近终步须切确定性 ODE 截断。
3. **CLI 兼容读数（`E17-07`，冻结基线套件）**：`VoxCPM2` 编解码步幅 `640 / 1,920`（非对称 `3.0×`），带宽扩展 `+16.0 kHz`（`16 → 48 kHz`），LM Patch 帧率 `6.25 Hz`。

</details>

**易错点**：$\tau_{\mathrm{rev}} \to 0^+$ 漂移有限并不代表全区间无奇点，仍需在两端设安全截断窗。

---

<a id="e35-10"></a>

### E35-10 · 连续潜空间稳定下界与双级走廊定界

- **题型**：T2 定界 ｜ **CLI（历史兼容）**：`python3 scripts/omni_lab.py run E17-08 --trace` ｜ **正文**：[`q-e35-10`](../chapters/35_elective-modern-acoustic-generation.md#q-e35-10)
- **题干**：$f_r=10\ \mathrm{Hz}, D=48, \sigma_z^2=0.64, a=0.95, \eta=0.14$。求 $\sigma_{\min}$ 以及 $R_{\min}=1{,}200\ \mathrm{bps}$ 与 `600 bps` 对应的 $\sigma_{\max}$，判定走廊开关。

$$\sigma_{\min} = \sigma_z\sqrt{\max(a+\eta-1,0)}, \qquad \sigma_{\max}(R_{\min}) = \frac{\sigma_z}{\sqrt{2^{2 R_{\min}/(D f_r)} - 1}} \tag{S35-10}$$

式中 $\sigma_z = \sqrt{\sigma_z^2}$ 为潜标准差，$a, \eta$ 为递推延续与扰动增益，$D, f_r$ 为维数与帧率，$R_{\min}$ 为最低码率门槛。

<details><summary>展开详解与数值验算</summary>

1. **稳定下界**：$\sigma_z = \sqrt{0.64} = 0.8$，$\sigma_{\min} = 0.8\sqrt{0.09} = \mathbf{0.2400}$。
2. **走廊开关判定**：$R_{\min}=1{,}200\ \mathrm{bps}$ 时 $2R_{\min}/(Df_r)=5$，$\sigma_{\max} = 0.8/\sqrt{31} = \mathbf{0.1437} < \sigma_{\min}$，**走廊关闭**；$R_{\min}=600\ \mathrm{bps}$ 时指数 `2.5`，$\sigma_{\max} = 0.8/\sqrt{2^{2.5}-1} = \mathbf{0.3707} > \sigma_{\min}$，**走廊开启**，可行域 `(0.2400, 0.3707]`。
3. **CLI 兼容读数（`E17-08`，冻结基线套件）**：线性调度 $\tau_{\mathrm{rev}}=0.25$ 权重 `4.0`；余弦同点掩码率 `0.0761`、权重 `7.8969`；经验掩码率 `0.4037` 贴合理论 `0.40`。

</details>

**易错点**：题设给的是方差 $\sigma_z^2 = 0.64$，若忘记开根号，上下界会整体少乘 `0.8`。

---

<a id="e35-11"></a>

### E35-11 · 余弦掩码配重、BD3-LM 压缩比与 G39 对拍

- **题型**：T3 实验 ｜ **CLI**：`python3 scripts/omni_lab.py run V3-E35-11 --trace` ｜ **正文**：[`q-e35-11`](../chapters/35_elective-modern-acoustic-generation.md#q-e35-11)
- **题干**：推余弦保留调度 $\bar{\alpha}_{\tau_{\mathrm{rev}}}=\cos(\frac{\pi}{2}\tau_{\mathrm{rev}})$ 的配重 $w(\tau_{\mathrm{rev}})$ 及 `0.20 / 0.80` 处比值；对 $L_p=48, L=192$ 对比 $S_{\mathrm{full}}=24$ 与块扩散（$B_{\mathrm{blk}}=12, S_{\mathrm{blk}}=4$）计算量；实跑 `V3-E35-11` 核对 `G39`。

$$w(\tau_{\mathrm{rev}}) = \frac{-\bar{\alpha}'_{\tau_{\mathrm{rev}}}}{1-\bar{\alpha}_{\tau_{\mathrm{rev}}}} = \frac{\pi}{2}\cot\!\left(\frac{\pi}{4}\tau_{\mathrm{rev}}\right), \qquad \mathcal{C}_{\mathrm{block}} = \sum_{b=0}^{N_b-1} S_{\mathrm{blk}} B_{\mathrm{blk}}\bigl(L_p + (b+1)B_{\mathrm{blk}}\bigr) \tag{S35-11}$$

式中 $w(\tau_{\mathrm{rev}})$ 为 ELBO 时刻配重，$L_p, L$ 为提示与目标长，$N_b = L/B_{\mathrm{blk}}$ 为块数，$S_{\mathrm{blk}}$ 为块内步数。

<details><summary>展开详解与数值验算</summary>

1. **余弦配重**：$w(0.20) = \mathbf{9.9176}$、$w(0.80) = \mathbf{2.1620}$，比值 **`4.5872`**。
2. **`BD3-LM` 压缩比**：全序列 $\mathcal{C}_{\mathrm{full}} = 24\times 240^2 = \mathbf{1{,}382{,}400}$ 对；块扩散 $N_b=16$ 块合计 $\mathcal{C}_{\mathrm{block}} = 48\times 16\times 150 = \mathbf{115{,}200}$ 对（总体压缩 **`12.00×`**），首块仅 `2,880` 对（首包压缩 **`480.0×`**）。
3. **`V3-E35-11`（`G39`）实测**：`u0_at_zero = 0.0`；$x'=2\tau$ 单步 Euler 误差 `1.0`、Heun 精确 `0.0`；等 NFE `4 / 8 / 16` 实测 Euler MAE 为 `0.887393 / 0.429771 / 0.206576`，Heun MAE 为 **`0.349798 / 0.221044 / 0.081426`**（稳定胜出 `1.94–2.54×`）。

</details>

**易错点**：核算第 $b$ 块注意力对数时需计入前缀 $L_p$，漏掉 $L_p$ 会低估块扩散计算开销。

---

<a id="e35-12"></a>

### E35-12 · VRPO 琴生上界、偶对称失效与 G39 单调域检验

- **题型**：T3 实验 ｜ **CLI**：`python3 scripts/omni_lab.py run V3-E35-12 --trace` ｜ **正文**：[`q-e35-12`](../chapters/35_elective-modern-acoustic-generation.md#q-e35-12)
- **题干**：取 $\Delta=0.5, \beta_{\mathrm{DPO}}=0.5$，对比标准差 `2.0` 与降噪 `4×` 后的琴生上界；构偶对称函数证镜像配对致 $\rho=+1$ 且方差翻倍；实跑 `V3-E35-12` 核对 `G39` Sway 边界与 Dual-CFG 极限。

$$\Delta_{\mathrm{Jensen}}^{\mathrm{UB}} = \frac{1}{8}\,\beta_{\mathrm{DPO}}^2\,\mathrm{Var}(\hat{\Delta}_{\mathrm{ELBO}}), \qquad \mathrm{Var}\!\left(\frac{h(U)+h(1-U)}{2}\right) = \frac{1+\rho}{2}\,\mathrm{Var}(h(U)) \tag{S35-12}$$

式中 $\beta_{\mathrm{DPO}}$ 为偏好逆温系数，$\hat{\Delta}_{\mathrm{ELBO}}$ 为无偏优势估计，$U \sim \mathrm{Uniform}(0,1)$，$\rho$ 为对偶相关系数。

<details><summary>展开详解与数值验算</summary>

1. **琴生上界**：真损失 $\ln(1+e^{-0.25}) = \mathbf{0.5759}$。标准差 `2.0`（$\mathrm{Var}=4.0$）上界为 **`0.1250`**（`21.70%`）；方差降 `4×` 至 `1.0` 上界降至 **`0.03125`**（`5.43%`）；若标准差降 `4×` 至 `0.5`（$\mathrm{Var}=0.25$）则降至 **`0.00781`**（`1.36%`）。
2. **偶对称失效**：取 $h(\tau_{\mathrm{rev}}) = (\tau_{\mathrm{rev}} - 0.5)^2$，有 $h(1-\tau_{\mathrm{rev}})\equiv h(\tau_{\mathrm{rev}})$，致 $\rho = +1$，单对均值方差退回 $\mathrm{Var}(h)$，相对 2 次独立均值方差 $\frac{1}{2}\mathrm{Var}(h)$ 精确**翻倍（`2.0×`）**。
3. **`V3-E35-12`（`G39`）实测**：Sway 合法域 `[-1.0, 1.751938]`，$f_{\mathrm{sway}}(0.5;-1)=\mathbf{0.292893}$（误差 `0.0`），`s=1.75` 单调而 `-1.2 / 1.80` 越界；Dual-CFG 三退化极限误差 `0.0`，解耦点 `(1.5, 2.5)` 输出 **`[7.0, 5.0]`**。

</details>

**易错点**：对偶采样降噪以目标单调趋势为前提，偶对称目标反而会让有效独立样本数减半。
