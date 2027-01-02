# 独立题解 · 第 16 章 · 音频大模型机械可解释性：AudioSAE 与 SARSteer 正交安全转向

🌐 **简体中文** ｜ [English](../exercises_en/ex16_mechanistic-interp-audiosae-steer.md)

> 本分册归属《卷七 · 独立习题解析卷》，对应主干正文 [第 16 章 · 音频大模型机械可解释性：AudioSAE 与 SARSteer 正交安全转向](../chapters/31_mechanistic-interp-audiosae-sarsteer.md)，收录全部 **11** 道零 GPU 习题（`E16-01`～`E16-11`），公式统一使用 `S16-k` 独立编号并经 `omni_lab.py` 实跑核验。

| 题号 | 核心考点 | 难度 | CLI 路由 | 正文节 |
| :--- | :--- | :---: | :--- | :--- |
| [`E16-01`](#e16-01) | 12 层岭回归线性探针与深层说话人重现 | ★★★★ | `E07-13` | §16.1 |
| [`E16-02`](#e16-02) | 因果激活修补与精确间接效应 $\mathrm{IE}(l)$ 定位 | ★★★★ | `E07-15` | §16.2 |
| [`E16-03`](#e16-03) | AudioSAE 幻觉特征钳制与 SARSteer 正交投影 | ★★★★ | `E07-16` | §16.4 |
| [`E16-04`](#e16-04) | GQA 键值头展开误用 `tile` 导致半数头错配 | ★★★☆ | `E21-14` | §16.2 |
| [`E16-05`](#e16-05) | 跨模态注意力头定位（汇聚 / 检索 / 先验头） | ★☆☆☆ | `V3-E16-05` | §16.2 |
| [`E16-06`](#e16-06) | 因果激活修补归一化恢复率与瓶颈层定位 | ★★☆☆ | `V3-E16-06` | §16.2 |
| [`E16-07`](#e16-07) | 多头消融敏感度单调性与最小充分头集校验 | ★★☆☆ | `V3-E16-07` | §16.2 |
| [`E16-08`](#e16-08) | AudioSAE 三种稀疏激活对比（L1 / Top-1 / JumpReLU） | ★★★☆ | `V3-E16-08` | §16.3 |
| [`E16-09`](#e16-09) | SARSteer SVD 正交投影消融与零良性漂移验证 | ★★★☆ | `V3-E16-09` | §16.4 |
| [`E16-10`](#e16-10) | 深层 U 形跨模态对齐律与线性 CKA 低谷层定位 | ★★★☆ | `V3-E16-10` | §16.1 |
| [`E16-11`](#e16-11) | 稀疏自编码器 STE 梯度直通与单特征抑制干预 | ★★★★ | `V3-E16-11` | §16.3 / §16.4 |

### 正文章尾思考题 ↔ 本册 CLI 题解双向导航

| 正文思考题锚点 | 本册对应题解 | 对应关系与说明 |
| :---: | :---: | :--- |
| [`q-e16-01`](../chapters/31_mechanistic-interp-audiosae-sarsteer.md#sec-31-1) | [`E16-01`](#e16-01) / [`E16-10`](#e16-10) | 对应 U 形重现，选择性探针 `12 vs 53 pp` 手算见文末点拨 |
| [`q-e16-02`](../chapters/31_mechanistic-interp-audiosae-sarsteer.md#sec-31-1) | [`E16-05`](#e16-05) | 对应四类注意力头，`Logit Lens` 两类病因区分见文末点拨 |
| [`q-e16-03`](../chapters/31_mechanistic-interp-audiosae-sarsteer.md#sec-31-1) | [`E16-02`](#e16-02) / [`E16-06`](#e16-06) | 同公式不同数值（`L10～L13` 锁定枢纽 `L12`），见文末点拨 |
| [`q-e16-04`](../chapters/31_mechanistic-interp-audiosae-sarsteer.md#sec-31-1) | [`E16-08`](#e16-08) | 对应 1D 幅值收缩，解码列单位化缩放证明见文末点拨 |
| [`q-e16-05`](../chapters/31_mechanistic-interp-audiosae-sarsteer.md#sec-31-1) | [`E16-08`](#e16-08) / [`E16-11`](#e16-11) | 对应 STE 梯度与四变体选型（`55%` 静音选 JumpReLU），见文末点拨 |
| [`q-e16-06`](../chapters/31_mechanistic-interp-audiosae-sarsteer.md#sec-31-1) | [`E16-03`](#e16-03) / [`E16-11`](#e16-11) | 对应残差保留减法，$\gamma = 1.0 / 1.25 / 2.0$ 算例见文末点拨 |
| [`q-e16-07`](../chapters/31_mechanistic-interp-audiosae-sarsteer.md#sec-31-1) | [`E16-09`](#e16-09) | 完全对应 3D 勾股正交投影 `[0, 1, 0]` 与零良性漂移证明 |
| [`q-e16-08`](../chapters/31_mechanistic-interp-audiosae-sarsteer.md#sec-31-1) | [`E16-03`](#e16-03) / [`E16-09`](#e16-09) | 对应 `d = 2048, 8×` `AudioSAE` `128.04 MiB` 与四维验收，见文末点拨 |
| [`cap-16`](../chapters/31_mechanistic-interp-audiosae-sarsteer.md#sec-31-1) | [`E16-03`](#e16-03) / [`E16-09`](#e16-09) / [`E16-11`](#e16-11) | 系统设计大题（免重训联合微创 SOP），方案要点见文末点拨 |

---

<a id="e16-01"></a>

### E16-01：12 层岭回归线性探针与深层说话人重现

**题型与难度**：表征探测实验 · ★★★★（Tier 4）｜**CLI**：`python3 scripts/omni_lab.py run E07-13 --trace`

**题干**：在 12 层合成特征（$N = 240, d = 24, \lambda = 0.5$）上训练五类岭回归线性探针，给出闭式解唯一性依据，定位声学、韵律、音素与语义峰值层并量化说话人 U 形重现幅度。

$$
\mathbf{W}^* = \left(\mathbf{X}^\top \mathbf{X} + \lambda \mathbf{I}_d\right)^{-1} \mathbf{X}^\top \mathbf{Y} \tag{S16-1}
$$

式中，$\mathbf{W}^*$ 为岭回归探针闭式权重，$\mathbf{X} \in \mathbb{R}^{N \times d}$ 为隐态矩阵，$\mathbf{Y}$ 为目标标签，$\mathbf{I}_d$ 为单位阵，$\lambda = 0.5$ 保证格拉姆矩阵最小特征值 $\ge \lambda > 0$。

<details>
<summary>展开详解与数值验算</summary>

峰值层依次为声学 **`L2`**、韵律 **`L6`**、音素 **`L7`**、语义 **`L11`**；说话人呈 U 形重现：`L1 0.8452 -> L7 0.2262 -> L12 0.6429`（深层回升 **`+0.4167`**）。

</details>

**易错点**：使用高容量非线性 MLP 探针却不配随机标签控制基线，把探针记忆力误当编码器表征能力。

---

<a id="e16-02"></a>

### E16-02：因果激活修补与精确间接效应 $\mathrm{IE}(l)$ 定位

**题型与难度**：因果干预实验 · ★★★★（Tier 4）｜**CLI**：`python3 scripts/omni_lab.py run E07-15 --trace`

**题干**：在 6 层音频残差回路（$m_{\mathrm{clean}} = +1.9693, m_{\mathrm{corrupt}} = -1.3541$）上执行激活修补，核验退化边界并利用相邻层差分 $\Delta\mathrm{IE}_{\mathrm{norm}}(l)$ 锁定核心因果写入层。

$$
\mathrm{IE}_{\mathrm{norm}}(l) = \frac{m_{\mathrm{patch}}^{(l)} - m_{\mathrm{corrupt}}}{m_{\mathrm{clean}} - m_{\mathrm{corrupt}}}, \qquad \Delta\mathrm{IE}_{\mathrm{norm}}(l) = \mathrm{IE}_{\mathrm{norm}}(l) - \mathrm{IE}_{\mathrm{norm}}(l - 1) \tag{S16-2}
$$

式中，$\mathrm{IE}_{\mathrm{norm}}(l)$ 与 $\Delta\mathrm{IE}_{\mathrm{norm}}(l)$ 为第 $l$ 层归一化间接效应与单层边际增益，$m_{\mathrm{clean}}, m_{\mathrm{corrupt}}, m_{\mathrm{patch}}^{(l)}$ 分别为干净、受损与修补第 $l$ 层的对数几率差。

<details>
<summary>展开详解与数值验算</summary>

归一化恢复度依次为 `[0.0246, 0.0546, 0.7191, 0.9346, 0.9646, 1.0000]`，第 **`3`** 层单步骤跳 **`+0.6645`** 锁定核心写入层；退化自检误差严格 **`0.0`**。

</details>

**易错点**：直接挑累积恢复度恒为 `1.0` 的末层当作因果写入层，未取相邻层边际差分。

---

<a id="e16-03"></a>

### E16-03：AudioSAE 幻觉特征钳制与 SARSteer 正交安全投影

**题型与难度**：机理干预与填空核验 · ★★★★（Tier 4，填空 `E07-16`）｜**CLI**：`python3 scripts/omni_lab.py run E07-16 --trace` ｜ **填空验收**：`python3 scripts/omni_lab.py check E07-16`

**题干**：在 8 维空间训练 20 维 AudioSAE 并以 $\alpha = -0.15$ 钳制幻觉潜元；设 $\mathbf{Q}_{\mathrm{safe}} = \mathbf{I}_{8 \times 3}$、$\mathbf{v}_{\mathrm{ref}} = (0.55, 0.35, 0.20, 0.70, 0.20, 0.10, 0, 0)^\top$，对比朴素引导与 SARSteer 在安全子空间的漂移。

$$
\mathbf{P}_\perp = \mathbf{I} - \mathbf{Q}_{\mathrm{safe}}\mathbf{Q}_{\mathrm{safe}}^\top, \qquad \mathbf{v}_\perp = \frac{\mathbf{P}_\perp \mathbf{v}_{\mathrm{ref}}}{\|\mathbf{P}_\perp \mathbf{v}_{\mathrm{ref}}\|_2}, \qquad \mathbf{Q}_{\mathrm{safe}}^\top \mathbf{v}_\perp = \mathbf{0} \tag{S16-3}
$$

式中，$\mathbf{P}_\perp$ 为安全子空间正交补投影阵，$\mathbf{Q}_{\mathrm{safe}}$ 为良性安全子空间正交基，$\mathbf{v}_{\mathrm{ref}}$ 为原始拒答方向，$\mathbf{v}_\perp$ 为正交化单位转向方向。

<details>
<summary>展开详解与数值验算</summary>

AudioSAE 达 $R^2 = \mathbf{0.9628}$、$L_0 = \mathbf{3.638}$、$\mathrm{MCC} = \mathbf{0.9660}$，幻觉率由 `1.000` 降至 **`0.050`**（降 **`95.0%`**）且干净语音 `1.000` 零损；SARSteer 将安全子空间漂移由 `0.6819 / 1.0025 =` **`0.6802`** 精确归零至 **`0.000000`**。

</details>

**易错点**：直接拿未正交净化的均值差向量转向，引发紧急医疗等敏感良性语音误拒暴涨。

---

<a id="e16-04"></a>

### E16-04：GQA 键值头展开误用 `tile` 导致半数头错配

**题型与难度**：底层算子排错 · ★★★☆（Tier 3）｜**CLI**：`python3 scripts/omni_lab.py run E21-14 --trace`

**题干**：GQA 层含 $n_h = 8$ 查询头与 $n_{\mathrm{kv}} = 2$ 键值头（值特征恒为 `+1.0` 与 `-3.0`）。对比 `np.repeat` 与误用 `np.tile` 的头映射、污染头集合、查询头 1 输出及最大误差。

$$
k_{\mathrm{repeat}}(h) = \left\lfloor \frac{h}{G} \right\rfloor, \qquad k_{\mathrm{tile}}(h) = h \bmod n_{\mathrm{kv}} \tag{S16-4}
$$

式中，$k_{\mathrm{repeat}}(h)$ 与 $k_{\mathrm{tile}}(h)$ 为两种展开映射的键值头编号，$h \in \{0, \dots, 7\}$ 为查询头号，$G = n_h / n_{\mathrm{kv}} = 4$ 为每组查询头数。

<details>
<summary>展开详解与数值验算</summary>

`repeat` 输出 `[0,0,0,0,1,1,1,1]`（头 1 为 **`+1.0`**）；`tile` 输出 `[0,1,0,1,0,1,0,1]`，静默污染 **`[1, 3, 4, 6]`** 共 **`4`** 头（`50%`），头 1 翻转为 **`-3.0`**，最大绝对误差 **`4.0`**。

</details>

**易错点**：只断言展开后的张量形状匹配而未校验各查询头分组归属，放过静默半头错配缺陷。

---

<a id="e16-05"></a>

### E16-05：跨模态注意力头定位（Audio-Sink、检索头与先验头）

**题型与难度**：角色分类审计 · ★☆☆☆（Tier 1）｜**CLI**：`python3 scripts/omni_lab.py run V3-E16-05 --trace`

**题干**：四头在 `(audio_sink, acoustic_retrieval, text_prior)` 上的得分依次为 `L02H01 (0.88, 0.08, 0.04)`、`L14H07 (0.10, 0.82, 0.08)`、`L22H03 (0.05, 0.12, 0.83)`、`L15H11 (0.12, 0.79, 0.09)`。完成角色分类并提取声学检索头集合。

$$
\mathrm{Role}(h) = \arg\max_{c \in \{\mathrm{sink},\, \mathrm{retr},\, \mathrm{prior}\}} s_{h,c} \tag{S16-5}
$$

式中，$\mathrm{Role}(h)$ 为注意力头 $h$ 的主导角色标签，$s_{h,c}$ 为头 $h$ 在角色探针 $c$ 上的得分。

<details>
<summary>展开详解与数值验算</summary>

分类结果：`L02H01` 为 `audio_sink`、`L22H03` 为 `text_prior`，中层 **`["L14H07", "L15H11"]`**（共 `2` 头）为 `acoustic_retrieval` 检索头。

</details>

**易错点**：把专注音频首帧吸收冗余注意力的 `Audio-Sink` 汇聚头误认成真正读取声学内容的检索头。

---

<a id="e16-06"></a>

### E16-06：因果激活修补归一化恢复率与瓶颈层定位

**题型与难度**：因果瓶颈核算 · ★★☆☆（Tier 2）｜**CLI**：`python3 scripts/omni_lab.py run V3-E16-06 --trace`

**题干**：干净得分 `4.2`、受损 `-1.8`；修补 `L04 / L14 / L26` 分别得 `-1.2 / 2.7 / -0.9`。计算跨度与各层归一化恢复率，并锁定超过 `70%` 的因果瓶颈层。

$$
R(l) = \frac{m_{\mathrm{patch}}^{(l)} - m_{\mathrm{corrupt}}}{m_{\mathrm{clean}} - m_{\mathrm{corrupt}}} \tag{S16-6}
$$

式中，$R(l)$ 为第 $l$ 层归一化恢复率，$m_{\mathrm{clean}}, m_{\mathrm{corrupt}}, m_{\mathrm{patch}}^{(l)}$ 分别为干净、受损与修补第 $l$ 层后的输出得分，分母跨度为 $4.2 - (-1.8) = 6.0$。

<details>
<summary>展开详解与数值验算</summary>

三层恢复率依次为 `L04 =` **`0.10`**、`L14 =` **`0.75`**、`L26 =` **`0.15`**，中层 **`L14`** 超过 `70%` 门限，锁定为因果瓶颈层。

</details>

**易错点**：直接比较原始修补得分而不按干净–受损跨度归一化，受不同样本 logit 尺度波动干扰。

---

<a id="e16-07"></a>

### E16-07：多头消融敏感度单调性与最小充分头集校验

**题型与难度**：必要性消融审计 · ★★☆☆（Tier 2）｜**CLI**：`python3 scripts/omni_lab.py run V3-E16-07 --trace`

**题干**：依次消融 `k = [0, 1, 2, 4, 8]` 个检索头，准确率曲线为 `[0.90, 0.78, 0.61, 0.42, 0.31]`。核算降幅曲线、验证单调性并找出触发 $\ge 40\ \mathrm{pp}$ 坍塌的最小充分头数。

$$
\Delta\mathrm{Acc}(k) = \mathrm{Acc}(0) - \mathrm{Acc}(k), \qquad k_{\min} = \min\bigl\{k \;\big|\; \Delta\mathrm{Acc}(k) \ge 0.40\bigr\} \tag{S16-7}
$$

式中，$\Delta\mathrm{Acc}(k)$ 为消融 $k$ 个头后的准确率降幅，$\mathrm{Acc}(0) = 0.90$ 为基线准确率，$k_{\min}$ 为触发 `40 pp` 坍塌的最小充分头数。

<details>
<summary>展开详解与数值验算</summary>

降幅依次为 **`[0.00, 0.12, 0.29, 0.48, 0.59]`**，严格单调退化；首个越过 `40 pp` 门槛的最小充分头集规模为 **`4`** 头。

</details>

**易错点**：仅做单头独立消融，被备份头代偿效应误导而低估关键检索头组的整体必要性。

---

<a id="e16-08"></a>

### E16-08：AudioSAE 三种稀疏激活对比（L1 收缩 vs Top-1 vs JumpReLU）

**题型与难度**：稀疏编码数学对比 · ★★★☆（Tier 3）｜**CLI**：`python3 scripts/omni_lab.py run V3-E16-08 --trace`

**题干**：对预激活 $\mathbf{u} = [10.0, 0.5, -2.0]^\top$，对比 $L_1$（$\lambda_{L1} = 1.0$）、Top-1 与 JumpReLU（$\theta_{\mathrm{jmp}} = 1.0$）的输出并量化 $L_1$ 幅值收缩偏差。

$$
z_j^{(L1)} = \max(0,\, u_j - \lambda_{L1}), \qquad z_j^{(\mathrm{Jump})} = u_j \cdot \mathbb{I}(u_j > \theta_{\mathrm{jmp}}) \tag{S16-8}
$$

式中，$z_j^{(L1)}$ 与 $z_j^{(\mathrm{Jump})}$ 分别为 $L_1$ 软阈值与 JumpReLU 稀疏激活，$u_j$ 为字典原子预激活，$\lambda_{L1} = 1.0$ 为正则系数，$\theta_{\mathrm{jmp}} = 1.0$ 为硬门限。

<details>
<summary>展开详解与数值验算</summary>

$L_1$ 输出 **`[9.0, 0.0, 0.0]`**（存在 **`1.0`** 幅值收缩偏差）；Top-1 与 JumpReLU 均精确保幅输出 **`[10.0, 0.0, 0.0]`**，零幅值收缩。

</details>

**易错点**：在静音占比过半的音频流上盲选固定 Top-$K$，强迫纯静音帧也激活 $K$ 个伪特征。

---

<a id="e16-09"></a>

### E16-09：SARSteer SVD 正交投影消融与零良性漂移验证

**题型与难度**：正交投影与 SVD 核验 · ★★★☆（Tier 3）｜**CLI**：`python3 scripts/omni_lab.py run V3-E16-09 --trace`

**题干**：对 3D 锚点 $\mathbf{v}_{\mathrm{ref}} = [0.8, 0.6, 0]^\top$ 与 $\mathbf{Q}_{\mathrm{safe}} = [1, 0, 0]^\top$ 手算正交化单位转向向量 $\mathbf{v}_\perp$；核验高维 SVD（$r = 12$）的正交误差与良性激活漂移上界。

$$
\mathbf{v}_{\mathrm{raw}} = \mathbf{v}_{\mathrm{ref}} - \mathbf{Q}_{\mathrm{safe}}\bigl(\mathbf{Q}_{\mathrm{safe}}^\top \mathbf{v}_{\mathrm{ref}}\bigr), \qquad \mathbf{v}_\perp = \frac{\mathbf{v}_{\mathrm{raw}}}{\|\mathbf{v}_{\mathrm{raw}}\|_2} \tag{S16-9}
$$

式中，$\mathbf{v}_{\mathrm{ref}}$ 为原始拒答向量，$\mathbf{Q}_{\mathrm{safe}}$ 为安全子空间正交基，$\mathbf{v}_{\mathrm{raw}}$ 为扣除安全子空间投影后的残差方向，$\mathbf{v}_\perp$ 为单位化正交转向向量。

<details>
<summary>展开详解与数值验算</summary>

3D 手算扣除 `[0.8, 0, 0]` 后单位化得 **`[0.0, 1.0, 0.0]`**；高维 $r = 12$ 实测正交误差与良性激活漂移均处于机器精度级（$< 10^{-12}$），实现零良性漂移。

</details>

**易错点**：把 SVD 截断秩 $r$ 选得过大逼近整层维度，将有效安全拒答方向一并投零导致防护失效。

---

<a id="e16-10"></a>

### E16-10：深层 U 形跨模态对齐律与线性 CKA 低谷层定位

**题型与难度**：跨模态表征分析 · ★★★☆（Tier 3）｜**CLI**：`python3 scripts/omni_lab.py run V3-E16-10 --trace`

**题干**：计算 7 个检查层 `L = [0, 4, 8, 12, 16, 20, 24]` 的音文线性 CKA 与模态距离 `1 - CKA`，定位 U 形曲线最低谷层。

$$
\mathrm{CKA}(\mathbf{X}, \mathbf{Y}) = \frac{\|\tilde{\mathbf{X}}^\top \tilde{\mathbf{Y}}\|_F^2}{\|\tilde{\mathbf{X}}^\top \tilde{\mathbf{X}}\|_F \,\|\tilde{\mathbf{Y}}^\top \tilde{\mathbf{Y}}\|_F}, \qquad d_{\mathrm{mod}}(l) = 1 - \mathrm{CKA}(l) \tag{S16-10}
$$

式中，$\mathrm{CKA}(\mathbf{X}, \mathbf{Y})$ 为中心化核对齐相似度，$\tilde{\mathbf{X}}, \tilde{\mathbf{Y}}$ 为按样本维中心化后的音文表征矩阵，$d_{\mathrm{mod}}(l)$ 为第 $l$ 层跨模态距离。

<details>
<summary>展开详解与数值验算</summary>

| 检查层 | 线性 CKA 相似度 | 模态距离 `1 - CKA` |
| :--- | :---: | :---: |
| `L0 / L4 / L8` | `0.5141 / 0.7621 / 0.9361` | `0.4859 / 0.2379 / 0.0639` |
| **`L12`（对齐谷底）** | **`0.9832`** | **`0.0168`** |
| `L16 / L20 / L24` | `0.9151 / 0.7355 / 0.5317` | `0.0849 / 0.2645 / 0.4683` |

模态距离呈经典 U 形，低谷严格落在内层 **`L12`**（浅层保留声学细节、深层分化输出头、中层语义对齐最深）。

</details>

**易错点**：计算线性 CKA 前未对样本维去均值中心化，导致跨模态全局偏置虚高相似度。

---

<a id="e16-11"></a>

### E16-11：稀疏自编码器 STE 梯度直通与单特征局部抑制干预

**题型与难度**：反向传播与前向手术 · ★★★★（Tier 4）｜**CLI**：`python3 scripts/omni_lab.py run V3-E16-11 --trace`

**题干**：输入 $\mathbf{x} = [2.0, -1.0, 0.5, 1.5]^\top$、$\mathbf{W}_{\mathrm{dec}} = \mathbf{I}_4$、JumpReLU 门限 `1.0`。求前向稀疏激活 $\mathbf{z}$、全 1 上游梯度经 STE 的回传梯度，以及对特征 `0` 施加抑制系数 $\gamma = 1.5$ 的精准改变量与非目标通道串扰。

$$
\frac{\partial \mathcal{L}}{\partial u_j} \approx \frac{\partial \mathcal{L}}{\partial z_j}\cdot \mathbb{I}(z_j > 0), \qquad \tilde{\mathbf{x}} = \mathbf{x} - \gamma\,z_{j^*}\,\mathbf{d}_{j^*} \tag{S16-11}
$$

式中，$\mathcal{L}$ 为训练损失，$u_j, z_j$ 为第 $j$ 原子预激活与稀疏激活，$\mathbf{x}, \tilde{\mathbf{x}}$ 为干预前后残差向量，$z_{j^*}$ 为目标特征激活值，$\mathbf{d}_{j^*}$ 为对应单位解码原子，$\gamma = 1.5$ 为抑制系数。

<details>
<summary>展开详解与数值验算</summary>

前向激活 **`z = [2.0, 0.0, 0.0, 1.5]`**（`2` 个活跃特征），STE 回传梯度 **`[1.0, 0.0, 0.0, 1.0]`**。按残差保留抑制公式扣除特征 0，精准改变量 $\Delta x_0 = -1.5 \times 2.0 =$ **`-3.0`**（`2.0 -> -1.0`），其余三通道串扰严格 **`0.0`**。

</details>

**易错点**：将抑制减号误写为加号反把幻觉放大，或用有损 SAE 重构直接替换原残差引入全维噪声。

---

## 正文章尾思考题补充点拨

<details>
<summary>展开正文章尾思考题补充点拨（变参与独立题手算要点）</summary>

- **`q-e16-01`（U 形重现与选择性探针防伪）**：自监督编码器中层聚焦跨说话人不变的音素/语义表征，故说话人可分度骤降；深层为重构原始掩码频谱或音色特征而重新恢复说话人信息，形成 U 形重现。按 $S_{\mathrm{sel}} = \mathrm{Acc}_{\mathrm{real}} - \mathrm{Acc}_{\mathrm{ctrl}}$，MLP 探针净选择性仅 `88% - 76% = 12 pp`（高度依赖过拟合记忆），而岭回归线性探针达 `79% - 26% = 53 pp`，后者远更具可信度。
- **`q-e16-02`（`Logit Lens` 两类病因与四类注意力头）**：若从浅层到深层警笛词排名始终垫底且 KL 高位不降，病灶在前端/浅层未提取到声学特征（涉及音频汇聚头 `Audio-Sink` 与浅层声学头）；若中层警笛词已跃居 Top-1 而深层突遭反转，则是被语言先验劫持（对应中层声学检索头与深层文本先验头竞争）。
- **`q-e16-03`（`L10～L13` 因果修补手算）**：分母跨度 $4.0 - (-2.0) = 6.0$。四层绝对与归一化间接效应及边际增量依次为：`L10` 得 $\mathrm{IE} = 0.60$（`10.0%`）；`L11` 得 `1.20`（`20.0%`，$\Delta = +0.60 / +10.0\%$）；**`L12`** 得 **`4.80`**（**`80.0%`**，单层暴跳 **`+3.60 / +60.0%`**）；`L13` 得 `5.10`（`85.0%`，$\Delta = +0.30 / +5.0\%$），精准锁定 **`L12`** 为因果枢纽层。
- **`q-e16-04`（解码列单位化缩放反证与 1D 收缩）**：若取消 $\|\mathbf{W}_{\mathrm{dec},:,j}\|_2 = 1$，将任意非零原子放大 $c > 1$ 倍同时把激活缩为 $z_j/c$，重构项 $\mathbf{W}_{\mathrm{dec}}\mathbf{z}$ 丝毫不变，而 $L_1$ 惩罚缩为 $1/c \to 0$，稀疏正则彻底失效。对 1D 输入 $x = 10$，$L_1$（$\lambda = 1$）收缩为 **`9.0`**，Top-1 与 JumpReLU（$\theta_{\mathrm{jmp}} = 1.0$）均保幅输出 **`10.0`**。
- **`q-e16-05`（STE 矩形核与 `55%` 静音会议流选型）**：JumpReLU 的门限阶跃 $\mathbb{I}(u > \theta)$ 几乎处处导数为零，反向传播须借有限宽矩形核近似脉冲导数以更新门限 $\theta$。对 `55%` 静音会议流首选 **JumpReLU AudioSAE**（兼顾无幅值收缩与静音帧允许 $L_0 = 0$，避免固定 Top-$K$ 强迫纯静音帧激活 $K$ 个伪特征）。
- **`q-e16-06`（残差保留恒等与 $\gamma$ 算例）**：当 $z_{j^*} = 0$ 时 $\tilde{\mathbf{x}} = \mathbf{x} - \gamma\cdot 0\cdot \mathbf{d}_{j^*} \equiv \mathbf{x}$，对未触发特征的干净语音严格零失真。真实幅值 `1.0` 被 $L_1$ 压矮为 `0.8` 时，剩余分量 $1.0 - 0.8\gamma$ 在 $\gamma = 1.0 / 1.25 / 2.0$ 依次为 **`+0.20`**（欠消）、**`0.00`**（精准清零）与 **`-0.60`**（反向过消注入伪影）；`r07` 将 $\gamma > 1.8$ 设为 fail-closed 红线以防反向过转向伤及干净语音 WER。
- **`q-e16-08`（单卡 A800 Hook 显存与四维双向验收）**：$d = 2{,}048$、`8×` 扩张（$F = 16{,}384$）的 `AudioSAE` 含编解码矩阵与偏置共 $2dF + F + d = 67{,}127{,}296$ 参数（`67.13 M`），BF16 推理权重占 $67{,}127{,}296 \times 2 / 2^{20} \approx \mathbf{128.04\ \mathrm{MiB}}$。上线前须通过四维双向回归：① 推理资源增量（低显存与 `< 1%` 延迟）；② 负向病灶压制（底噪幻觉降幅 `>= 60%～70%`）；③ 正向无损保真（干净语音 $|\Delta\mathrm{WER}| \le 0.1\ \mathrm{pp}$ 且良性子空间漂移 `< 1e-10`）；④ 过转向 fail-closed 拦截（阻断 $\gamma > 1.8$）。
- **`cap-16`（联合微创方案要点）**：构建底噪幻觉与急救误拒双对照校准集 → 用选择性探针加因果修补定出单枢纽层 → 挂 JumpReLU `AudioSAE`（$\gamma \in [1.15, 1.25]$，硬锁 $\le 1.8$）压制夜间底噪幻觉，同步对急救良性音频隐态做 SVD 选秩 $r$ 构造 $\mathbf{Q}_{\mathrm{safe}}$ 并挂 `SARSteer` 正交转向压降误拒 → 单层仅增约 `128 MiB`（`d = 2048`）与 `< 1%` 延迟，按上述四维双向灰度门禁放行或秒级回滚。

</details>
