# 配套习题册 · 第 7 章 · 通用音频理解、情感副语言、声学推理与机理可解释性

🌐 **简体中文** ｜ [English](../exercises_en/ex07_audio-understanding-reasoning.md)

> 本分册为 [第 7 章 · 通用音频理解、情感副语言、声学推理与机理可解释性](../chapters/07_audio-understanding-reasoning.md) 的独立配套习题册，收录本章全部 **16** 道零 GPU 练习与分层解析（`E07-01`–`E07-16`），归入《卷三：习题解析、微玩具与速查手册》，与主干正文分册编排便于对照查验。
>
> - **返回主干正文**：[第 7 章 · 通用音频理解、情感副语言、声学推理与机理可解释性](../chapters/07_audio-understanding-reasoning.md)
> - **一键核验填空**：`.venv/bin/python scripts/omni_lab.py check ch07`
> - **运行全章实验核**：`.venv/bin/python scripts/omni_lab.py run ch07 --list`

---

### 7.6.3 本章 16 道零 GPU 动手练习（核心 5 题 + 拓展 11 题）

> **Omni-Mini 路线定位提示**：本章聚焦离线通用音频理解、声学推理与机理诊断，不单独设 `Omni-Mini` 实操站；若你正沿全书 9 站零 GPU 实操流水线推进，完成[第 6 章站 5](../chapters/06_multistream-omni-architectures.md#omni-mini-5) 后可直接跳往[第 9 章站 6](../chapters/09_full-duplex-dialogue.md#omni-mini-6) 搭建全双工实时通话与打断状态机，概念主线则照常顺读[第 8 章](../chapters/08_music-sfx-av-generation.md)。

在仓库根目录推荐统一通过 `omni_lab.py` 执行单题分步追踪或全章复现，普通笔记本 CPU 约 `0.36 s` 即可完成全部 16 题校验；小注：底层直接模块路径为 `.venv/bin/python -m codes.chapters.ch07.chapter07_experiments`（算法核位于 `codes/chapters/ch07/core/`）：

```bash
.venv/bin/python scripts/omni_lab.py run E07-01 --trace
.venv/bin/python scripts/omni_lab.py run ch07
.venv/bin/python -m codes.chapters.ch07.examples.generate_ch07_audio --check
```

正文展开覆盖五大主干公式的 **5 道核心练习**（`E07-01`、`E07-05`、`E07-09`、`E07-10`、`E07-11`），其余 **11 道拓展与前沿挑战题**按顺排编号分组折叠，全部 16 个锚点与 CLI 命令一一对应。

<a id="e07-01"></a>

#### E07-01 `[核心 · 纸笔]`：CLAP 对称 InfoNCE 手算与正交退化极限

**先凭直觉猜**：当 $B=4$ 组音频和文本两两完全正交（余弦全为 `0`）时，无论温度 $T_{\mathrm{temp}}$ 调成 `0.07` 还是 `10.0`，InfoNCE 损失会随温度变化，还是锁死在一个只与 $B$ 有关的常数上？

设 $B=2$，单位化音频嵌入 $\hat{\mathbf{a}}_1=(1,0)^\top,\ \hat{\mathbf{a}}_2=(0,1)^\top$，单位化文本嵌入 $\hat{\mathbf{t}}_1=(0.8,0.6)^\top,\ \hat{\mathbf{t}}_2=(0.6,0.8)^\top$，温度 $T_{\mathrm{temp}}=0.5$。按式 (7-1) 手算音到文损失、文到音损失、总损失 $\mathcal{L}_{\mathrm{CLAP}}$ 及单批估计值 $\ln B-\mathcal{L}_{\mathrm{CLAP}}$；并求 $B=4$ 严格正交（$S_{ij}\equiv 0,\ T_{\mathrm{temp}}=0.07$）时的精确损失值。

<details>
<summary>提示</summary>

先算 $2\times 2$ 余弦矩阵 $\mathbf{S}=\hat{\mathbf{A}}\hat{\mathbf{T}}^\top$；化简 $-\ln\frac{e^a}{e^a+e^b}=\ln(1+e^{-(a-b)})$ 只依赖对数几率差。

</details>

<details>
<summary>关键一步</summary>

内积得 $S_{11}=S_{22}=0.8,\ S_{12}=S_{21}=0.6$；除以 $T_{\mathrm{temp}}=0.5$ 得 $L_{11}=1.6,\ L_{12}=1.2$（差 `0.4`）。

</details>

<details>
<summary>最终答案</summary>

双向损失相等：$\mathcal{L}_{a\to t}=\mathcal{L}_{t\to a}=\mathcal{L}_{\mathrm{CLAP}}=\ln(1+e^{-0.4})\approx\mathbf{0.513015\ \mathrm{nats}}$，单批互信息估计为 $\ln 2-0.513015=\mathbf{0.180132\ \mathrm{nats}}$。正交 $B=4$ 时所有 $L_{ij}=0$，损失精确等于 $\ln 4\approx\mathbf{1.386294\ \mathrm{nats}}$（误差 `0.0`）。

</details>

<details>
<summary>拓展练习：E07-02 ～ E07-04（CLAP 超球面梯度、零样本近义边距与 SED 池化裂痕）</summary>

<a id="e07-02"></a>

#### E07-02 `[拓展 · 零 GPU]`：CLAP 超球面解析梯度核验与温度锐度扫参

在 `chapter07_experiments.py`（种子 `2026`，$5\times 6$ 随机矩阵，$T_{\mathrm{temp}}=0.07$）上按式 (7-2) 以步长 $10^{-6}$ 中心有限差分核验音频嵌入切空间梯度与温度梯度，并在对齐 $4\times 4$ 批上比较 $T_{\mathrm{temp}}\in\{0.02,0.07,0.50\}$ 的损失。

<details>
<summary>提示</summary>

球面切向梯度与单位向量 $\hat{\mathbf{a}}_i$ 内积必为零，因此须减去径向投影 $(\mathbf{g}^\top\hat{\mathbf{a}}_i)\hat{\mathbf{a}}_i$。

</details>

<details>
<summary>关键一步</summary>

验证 $(\mathbf{g}_{\hat{\mathbf{a}},i}-(\mathbf{g}_{\hat{\mathbf{a}},i}^\top\hat{\mathbf{a}}_i)\hat{\mathbf{a}}_i)^\top\hat{\mathbf{a}}_i\equiv 0$。

</details>

<details>
<summary>最终答案</summary>

音频嵌入梯度最大误差 **`1.62e-9`**，温度标量梯度误差 **`3.75e-8`**；三档温度损失依次为 $T_{\mathrm{temp}}=0.02\to\mathbf{0.000000}$、$0.07\to\mathbf{0.000011}$、$0.50\to\mathbf{0.364548}\ \mathrm{nats}$。

</details>

<a id="e07-03"></a>

#### E07-03 `[拓展 · 零 GPU]`：零样本六类声学概念检索与近义混淆边距

在 $\mathbb{R}^{12}$ 构造 6 个声学原型（其中警笛混入警报方向 $\mathbf{t}_6=0.85\mathbf{q}_6+0.35\mathbf{q}_1$），音频叠标准差 `0.18` 高斯噪声（$T_{\mathrm{temp}}=0.07$）。手算无噪时警笛与警报原型余弦，并按式 (7-3) 核验零样本 Top-1、双向 Recall@1 与最小/平均边距。

<details>
<summary>提示</summary>

正交基满足 $\mathbf{q}_1\perp\mathbf{q}_6$，故 $\|\mathbf{t}_6\|_2=\sqrt{0.85^2+0.35^2}$。

</details>

<details>
<summary>关键一步</summary>

无噪固有余弦为 $0.35/\sqrt{0.845}\approx\mathbf{0.3808}$。

</details>

<details>
<summary>最终答案</summary>

Top-1 与双向 Recall@1 均为 **`1.0000`**；六类平均边距 **`0.6341`**，最小边距被警报与警笛压低至 **`0.3608`**。

</details>

<a id="e07-04"></a>

#### E07-04 `[拓展 · 纸笔]`：片段级音频标签 mAP 与帧级事件检测 SED 的割裂

6 段各 40 帧音频（前 4 段事件区间 $[6,14),[18,28),[24,30),[4,10)$，后 2 段负例），帧级模型在事件帧输出 `0.85`、其余 `0.12`（阈值 `0.5`）。对比逐帧预测与全局最大池化再广播回帧级的片段 AP、帧级 F1 与帧级 IoU。

<details>
<summary>提示</summary>

F1 与 IoU 的分母均不包含真负例 `TN`。

</details>

<details>
<summary>关键一步</summary>

真实正例总帧数 $8+10+6+6=\mathbf{30}$；广播后 4 段全判正例共 `160` 帧（`TP=30, FP=130, FN=0`）。

</details>

<details>
<summary>最终答案</summary>

两者片段 `AP` 均为 **`1.0000`**；逐帧预测 F1 与 IoU 为 `1.0000`，全局最大池化广播后跌至 $\mathrm{F1}=60/190\approx\mathbf{0.3158}$、$\mathrm{IoU}=30/160=\mathbf{0.1875}$。

</details>

</details>

<a id="e07-05"></a>

#### E07-05 `[核心 · 零 GPU]`：时序顺序盲诊断（$A\to B$ 对比 $B\to A$）

**先凭直觉猜**：前半段录音是“男声 → 女声”，后半段完全反过来变成“女声 → 男声”，但把两半段各自做时间平均池化后，它们的余弦相似度会接近 `0` 还是直接等于 `1.0`？

将配套音轨 `ch07_temporal_order_ab_vs_ba.wav`（$2.4\ \mathrm{s}, 16\ \mathrm{kHz}$）沿中点拆为前半段（`0.10–0.55 s` 真实男声→`0.65–1.10 s` 真实女声）与后半段（`1.30–1.75 s` 女声→`1.85–2.30 s` 男声）。依据式 (7-4) 解释全局均值池化余弦为何趋近 `1.0`，并在 STFT（窗长 `400`、帧移 `160`）上核验池化余弦、保序展平余弦及低频（`350–1200 Hz`）减高频（`>=2000 Hz`）的能量质心时差。

<details>
<summary>提示</summary>

沿时间求和再求均值满足加法交换律，两半段只是帧序列顺序置换。

</details>

<details>
<summary>关键一步</summary>

由式 (7-4) $\bar{\mathbf{x}}_{A\to B}=\bar{\mathbf{x}}_{B\to A}$，全局池化抹去帧下标。

</details>

<details>
<summary>最终答案</summary>

全局均值池化余弦高达 **`1.000000`**，保序展平余弦骤降至 **`0.2757`**；男女声先后对调后两频带质心时差发生显著偏移：前半 **`-0.1063 s`**、后半 **`-0.0154 s`**。

</details>

<details>
<summary>拓展练习：E07-06 ～ E07-08（脉冲计数塌陷、SER 韵律提取与跨语料 z-norm）</summary>

<a id="e07-06"></a>

#### E07-06 `[拓展 · 纸笔]`：高速重复瞬态脉冲在低帧率池化下的计数塌陷

100 Hz 包络含 5 次高斯脉冲（间隔 $\Delta t=110\ \mathrm{ms}$，脉宽 $35\ \mathrm{ms}$），平均池化至 $\{100,50,12.5,3\}\ \mathrm{Hz}$ 后统计高于峰值 `35%` 的局部极大值个数。估算每峰谷周期两帧的参考帧率，并核验四档检出数。

<details>
<summary>提示</summary>

参考帧移 $\Delta t/2=55\ \mathrm{ms}$，对应帧率 $2/0.110\approx 18.18\ \mathrm{Hz}$。

</details>

<details>
<summary>关键一步</summary>

四档非重叠均值池化步长依次为 `1, 2, 8, 33` 帧（`10 / 20 / 80 / 330 ms`）。

</details>

<details>
<summary>最终答案</summary>

四档检出脉冲数依次为 **`5, 5, 2, 1`**（真值 `5`）；一旦步长超半周期 `55 ms`，波谷被填平且下游大模型无法复原。

</details>

<a id="e07-07"></a>

#### E07-07 `[拓展 · 零 GPU]`：三段受控 SER 试听音轨的声学韵律物理量提取

对共享导出增益（`0.55`）的三段真实人声 SER 音轨按式 (7-5) 提取 $\bar{f}_0$、语速、停顿占比、活跃帧谱质心与 $\mathrm{Jitter}_{\mathrm{rel}}$（窗 `512`、帧移 `160`、活跃门限 `-18 dB`），核对三者物理指纹差异。

<details>
<summary>提示</summary>

高唤醒对应高 $\bar{f}_0$、高语速与高谱质心；犹豫态对应高停顿占比。

</details>

<details>
<summary>关键一步</summary>

运行 `chapter07_experiments.py` 核对 `E07-07` 与 §7.3.1 表格。

</details>

<details>
<summary>最终答案</summary>

激动音轨 $\bar{f}_0=\mathbf{197.03\ \mathrm{Hz}}$、语速 `5.83 Hz`、谱质心 `685.3 Hz`、停顿 `0.114`；平静音轨 `93.57 Hz` / `2.92 Hz` / `665.2 Hz` / `0.342`；犹豫音轨 `97.52 Hz`、停顿占比 **`0.570`**、$\mathrm{Jitter}_{\mathrm{rel}}=\mathbf{0.0607}$。

</details>

<a id="e07-08"></a>

#### E07-08 `[拓展 · 零 GPU]`：SER 类别不平衡下的跨语料偏移与说话人 z-norm 修复

4 类情感不平衡测试集（中性 `180`、高兴 `60`、愤怒 `45`、悲伤 `45`，共 `330` 条）施加仿射域偏移后运行 `E07-08`。手算全猜中性的 WA 与 UA，并对比源域、裸迁移与域内 z-norm 后的 WA 与 UA。

<details>
<summary>提示</summary>

仿射变换 $x'=sx+b$（$s>0$）经 z-norm 后精确还原为 $(x-\mu)/\sigma$。

</details>

<details>
<summary>关键一步</summary>

全猜中性得 $\mathrm{WA}=180/330\approx\mathbf{0.5455}$，而 $\mathrm{UA}=1/4=\mathbf{0.2500}$。

</details>

<details>
<summary>最终答案</summary>

源域 `WA=0.9152, UA=0.8875`；裸迁移跌至 `WA=0.6970, UA=0.7042`（UA 降 `18.33 pp`）；域内 z-norm 免重训恢复至 **`WA=0.9152, UA=0.8819`**。

</details>

</details>

<a id="e07-09"></a>

#### E07-09 `[核心 · 纸笔]`：反讽语音中文本捷径翻转的临界权重阈值

**先凭直觉猜**：声音里愤怒的优势边距是 `3.2`，字面褒义的误导边距更大（`4.0`），那么当声文各占五五开（$\alpha=0.5$）时，模型会听信声音还是被字面带偏？

设愤怒反讽三分类（`0` 愤怒、`1` 高兴、`2` 中性）的声学对数几率为 $\mathbf{z}_{\mathrm{aud}}=(2.4,-0.8,0.2)^\top$，文本字面为 $\mathbf{z}_{\mathrm{txt}}=(-1.0,3.0,0.1)^\top$，融合为 $\mathbf{z}(\alpha)=(1-\alpha)\mathbf{z}_{\mathrm{aud}}+\alpha\mathbf{z}_{\mathrm{txt}}$。按式 (7-6) 手算临界翻转权重 $\alpha^*$，并给出 $\alpha\in\{0.35,0.50,0.70\}$ 时的融合向量与预测类别。

<details>
<summary>提示</summary>

分别算出声学类 0 领先类 1 的边距 $\Delta_a$ 与文本类 1 反超类 0 的边距 $\Delta_t$。

</details>

<details>
<summary>关键一步</summary>

$\Delta_a=2.4-(-0.8)=3.2$，$\Delta_t=3.0-(-1.0)=4.0$。

</details>

<details>
<summary>最终答案</summary>

临界翻转点 $\alpha^*=3.2/7.2=\mathbf{4/9\approx 0.4444}$。$\alpha=0.35$ 得 $(\mathbf{1.21},\ 0.53,\ 0.165)$ 判类 `0`（正确）；$\alpha=0.50$ 得 $(0.70,\ \mathbf{1.10},\ 0.15)$ 误判类 `1`；$\alpha=0.70$ 得 $(0.02,\ \mathbf{1.86},\ 0.13)$ 高置信误判类 `1`。

</details>

<a id="e07-10"></a>

#### E07-10 `[核心 · 推导]`：长声学思维链中的音频注意力质量衰减

**先凭直觉猜**：音频前缀固定 `200` 个键，思维链写到第 `500` 个文字 token 时，若按单纯个数比音频还应占 `200/700 ≈ 28.6%`——叠加文本亲和与自回声后，你猜实际音频注意力还会剩超过 `10%`，还是暴跌到 `1%` 左右？

采用本章统一标定参数 $T_a=200,\ \Delta_{\mathrm{mod}}=1.6,\ \lambda_{\mathrm{echo}}=0.004$，按式 (7-7) 手算 $s=20$ 与 $s=500$ 的单步音频注意力 $A_{\mathrm{aud}}(s)$，并对照脚本核验 $L_{\mathrm{cot}}\in\{0,20,60,120,250,500\}$ 上的全链平均 $\bar{A}_{\mathrm{aud}}$ 与末端单步 $A_{\mathrm{aud}}$。

<details>
<summary>提示</summary>

分母竞争项为 $s\exp(1.6+0.004s)$；$s=500$ 时 $e^{3.6}\approx 36.5982$。

</details>

<details>
<summary>关键一步</summary>

$s=20$ 时竞争项 $20 e^{1.68}\approx 107.31\Rightarrow A_{\mathrm{aud}}(20)\approx\mathbf{0.6508}$；$s=500$ 时竞争项 $500 e^{3.6}\approx 18{,}299.1\Rightarrow A_{\mathrm{aud}}(500)\approx\mathbf{0.0108}$。

</details>

<details>
<summary>最终答案</summary>

随 $L_{\mathrm{cot}}\in\{0,20,60,120,250,500\}$ 递增，全链均值 $\bar{A}_{\mathrm{aud}}$ 为 `[1.0000, 0.7964, 0.5791, 0.4114, 0.2496, 0.1381]`，末端单步 $A_{\mathrm{aud}}$ 为 `[1.0000, 0.6508, 0.3461, 0.1723, 0.0561, 0.0108]`——末端仅剩 `1.08%` 时，结论已完全脱离声音。

</details>

<a id="e07-11"></a>

#### E07-11 `[核心 · 推导]`：朴素长思维链倒置扩展对比 MGRD 正向扩展

**先凭直觉猜**：把不加锚定的思维链从 `40` token 一口气拉长 `10` 倍到 `400` token，问答准确率会小幅回落几个百分点，还是反倒跌得比 `0` token 不思考（`58%`）还要差？

严格沿用 `E07-10` 与式 (7-7) 的同一组标定参数（$T_a=200,\ \Delta_{\mathrm{mod}}=1.6,\ \lambda_{\mathrm{echo}}=0.004$），按式 (7-8) 取 $p_{\mathrm{ideal}}(L)=0.58+0.34(1-e^{-L/45})$、$p_{\mathrm{surr}}=0.42$ 与 MGRD 保底 $g_{\mathrm{MGRD}}(L)=\max(\bar{A}_{\mathrm{aud}}(L),0.78)$，在 $L_{\mathrm{cot}}\in\{0,20,40,60,100,200,400\}$ 上评估准确率。手算 $L=400$ 处 MGRD 准确率，并求出朴素 TSR 峰值位置 $L^*$、倒置跌落幅度与 MGRD 净增益。

<details>
<summary>提示</summary>

在 $L=400$ 处 $e^{-400/45}\approx 0.000138$，且 $\bar{A}_{\mathrm{aud}}(400)<0.78$，故 $g_{\mathrm{MGRD}}(400)=0.78$。

</details>

<details>
<summary>关键一步</summary>

$p_{\mathrm{ideal}}(400)\approx 0.91995$，代入式 (7-8) 得 $0.78\times 0.91995+0.22\times 0.42=\mathbf{0.8100}$。

</details>

<details>
<summary>最终答案</summary>

朴素 TSR 链在粗网格采样点 **$L=40$ token** 取最大采样值 **`0.6613`**（式 (7-8) 精确离散解析峰位于 $L^*=44$，`0.6617`），至 $L=400$ 反跌至 **`0.5044`**（较粗网格采样峰倒置下跌 **`-15.69 pp`**）；MGRD 稳定爬升至 **`0.8100`**，相对朴素长链净胜 **`+30.55 pp`**（按未舍入原值）。

</details>

<details>
<summary>拓展练习：E07-12 ～ E07-16（MGRD 双门控过滤与 §7.5 机理可解释性挑战）</summary>

<a id="e07-12"></a>

#### E07-12 `[拓展 · 纸笔]`：★ 概念级 MGRD 声学锚定轨迹过滤器

20 条候选思维链中 12 条答对（含 7 条高锚定 `0.88,0.84,0.79,0.76,0.91,0.72,0.82` 与 5 条低锚定捷径 `0.21,0.34,0.18,0.42,0.29`）、8 条答错。门限 $\theta_g=0.65$ 时对比朴素筛选与 MGRD 双门控的保留数与平均锚定度。

<details>
<summary>提示</summary>

MGRD 为“答对且 $g\ge 0.65$”的与门过滤。

</details>

<details>
<summary>关键一步</summary>

7 条高锚定之和 `5.72`，5 条捷径之和 `1.44`。

</details>

<details>
<summary>最终答案</summary>

朴素保留 12 条、均值 `7.16/12 = 0.5967`；MGRD 剔除 5 条捷径保留 7 条、均值跃升至 `5.72/7 =` **`0.8171`**（净升 **`+0.2204`**）。

</details>

<a id="e07-13"></a>

#### E07-13 `[挑战 ★ · 机理实验]`：12 层岭回归线性探针与深层说话人重现

在 12 层合成特征（$N=240, d=24, \lambda=0.5$）上按式 (7-9) 运行 `E07-13`，找出声学、韵律、音素与语义峰值层并核验说话人 U 形重现幅度。

<details>
<summary>提示</summary>

格拉姆矩阵加 $\lambda\mathbf{I}_d$ 后特征值严格 $\ge\lambda>0$，保证闭式解唯一。

</details>

<details>
<summary>关键一步</summary>

运行 `chapter07_experiments.py` 读取 5 条逐层曲线峰值。

</details>

<details>
<summary>最终答案</summary>

峰值层依次为声学 **L2**、韵律 **L6**、音素 **L7**、语义 **L11**；说话人呈 U 形重现：`L1 0.8452 → L7 0.2262 → L12 0.6429`（回升 **`+0.4167`**）。

</details>

<a id="e07-14"></a>

#### E07-14 `[挑战 ★ · 机理实验]`：Logit Lens 收敛与 LatentLens 声音幻觉诊断

① 按式 (7-10) 运行 6 层 Logit Lens 核验 Top-1 轨迹与 KL 收敛；② 8 帧音频仅第 2～4 帧（0-based）为警报 `(0.88,0.04,0.04,0.04)`，余 5 帧为背景 `(0.10,0.10,0.10,0.70)`，注意力权重 `(0.04,0.06,0.28,0.32,0.20,0.05,0.03,0.02)`，幻觉输出 $\mathbf{p}_{\mathrm{dec}}=(0.08,0.07,0.80,0.05)$，手算警报帧注意力总量、$\mathbf{q}_{\mathrm{att}}$ 及与 $\mathbf{p}_{\mathrm{dec}}$ 的余弦并核验 JSD。

<details>
<summary>提示</summary>

索引 2～4 帧注意力之和为 `0.80`，其余 5 帧之和为 `0.20`。

</details>

<details>
<summary>关键一步</summary>

$\mathbf{q}_{\mathrm{att}}=0.80(0.88,0.04,0.04,0.04)+0.20(0.10,0.10,0.10,0.70)=(0.724,0.052,0.052,0.172)$。

</details>

<details>
<summary>最终答案</summary>

Logit Lens Top-1 为 `[1,1,0,0,0,0]`，KL 由 `4.1672` 降至 `0.0`；LatentLens 真实帧注意力 **`0.8000`**，但对齐余弦仅 **`0.1848`**、JSD 高达 **`0.3642 nats`**。

</details>

<a id="e07-15"></a>

#### E07-15 `[挑战 ★ · 机理实验]`：因果激活修补与精确间接效应 $\mathrm{IE}(l)$ 定位

在 6 层音频残差回路上按式 (7-11) 运行 `E07-15`，证明干净等于受损时 $\mathrm{IE}(l)\equiv 0$、末层覆写 $\mathrm{IE}_{\mathrm{norm}}(L)=1$，并用差分 $\Delta\mathrm{IE}_{\mathrm{norm}}(l)$ 锁定核心因果写入层。

<details>
<summary>提示</summary>

累积曲线末层必然为 `1.0`，真实写入层对应相邻层最大跳变。

</details>

<details>
<summary>关键一步</summary>

$m_{\mathrm{clean}}=+1.9693,\ m_{\mathrm{corrupt}}=-1.3541$（总差 `3.3234`）。

</details>

<details>
<summary>最终答案</summary>

归一化恢复度为 `[0.0246, 0.0546, 0.7191, 0.9346, 0.9646, 1.0000]`，第 3 层边际骤跳 **`+0.6645`** 锁定为核心写入层；退化自检误差 `0.0`。

</details>

<a id="e07-16"></a>

#### E07-16 `[挑战 ★ · 机理实验]`：AudioSAE 幻觉钳制与 SARSteer 正交安全投影

① 按式 (7-12)～(7-13) 在 8 维空间训练 20 维 SAE 并以 $\alpha=-0.15$（$\gamma=1.15$）钳制幻觉潜元；② 设良性安全子空间 $\mathbf{Q}_{\mathrm{safe}}=\mathbf{I}_{8\times 3}$，原始拒答向量 $\mathbf{v}_{\mathrm{ref}}=(0.55,0.35,0.20,0.70,0.20,0.10,0,0)^\top$，手算朴素单位引导与 SARSteer 正交投影在良性子空间的漂移。

<details>
<summary>提示</summary>

$\|\mathbf{v}_{\mathrm{ref}}\|_2=\sqrt{1.005}\approx 1.0025$，前 3 维模长 $\sqrt{0.465}\approx 0.6819$。

</details>

<details>
<summary>关键一步</summary>

$(\mathbf{I}-\mathbf{Q}_{\mathrm{safe}}\mathbf{Q}_{\mathrm{safe}}^\top)\mathbf{v}_{\mathrm{ref}}$ 直接将前 3 维安全分量归零。

</details>

<details>
<summary>最终答案</summary>

AudioSAE 达 $R^2=\mathbf{0.9628},\ L_0=\mathbf{3.638},\ \mathrm{MCC}=\mathbf{0.9660}$，幻觉触发率由 `1.000` 降至 **`0.050`**（降 **`95.0%`**）且干净语音 `1.000` 零损；SARSteer 将良性子空间漂移从 `0.6819/1.0025=` **`0.6802`** 精确归零至 **`0.000000`**。

</details>

</details>

---

## 系统设计 Capstone（CAP-07）

<a id="cap-07"></a>

#### CAP-07 `[T5 · 系统设计大题]`：面向反讽客服质检的防 Audio-Blind 声学推理系统设计

> **回溯主章核心原理**：结合 [第 7 章 §7.3（语音情感理解与副语言感知）](../chapters/07_audio-understanding-reasoning.md#sec-7-3) 与 [§7.4（声学推理与长思维链倒置扩展）](../chapters/07_audio-understanding-reasoning.md#sec-7-4) 完成架构权衡与指标核算。

**业务场景与硬约束**：某商业客服质检平台日处理 `50,000` 通双声道中文投诉录音（单通 `3～15 min`），核心痛点是高危客户常在字面上说出反话（典型如实存测试锚点 [`sarcasm_zh_ironic.wav`](../assets/audio/v2/scenes/sarcasm_zh_ironic.wav) 的“行啊，那你可真棒！”），且坐席背景偶发警报或多人抢话（参考 [`ch07_scene_alarm_plus_voice.wav`](../codes/chapters/ch07/audio/ch07_scene_alarm_plus_voice.wav)）。业务要求：① **商用许可洁净**（排除非商用权重 `L12`，详见 [HB-06 §3.3](../codes/chapters/ch00/research/06_benchmarks_errata_and_licenses.md#sec-3-3) 与 [生态看板 · 许可矩阵](../site/ecosystem.html#tab-license)）；② 反讽漏检率 `< 8%` 且良性正常投诉过拒答漂移为 `0`；③ 支持多跳声学推理并给出精确起止时间戳证据。

**请依次完成以下四项系统设计任务**：

1. **端到端系统架构框图**：手绘或用模块流图画出完整质检链路（覆盖：多帧率听觉前端、说话人 z-norm 校准模块、副语言双粒分支、保序投影器、声学锚定长推理主干、`replay_segment` 回听工具、以及 AudioSAE/SARSteer 干预层），逐段标明张量帧率（`Hz`）、数据实线与红/绿控制反馈线。
2. **反讽防失明与帧率账本**：给出声文融合权重 $\alpha$ 的上限约束（基于式 `7-6` 与实测 $\Delta_a=3.2,\ \Delta_t=4.0$），并说明为何事件计数与时间戳定位端不能全局均值池化、且脉冲检测帧率须满足 $f_r \ge 2/\Delta t_{\mathrm{event}}$。
3. **两项故障注入推演**：
   - **故障 A（前端降频与池化误配）**：上线前有人为了省算力，在编码器后加了全局时间均值池化并将前端压至 `5 Hz`。请定量推演该改动对 `110 ms` 间隔脉冲计数（`E07-06`）、`A→B` 与 `B→A` 时序判别（式 `7-4`）以及 `ch07_scene_alarm_plus_voice.wav` 帧级 IoU 的具体破坏后果，并给出最小修复方案。
   - **故障 B（无锚定长链 + 裸安全转向）**：团队直接放开 `400 token` 无锚定 `<think>` 链，同时在未对良性安全子空间 $\mathbf{Q}_{\mathrm{safe}}$ 做正交消融的情况下叠加安全拒答向量 $\mathbf{v}_{\mathrm{ref}}$，并将 AudioSAE 干预强度误设为 $\gamma = 2.1$。请用式 `(7-7)`、`(7-8)`、`(7-13)` 定量推演音频注意力衰减、倒置扩展跌落与干净语音 WER / 过拒答崩塌，并写出三步闭环修复参数。
4. **线上评测与防刷榜方案**：设计离线回归与上线灰度监测指标（明确为何同时报 WA/UA、Macro-F1、MISHAP-Bench 开放幻觉抽检与反事实遮音验证）。

<details>
<summary>100 分自评 Rubric 与参考架构要点</summary>

| 评分维度 | 满分 | 核心得分细则（逐项自查） |
|---|---:|---|
| **1. 架构完整度与商用合规** | **25 分** | ① 完整串联 `>= 12.5 Hz` 保序音频前端 + 说话人 z-norm + 帧/句双粒副语言支路 + 声学锚定推理主干 + `replay_segment(t1, t2, fps=100)` 回听 + AudioSAE/SARSteer（15 分）；② 明确选用商用洁净组件（如 `MiDashengLM-7B` / `Qwen3-Omni-Captioner` / `Step-Audio-R1` 商用核验路径），主动排除 `AF-Next` 非商用权重 `L12`（10 分）。 |
| **2. 数学约束与帧率账本** | **25 分** | ① 准确套用式 `(7-6)` 得出临界翻转点 $\alpha^* = 3.2/7.2 \approx 0.444$，设定融合权重 $\alpha < 0.40$ 或引入 SECap 去词义互信息惩罚（13 分）；② 准确核算 `110 ms` 脉冲最低帧率 $f_r \ge 2/0.110 \approx 18.2\ \mathrm{Hz}$，给出粗扫 `12.5–25 Hz` + `replay_segment` `100 fps` 局部精扫双级帧率设计（12 分）。 |
| **3. 故障注入 A / B 精准排障** | **30 分** | ① **故障 A**（15 分）：指出全局均值池化使倒序余弦恒为 `1.0`（式 `7-4`）、片段广播让帧级 IoU 跌破 `0.20`、`5 Hz` 使 `5` 次敲击塌陷为 `1–2` 次；给出移除全局池化并恢复保序帧流与 `replay_segment`；② **故障 B**（15 分）：指出 `L=400` 无锚定长链越过拐点 $L^*=44$ 跌至 `50.4%`（`s=500` 音频注意剩 `1.1%`），须用 ATT/MGRD 把全链锚定保底至 `>= 0.78`（准率回升 `81.0%`）；指出 $\gamma=2.1 > 1.8$ 损伤干净语音须回调至 $\gamma \in [1.15, 1.25]$，并对 $\mathbf{v}_{\mathrm{ref}}$ 施加 $(\mathbf{I}-\mathbf{Q}_{\mathrm{safe}}\mathbf{Q}_{\mathrm{safe}}^\top)$ 正交投影清零过拒答漂移。 |
| **4. 评测口径与线上观测闭环** | **20 分** | ① 情感类同报 WA、UA 与 Macro-F1，并加入同句反讽对（`sarcasm_zh_{sincere,ironic}.wav`）专项回归（10 分）；② 引入反事实遮音验证（遮掉音频后仍答对即标记 TSR 捷径）与开放式细则抽检防 MISHAP 幻觉漏网（10 分）。 |

</details>

---

> **本章如果只记住 3 件事 & 下一章阅读导航**
>
> 1. **保序高帧率编码是事件计数与定位的底线**：全局时间均值池化会把 $A \to B$ 与 $B \to A$ 压成完全相同的向量（式 `7-4`），低帧率也会漏掉短促脉冲；生产理解管线须保留 `>= 12.5 Hz` 保序帧序列，并在细粒度时间定位时按需调用高频 `replay_segment` 复听放大。
> 2. **副语言反讽必须压住纯文本先验**：当文字字面极性与声学语调相悖时，过高的文本融合权重 $\alpha$ 会直接翻转语义判定（式 `7-6`）；须配合说话人归一化、双粒度副语言特征与同句反讽对回归，并同报 WA、UA 与 Macro-F1 防止类别不平衡掩盖漏检。
> 3. **长音频思维链须锚定声学证据，且安全转向须正交投影**：无锚定的长 `<think>` 链会不断稀释音频注意力并触发越想越错的逆缩放（式 `7-7`–`7-8`），须配合音频回看锚点维持下界；基于 AudioSAE 或表征转向抑制幻觉时，须把拒绝向量投影到良性子空间正交补（式 `7-13`）并严守干预强度上限，避免误伤正常语音识别。
>
> **下一章阅读导航**：至此，从宽带声景理解、副语言反讽到声学推理与机理转向的“听懂世界”主线已完整闭合。理解之后自然迈向创造——接下来进入 **[第 8 章：音乐生成、音效合成与统一音视频联合生成](../chapters/08_music-sfx-av-generation.md)**，把本章的 CLAP 语义对齐与帧率边界直接化作生成模型的重排器与质量标尺，拆解 DiT 如何合成多轨音乐、空间音效与毫秒锁相音视频。

---
