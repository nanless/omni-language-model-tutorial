# 第 14 章 · 声纹表征、多说话人日志（Diarization）与多人重叠语音转写

🌐 **简体中文** ｜ [English](../chapters_en/14_speaker-verification-diarization-mtasr.md)

> **卷一收官定位与阅读建议**：本章是《卷一 · 声学基础、前端门控、自监督表征、语音识别与多说话人处理》的压轴专章，也是全书**声纹核身与说话人日志（§14.1～§14.2）、鸡尾酒会语音分离与目标说话人提取（§14.3）及音视频唇读抗噪融合（§14.4）**的唯一事实归口。零基础精读耗时 **50～65 分钟**；熟悉端到端 ASR 的工程师可重点细读门禁代价标定、到达序缓存淘汰、静音感知负损与零初始化门控交叉注意力四处推导。
>
> - **代码核与交互联动**：内置两套零 GPU 纯 NumPy 核——[`codes/kernels/g16_speaker_aam_asnorm_eer.py`](../codes/kernels/g16_speaker_aam_asnorm_eer.py)（AAM-Softmax、AS-Norm、EER 与 minDCF 扫描）与 [`codes/kernels/g17_powerset_diar_cpwer_der.py`](../codes/kernels/g17_powerset_diar_cpwer_der.py)（7 类 Powerset 解码、匈牙利匹配 `cpWER / tcpWER` 与 `DER` 三分解），并配 `toy11` 失真听诊微玩具与 [Sim-16 音画同步微模拟器](../assets/readme/lab/sim16_av_lipsync_estop.html?embed=1&tab=sync)。

把单人安静录音转成文字只是听觉感知的第一关。真实会议室里四人交替抢话，客服热线里旁人聊天的声音穿过听筒，车载麦克风淹没在 `0 dB` 嘈杂人声与风噪中。此时单流语音识别常把插话者的数字错安给主讲人，或在用户闭嘴时把背景电视人声转成指令。要守住复杂声场下的感知底线，系统须连闯三关：先回答“**是谁在说**”（声纹核身与多说话人日志），再做到“**只拎出目标人声**”（盲源分离、声纹个性化增强与零声纹视觉引导提取），最后在声学频谱坍塌时借助画面回答“**嘴唇在念什么**”（音视频唇读抗噪融合）。

> **最小操作指标盒（完整口径与评测红线见卷五评测专章）**
>
> - **声纹核身**：`EER ↓` 为虚警率与漏报率相等处的错误率；`minDCF ↓` 与独立验证集锁定阈值的 `actDCF ↓` 按目标先验 $P_{\mathrm{tgt}}$ 对两类错误不对称加权，门禁场景不可用 `EER` 替代 `actDCF`。
> - **多说话人日志与转写**：`DER ↓` 等于漏检、虚警与说话人混淆时长之和除以全体说话人活跃总时长；`cpWER ↓` 忽略时间戳，`tcpWER ↓` 在容差窗 $\Delta$ 外禁止对齐以拦截跨时间幻觉。
> - **分离与视听抗噪**：`SI-SDR ↑` 衡量分离波形相对参考的对数能量比；非目标拒识须单独考核目标静默段残余抑制比（单位 `dB`）与下游 ASR 误触发率；AVSR 须在 `MUSAN` Babble `-5 / 0 / +5 dB` 阶梯噪声下对比融合前后 WER。

### 本章核心符号速查

| 符号 | 含义与工程直觉 | 首次出现 |
|---|---|---|
| $\hat{\mathbf{e}}_i,\ \hat{\mathbf{w}}_j,\ \theta_{i,j},\ s,\ m$ | 单位声纹向量、类原型向量、超球面夹角、尺度半径与加性角度间隔 | §14.1.2 |
| $s_{\mathrm{AS}}(e,t),\ P_{\mathrm{miss}},\ P_{\mathrm{fa}},\ \mathrm{DCF}_{\mathrm{norm}}$ | AS-Norm 对称归一化分、漏报率、虚警率与归一化检测代价 | §14.1.3 |
| $\mathbf{M}_{\mathrm{pow}},\ \hat{\mathbf{y}}_t^{\mathrm{hard}},\ \hat{\mathbf{y}}_t^{\mathrm{soft}}$ | Powerset 二值映射矩阵、硬活动向量与软边缘活动概率 | §14.2.1 |
| $u_t(s),\ m_s,\ \mathrm{DER},\ \mathrm{cpWER},\ \mathrm{tcpWER}$ | AOSC 单人排他纯净分、说话人缓存配额与三大日志转写指标 | §14.2.3 |
| $\boldsymbol{\gamma},\ \boldsymbol{\beta},\ \mathcal{L}_{\mathrm{sil}},\ g_{\mathrm{gate}}$ | FiLM 仿射缩放与偏置、静音感知负损与闭嘴平滑门控增益 | §14.3.2 |
| $\alpha_g,\ \tanh(\alpha_g),\ p_{\mathrm{vis}},\ \Delta\mathrm{SNR}_{\mathrm{eff}}$ | 零初始化门控标量、门控系数、同口型错率下限与等效信噪比增益 | §14.4.1 |

---

<a name="sec-14-1"></a>

## 14.1 声纹表征、AAM-Softmax 与门禁级决策阈值

声纹验证判断预先录入的注册音频 $e$ 与实时测试音频 $t$ 是否出自同一人。与语音识别恰好相反，声纹模型必须抹去文字内容、语速和情绪起伏，把声道几何结构与发声习惯稳定压进低维定长向量中。

<a name="sec-14-1-1"></a>

### 14.1.1 从 `x-vector`、`ECAPA-TDNN` 到 `ReDimNet / ReDimNet2`

早期 **`x-vector`** 确立了“帧级 TDNN 编码 + 均值与标准差统计池化 + 段级嵌入”的三段范式，把变长语音压成定长点，但普通一维卷积过早打散了频率轴局部结构，且等权池化会把静音帧与浊音元音混在一起。**`ECAPA-TDNN`**（`arXiv:2005.07143`）为此引入 `SE-Res2Block` 多尺度感受野、多层特征聚合（MFA）与**通道相关注意力统计池化**——为每个特征通道单独学习帧级注意力权重，使低频通道聚焦稳定元音共振峰、高频通道聚焦个体擦音特征，配合 `WeSpeaker` 工具链（`arXiv:2210.17016`）成为端侧与服务端常青基线。

纯 1D 卷积擅长长距时间汇聚却弱于保留频带拓扑，纯 2D 卷积（如 ResNet）擅长捕捉局部共振峰纹理却受限于时间感受野。**`ReDimNet`**（Yakovlev et al., Interspeech 2024，官仓 `IDRnD/ReDimNet`）及其变长扩展 **`ReDimNet2`**（`arXiv:2603.11841`，MIT，VoxCeleb1-O `0.287% EER`）通过**2D/1D 频时维度交替重塑**打通两路优势。在跨体裁评测中，从影视访谈（`VoxCeleb`，`arXiv:1706.08612`）迁移到歌唱、播客与多场景中文语料（`CN-Celeb`，`arXiv:2012.12468`）时，这种多尺度频时融合表现出比单一 1D 主干更稳的跨信道泛化能力。

> **原论文延伸架构图（站内查阅，不编入印刷 PDF）**：[图 PF-33：ReDimNet 2D/1D 维度交替重塑与多尺度特征汇总架构原图（MIT，源自 IDRnD/ReDimNet）](../figures/papers/tier2/PF-33.png)
*图 PF-33 展示 ReDimNet 双轨拓扑（ID R&D / Yakovlev et al., 2024，MIT）：梅尔谱经 `Stem 2d` 输出三维张量后，上排 `Block 2d` 逐级减半频带同时加倍通道，下排借 `Reshape 2d -> 1d` 展平做时序上下文建模（`Block 1d`）与多尺度加权融合，再借 `Reshape 1d -> 2d` 回喂下一级并最终送入 `Pooling`。*

图 PF-33 最巧妙的几何约束在于维度守恒：设第 $l$ 级 2D 分支输出形状为 $(C_l, F_l, T)$，每下采样一次频率轴即翻倍通道数，从而令展平宽度 $D_{\mathrm{1d}} = F_l \cdot C_l$ 跨全部层级严格恒定：

$$
\begin{aligned}
F_l &= \frac{F_0}{2^{l-1}}, \qquad C_l = 2^{l-1} C_0 \implies F_l \cdot C_l = F_0 C_0 = D_{\mathrm{1d}}, \\
\mathbf{Z}_l^{\mathrm{1d}} &= \mathrm{Reshape}_{2\mathrm{D}\to 1\mathrm{D}}\!\bigl(\mathbf{Z}_l^{\mathrm{2d}}\bigr) \in \mathbb{R}^{D_{\mathrm{1d}} \times T}, \qquad
\tilde{\mathbf{Z}}_l^{\mathrm{1d}} = \mathrm{Block}_{1\mathrm{d}}\!\bigl(\mathbf{Z}_l^{\mathrm{1d}}\bigr) + \sum_{r=0}^{l-1} \lambda_{l,r}\,\tilde{\mathbf{Z}}_r^{\mathrm{1d}}
\end{aligned} \tag{14-1}
$$

其中 $F_0, C_0$ 为初始频带数与通道数，$D_{\mathrm{1d}}$ 为恒定展平维度，$\lambda_{l,r}$ 为跨尺度加权系数。浅层高频率分辨率共振峰与深层全局语义无需额外投影即可直接相加融合。`ReDimNet2` 进一步加入时间池化维度重塑，使同一套权重在 `1 s` 短唤醒与 `10 s` 长会议片段上保持稳定判别力。

> **失效边界**：当有效语音短于 `0.8 s` 或电话编解码截断 `> 3.4 kHz` 频带时，仅靠堆叠 2D/1D 主干难以压缩类内方差，需改用多句聚合或引入自监督前端 `WavLM`（`arXiv:2110.13900`）。

<a name="sec-14-1-2"></a>

### 14.1.2 AAM-Softmax（ArcFace）超球面安全带与训练-推理双阶段分离

普通分类 Softmax 只要求同类样本落在超平面正确一侧，导致样本松散贴边；面对推理期从未见过的陌生注册用户，不同说话人云团便会交错。**AAM-Softmax（`ArcFace`，`arXiv:1801.07698`）**将声纹向量 $\mathbf{e}_i$ 与类原型 $\mathbf{w}_j$ 均做 $L_2$ 归一化锁在单位超球面上，对真实类夹角 $\theta_{i,y_i}$ 强加角度间隔 $m > 0$（常用 `0.2 rad` $\approx 11.5^\circ$）并乘以半径 $s \in [16, 32]$，同时在 $\theta + m > \pi$ 区间启用单调线性尾保护防止梯度反转：

$$
\begin{aligned}
\theta_{i,j} &= \arccos\!\bigl(\mathrm{clip}(\hat{\mathbf{w}}_j^\top \hat{\mathbf{e}}_i,\,-1+\epsilon,\,1-\epsilon)\bigr), \\
\phi(\theta) &= \begin{cases}
\cos(\theta + m), & \text{if } \cos\theta \ge \cos(\pi - m), \\
\cos\theta - m\sin(\pi - m), & \text{otherwise},
\end{cases} \\
\mathcal{L}_{\mathrm{AAM}} &= -\frac{1}{N}\sum_{i=1}^{N} \ln \frac{\exp\!\bigl(s\,\phi(\theta_{i,y_i})\bigr)}{\exp\!\bigl(s\,\phi(\theta_{i,y_i})\bigr) + \sum_{j \ne y_i} \exp\!\bigl(s\cos\theta_{i,j}\bigr)}
\end{aligned} \tag{14-2}
$$

其中 $N$ 为样本数，$\hat{\mathbf{e}}_i, \hat{\mathbf{w}}_j$ 为单位向量，$s$ 为超球面半径，$m$ 为加性角度惩罚。当 $m=0$ 时退化为普通余弦 Softmax；即使 $\theta \to 0$，样本仍承受 $\cos m < 1$ 的残余拉力，持续收紧类内簇。

![图 9-SVG-0：AAM-Softmax 二维单位圆角度安全带对比——普通 Softmax 零余量与加性角度惩罚 +m 压紧同类簇](../figures/svg/svg_ch04_aam_softmax_hypersphere.svg)

*图 9-SVG-0 直观展示角度惩罚 $+m$ 如何在单位圆上硬挤出安全带，迫使本人多条录音收敛进窄扇区。*

用二维单位圆手算核验惩罚梯度（与 [`codes/kernels/g16_speaker_aam_asnorm_eer.py`](../codes/kernels/g16_speaker_aam_asnorm_eer.py) 一致）：设两类正交原型 $\hat{\mathbf{w}}_0=[1,0]^\top, \hat{\mathbf{w}}_1=[0,1]^\top$，$s=16.0, m=0.2\ \mathrm{rad}$。样本 0 属类 0（偏角 $30^\circ$），样本 1 属类 1（偏角 $15^\circ$）：

| 计算步骤（$s=16.0$） | 样本 0（类 0，夹角 $30^\circ$） | 样本 1（类 1，夹角 $15^\circ$） | 批次平均损失 |
|---|---:|---:|---:|
| **无间隔余弦分** $(\cos\theta_{i,y_i},\ \cos\theta_{i,\bar{y}_i})$ | `(0.8660, 0.5000)` | `(0.9659, 0.2588)` | — |
| **无间隔 logits 差** $s(\cos\theta_{i,y_i}-\cos\theta_{i,\bar{y}_i})$ | `+5.8564` | `+11.3137` | **`0.00143`** |
| **加 $m=0.2\ \mathrm{rad}$ 后真实类余弦** | `0.7494` | `0.8953` | — |
| **AAM logits 差** $s(\phi(\theta_{i,y_i})-\cos\theta_{i,\bar{y}_i})$ | **`+3.9908`** | **`+10.1829`** | **`0.00918`**（跃升 **`6.4×`**） |

无间隔时偏角达 $30^\circ$ 的样本 0 损失已近零，梯度几乎停滞；施加 `0.2 rad` 惩罚后平均损失跃升 `6.4×`，重新激活向原型收缩的拉力。落地时须严格区分两阶段：**训练期**在 `VoxCeleb2`（`arXiv:1806.05622`）或 `CN-Celeb`（`arXiv:1911.01799`）上保留超球面分类头 $\mathbf{W}$ 雕刻空间；**推理期**面对开放集新用户，直接丢弃分类头 $\mathbf{W}$，仅取单位嵌入 $\hat{\mathbf{e}}$ 计算余弦分，再经队列归一化与独立验证集 `dev` 标定阈值。

<a name="sec-14-1-3"></a>

### 14.1.3 AS-Norm 对称归一化、EER 陷阱与门禁级 `minDCF / actDCF` 标定

跨麦克风与跨说话人场景存在“绵羊与山羊”基线漂移：部分浑厚音色与任意冒充者的余弦分都偏高，而强混响下的本人余弦分偏低，直接卡全局裸阈值会顾此失彼。**自适应对称归一化（AS-Norm）**离线维护一组多样背景冒充队列（Cohort），推理时分别取注册端与测试端与队列最相近的 **Top-$K$** 难负例均值与标准差，对双端 z-score 取平均：

$$
z_e = \frac{s_{\mathrm{raw}}(e, t) - \mu_e}{\sigma_e}, \qquad
z_t = \frac{s_{\mathrm{raw}}(e, t) - \mu_t}{\sigma_t}, \qquad
s_{\mathrm{AS}}(e, t) = \frac{1}{2}\bigl(z_e + z_t\bigr) \tag{14-3}
$$

其中 $s_{\mathrm{raw}}(e, t) = \hat{\mathbf{e}}_e^\top \hat{\mathbf{e}}_t$ 为原始余弦分，$(\mu_e, \sigma_e)$ 与 $(\mu_t, \sigma_t)$ 为两端 Top-$K$ 队列总体均值和标准差。为何要同时对两端做对称归一化？早期单边方案（仅在注册端做的 `Z-Norm` 或仅在测试端做的 `T-Norm`）只抵消了一侧信道偏移：当用户用安静手机注册、却在嘈杂免提车载麦克风下验证时，单边归一化无法拉平测试端剧烈收窄的分数方差。`AS-Norm` 取双端 z-score 均值，把注册端说话人固有偏置与测试端实时环境信道偏移一并拉回同一标尺，且只取 Top-$K$ 难负例避免无关异性队列稀释局部边界。

手算核验（同步 `g16` 核）：取 $s_{\mathrm{raw}} = 0.80, K = 2$，注册队列排序 `[-0.20, -0.10, 0.00, 0.40]` 的 Top-2 为 `[0.00, 0.40]`（$\mu_e=0.20, \sigma_e=0.20 \Rightarrow z_e=3.0$）；测试队列 `[-0.10, 0.10, 0.30, 0.50]` 的 Top-2 为 `[0.30, 0.50]`（$\mu_t=0.40, \sigma_t=0.10 \Rightarrow z_t=4.0$），对称均值精确得 $s_{\mathrm{AS}} = \mathbf{3.5}$。注册端 $(\mu_e, \sigma_e)$ 可在开户时一次离线缓存，线上不增加额外检索开销。

决策阈值 $\eta$（得分 $\ge \eta$ 放行）的代价取决于目标先验 $P_{\mathrm{tgt}}$、漏报代价 $C_{\mathrm{miss}}$ 与误放行代价 $C_{\mathrm{fa}}$。NIST 归一化检测代价 $\mathrm{DCF}_{\mathrm{norm}}$ 以“盲目全拒或全放”的最优默认代价 $C_{\mathrm{def}} = \min(C_{\mathrm{miss}} P_{\mathrm{tgt}}, C_{\mathrm{fa}}(1 - P_{\mathrm{tgt}}))$ 为基准：

$$
\begin{aligned}
P_{\mathrm{miss}}(\eta) &= \frac{\lvert\{s \in \mathcal{S}_{\mathrm{tgt}} : s < \eta\}\rvert}{\lvert\mathcal{S}_{\mathrm{tgt}}\rvert}, \qquad
P_{\mathrm{fa}}(\eta) = \frac{\lvert\{s \in \mathcal{S}_{\mathrm{non}} : s \ge \eta\}\rvert}{\lvert\mathcal{S}_{\mathrm{non}}\rvert}, \\
\mathrm{DCF}_{\mathrm{norm}}(\eta) &= \frac{C_{\mathrm{miss}}\, P_{\mathrm{tgt}}\, P_{\mathrm{miss}}(\eta) + C_{\mathrm{fa}}\,(1 - P_{\mathrm{tgt}})\, P_{\mathrm{fa}}(\eta)}{\min\!\bigl(C_{\mathrm{miss}} P_{\mathrm{tgt}},\; C_{\mathrm{fa}}(1 - P_{\mathrm{tgt}})\bigr)}, \qquad
\mathrm{minDCF} = \min_{\eta}\,\mathrm{DCF}_{\mathrm{norm}}(\eta)
\end{aligned} \tag{14-4}
$$

式中 $\mathrm{DCF}_{\mathrm{norm}} \ge 1.0$ 意味着该阈值还不如彻底关闭声纹核身、一律拒绝所有人。用 4 条本人得分 `[0.4, 0.6, 0.8, 0.9]` 对 4 条冒充得分 `[0.1, 0.2, 0.3, 0.5]` 全扫描验证为何拿 `EER` 上线门禁会酿成事故：设 $C_{\mathrm{miss}} = C_{\mathrm{fa}} = 1.0$ 且 $P_{\mathrm{tgt}} = 0.2$，此时冒充先验为本人的 4 倍，基准 $C_{\mathrm{def}} = 0.2$，归一化公式化简为 $\mathrm{DCF}_{\mathrm{norm}} = P_{\mathrm{miss}} + 4 P_{\mathrm{fa}}$：

| 候选阈值 $\eta$ | 漏报率 $P_{\mathrm{miss}}$ | 虚警率 $P_{\mathrm{fa}}$ | $\mathrm{DCF}_{\mathrm{norm}} = P_{\mathrm{miss}} + 4 P_{\mathrm{fa}}$ | 工程诊断 |
|---:|---:|---:|---:|---|
| `0.35` | `0.00` (`0/4`) | `0.25` (`1/4`) | `1.00` | 与盲目全拒绝打平 |
| **`0.45`（`EER` 点）** | **`0.25`** (`1/4`) | **`0.25`** (`1/4`) | **`1.25`**（劣于全拒绝！） | **`EER=25%` 处误放行代价失控** |
| **`0.55`（`minDCF` 点）** | **`0.25`** (`1/4`) | **`0.00`** (`0/4`) | **`0.25`**（最优谷底） | 抬阈 `0.10` 清零冒充，代价降 `5×` |
| `0.70` | `0.50` (`2/4`) | `0.00` (`0/4`) | `0.50` | 本人拒真翻倍 |
| `1.90`（全拒绝） | `1.00` (`4/4`) | `0.00` (`0/4`) | `1.00` | 默认基线 |

在真实电话银行防欺诈（$P_{\mathrm{tgt}} = 0.01$，虚警权重放大 `99×`）中，沿用 `EER` 阈值会引发灾难性误放行。上线验收还必须区分 **`minDCF`**（事后扫描测试集下界）与 **`actDCF`**（在独立同域 `dev` 集锁死阈值 $\eta_{\mathrm{dev}}$ 后冻结评估盲测集）：标准工业标定流程会在 `dev` 集上用逻辑回归将 `AS-Norm` 分数仿射映射为校准对数似然比 $\mathrm{LLR} = a\,s_{\mathrm{AS}} + b$，再代入理论贝叶斯最优阈值 $\eta_{\mathrm{Bayes}} = -\ln\frac{C_{\mathrm{miss}} P_{\mathrm{tgt}}}{C_{\mathrm{fa}}(1-P_{\mathrm{tgt}})}$ 直接决策。若麦克风变更导致分数整体偏移，`minDCF` 纹丝不动而 `actDCF` 立刻飙升。另须注意，声纹核身仅回答“声音是否像本人”，面对录音回放与语音克隆攻击时，必须与卷四介绍的活体反欺骗检测串联布防。运行 `.venv/bin/python codes/kernels/g16_speaker_aam_asnorm_eer.py` 可完整复现上述三组数值。

---

<a name="sec-14-2"></a>

## 14.2 多说话人日志：Powerset、DiariZen、Sortformer 与 `cpWER / DER`

把麦克风放上会议桌录下一小时自由讨论时，系统事先既不知道人数也没有注册声纹，必须自动切出“谁在何时发言”——这就是**说话人日志（Speaker Diarization）**。

<a name="sec-14-2-1"></a>

### 14.2.1 传统聚类重叠地板与 `Powerset` 7 类互斥编码

模块式“VAD + 滑窗声纹 + 聚类”每帧至多指派 1 人，在双人抢话区间必然漏掉另一人：双人各讲 60 帧且重叠 20 帧（分母活跃总时长 120 帧）时，哪怕非重叠全对仍锁死在 `20 / 120 = 16.7%` 漏检地板。端到端 **`EEND`**（`arXiv:1909.05952`、`1909.06247`）借多标签 Sigmoid 与置换不变训练（PIT）原生支持重叠，但需精调各通道阈值且缺少并发人数硬约束。

**`Powerset` 互斥幂集编码**（Plaquet & Bredin, Interspeech 2023，落地于 `pyannote.audio` `arXiv:1911.01255` 与 `DiariZen`）指出：在 `5～10 s` 局部窗内，出场人数一般 $S \le 3$ 且同瞬开口人数 $K \le 2$。所有合法组合构成 $C = \sum_{k=0}^{2}\binom{3}{k} = \mathbf{7}$ 个互斥类，直接转为单标签 Softmax 分类：

| 幂集类 $c$ | 活跃说话人集合 | 映射行 $\mathbf{M}_{\mathrm{pow}}[c, :]$ | 帧状态类别 | 是否提取声纹（纯净掩码） |
|---:|---|---|---|---:|
| `0` | $\varnothing$（静音） | `[0, 0, 0]` | 静音 / 纯噪声 | 否 |
| **`1`** | `{0}`（仅 spk-0） | `[1, 0, 0]` | **纯净单人帧** | **是（提取 spk-0）** |
| **`2`** | `{1}`（仅 spk-1） | `[0, 1, 0]` | **纯净单人帧** | **是（提取 spk-1）** |
| **`3`** | `{2}`（仅 spk-2） | `[0, 0, 1]` | **纯净单人帧** | **是（提取 spk-2）** |
| `4` | `{0, 1}`（双人重叠） | `[1, 1, 0]` | 双人重叠帧 | 否（防混叠污染） |
| `5` | `{0, 2}`（双人重叠） | `[1, 0, 1]` | 双人重叠帧 | 否（防混叠污染） |
| `6` | `{1, 2}`（双人重叠） | `[0, 1, 1]` | 双人重叠帧 | 否（防混叠污染） |

推理期经 `argmax` 免阈值硬回推，乘以二值矩阵 $\mathbf{M}_{\mathrm{pow}} \in \{0,1\}^{7\times 3}$ 则得软边缘概率；最关键的是用 `c* ∈ {1, 2, 3}` 生成**纯净单人帧掩码** $m_t^{\mathrm{pure}}$，将重叠混叠帧挡在声纹池化之外：

$$
\begin{aligned}
c_t^* &= \arg\max_{c \in \{0,\dots,6\}} p_t(c), \qquad
\hat{\mathbf{y}}_t^{\mathrm{hard}} = \mathbf{M}_{\mathrm{pow}}[c_t^*, :] \in \{0, 1\}^{3}, \\
\hat{\mathbf{y}}_t^{\mathrm{soft}} &= \mathbf{p}_t^\top \mathbf{M}_{\mathrm{pow}} \in [0, 1]^{3}, \qquad
m_t^{\mathrm{pure}} = \mathbb{I}\!\bigl[c_t^* \in \{1, 2, 3\}\bigr]
\end{aligned} \tag{14-5}
$$

其中 $\mathbf{p}_t \in \Delta^6$ 为 7 类概率，$\hat{\mathbf{y}}_t^{\mathrm{hard}}, \hat{\mathbf{y}}_t^{\mathrm{soft}}$ 为硬、软说话人活跃向量。同步 `g17` 核 4 帧手算：第 2 帧重叠概率 `[0.01, 0.08, 0.07, 0.02, 0.76, 0.04, 0.02]` 中，spk-0 占 `{1,4,5}` 和为 `0.88`，spk-1 占 `{2,4,6}` 和为 `0.85`，spk-2 占 `{3,5,6}` 和为 `0.08`；4 帧纯净单人掩码精确输出 `[False, True, False, True]`，自动剔除重叠帧以免生成“幽灵声纹”破坏聚类。

工程中还需注意滑窗边界效应：局部 Powerset 模型通常以 `5～10 s` 窗长、约 `1 s` 步长扫过整段长录音。同一帧会被连续数个滑窗覆盖，因此前端在送入后端全局聚类前，会先在相邻窗重叠区按最大相关性对齐局部说话人槽位，再用软边缘概率 $\hat{\mathbf{y}}_t^{\mathrm{soft}}$ 加权平均以抚平窗边缘截断抖动；而在最终抽取局部声纹向量时，仍严格只保留跨窗一致判定为 `c* ∈ {1, 2, 3}` 的高置信纯净单人帧。

![图 106：多人重叠语音识别与日志三大范式——PIT 置换不变、SOT 串行输出与 Sortformer/Powerset 到达排序对比](../figures/fig106_concept_sot_pit_diarization.png)

*图 106 对照 4 秒双人插话场景下的 PIT（枚举置换锁通道）、SOT（按起音展平直通 LLM）与 Powerset / Sortformer（互斥幂集刻画重叠或到达序锁身份）三种解法。*

<a name="sec-14-2-2"></a>

### 14.2.2 `DiariZen` 四步闭环：WavLM `s80` 剪枝蒸馏、纯净声纹与 VBx 全局聚类

局部窗互相独立且最多容纳 3 人，跨分钟会议还需全局拼合。**`DiariZen`**（Han, Landini 等，BUT，`arXiv:2409.09408`）以四步闭环在 `AMI`、`DIHARD III`（`arXiv:2012.01477`）与 `AISHELL-4`（`arXiv:2104.03603`）等基准上确立了开源高精度标杆：

1. **WavLM 25 层加权聚合**：对重叠去噪预训练的 `WavLM Large` 全部 25 层输出施加 Softmax 归一化可学习权重 $v_m$，兼取浅层音色与深层话轮上下文，接轻量 Conformer 输出 7 类 Powerset 概率；
2. **`s80` 一阶泰勒 80% 结构化剪枝与 KL 蒸馏**：按一阶泰勒重要性指标 $\mathcal{I}(\theta_g)$ 联合剪除注意力头与前馈通道至 80% 稀疏度（仅留约 20% 核心参数），并以完整教师的隐层表征与 7 类输出分布做逐帧 KL 蒸馏，大幅压降推理显存与延时：

$$
\mathbf{H}_{\mathrm{agg}} = \sum_{m=0}^{24} \frac{\exp(v_m)}{\sum_{r=0}^{24} \exp(v_r)}\,\mathbf{H}^{(m)}, \qquad
\mathcal{I}(\theta_g) = \left\lvert \theta_g \cdot \frac{\partial \mathcal{L}_{\mathrm{task}}}{\partial \theta_g} \right\rvert \tag{14-6}
$$

其中 $\mathbf{H}^{(m)}$ 为 WavLM 第 $m$ 层帧特征，$v_m$ 为层权重参数，$\mathcal{I}(\theta_g)$ 为第 $g$ 组结构参数的一阶泰勒剪枝打分。

3. **纯净单人帧提取局部声纹**：严格启用式 `(9-5)` 的 `c* ∈ {1, 2, 3}` 掩码，仅在无重叠单人帧上调用 `WeSpeaker / ReDimNet2` 提取纯净声纹；
4. **AHC 初聚与 VBx 变分贝叶斯 HMM 全局重聚**：由 AHC 给出初始簇划分，再由 VBx（Landini et al., CSL 2022）在变分贝叶斯隐马尔可夫模型上跨全篇合并同一说话人并突破局部 3 人上限。VBx 的行为由三个清晰物理超参主导：声学缩放因子 $F_A$ 控制观测量权重、说话人正则因子 $F_B$ 惩罚多余幽灵说话人簇、状态自转移概率 $P_{\mathrm{loop}}$ 利用话轮连续性先验抑制零星抖动；最终把重叠帧按所属局部说话人映射回全局 ID，导出 10 列 NIST **`RTTM`**。

直接核查仓库真实标本 [`04_nist_diarization.rttm`](../assets/annotations/specimens/04_nist_diarization.rttm) 与 [`18_sot_sc_vs_rttm.txt`](../assets/annotations/specimens/18_sot_sc_vs_rttm.txt) 中 `AMI_EN2002a` 前三行：

```text
# 列序: Type | File_ID | Chnl | Tbeg(s) | Tdur(s) | Ortho | Stype | Spk_Name | Conf | Slat
SPEAKER AMI_EN2002a 1 354.750 2.380 <NA> <NA> SPK_A <NA> <NA>
SPEAKER AMI_EN2002a 1 356.800 2.650 <NA> <NA> SPK_B <NA> <NA>
SPEAKER AMI_EN2002a 1 357.400 3.450 <NA> <NA> SPK_A <NA> <NA>
```

第 1 行 `SPK_A` 覆盖 `[354.750, 357.130] s`，第 2 行 `SPK_B` 于 `356.800 s` 提前插话，形成 `330 ms` 首次重叠；随后 `SPK_A` 在 `357.400 s` 接话修正预算，与 `SPK_B`（至 `359.450 s`）形成 `2,050 ms` 二次重叠。

对比标本中的 **串行输出训练（SOT，`arXiv:2003.12687`）**及其说话人感知扩展 `SA-SOT`（`arXiv:2403.02010`）：SOT 按起音时刻将三段话展平为单条文本并用 `<sc>` 隔开，省去多通道结构却丢失毫秒级起止时间；而无 `<sc>` 的朴素单流 ASR 会吞掉较弱一侧，把 `SPK_B` 的 `thirty thousand` 错安到 `SPK_A` 头上反转会议决策。引用 `DiariZen` 请直接锚定原始论文 `arXiv:2409.09408` 与 BUT 官方仓（不引用非官方个人教程仓），并注意其部分 2026 预训练权重采用 `CC-BY-NC-4.0`，商业部署宜核对四层许可或转向下一节的 `Streaming Sortformer v2/v2.1` 或 `pyannote 3.1`。

<a name="sec-14-2-3"></a>

### 14.2.3 `Streaming Sortformer`：到达序与 AOSC 恒定显存缓存淘汰

离线 VBx 需等整场录音结束，在线流式日志要求每到 1 秒音频立即给出稳定 ID 且长跑不涨显存。NVIDIA **`Sortformer`**（`arXiv:2409.06656`）与 **`Streaming Sortformer`**（`arXiv:2507.18446`）用**到达时间排序**固定说话人槽位 `spk-0..spk-3`（按首次开口先后编号），并以混合目标函数 **`0.5 PIL + 0.5 ATS`** 联合监督，彻底消除传统滑窗跨窗换轨：

$$
\mathcal{L}_{\mathrm{Sortformer}} = 0.5\,\underbrace{\min_{\pi \in \mathfrak{S}_{S_{\max}}} \mathrm{BCE}\!\bigl(\hat{\mathbf{Y}},\, \mathbf{Y}_{\pi}\bigr)}_{\text{PIL (Permutation-Invariant)}} + 0.5\,\underbrace{\mathrm{BCE}\!\bigl(\hat{\mathbf{Y}},\, \mathbf{Y}_{\mathrm{arr}}\bigr)}_{\text{ATS (Arrival-Time Sorted)}} \tag{14-7}
$$

其中 $\hat{\mathbf{Y}} \in [0,1]^{T \times S_{\max}}$ 为逐帧预测活跃概率矩阵，$\mathbf{Y}_{\pi}$ 为经排列 $\pi$ 重排后的真值标签，$\mathbf{Y}_{\mathrm{arr}}$ 为严格按首次起音时刻排列的确定性真值矩阵。为何不单独只用 `ATS`？在训练初期模型尚未学会追踪跨句音色，强行用单一固定顺序 `ATS` 会让前几轮梯度剧烈震荡；加入 `0.5` 权重的 `PIL` 帮助编码器快速把各人声音分簇成形，而 `0.5` 权重的 `ATS` 则持续把输出槽位拧回确定性的“先来后到”顺序，两者协同兼得快速收敛与流式顺序稳定性。

> **原论文延伸架构图（站内查阅，不编入印刷 PDF）**：[图 PF-02：Streaming Sortformer 的 AOSC 到达序缓存、FIFO 队列与流式输入缓冲三段架构原图（CC BY 4.0，源自 arXiv:2507.18446 Fig. 1）](../figures/papers/tier2/PF-02.png)
*图 PF-02 展示三段式定长上下文拼接（Medennikov et al., 2025，`arXiv:2507.18446` Fig. 1，CC BY 4.0）：右侧 `Input Buffer`（`1.04 s`）接最新块，中间 `FIFO Queue`（`15 s`）存近期完整帧，溢出帧经 `FIFO Queue Pop, AOSC Insert` 按到达序槽位 `spk-0..spk-3` 压入左侧 `15 s` AOSC 缓存。*

为将自注意力显存锁死在 $O(1)$ 常数级（总上下文恒定为 `31.04 s`），当 `FIFO` 溢出帧写入 `AOSC` 触发超限时，系统按每帧 $t$ 对说话人 $s$ 的**单人排他纯净分 $u_t(s)$**（仅说话人 $s$ 活跃且其余全静默的联合对数概率）执行 Top-$m_s$ 配额剪枝：

$$
\begin{aligned}
u_t(s) &= \ln p_{t,s} + \sum_{r \ne s} \ln(1 - p_{t,r})
        = \ln\frac{p_{t,s}}{1 - p_{t,s}} + \sum_{r=0}^{S_{\max}-1} \ln(1 - p_{t,r}), \\
\mathcal{C}_s^{\mathrm{new}} &= \mathrm{TopK}_{m_s}\!\bigl(\{t \in \mathcal{C}_s \cup \mathcal{F}_{\mathrm{pop}}\},\; \text{key}=u_t(s)\bigr), \qquad
\sum_{s=0}^{S_{\max}-1} m_s \le M_{\mathrm{cache}}
\end{aligned} \tag{14-8}
$$

其中 $S_{\max} = 4$ 为最大槽位数，$\mathcal{F}_{\mathrm{pop}}$ 为 FIFO 弹出帧集，$m_s$ 为各说话人配额，$M_{\mathrm{cache}}$ 为缓存总帧上限。我们用两帧真实数值手算一次 $u_t(0)$ 即可看清其筛选锐度：若帧 A 为纯净独白 `[0.92, 0.02, 0.01, 0.01]`，则 $u_A(0) = \ln 0.92 + \ln 0.98 + 2\ln 0.99 \approx \mathbf{-0.124}$；若帧 B 虽同样对 `spk-0` 给出 `0.92` 高分，却与 `spk-1` 重叠 `[0.92, 0.88, 0.01, 0.01]`，则 $\ln(1 - 0.88) = \ln 0.12 \approx -2.120$ 瞬间把纯净分拉垮至 $u_B(0) \approx \mathbf{-2.224}$。单单一个并发说话人就扣掉 `2.10` 个对数单位，确保重叠污染帧在 Top-$m_s$ 竞争中立刻被淘汰出局。

淘汰重叠与静音帧后，各槽位按 `spk-0..spk-3` 严格重排（并在相邻说话人槽位间插入少量静音间隔帧，避免自注意力把不同人的首尾误拼成连续话轮）。即使 `spk-0` 沉默半小时后再次开口，缓存左端仍完整保留其历史最纯净声学锚点，确保在线 ID 始终锁定在槽位 `0`。需牢记其**4 人硬边界**：超过 4 位并发参会者时须切回 Powerset + VBx 或多槽位扩展架构。

<a name="sec-14-2-4"></a>

### 14.2.4 多说话人评测铁三角：`cpWER`、`tcpWER` 与 `DER` 精确三分解

![图 9-SVG-1：说话人智能全栈架构全景——声纹核身、Powerset/Sortformer 日志与鸡尾酒会目标说话人提取](../figures/svg/svg_v3_v1_11_speaker_stack_tse.svg)

*图 9-SVG-1 串联 §14.1～§14.3 三层栈：左侧声纹核身建立身份坐标，中路分叉离线聚类（`DiariZen` + `VBx`）与在线 $O(1)$ 流式（`Streaming Sortformer`），右侧衔接目标提取并由 `DER / tcpWER` 闭环审计。*

`MeetEval`（`arXiv:2307.11394`）定义的 `cpWER / tcpWER` 与 NIST `DER` 均借 $O(S_{\max}^3)$ 匈牙利算法求解最优说话人一一对应 $\pi^*$（人数不等时以空流补齐至 $S_{\max}$）：

$$
\begin{aligned}
\mathrm{cpWER} &= \frac{\min_{\pi} \sum_{r=1}^{S_{\max}} \mathrm{ED}\!\bigl(R_r,\, H_{\pi(r)}\bigr)}{\sum_{r} \lvert R_r\rvert}, \qquad
\mathrm{tcpWER}(\Delta) = \frac{\min_{\pi} \sum_{r=1}^{S_{\max}} \mathrm{ED}_{\Delta}\!\bigl(R_r,\, H_{\pi(r)}\bigr)}{\sum_{r} \lvert R_r\rvert}, \\
\mathrm{DER} &= \frac{\mathrm{MS} + \mathrm{FA} + \mathrm{SC}}{T_{\mathrm{ref}}}, \quad
\begin{cases}
\mathrm{MS} = \sum_t w_t \max(0,\, N_{\mathrm{ref},t} - N_{\mathrm{hyp},t}), \\
\mathrm{FA} = \sum_t w_t \max(0,\, N_{\mathrm{hyp},t} - N_{\mathrm{ref},t}), \\
\mathrm{SC} = \sum_t w_t \bigl(\min(N_{\mathrm{ref},t}, N_{\mathrm{hyp},t}) - N_{\mathrm{corr},t}\bigr), \\
T_{\mathrm{ref}} = \sum_t w_t N_{\mathrm{ref},t}
\end{cases}
\end{aligned} \tag{14-9}
$$

其中 $\mathrm{ED}_{\Delta}$ 仅在参考区间 $[r_s, r_e]$ 与预测区间 $[h_s, h_e]$ 满足 $\max(r_s, h_s) \le \min(r_e, h_e) + \Delta$ 时允许对齐或替换，超窗拆为 1 删加 1 插；$w_t$ 为帧长，$N_{\mathrm{ref},t}, N_{\mathrm{hyp},t}, N_{\mathrm{corr},t}$ 分别为参考、预测与正确匹配人数。用三组纯整数算例（同步 [`g17_powerset_diar_cpwer_der.py`](../codes/kernels/g17_powerset_diar_cpwer_der.py)）验证关键陷阱：

1. **2 人标签反转 `cpWER = 25%`**：Ref `{A: ["hello","world"], B: ["good","morning"]}` 对 Hyp `{spk0: ["good","evening"], spk1: ["hello","world"]}`，匈牙利匹配 `A <-> spk1`（0 错）与 `B <-> spk0`（1 错），得 `1 / 4 = 25%`。
2. **时间严格递增的跨时间幻觉陷阱**：Ref `{A: [("yes", 1.0 s), ("ok", 10.0 s)]}` 对 Hyp `{spk0: [("yes", 1.2 s), ("ok", 25.0 s)]}`。两序列时间戳均严格递增，但 `"ok"` 漂移 `15 s`：`cpWER` 忽略时间虚报 **`0.0`**，而 $\Delta = 5.0\ \mathrm{s}$ 的 `tcpWER` 禁止对齐，记 1 删 + 1 插得 **`2 / 2 = 1.0 (100%)`**。
3. **4 段 1 s 含 1 s 重叠 `DER = 75%`**：如下表所示，重叠 1 s 段分母 $T_{\mathrm{ref}}$ 必须按人数计 **`2 s`**，静音虚警段分母计 `0 s`（故虚警过高时 `DER` 可超 `100%`）：

| 时间段（每段 $1\ \mathrm{s}$） | 参考活跃 | 预测活跃 | $N_{\mathrm{ref}}$ | $N_{\mathrm{hyp}}$ | $N_{\mathrm{corr}}$ | `MS / FA / SC` 归因 |
|---|---|---|---:|---:|---:|---|
| 第 0 段 `[0, 1) s` | `{A}` | `{A}` | `1` | `1` | `1` | `0 / 0 / 0`（命中） |
| **第 1 段 `[1, 2) s`（重叠）** | **`{A, B}`** | `{A}` | **`2`** | `1` | `1` | **`MS = 1 s`**（分母计 2 s！） |
| 第 2 段 `[2, 3) s` | `{B}` | `{A}` | `1` | `1` | `0` | **`SC = 1 s`**（说话人混淆） |
| 第 3 段 `[3, 4) s` | `{}` | `{B}` | `0` | `1` | `0` | **`FA = 1 s`**（静音虚警） |
| **合计** | — | — | **$T_{\mathrm{ref}} = 4\ \mathrm{s}$** | `4 s` | `2 s` | $\mathrm{DER} = (1+1+1)/4 = \mathbf{75\%}$ |

跨基准对比（`CHiME-8 DASR` `arXiv:2407.16447`、`NOTSOFAR-1` `arXiv:2401.08887`、`SpeakerLM` `arXiv:2508.06372`）须统一声明重叠是否计入与 `collar` 取值。运行 `.venv/bin/python codes/kernels/g17_powerset_diar_cpwer_der.py` 可复现全部四组输出；另可按共享增益 `0.996`（调低音量）试听双人抢话素材：男声 [`ch05_speaker_a_ref.wav`](../codes/chapters/ch05/audio/ch05_speaker_a_ref.wav)、女声 [`ch05_speaker_b_ref.wav`](../codes/chapters/ch05/audio/ch05_speaker_b_ref.wav)、混叠 [`ch05_overlap_two_talkers.wav`](../codes/chapters/ch05/audio/ch05_overlap_two_talkers.wav) 与双声道 [`duplex_bargein_yield_stereo.wav`](../assets/audio/v2/scenes/duplex_bargein_yield_stereo.wav)。

---

<a name="sec-14-3"></a>

## 14.3 鸡尾酒会语音分离与目标说话人提取

交互终端往往需要与会议纪要相反的动作：**只把正在对话的目标说话人从鸡尾酒会喧闹中单独拎出，将旁人聊天与电视声彻底压零**。该领域形成了盲源分离（BSS）、纯音频注册声纹个性化增强（PSE）与零声纹视觉引导提取（AV-TSE）三套主力技术栈。

<a name="sec-14-3-1"></a>

### 14.3.1 盲源分离双标杆：`MossFormer2` 与 `TF-GridNet`

单通道盲源分离从混音 $\mathbf{x} = \sum_{c=1}^{C}\mathbf{s}_c + \mathbf{n}$ 无先验重建 $C$ 条独立波形，核心波形指标为**尺度不变信噪比（`SI-SDR`）**：

$$
\mathbf{s}_{\mathrm{target}} = \frac{\langle \hat{\mathbf{s}}, \mathbf{s}\rangle}{\lVert \mathbf{s} \rVert_2^2}\,\mathbf{s}, \qquad
\mathbf{e}_{\mathrm{noise}} = \hat{\mathbf{s}} - \mathbf{s}_{\mathrm{target}}, \qquad
\mathrm{SI\text{-}SDR}(\hat{\mathbf{s}}, \mathbf{s}) = 10\log_{10}\frac{\lVert \mathbf{s}_{\mathrm{target}} \rVert_2^2}{\lVert \mathbf{e}_{\mathrm{noise}} \rVert_2^2} \tag{14-10}
$$

其中 $\mathbf{s}_{\mathrm{target}}$ 是参考真值沿预测方向的最优投影，$\mathbf{e}_{\mathrm{noise}}$ 是残余干扰与失真。用 2 点向量做一笔 10 秒心算，即可看懂为何 `SI-SDR` 尺度不变却怕相位偏折：设参考真值 $\mathbf{s} = [3, 4]$（$\lVert \mathbf{s}\rVert_2^2 = 25$），若预测波形仅放大两倍为 $\hat{\mathbf{s}}_1 = [6, 8]$，则 $\mathbf{s}_{\mathrm{target}} = [6, 8]$、$\mathbf{e}_{\mathrm{noise}} = [0, 0]$，得 `SI-SDR = +∞ dB`，完全不受音量缩放影响。

但若预测波形混入少量垂直于真值的正交干扰变成 $\hat{\mathbf{s}}_2 = [3, 4] + [-0.4, 0.3] = [2.6, 4.3]$，则 $\lVert \mathbf{s}_{\mathrm{target}}\rVert_2^2 = 25$、$\lVert \mathbf{e}_{\mathrm{noise}}\rVert_2^2 = 0.25$，得 `SI-SDR = 10 log10(25 / 0.25) = +20.0 dB`。工程验收还须同步检测下游 ASR（`arXiv:2201.06685` 指出过度追求 `SI-SDR` 引入的谱伪影有时反而抬高词错率）。继 `Conv-TasNet`（`arXiv:1809.07454`）开创时域短窗分离后，盲分离形成两大标杆：

**时域标杆 `MossFormer2`**（`arXiv:2312.11825`，原图及部分发布带 **`CC BY-NC-SA 4.0`** 许可属性，商用再分发须独立核查）。其在每个重复模块中把联合局部-全局的 `MossFormer Module` 与**无 RNN 的门控循环模块（Recurrent Module）**串联，无需递归隐状态串行瓶颈即补齐了长距基频连续与周期性建模。

![图 PF-58：MossFormer 与 MossFormer2 时域单通道语音分离架构对比原图（CC BY-NC-SA 4.0，源自 arXiv:2312.11825 Fig. 1）](../figures/papers/tier1/PF-58.png)

*图 PF-58 对比 MossFormer（上）与 MossFormer2（下）（Zhao et al., 2023，`arXiv:2312.11825` Fig. 1，CC BY-NC-SA 4.0）：每层在 `MossFormer Module` 后串联无 RNN 的 `Recurrent Module` 并保留外部残差，掩码相乘后经解码器重建各声源。*

**复数时频标杆 `TF-GridNet`**（`arXiv:2211.12433`，`CC BY 4.0`）。传统幅度谱掩码（IRM）直接借用混合相位做逆变换，在低信噪比重叠处天生受限于混合相位误差天花板；`TF-GridNet` 直接在复数 STFT 实虚部网格 $(D, F, T)$ 上执行三维全频-子带-跨帧联合映射，单块串联三套互补扫描模块，同步恢复精准幅值与相位，在 `WHAM!`（`arXiv:1907.01160`）与 `WHAMR!`（`arXiv:1910.10279`）混响噪声集上登顶离线精度：

> **原论文延伸架构图（站内查阅，不编入印刷 PDF）**：[图 PF-59：TF-GridNet 帧内全频、子带时序与跨帧自注意力三模块串联架构原图（CC BY 4.0，源自 arXiv:2211.12433 Fig. 2）](../figures/papers/tier2/PF-59.png)
*图 PF-59 解剖单个 `TF-GridNet block × B`（Wang et al., 2022，`arXiv:2211.12433` Fig. 2，CC BY 4.0）：依次经帧内全频双向扫描（锁谐波梳）、子带时序双向扫描（剥离混响拖尾）与跨帧多头自注意力（跨停顿对齐全局声纹），最后由 `Deconv2D` 输出复数谱。*

三套扫描模块在物理上恰好构成正交分工：帧内全频模块沿频率轴把同一瞬间的基频与高次谐波捆绑成单一说话人轮廓，防止清辅音与浊元音分错通道；子带时序模块沿时间轴跟踪窄带混响衰减尾，剥离房间反射；跨帧自注意力模块则跨越数秒停顿把前后句声纹重新钉死在同一输出槽，弥补循环网络的长程遗忘。下表对比四套主流盲源分离模型（含轻量化频带交替标杆 `TIGER`，`arXiv:2410.01469`）：

| 盲源分离架构 | 信号表示域 | 核心长距依赖机制 | 流式改造难度 | 适用定位与许可说明 |
|---|---|---|---|---|
| **`Conv-TasNet`**（`1809.07454`） | 时域可学习短窗 | 膨胀深度可分离 1D 卷积 | 低（因果填充即低延迟） | 轻量基线；强混响分离上限受限 |
| **`MossFormer2`**（`2312.11825`） | 时域编解码特征 | 联合注意力 + 无 RNN 门控循环模块 | 中（块因果掩码改造） | 高保真时域分离；注意 `CC BY-NC-SA 4.0` 属性 |
| **`TF-GridNet`**（`2211.12433`） | 复数 STFT 网格 | 帧内全频 + 子带时序 + 跨帧注意力 | 高（双向与全局算力密） | 混响高噪离线精度标杆与教师源（`CC BY 4.0`） |
| **`TIGER`**（`2410.01469`） | 频带拆分复数谱 | 频带压缩 + 轻量时频交替注意力 | 中低（参数与 MACs 低） | 算力受限服务端与端侧高效分离 |

盲分离有两个天然短板：必须预知人数 $C$，且分离后仍不知哪一条才是目标用户。引入条件线索的**目标说话人提取（TSE）**一举绕开了人数假设与置换模糊。

<a name="sec-14-3-2"></a>

### 14.3.2 纯音频个性化增强（PSE）：FiLM、块因果 KV 与静音感知负损

纯音频 **PSE** 预先采集 `3～5 s` 注册音频提得声纹 $\mathbf{e}_{\mathrm{tgt}}$，再注入流式分离主干输出唯一目标流。条件注入以**零初始化残差 FiLM**（Perez et al., AAAI 2018）最为轻巧高效：

$$
\tilde{\mathbf{H}} = \bigl(\mathbf{1} + \boldsymbol{\gamma}(\mathbf{e}_{\mathrm{tgt}})\bigr) \odot \mathbf{H} + \boldsymbol{\beta}(\mathbf{e}_{\mathrm{tgt}}), \qquad
\boldsymbol{\gamma}_0 = \mathbf{0},\quad \boldsymbol{\beta}_0 = \mathbf{0} \implies \tilde{\mathbf{H}}_0 = \mathbf{H} \tag{14-11}
$$

其中 $\mathbf{H} \in \mathbb{R}^{C\times T}$ 为中间特征，$\odot$ 为通道广播逐元素乘。写成 $(\mathbf{1} + \boldsymbol{\gamma})$ 并零初始化，训练第 0 步呈现严格恒等映射不破坏通用降噪底子；且**零序列长度膨胀**，离线一次算出常数向量即可与**块因果 UDiT 的流式 KV-Cache** 无缝兼容。若需保留更细的注册元音习惯，可选帧级 `Cross-Attention` 或将注册帧离线编码为只读**块因果静态前缀 KV**：

| 声纹注入机制 | 序列与算力特征 | 块因果 KV-Cache 兼容性 | 适用场景与权衡 |
|---|---|---|---|
| **恒等初始化 FiLM** | 零序列膨胀，逐通道乘加开销近零 | 原生兼容（离线预计算常数向量） | 端侧纯 CPU 与流式 UDiT 首选；单向量略损局部细节 |
| **帧级 Cross-Attention** | 每层增加 $O(T \cdot T_{\mathrm{enr}})$ 计算 | 需独立维护注册 K/V 序列 | 抗长短句音色漂移；算力随注册时长线性增长 |
| **块因果静态前缀 KV** | 固定静态前缀，新块零重算复用 | 原生兼容块因果 Transformer / UDiT | 兼顾深层交互与单块延迟；须留意位置编码外推 |

鸡尾酒会落地最危险的故障是**目标静默过提取幻觉**：目标明明闭嘴、屋里仅剩旁人或电视声，分离网络却把旁人硬捏成目标音色吐给下游 ASR。根因就在式 `(9-10)`——当目标真值 $\mathbf{s} \equiv \mathbf{0}$ 时 `SI-SDR` 出现 `0 / 0` 未定义，传统分离库（如 `LibriMix`，`arXiv:2005.11262`）只含双人齐讲样本，模型从未学过“应该输出静音”。工业级 PSE 必须三管齐下：

1. **批次混入 `15%～25%` 目标静默负例**：显式构造“仅干扰人声/电视声、目标真值为全零”训练样本，配随机无关注册声纹；
2. **启用双分支静音感知负损（Silence-Aware Loss）**：目标活跃时走 `SI-SDR` 加多分辨率复数谱损失，目标静默时自动切换为相对混音能量的绝对抑制负损，将输出能量压向底噪地板 $\tau_{\mathrm{sil}} \in [10^{-4}, 10^{-3}]$：

$$
\mathcal{L}_{\mathrm{PSE}}(\hat{\mathbf{s}}, \mathbf{s}, \mathbf{x}) =
\begin{cases}
-\,\mathrm{SI\text{-}SDR}(\hat{\mathbf{s}}, \mathbf{s}) + \lambda_{\mathrm{spec}}\,\mathcal{L}_{\mathrm{MR\text{-}STFT}}(\hat{\mathbf{s}}, \mathbf{s}), & \text{if } \lVert \mathbf{s} \rVert_2^2 > \varepsilon_{\mathrm{act}}, \\
10\log_{10}\!\Bigl(\lVert \hat{\mathbf{s}} \rVert_2^2 + \tau_{\mathrm{sil}}\,\lVert \mathbf{x} \rVert_2^2 + \epsilon\Bigr) - 10\log_{10}\!\bigl(\tau_{\mathrm{sil}}\,\lVert \mathbf{x} \rVert_2^2 + \epsilon\bigr), & \text{otherwise}
\end{cases} \tag{14-12}
$$

其中 $\varepsilon_{\mathrm{act}}$ 为活跃能量阈值，$\lambda_{\mathrm{spec}}$ 为复数谱权重，$\tau_{\mathrm{sil}}$ 防零点梯度爆炸；当 $\hat{\mathbf{s}} \to \mathbf{0}$ 时静默分支损失平滑归零。

3. **单列非目标说话人拒识测试集并叠加静音门控**：评测不宜只看重叠 `SI-SDRi`，必须考核目标静默段残余抑制比（`> 25～35 dB`）与 ASR 零误唤醒。15 秒整数心算：2 通道特征目标与干扰幅值均为 `10`，开口时 FiLM 施 $1+\boldsymbol{\gamma}=[2,0]$ 得目标 `20`、干扰 `0`；闭嘴时即便分离器泄漏幅值 `2`（仅抑 `14 dB`），叠加平滑闭嘴门控 $g_{\mathrm{gate}}=0.05$ 后残余立压至 `0.1`，达成 **`40 dB`** 深度抑制，彻底杜绝幻觉。在流式工程部署中，块因果 UDiT 还需把延迟预算拆成固定块长与严格因果提交契约（每步仅提交已完成因果注意力计算的帧，历史块 KV 缓存只读复用不回改），并在多麦硬件上遵循“先空域波束初筛、后声纹 PSE 提纯”的级联秩序，避免单通道网络硬扛强远场混响。

**目标说话人提取与跨风格声纹真实基准听诊台（`rb_t9` 共 7 段，统一共享导出增益 `0.591107`，Public Domain Mark 1.0）**。试听前请先调低音量，在完全一致的响度标尺下逐段比对注册声纹、双人/三人鸡尾酒会混音、纯净目标真值、长窗边界切换与跨风格英文说话人对照：

| 音频编号与直链 | 时长 | 真实声学与说话人条件 | 分离与声纹听辨焦点 |
|---|---:|---|---|
| [rb_t9_01_tse_enroll_target_zh.ogg](../assets/audio/real_bench/part2/rb_t9_01_tse_enroll_target_zh.ogg) | `3.61 s` | TSE 三联对照①：目标中文女声注册参考声纹 | 锚定纯净目标说话人音色与基频特征 |
| [rb_t9_02_tse_mixture_2spk_0db.ogg](../assets/audio/real_bench/part2/rb_t9_02_tse_mixture_2spk_0db.ogg) | `4.01 s` | TSE 三联对照②：`0 dB SIR` 双人重叠混音 | 目标女声与干扰男声等能量线性叠加 |
| [rb_t9_03_tse_clean_target_gt.ogg](../assets/audio/real_bench/part2/rb_t9_03_tse_clean_target_gt.ogg) | `4.01 s` | TSE 三联对照③：严格样本对齐纯净目标真值 | 与 `rb_t9_02` 同相位对齐，作直听与 `SI-SDR` 参考 |
| [rb_t9_04_tse_mixture_3spk_cafe.ogg](../assets/audio/real_bench/part2/rb_t9_04_tse_mixture_3spk_cafe.ogg) | `4.01 s` | TSE 极限混音：三人鸡尾酒会加咖啡馆底噪 | 目标女声叠两路干扰（`+2/+4 dB SIR`）与 `+12 dB` 餐厅噪 |
| [rb_t9_05_long_window_boundary_6s.ogg](../assets/audio/real_bench/part2/rb_t9_05_long_window_boundary_6s.ogg) | `6.41 s` | 长窗边界切片：`6.4 s` 流在 `4.4 s` 切换说话人 | 检验流式分块长窗跨边界追踪与防粘连能力 |
| [rb_t9_06_cross_accent_en_speaker_a.ogg](../assets/audio/real_bench/part2/rb_t9_06_cross_accent_en_speaker_a.ogg) | `4.20 s` | 跨风格英文说话人 A：低沉古典英式朗读（~$122\ \mathrm{Hz}$） | 规整吐字与低基频声纹参照 A |
| [rb_t9_07_cross_accent_en_speaker_b.ogg](../assets/audio/real_bench/part2/rb_t9_07_cross_accent_en_speaker_b.ogg) | `4.65 s` | 跨风格英文说话人 B：自然停顿美式演说口语 | 含换气与节奏抑扬，配对检验跨口音/跨风格鲁棒性 |

<a name="sec-14-3-3"></a>

### 14.3.3 零声纹视觉引导 `AV-TSE`：25 fps 时钟网格与四态闭嘴门控

陌生访客来不及提前录声纹、同性别近音色并排易串台时，带摄像头的端侧设备转向**零声纹视觉引导 `AV-TSE`**（开创工作见 `Looking to Listen`，`arXiv:1804.03619`）。构建严格因果视听流的首要基石是 **`25 fps` 零分数相位漂移时钟网格**：

$$
T_v = \frac{1}{25\ \mathrm{fps}} = 40\ \mathrm{ms}, \qquad
N_{\mathrm{samp}} = \frac{16{,}000\ \mathrm{Hz}}{25\ \mathrm{fps}} = 640\ \mathrm{samples/frame}, \qquad
K_{\mathrm{stft}} = \frac{100\ \mathrm{Hz}}{25\ \mathrm{fps}} = 4\ \mathrm{STFT\ frames/video\ frame} \tag{14-13}
$$

其中 $T_v$ 为单视频帧时长，$N_{\mathrm{samp}}$ 为每视频帧严格对应的 `16 kHz` 音频样点数，$K_{\mathrm{stft}}$ 为 `10 ms` 帧移 STFT 对齐倍率。对比 `30 fps` 产生的 `533.33...` 非整数样点抖动，`25 fps` 构成了零累积漂移的精确整数时钟树。

纯 CPU 端侧因果前端组合 **`SCRFD`**（毫秒级人脸与唇部关键点定位）、**因果 `LR-ASD`**（40 ms 步进主动说话人检测概率 $p_{\mathrm{asd}}$）与低延迟神经 VAD（输出语音活动概率 $p_{\mathrm{vad}}$，过滤无声咀嚼），共同驱动**双级四态闭嘴静音门控状态机**。需要特别标清合规红线：开源研究原型常采用 **`TEN-VAD`**，但其附带 **`L08` 非 OSI 附加限制（明确禁止终端设备部署与禁止与声网竞争）**；面向商用端侧平板、车载或嵌入式硬件量产出货时，VAD 节点**必须替换为 `Silero VAD`（MIT）或 `FireRedVAD`（Apache-2.0）**。

| 状态节点 | 触发转移条件 | 输出增益策略 | 解决的工程痛点 |
|---|---|---|---|
| **`IDLE`** | 无人脸或目标持续静默 | 静音输出（门控关闭） | 阻止背景闲聊误唤醒 |
| **`LOCKED_SPEAKING`** | 因果 `LR-ASD` 与 `TEN-VAD` 双确认 | `0 dB` 放行并滚动缓存声学特征 | 零声纹秒锁屏幕前开口目标 |
| **`OCCLUDED_HOLD`** | 锁定后低头记笔记、捂嘴或侧脸 | 维持 **`1.5 s` 遮挡保持窗**（`TEN-VAD` 活跃即续放） | 防止低头写字把句子砍成电报音 |
| **`SILENT_GATED`** | 视觉确认闭嘴或遮挡超 `1.5 s` 失配 | 平滑衰减 **`-40 dB`** 后退回 `IDLE` | 闭嘴瞬间彻底掐断旁人串音 |

```text
 [IDLE] ──(LR-ASD & TEN-VAD 双激活)──▶ [LOCKED_SPEAKING] ──(低头/手捂嘴/出画)──▶ [OCCLUDED_HOLD]
 (静音)                                  │   ▲     (0 dB 放行)                     │  (维持 1.5 s)
   ▲                                     │   └───────(人脸回归且唇动同步)──────────┘         │
   │                                     │(视觉确认闭嘴且防抖达标)               (超时 1.5 s 或失配)
   │                                     ▼                                                   │
   └────(平滑淡出归零)─────────── [SILENT_GATED (-40 dB 深度衰减)] ◀─────────────────────────┘
```

状态转移必须加入双阈值迟滞防抖（例如进入 `LOCKED_SPEAKING` 要求连续 `3` 帧 `120 ms` 双确认，退出至 `SILENT_GATED` 要求连续 `4` 帧 `160 ms` 闭嘴，并叠加 `15～20 ms` 余弦包络平滑淡出），避免单帧人脸检测闪烁引发爆音咔哒声。

![图 9-SVG-2：鸡尾酒会桌边滤波器——纯音频 PSE、零声纹 AV-TSE 四态闭嘴门控与重叠分离边界](../figures/svg/svg_v3_v1_12_cocktail_table_filter.svg)

*图 9-SVG-2 对照呈现纯音频 PSE（FiLM / 块因果 KV + 静音感知负损）与零声纹 `25 fps` 四态闭嘴门控（`1.5 s` 遮挡保持与 `-40 dB` 压零）的信号流向与能力边界。*

> **诚实的工程边界（状态门控引擎 vs 端到端视听分离模型）**：必须明确区分两类系统。**纯 CPU 状态检测与静音门控引擎**（`SCRFD + 因果 LR-ASD + 神经 VAD + 四态门控`；商用端侧须用 `Silero VAD` 或 `FireRedVAD` 替代受 `L08` 限禁终端部署的 `TEN-VAD`）算力极低，可在目标闭嘴时实现 `-40 dB` 零幻觉压制并扛住 `1.5 s` 低头遮挡，但因未接入复数谱分离骨干，在**目标与旁人同秒重叠开口**的 `LOCKED_SPEAKING` 帧内无法仅靠标量增益剔除旁人。若需解决同秒重叠，须在其后串联**端到端视听分离骨干**（如因果轻量化 `TF-GridNet` 或视听 UDiT），以前端门控控开关、后端分离清重叠构成完整闭环。

---

<a name="sec-14-4"></a>

## 14.4 音视频唇读抗噪融合

当环境落入 `0 dB` 甚至 `-5 dB` 嘈杂人声，或用户在安静场合气声窃窃私语（基频 $f_0 = 0$）时，单靠麦克风频谱已难以完整解码语音。将 `25 fps` 唇部视觉信息直接融合进识别解码器——**音视频语音识别（AVSR）**——由此成为抗噪终极防线。

<a name="sec-14-4-1"></a>

### 14.4.1 视位同口型天花板与 25 fps 唇部诊断标本

纯视觉唇读为何永远无法取代声音？根源在构音解剖学的**视位（Viseme）多对一折叠**：摄像头只能拍到外部嘴唇开合与下颌轮廓，完全看不见藏在喉部的声带清浊振动与口腔后部的软腭鼻腔开合（经典深度唇读研究见 `arXiv:1806.06053`）。下表列出英汉语音中最典型的三组同口型混淆族，直观解释视觉信息的物理上限：

| 构音部位类别 | 视觉唇形特征（摄像头可见） | 折叠为同一视位的代表音素 | 隐藏的声学区分线索（摄像头不可见） |
|---|---|---|---|
| **双唇音** | 上下唇完全闭合后爆破或持续闭合 | 英语 `/p, b, m/`；汉语 `b, p, m` | 声带清浊振动、送气强弱与鼻腔通道开闭 |
| **唇齿音** | 上门齿轻触下唇内缘摩擦 | 英语 `/f, v/`；汉语 `f` | 声带是否伴随浊音周期振动 |
| **齿龈与软腭音** | 嘴唇微张、舌尖或舌根藏于齿列之后 | 英语 `/t, d, n, l/` 与 `/k, g/` | 舌位前后遮挡、送气时长与鼻音共振峰 |

正因存在这层物理折叠，纯唇读在完全无声时会触及不可逾越的错误率地板。记声学信噪比为 $\gamma$，逻辑斯蒂退化函数为 $p_{\mathrm{exc}}(\gamma) = \bigl[1 + \exp(\beta_{\mathrm{snr}}(\gamma - \gamma_0))\bigr]^{-1}$，干净底噪错率为 $p_{a0}$、纯视觉同口型错误率下限为 $p_{\mathrm{vis}}$（约 `25%～36%`），两类错率与等效信噪比增益满足：

$$
\begin{aligned}
\mathrm{WER}_{\mathrm{A}}(\gamma) &= p_{a0} + (1 - p_{a0})\,p_{\mathrm{exc}}(\gamma), \qquad
\mathrm{WER}_{\mathrm{AV}}(\gamma) = p_{a0} + (p_{\mathrm{vis}} - p_{a0})\,p_{\mathrm{exc}}(\gamma), \\
\Delta\mathrm{SNR}_{\mathrm{eff}}(e^*) &= \frac{1}{\beta_{\mathrm{snr}}}\ln\frac{1 - e^*}{p_{\mathrm{vis}} - e^*}, \qquad e^* \in (p_{a0},\, p_{\mathrm{vis}})
\end{aligned} \tag{14-14}
$$

其中 $\gamma_0, \beta_{\mathrm{snr}}$ 为恶化曲线中点与斜率。代入 $p_{a0}=0.03, p_{\mathrm{vis}}=0.36, \gamma_0=-2\ \mathrm{dB}, \beta_{\mathrm{snr}}=0.30$：极噪下纯唇读卡死在 `36%` 同口型天花板，但在强噪中声学恰保留低频清浊线索、视觉恰看清唇齿开合——**误差正交互补**，在 $e^*=0.20$ 处凭空换回 $\mathbf{+5.36\ \mathrm{dB}}$ 等效信噪比增益，足以在 `0 dB` Babble 下救回逾半数 WER。

核查仓库真实标本 [`assets/annotations/specimens/20_avsr_25fps_lip_roi.json`](../assets/annotations/specimens/20_avsr_25fps_lip_roi.json) 中的三条极端工况诊断记录，可直观检验融合收益与防劫持红线：

| 标本编号与工况 | 声学与同步状态 | 纯音频表现 | 融入 `25 fps` 唇部 ROI 诊断 |
|---|---|---|---|
| **`aishell6_whisper_0042`**（中文气声私语） | $f_0 = 0$，电平 `-28.4 dBFS`，同步 `0 ms` | 能量 VAD 漏检整句 | 唇张合 `0.22～0.41` 且 ASD `0.88～0.96`，完整救回文本 |
| **`lrs3_babble_neg5db_0088`**（`-5 dB` Babble） | `MUSAN` 嘈杂人声，同步 `0 ms` | 纯音频 WER 飙至 **`42.9%`** | 融合后 WER 骤降至 **`7.1%`**（直降 `35.8` 个百分点） |
| **`avhbench_conflict_0119`**（画外音冲突） | 失步 **`+240 ms`**（超 `[-45,+125] ms` 窗），唇张合 `0.04` | 画外人 B 发出确认下单指令 | 失步与低张合双告警拦截视觉劫持，避免错归因给屏幕人物 A |

因此 AVSR 评测不可仅跑干净 `LRS3-TED`（`arXiv:1809.00496`），必须跨 `MUSAN`（`arXiv:1510.08484`）`-5 / 0 / +5 / +10 dB` 噪声阶梯与音画冲突样本双线验收。在逐帧数据管线对齐上，该标本清晰演示了 `25 fps` 同步索引契约：视频第 `0 / 1 / 2` 帧（时刻 `0 / 40 / 80 ms`）严格对应 `16 kHz` 音频的 `[0, 640]`、`[640, 1280]` 与 `[1280, 1920]` 采样区间，并同步记录唇框坐标 `lip_bbox_xyxy`、张合比 `mouth_open_ratio` 与主动说话人置信度 `active_speaker_prob`。上线前若出现画面卡顿或掉帧，预处理管线必须按呈现时间戳重新对齐 `640` 样点栅格，并在连续掉帧超过 `120 ms` 时主动把视觉门控衰减至零，退回纯音频流式识别。

<a name="sec-14-4-2"></a>

### 14.4.2 四代 AVSR 演化零黑盒剖析：`AV-HuBERT` 到 `MMS-LLaMA`

**初代 `AV-HuBERT`（Shi et al., ICLR 2022）**把 HuBERT 迭代聚类掩码预测拓展到音视频双流：首轮用音频 MFCC 聚类作伪标签，后续轮次以视听融合隐层重聚类，并借**随机模态丢弃（Modality Dropout）**逼迫视觉支路学会独立推断音素簇，成为后三代共同的视觉底座。

**二代 `Auto-AVSR`（Ma et al., ICASSP 2023，官仓 `mpc001/auto_avsr`）**借成熟纯音频 ASR 为野生带脸视频自动生成文本伪标签，将英语有监督训练语料从数百小时扩至 **`3,448 h`**，突破小数据瓶颈。

> **原论文延伸架构图（站内查阅，不编入印刷 PDF）**：[图 PF-85：Auto-AVSR 3D 卷积、ResNet-18、Conformer 与混合 CTC/CE 解码器架构原图（Apache-2.0，源自 mpc001/auto_avsr）](../figures/papers/tier2/PF-85.png)
*图 PF-85 展示 Auto-AVSR 单流唇读管线（Pingchuan Ma et al., `mpc001/auto_avsr`，Apache-2.0）：`25 fps` 唇部序列经 `3D Convolution` 提短时运动、`ResNet-18` 提空间特征、再进 `Conformer Encoder`，顶部并联 `CTC Loss` 与带前缀的 `Transformer Decoder CE Loss` 联合优化。*

**三代 `Whisper-Flamingo`（Rouditchenko et al., Interspeech 2024，官仓 `roudimit/whisper-flamingo`）**避免从零重训巨型模型：完全冻结 `Whisper`（`arXiv:2212.04356`）与 `AV-HuBERT` 双编码器，将 `25 Hz` 唇部特征做 **`2×` 上采样**对齐至 Whisper 的 `50 Hz` 网格，并仿照 `Flamingo`（`arXiv:2204.14198`）在冻结解码器块前嵌入可训练**零初始化门控交叉注意力层**。

> **原论文延伸架构图（站内查阅，不编入印刷 PDF）**：[图 PF-86：Whisper-Flamingo 双冻结编码器与零初始化 tanh 门控交叉注意力解码器架构原图（BSD-3-Clause，源自 roudimit/whisper-flamingo）](../figures/papers/tier2/PF-86.jpg)
*图 PF-86 标出冻结与可训练边界（Andrew Rouditchenko et al., `roudimit/whisper-flamingo`，BSD-3-Clause）：蓝雪花标记冻结 `AV-HuBERT` 与 `Whisper` 双编码器及原解码层；右侧火焰标记每个可训练 `Gated Cross Attention Layer` 内部含 `Cross Attention + tanh gating` 与 `FFW + tanh gating` 两段零初始化残差，支持英语转写与 `En-X` 多语种翻译。*

为何必须用 **$\tanh(\alpha_g)$ 零初始化门控（$\alpha_g = 0$）**？写出前向恒等性与第 0 步反向梯度即可见分晓：

$$
\begin{aligned}
\mathbf{h}' &= \mathbf{h} + \tanh(\alpha_g)\,\mathrm{CrossAttn}\!\bigl(\mathbf{h},\, \mathbf{V}_{\uparrow 2\times}\bigr), \\
\mathrm{Init}\ (\alpha_g = 0): &\quad \tanh(0) = 0 \implies \mathbf{h}' = \mathbf{h}, \\
\mathrm{Grad}\ (\alpha_g = 0): &\quad \left.\frac{\partial \mathbf{h}'}{\partial \alpha_g}\right|_{\alpha_g = 0}
= \mathrm{sech}^2(0)\,\mathrm{CrossAttn}\!\bigl(\mathbf{h},\, \mathbf{V}_{\uparrow 2\times}\bigr)
= 1 \cdot \mathrm{CrossAttn}\!\bigl(\mathbf{h},\, \mathbf{V}_{\uparrow 2\times}\bigr) \ne \mathbf{0}
\end{aligned} \tag{14-15}
$$

其中 $\mathbf{h}$ 为解码器当前隐状态，$\mathbf{V}_{\uparrow 2\times}$ 为 `2×` 上采样对齐至 `50 Hz` 的唇部视觉特征，$\alpha_g$ 初始化为 `0`，$\mathrm{sech}^2(x) = 1 - \tanh^2(x)$。拿一组 1D 数值验算：设 $h = 2.0$，交叉注意力输出 $c = -0.8$，监督梯度 $\partial\mathcal{L}/\partial h' = +1.0$。第 0 步 $\alpha_g = 0$ 时前向精确等于 $h' = 2.0$，100% 比特恒等保护冻结 Whisper 分布不受随机权重污染；而反向链式求导给出 $\partial\mathcal{L}/\partial\alpha_g = 1.0 \times \mathrm{sech}^2(0) \times (-0.8) = \mathbf{-0.8}$，以满幅斜率 `1` 瞬间激活视觉支路（若改用 $\mathrm{sigmoid}$ 则初始值 `0.5` 污染前向，改用 $\alpha_g^2$ 则零点导数为 `0` 造成死锁）。

复现 `Whisper-Flamingo` 还有一条决定成败的训练秘诀：**噪杂增强与视觉门控双段防惰性**。由于冻结 Whisper 在干净音频上已经接近零错率，如果直接拿干净视频微调，解码器会“偷懒”把 $\alpha_g$ 一直停在 `0` 附近、根本不看嘴唇。因此训练期必须高频向音频动态混入 `MUSAN` Babble 嘈杂人声与环境噪声，迫使解码器在声学特征坍塌时主动拉开 `Cross Attention` 与 `FFW` 两道 $\tanh$ 门控汲取唇读线索；与此同时保留部分干净样本，确保在安静房间里不发生性能倒退。

在 LRS3 `0 dB` Babble 强噪下，`Whisper-Flamingo` 将纯音频 Whisper WER 由 **`11.7%` 压低至 `5.6%`**（减半以上），并在 `MuAViC`（`arXiv:2303.00628`）多语种视听翻译上验证了跨语种抗噪增益。读者可直接观摩官方实证在线演示卡 **`OD-30`**（仅外链观看，零媒体搬运）：[Whisper-Flamingo Interspeech 2024 强噪唇读对比视频（`OD-30`）](https://youtu.be/elHF-EQgmNs)，对比纯音频失守时 `25 fps` 唇读如何逐词拉回准确转写。

**四代 `MMS-LLaMA`（Yeo et al., ACL 2025）**直面大语言模型接入的序列膨胀痛点：常规 `25～50 Hz` 视听流每分钟耗掉数千个多模态输入单元，既挤占 LLM 上下文又拖慢首字延迟。`MMS-LLaMA` 依据人类口语每秒仅发出约 3～5 个音节的物理信息率，设计了**多模态语音信息率自适应压缩器**，动态合并相邻稳态冗余帧，将联合视听流压低至惊人的 **`3.5 tok/s`**（较 `50 Hz` 压缩 **`14.3×`**，较 `25 Hz` 压缩 **`7.1×`**），再投影送入 LLM，以近纯文本算力预算打通强噪唇读与长上下文推理。中文与远场车载场景可配合 `MISP 2022`（`arXiv:2303.06326`）与 `AISHELL-5`（`arXiv:2505.23036`）完成双模态回归测试。

![图 9-SVG-3：四代 AVSR 音视频唇读抗噪融合演化全景——AV-HuBERT、Auto-AVSR、Whisper-Flamingo 与 MMS-LLaMA](../figures/svg/svg_v3_v1_13_avsr_lip_fusion.svg)

*图 9-SVG-3 串联四代 AVSR 接口演进：以 `25 fps`（`640` 样点/帧）为统一底座，经自监督掩码预测、伪标规模化与零初始化 $\tanh(\alpha_g)$ 门控，走向 `3.5 tok/s` 极低帧率 LLM 桥接。*

| AVSR 代际与代表 | 核心范式 | 视听对齐速率 | 代表性量化收益与工程边界 |
|---|---|---|---|
| **初代 `AV-HuBERT`**（ICLR 2022） | 双模态掩码自监督 + 模态丢弃 | `25 Hz` | 通用视觉唇读底座；需下游微调 |
| **二代 `Auto-AVSR`**（ICASSP 2023） | 自动伪标扩至 `3,448 h` + Conformer | `25 Hz` | 破解小数据瓶颈；整网重训成本高 |
| **三代 `Whisper-Flamingo`**（Interspeech 2024） | 双冻结编码器 + 零初始化 $\tanh(\alpha_g)$ 门控 | `25 Hz -> 50 Hz` | `0 dB` Babble WER **`11.7% -> 5.6%`**；不压缩 LLM 长度 |
| **四代 `MMS-LLaMA`**（ACL 2025） | 自适应信息率压缩 + LLM 投影桥接 | **`3.5 tok/s`** | 较 `50 Hz` 压 **`14.3×`**；须防极快语速过压缩漏字 |

---

<a name="sec-14-5"></a>

## 14.5 工程选型决策树、交互实战与配套练习

<a name="sec-14-5-1"></a>

### 14.5.1 四大典型业务场景工程选型决策树

在架构评审会上，按“是否全员留档 → 是否在线流式 → 是否有前置摄像头 → 是否面临强噪或高误放行代价”四步分流，即可迅速锁定端到端技术栈：

```text
业务输入音频/音视频流
  ├─ [分支 A：保留所有人发言与归属] ──▶ 说话人日志 + 多人转写
  │     ├─ 离线/准实时且 > 4 人（已获许可） ──▶ DiariZen (WavLM s80 + Powerset + VBx) + tcpWER
  │     └─ 在线流式 <= 4 人 / 商用洁净优先 ──▶ Streaming Sortformer v2/v2.1 (AOSC O(1)) + SA-SOT
  │
  └─ [分支 B：只保留目标说话人、压制旁人] ──▶ 目标提取与抗噪
        ├─ 金融/门禁身份核验              ──▶ ReDimNet2 + Top-K AS-Norm + dev 标定 actDCF（禁用 EER 阈值）
        ├─ 无摄像头（客服热线 / 耳机）    ──▶ 纯音频 PSE（FiLM / 块因果 KV + 15%～25% 静默负例与静音感知负损）
        ├─ 车载高噪 / 远场弱语音          ──▶ 物理阵列波束 + 25 fps Whisper-Flamingo / MMS-LLaMA 唇读融合
        └─ 直播多麦 / AI 教学平板         ──▶ 零声纹 AV-TSE（SCRFD + LR-ASD + Silero VAD / FireRedVAD 商用洁净四态门控 [1.5 s / -40 dB]；研究原链 TEN-VAD 受 L08 限禁端侧）
                                              └─ 同秒重叠抢话 ──▶ 串联因果 TF-GridNet / MossFormer2 分离层
```

| 业务场景 | 推荐主干技术栈 | 核心上线验收指标 | 最高频生产红线与规避动作 |
|---|---|---|---|
| **会议纪要** | 离线 `> 4` 人用 `DiariZen`；在线 `<= 4` 人商用用 `Streaming Sortformer v2/v2.1` | `DER` 三分解（含重叠）+ `tcpWER`（$\Delta = 5\ \mathrm{s}$） | 只看 `cpWER` 放过跨时间幻觉；超 4 人硬跑 4 槽位；忽略 `DiariZen` 权重 NC 边界 |
| **客服防串话与门禁** | `ReDimNet2` + Top-$K$ `AS-Norm` + 块因果 `FiLM` PSE | 独立 `dev` 锁定阈值 `actDCF` + 非目标抑制 `> 30 dB` | 直接拿 `EER` 上线误放行；缺 `15%～25%` 静默负例致闭嘴过提取幻觉 |
| **车载高噪交互** | 多麦阵列 + `25 fps` `Whisper-Flamingo` 或 `MMS-LLaMA`（`3.5 tok/s`） | `MUSAN` `-5 / 0 / +5 dB` 阶梯 WER + 冲突拦截率 | 只测干净 `LRS3`；缺 `[-45,+125] ms` 失步与唇张合校验致画外音劫持 |
| **直播多麦与教学平板** | `SCRFD + 因果 LR-ASD + Silero VAD`（MIT）/`FireRedVAD`（Apache-2.0）四态门控 + 按需分离层 | 遮挡掉字率 + 闭嘴 `-40 dB` 抑制度 + 重叠 ASR WER | 误将 `TEN-VAD` 打包进商用端侧设备触犯 `L08` 非 OSI 限制（禁终端部署与禁竞品）；缺 `1.5 s` 遮挡保持致低头断音；把状态门控误当同秒重叠分离模型 |

在多模块串联投产前，还应逐项核查四条跨层工程守则：第一，严格核对四层许可边界，把代码开源、预训练权重与附加限制条款分开审计——`Streaming Sortformer v2/v2.1`、`ReDimNet2`、`Silero VAD`（MIT）与 `FireRedVAD`（Apache-2.0）商用洁净，`DiariZen` 部分 2026 权重与 `MossFormer2` 原图含非商条款，而 **`TEN-VAD` 附带 `L08` 非 OSI 附加限制，明确禁止终端设备部署与禁止与声网竞争**，商用平板或硬件量产必须替换为 `Silero VAD` 或 `FireRedVAD`；第二，流式吞吐验收一律按**新增帧移时长**归一化计算实时率 `RTF` 并记录硬件 SKU 与并发路数，避免把批处理离线吞吐误报为流式单路时延；第三，前端阵列、PSE 与 AVSR 级联时须核算累计缓冲延迟，确保端到端音画偏移始终落于人类与模型容忍窗内；第四，凡发生麦克风型号更换、房间部署迁移或编解码码率调整，必须立刻在独立 `dev` 集上重新校准 `AS-Norm` 队列与 `actDCF` 阈值，防止静默性能漂移。

<a name="sec-14-5-2"></a>

### 14.5.2 全章核心机制失效边界总表

| 核心机制 | 一句话可证伪失效边界 | 工程替代或补救手段 |
|---|---|---|
| **`EER` 切门禁阈值** | 4 真 4 假算例在 $P_{\mathrm{tgt}}=0.2$ 时 `EER=25%` 处 $\mathrm{DCF}_{\mathrm{norm}}=1.25 > 1.0$ | Top-$K$ `AS-Norm` 后于独立 `dev` 集标定阈值并持续监控 `actDCF` |
| **传统单人聚类** | 每帧至多 1 人，双人 `20%` 重叠必触漏检地板且混叠帧污染声纹 | 改用 7 类 `Powerset` + `c* ∈ {1,2,3}` 纯净掩码 + VBx 全局聚类 |
| **`Streaming Sortformer`** | 原生固定 4 槽位，并发 `> 4` 人时溢出发言者被合并或漏检 | 超 4 人切局部 Powerset + VBx 或多槽位扩展版 |
| **单一 `cpWER` 评测** | 跨 15 秒错位幻觉仍被 `cpWER` 误报 `0.0` 满分 | 同步汇报带 $\Delta = 5\ \mathrm{s}$ 容差的 `MeetEval tcpWER` |
| **无静默负例 PSE** | 目标闭嘴时 `SI-SDR` 未定义，模型发生过提取把旁人捏成目标音色 | 混入 `15%～25%` 目标静默负例 + 静音感知负损（式 `9-12`）+ 闭嘴门控 |
| **无遮挡保持门控** | 目标低头写字或手捂嘴瞬间被误判闭嘴而把完整语句切碎 | 启用 `OCCLUDED_HOLD` `1.5 s` 遮挡维持与 `SILENT_GATED` `-40 dB` 衰减 |
| **纯唇读 / 未门控 AVSR** | `/p,b,m/` 同口型致极噪下限卡在约 `25%～36%`；`+240 ms` 失步致视觉劫持 | 坚持音视频互补 + 零初始化 $\tanh(\alpha_g)$ 门控 + 失步/唇动一致性告警 |

<a name="sec-14-5-3"></a>

### 14.5.3 交互微模拟器与 10 秒听觉微玩具实战

视听抗噪与 `AV-TSE` 对 `25 fps` 音画同步窗高度敏感。展开下方内嵌微模拟器 **Sim-16（Tab 1 音画同步感知器）**，拖动音画偏移 $\Delta_{\mathrm{AV}}$ 亲历声早于画红区与声滞后容忍窗的不对称边界：

<div class="sim-embed-card" data-sim-src="../assets/readme/lab/sim16_av_lipsync_estop.html?embed=1&tab=sync" data-sim-title="Sim-16 真核实验室：音画同步非对称感知窗与 25 fps 唇音对拍台">
  <div class="sim-embed-bar">
    <div class="sim-embed-info">
      微模拟器：Sim-16 真核实验室——音画同步非对称感知窗与 25 fps 唇音对拍台
      <span class="sim-embed-sub">按需加载 · 拖动 Δ_AV 体验 EBU R37 与 ITU-R BT.1359 非对称容忍窗，手动触发静音安全光声节拍辨别失步</span>
    </div>
    <div class="sim-embed-actions">
      <button type="button" class="sim-activate-btn" aria-expanded="false">点击展开交互微模拟器</button>
      <a href="../assets/readme/lab/sim16_av_lipsync_estop.html?tab=sync" target="_blank" rel="noopener">新窗口打开</a>
    </div>
  </div>
  <div class="sim-embed-stage"></div>
</div>

> **动手剧本（[全屏打开 Sim-16](../assets/readme/lab/sim16_av_lipsync_estop.html?tab=sync) 与 `toy11`）**
>
> 1. **在 Sim-16 Tab 1 点击 `反例 A（+75 ms 声早于画）`**：感受为何声音超前迅速破窗，关联标本 `20_avsr_25fps_lip_roi.json` 的 `+240 ms` 画外音冲突告警，印证 `25 fps` 时钟锁相的前置必要性。
> 2. **运行 10 秒听觉微玩具 `toy11`**：执行 `.venv/bin/python scripts/omni_lab.py toy 11`（支持 `--in your_voice.wav`），对比 `-18 dBFS` 共享增益下过度谱减（`02_collapse_over_se_hollow.wav` 发空失真）、`2 ms` 延迟叠加（`03_collapse_2ms_comb_metallic.wav` `250 Hz` 首陷波金属腔）与温和维纳保护（`04_ok_aligned_wiener.wav`），亲耳验证分离增强的伪影红线。

> **卷一收官接力棒 → 卷二第 10 章**：至此，《卷一》九章听觉感知底座全线贯通——从声波频谱、前端门控、神经编解码与单流听写，一直推进到本章的声纹核身、多人日志、鸡尾酒会提纯与唇读抗噪。从《卷二 · 通用音频理解、副语言、全模态主干架构、声学推理与可解释性》第 10 章起，视角将从“听清字与分清人”正式跃入“听懂万千声景与情绪副语言，构建统一全模态推理大脑”。

<a name="sec-14-5-4"></a>

### 14.5.4 本章核心练习题干（E09-01 ～ E09-08）

> 以下为本章 8 道核心题干，分步解析与参考答案见《卷七》独立习题册及 `g16` / `g17` 零 GPU 教学核。

<div id="q-e09-01"></div>

1. **`E09-01`（AAM-Softmax 角度间隔与尾保护）**：在二维单位圆取正交原型 $\hat{\mathbf{w}}_0=[1,0]^\top, \hat{\mathbf{w}}_1=[0,1]^\top$ 与 $s=16.0, m=0.2\ \mathrm{rad}$，手算极角 $30^\circ$（距原型偏角 $30^\circ$）与极角 $75^\circ$（距原型偏角 $15^\circ$）样本（分别属类 0 与类 1）在无间隔与 AAM-Softmax 下的平均损失，并推导 $\theta+m > \pi$ 时缺少线性尾保护为何致梯度反转。（核验：`g16_speaker_aam_asnorm_eer.py::aam_softmax_loss`）

<div id="q-e09-02"></div>

2. **`E09-02`（Top-$K$ AS-Norm 对称归一化）**：原始余弦分 `0.80`，注册队列 `[-0.20, -0.10, 0.00, 0.40]`，测试队列 `[-0.10, 0.10, 0.30, 0.50]`。取 $K=2$ 手算 $z_e, z_t$ 与 $s_{\mathrm{AS}}$，并说明注册端离线缓存 $(\mu_e, \sigma_e)$ 的延迟收益。（核验：`g16_speaker_aam_asnorm_eer.py::as_norm_score`）

<div id="q-e09-03"></div>

3. **`E09-03`（`EER` 门禁陷阱与 `minDCF / actDCF`）**：对 4 真 `[0.4, 0.6, 0.8, 0.9]` 与 4 假 `[0.1, 0.2, 0.3, 0.5]`，在 $P_{\mathrm{tgt}}=0.2, C_{\mathrm{miss}}=C_{\mathrm{fa}}=1.0$ 下全扫描阈值，证明 `EER=25%` 处 $\mathrm{DCF}_{\mathrm{norm}}=1.25$ 而 `0.55` 处得 `minDCF=0.25`，再解释为何上线须以独立 `dev` 集监控 `actDCF`。（核验：`g16_speaker_aam_asnorm_eer.py::compute_eer_and_mindcf`）

<div id="q-e09-04"></div>

4. **`E09-04`（Powerset 7 类解码与纯净掩码）**：写出 $S=3, K=2$ 的 $7\times 3$ 矩阵 $\mathbf{M}_{\mathrm{pow}}$；对概率行 `[0.01, 0.08, 0.07, 0.02, 0.76, 0.04, 0.02]` 手算硬解码、软边缘概率与纯净单人掩码，分析误将此帧送入声纹池化对 `VBx` 的危害。（核验：`g17_powerset_diar_cpwer_der.py::powerset_decode`）

<div id="q-e09-05"></div>

5. **`E09-05`（`cpWER / tcpWER` 与 `DER` 三分解）**：分别手算 2 人标签反转 `cpWER = 25%`、时间递增跨 15 秒错位的 `cpWER = 0.0` vs `tcpWER(5 s) = 1.0`，以及 4 段含 1 s 重叠的 `DER = 75%`；另构造一段 `DER = 150%` 的极简反例。（核验：`g17_powerset_diar_cpwer_der.py::run_demo`）

<div id="q-e09-06"></div>

6. **`E09-06`（AOSC 排他纯净分淘汰）**：依据式 `(9-8)` 计算帧 A `[0.92, 0.02, 0.01, 0.01]` 与重叠帧 B `[0.92, 0.88, 0.01, 0.01]` 的 $u_t(0)$，说明 `Streaming Sortformer` 如何在 `FIFO` 溢出时保持 `spk-0..spk-3` 到达序与 $O(1)$ 显存。

<div id="q-e09-07"></div>

7. **`E09-07`（恒等 FiLM 与静音感知负损）**：结合式 `(9-11)` 与 `(9-12)` 说明为何目标静默时 `SI-SDR` 失效、静音感知负损中 $\tau_{\mathrm{sil}}\lVert\mathbf{x}\rVert_2^2$ 的作用，以及 FiLM 与帧级 Cross-Attention 在块因果 UDiT KV-Cache 上的差异。

<div id="q-e09-08"></div>

8. **`E09-08`（零初始化门控梯度与多场景选型）**：结合式 `(9-15)` 对比 $\tanh(\alpha_g)$、$\mathrm{sigmoid}(\alpha_g)$ 与 $\alpha_g^2$ 在 $\alpha_g=0$ 处的前向恒等性与反向梯度；为“6 人圆桌离线纪要 + 车载强噪导航 + AI 教学平板”三线客户设计完整选型与许可合规清单。

---

## 延伸阅读与核心文献

1. **声纹表征与工具链**：Deng, J. et al. (2019), *ArcFace* (`arXiv:1801.07698`); Desplanques, B. et al. (2020), *ECAPA-TDNN* (`arXiv:2005.07143`); Chen, S. et al. (2022), *WavLM* (`arXiv:2110.13900`); Wang, H. et al. (2023), *WeSpeaker* (`arXiv:2210.17016`); Yakovlev, I. et al. (2024), *ReDimNet* (Interspeech 2024, `IDRnD/ReDimNet`); *ReDimNet2* (`arXiv:2603.11841`); 语料：*VoxCeleb* (`arXiv:1706.08612`), *VoxCeleb2* (`arXiv:1806.05622`), *CN-Celeb* (`arXiv:1911.01799`, `arXiv:2012.12468`).
2. **说话人日志、Powerset 与多说话人评测**：Fujita, Y. et al. (2019), *EEND* (`arXiv:1909.05952`, `arXiv:1909.06247`); Bredin, H. et al. (2020), *pyannote.audio* (`arXiv:1911.01255`); Plaquet, A. & Bredin, H. (2023), *Powerset Multi-Class Cross Entropy Loss for Neural Speaker Diarization* (Interspeech 2023); Landini, F. et al. (2022), *VBx* (Computer Speech & Language); Han, J. et al. (2024), *DiariZen* (`arXiv:2409.09408`); Park, T. et al. (2024), *Sortformer* (`arXiv:2409.06656`); Medennikov, I. et al. (2025), *Streaming Sortformer* (`arXiv:2507.18446`); Kanda, N. et al. (2020), *SOT* (`arXiv:2003.12687`) 与 *SA-SOT* (`arXiv:2403.02010`); von Neumann, T. et al. (2023), *MeetEval* (`arXiv:2307.11394`); 基准：*DIHARD III* (`arXiv:2012.01477`), *AISHELL-4* (`arXiv:2104.03603`), *NOTSOFAR-1* (`arXiv:2401.08887`), *CHiME-8 DASR* (`arXiv:2407.16447`), *AISHELL-5* (`arXiv:2505.23036`), *SpeakerLM* (`arXiv:2508.06372`).
3. **语音分离与目标说话人提取**：Luo, Y. & Mesgarani, N. (2019), *Conv-TasNet* (`arXiv:1809.07454`); Ephrat, A. et al. (2018), *Looking to Listen* (`arXiv:1804.03619`); Perez, E. et al. (2018), *FiLM* (AAAI 2018); Iwamoto, K. et al. (2022), *Enhancement Artifacts on ASR* (`arXiv:2201.06685`); Wang, Z.-Q. et al. (2023), *TF-GridNet* (`arXiv:2211.12433`); Zhao, S. et al. (2024), *MossFormer2* (`arXiv:2312.11825`); Xu, M. et al. (2024), *TIGER* (`arXiv:2410.01469`); 语料：*WHAM!* (`arXiv:1907.01160`), *WHAMR!* (`arXiv:1910.10279`), *LibriMix* (`arXiv:2005.11262`).
4. **音视频唇读抗噪（AVSR）**：Chung, J. S. & Zisserman, A. (2018), *Deep Lip Reading* (`arXiv:1806.06053`); Afouras, T. et al. (2018), *LRS3-TED* (`arXiv:1809.00496`); Snyder, D. et al. (2015), *MUSAN* (`arXiv:1510.08484`); Shi, B. et al. (2022), *AV-HuBERT* (ICLR 2022); Alayrac, J.-B. et al. (2022), *Flamingo* (`arXiv:2204.14198`); Radford, A. et al. (2022), *Whisper* (`arXiv:2212.04356`); Ma, P. et al. (2023), *Auto-AVSR* (ICASSP 2023, `mpc001/auto_avsr`); Anwar, M. et al. (2023), *MuAViC* (`arXiv:2303.00628`); Wang, Z. et al. (2023), *MISP 2022* (`arXiv:2303.06326`); Rouditchenko, A. et al. (2024), *Whisper-Flamingo* (Interspeech 2024, `roudimit/whisper-flamingo`); Yeo, J. H. et al. (2025), *MMS-LLaMA* (ACL 2025).
