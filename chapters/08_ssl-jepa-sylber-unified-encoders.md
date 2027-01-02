# 第 8 章 · 自监督语音与通用音频表征学习（SSL）、潜空间预测（JEPA）与统一全领域编码器

🌐 **简体中文** ｜ [English](../chapters_en/08_ssl-jepa-sylber-unified-encoders.md)

> **阅读耗时预估**：零基础精读约 **55～65 分钟**；熟悉文本掩码语言模型与视觉掩码自编码器的工程师按下方差分通道速读约 **25 分钟**。
>
> **LLM 与视觉工程师快速差分通道**：承接第 5 章连续音频编码器与第 6～7 章神经编解码量化基石，本章聚焦“没有人工标注时如何训出强健听觉表征”的五大核心增量：① **无固定词典时的防坍缩机制**（§8.1–§8.2：Gumbel-Softmax 批平均熵多样性正则、同句负采样隐蔽碰撞机理、三轮离线 K-means 冻结标签与 WavLM 话语混叠去噪）；② **百万小时千语种免重聚类扩展**（§8.3：BEST-RQ 冻结随机投影的保距几何证明、Google USM 2B、w2v-BERT 2.0 在线隔断串联与 XEUS 4,057 语种去噪预训练）；③ **通用声景 2D 谱块与高掩码效率革命**（§8.4：BEATs 交替反向特征蒸馏、Dasheng 1.2B 全频 1D 块省 4× 线性算力与 16× 注意力算力、EAT 80% 逆块掩码配 `M=16` 多克隆复用账本）；④ **潜空间联合嵌入预测与音节级超低帧率前沿**（§8.5–§8.6：Audio-JEPA / WavJEPA / GMM-Anchored S-JEPA、Sylber 4.27 Hz 音节自发涌现、USAD 2.0 与 SPEAR 全领域统一蒸馏）；⑤ **跨任务层级信息瓶颈律**（§8.6.3：为什么任何下游任务都不宜盲目抽取最顶层）。
>
> **前置与动手入口**：本章在零先用后定义（Zero-PUBD）顺序下直接复用第 6 章的向量量化与直通估计直觉；交互验算可直接展开 §8.2.1 主嵌实验室 [Lab-01（VQ 量化与死码坍缩标签页）](../assets/readme/lab/lab01_mel_rvq_codec.html?embed=1&tab=vq)，零 GPU 练习题干位于章末 `q-v4-ch08-01` 至 `q-v4-ch08-06`。

互联网上每小时新增数十万小时播客、广播、通话、街头录音与现场声景，但配备逐字精校转录或逐帧事件边界标注的语料在其中所占比例连千分之一都不到。如果听觉系统只能依赖人工标注开展监督训练，模型要么困死在少数高资源语种的安静朗读语料里、一进真实噪声现场就失准，要么对全球数千种中小语种与丰富环境声景彻底失聪。**自监督语音与音频表征学习（Self-Supervised Speech Representation Learning, Speech SSL / Audio SSL）**的核心使命，就是在不耗费人工标注的前提下，让深度编码器直接从海量原始声音里自发提炼出稳定、解耦、可跨任务迁移的帧级表征。

> **最小操作指标盒（完整评测协议与榜单明细详见第 49 章）**
>
> 评估预训练听觉表征的质量通常不直接比较预训练损失，而在冻结编码器参数并接轻量探针（或微调）后考察多维下游指标：语音识别字错率与词错率（衡量文本转写编辑距离，越低越好，详见第 49 章）、音素错误率 `PER ↓`、说话人验证等错误率 `EER ↓`、多标签声景平均精确率 `mAP ↑`（AudioSet）与单标签分类准确率 `Acc ↑`（ESC-50 / HEAR）。在离线离散标签质量审计中，固定聚类数 $K$ 下的音素**聚类纯度（Purity ↑）**定义为各簇中主导音素占比的加权均值，用于衡量伪标签与真实音素边界的贴合度。跨模型横向对照须统一探针结构、特征层选择协议与预训练语料量级。

### 本章核心符号速查

| 符号 | 含义与工程直觉 | 首次出现 |
|---|---|---|
| $\mathbf{z}_t,\ \mathbf{q}_t,\ \mathbf{c}_t$ | 卷积前端输出潜特征、量化目标向量与上下文编码向量 | §8.2.1 |
| $G,\ V,\ T_g,\ \bar{p}_{g,v}$ | 乘积量化码本组数、每组码字数、Gumbel 温度与批平均激活概率 | §8.2.1 |
| $\mathcal{M},\ z_t,\ T_{\mathrm{hub}}$ | 掩码帧索引集合、冻结离散伪标签与低温余弦温度标量 | §8.2.2 |
| $\rho_{\mathrm{ovl}},\ d_{i-j},\ r_{i-j}^{\mathrm{gated}}$ | 干扰话语重叠占比、静态相对位置桶偏置与门控相对位置偏置 | §8.2.3 |
| $\mathbf{A},\ \mathbf{C},\ \hat{\mathbf{u}}_t$ | BEST-RQ 冻结随机投影矩阵、冻结随机码本与单位超球面归一化投影 | §8.3.1 |
| $\operatorname{sg}(\cdot),\ \eta,\ M$ | 停止梯度算子（`stop_gradient`）、EMA 动量系数与 EAT 克隆倍数 | §8.3.2 / §8.4.3 |
| $f_\theta,\ g_\psi,\ f_{\bar{\theta}},\ q_{\mathrm{gmm}}$ | JEPA 在线编码器、潜空间预测器、EMA 目标编码器与冻结 GMM 软后验 | §8.5 |
| $s_t,\ \theta_{\mathrm{syl}},\ \bar{\mathbf{h}}_m$ | 相邻帧余弦相似度、Sylber 音节切分阈值与段内常值均值目标 | §8.6.1 |

---

<a name="sec-8-1"></a>

## 8.1 为什么需要无标注自监督与 SSL 六大监考范式全景

把文本领域成熟的掩码语言模型直接搬到声音信号上，第一步就会撞上物理连续性与离散符号性之间的结构高墙。自然语言天然由有限词表构成，词与词之间边界清晰且离散无歧义；而声音是高采样率的连续气压波形，同一句话换一位说话人、换一间有混响的房间、甚至把麦克风移远十厘米，每一帧的波形采样点与梅尔频谱数值就会全面改观，相邻音素之间也不存在天然空格。

如果绕开离散抽象，直接采用最朴素的“遮住一段频谱、要求编码器用均方误差把原始像素补回去”的方案，网络容量会被大量耗费在预测与语义无关的高频微噪、局部相位抖动和房间混响尾音上。反之，如果为了让目标更抽象，允许编码器一边更新权重、一边用自己的实时输出聚类当作监督标签，优化器很快就会找到一条零损失捷径：无论输入什么声音，编码器一律输出全零常数向量，目标端也一律聚到同一个簇号，训练损失瞬间归零，表征却彻底死锁。这种“答题人与出题人合谋把考题改成全选 A”的病态解，称为**表征坍缩（Representation Collapse）**。

![图 8-SVG-1 八大自监督语音与通用音频表征家族与四类监考范式全景](../figures/svg/svg_v3_v1_06_ssl_eight_families.svg)

*图 8-SVG-1 按监考目标的构造逻辑，将工业界最具代表性的听觉 SSL 家族归纳为对比量化、离线迭代聚类、冻结随机投影与高遮蔽谱块/潜空间预测四大基础路线，为后文展开六大细分范式奠定总坐标系。*

过去数年间，从纯语音到通用声景再到全领域统一听觉编码器，所有核心架构演进本质上都在回答同一个问题：**在没有人工真值标签时，由谁来担任“监考老师”给掩码区域出题，才能既逼出跨帧高层语义，又从数学上彻底封死表征坍缩？** 顺着这一主线，截至 `2026-12-25` 的全部主流听觉 SSL 清晰分化为六大范式：

```mermaid
flowchart TD
    RAW["无标注原始音频: 16 kHz 波形或 100 Hz 梅尔频谱"] --> P1
    RAW --> P2
    RAW --> P3
    RAW --> P4
    RAW --> P5
    RAW --> P6

    subgraph P1["范式 1: 在线对比量化"]
        W1["wav2vec 2.0: PQ + Gumbel-STE"] --> W2["InfoNCE + 批平均熵多样性损失"]
    end

    subgraph P2["范式 2: 离线迭代聚类"]
        H1["HuBERT / WavLM: 冻结 K-means 标签"] --> H2["仅掩码区低温余弦交叉熵 + 混叠去噪"]
    end

    subgraph P3["范式 3: 随机投影与超大规模多语"]
        B1["BEST-RQ / USM / XEUS / w2v-BERT 2.0"] --> B2["冻结单位球投影或 stop_gradient 在线串联"]
    end

    subgraph P4["范式 4: 通用音频谱块迭代与高掩码 MAE"]
        E1["BEATs / Dasheng 1.2B / EAT"] --> E2["75%-80% 高掩码 + 反向蒸馏或 M=16 克隆复用"]
    end

    subgraph P5["范式 5: 潜空间联合嵌入预测 JEPA"]
        J1["Audio-JEPA / WavJEPA / GMM-S-JEPA"] --> J2["EMA 潜空间块预测 + 冻结 GMM 软后验锚定"]
    end

    subgraph P6["范式 6: 音节级低帧率与全领域统一"]
        U1["Sylber / USAD 2.0 / SPEAR"] --> U2["4.27 Hz 音节段平均自蒸馏或双域多教师蒸馏"]
    end
```

为避免流于模型名录，本章对上述六大范式严格遵循**五段式零黑盒剖析协议**：**输入张量与下采样形状 → 掩码协议与覆盖率 → 目标生成与防坍缩机理 → 零跳步损失公式与 1D 数值手算 → 反向梯度流与可证伪失效边界**。读完本章后，你不仅能够手算每类损失的梯度方向与算力账本，还能在真实语音、多语与声景工程中精准选型与排障。

---

<a name="sec-8-2"></a>

## 8.2 对比学习与离线聚类路线：wav2vec 2.0、HuBERT 与 WavLM

语音自监督的第一波里程碑全部围绕 `16 kHz` 单声道原始波形展开。wav2vec 2.0、HuBERT 与 WavLM 三代架构共享同一套 7 层一维时间卷积前端，却在“离散目标怎样构造”以及“怎样抵抗多人抢话与强噪声”上走出了三条迥异的技术路径。

<a name="sec-8-2-1"></a>

### 8.2.1 wav2vec 2.0：乘积量化、Gumbel-STE、多样性损失与同句负采样隐蔽碰撞

**wav2vec 2.0**（Baevski et al., `arXiv:2006.11477`）首次证明仅凭数万小时无标注语音预训练，配合极少量标注数据即可媲美传统全监督混合系统。它的完整张量流与数学机制如下。

**输入张量、320× 下采样与卷积相对位置编码**。原始 `16 kHz` 单声道波形 $\mathbf{x} \in \mathbb{R}^{B \times N}$ 经 7 层一维卷积提取局部声学特征，各层卷积核宽依次为 `10, 3, 3, 3, 3, 2, 2`，步幅依次为 `5, 2, 2, 2, 2, 2, 2`。累积下采样倍率为 $5 \times 2^6 = \mathbf{320}$ 采样点，对应精确步移 `320 / 16000 = 20 ms`（帧率 `50 Hz`）；按多层感受野递推可知入口单帧视野恰好覆盖 **`400` 采样点（`25 ms`）**，用端到端可学习卷积复现了经典短时傅里叶分析的 `25 ms` 窗宽与 `20 ms` 帧移。

卷积前端输出潜序列 $\mathbf{Z} \in \mathbb{R}^{B \times T \times 512}$，再经线性投影映射至 `768` 维（Base，12 层，约 `95M` 参数）或 `1024` 维（Large，24 层，约 `317M` 参数）。在进入上下文 Transformer 之前，wav2vec 2.0 放弃了静态正弦绝对位置编码，改用一层**核宽 `128`、分组数 `16` 的一维分组卷积**（覆盖约 `2.56 s` 邻域上下文）叠加残差，充当平移等变的相对位置编码器。

**掩码协议**。对输入上下文 Transformer 的潜特征序列 $\mathbf{Z}$，以概率 $p = 0.065$ 在时间轴上随机挑选掩码起点，自每个起点向后连续遮蔽 $M = 10$ 帧（约 `200 ms`，跨越 1～2 个音素），允许不同掩码跨度重叠，最终平均约有 **`49%`** 的时间步被替换为全局共享的可学习掩码向量 $\mathbf{m}_{\mathrm{mask}}$。关键边界在于：被遮蔽的是送入 Transformer 上下文分支的 $\mathbf{Z}$，而另一条并行的量化分支看到的始终是未遮蔽的原始 $\mathbf{Z}$。

**目标生成、Gumbel-Softmax 直通估计与多样性防坍缩**。为将连续潜特征 $\mathbf{z}_t$ 离散化为监考目标 $\mathbf{q}_t$，wav2vec 2.0 采用**乘积量化（Product Quantization, PQ）**：维护 $G = 2$ 个独立码本，每组含 $V = 320$ 个码字向量 $\mathbf{e}_{g,v} \in \mathbb{R}^{d_q / G}$，将两组选出的码字拼接并线性投影为最终目标 $\mathbf{q}_t$（理论离散状态高达 $320^2 = 102{,}400$ 种）。由于硬索引操作 $\arg\max$ 梯度为零，模型引入 **Gumbel-Softmax 直通估计器**（Jang et al., `arXiv:1611.01144`）：前向严格执行硬 `argmax` 取唯一码字，反向则借带温度 $T_g$ 的软分布梯度直接回传（训练中 $T_g$ 从 `2.0` 按指数退火至 `0.5`）。同时挂入**批平均熵多样性损失** $\mathcal{L}_d$ 与 CNN 输出特征 $\ell_2$ 惩罚 $\mathcal{L}_f$，防止码本死锁与卷积潜特征幅值发散：

$$
\begin{aligned}
p_{g,v}(\mathbf{z}_t) &= \frac{\exp\!\bigl((l_{g,v} + n_v)/T_g\bigr)}{\sum_{k=1}^{V}\exp\!\bigl((l_{g,k} + n_k)/T_g\bigr)}, \qquad
\mathcal{L}_m = -\sum_{t \in \mathcal{M}} \ln \frac{\exp\!\bigl(\operatorname{sim}(\mathbf{c}_t, \mathbf{q}_t)/T_{\mathrm{con}}\bigr)}{\sum_{\tilde{\mathbf{q}} \in \mathcal{Q}_t}\exp\!\bigl(\operatorname{sim}(\mathbf{c}_t, \tilde{\mathbf{q}})/T_{\mathrm{con}}\bigr)}, \\
\mathcal{L}_d &= \frac{1}{GV}\sum_{g=1}^{G}\sum_{v=1}^{V}\bar{p}_{g,v}\ln \bar{p}_{g,v}, \qquad
\mathcal{L}_{\mathrm{w2v2}} = \mathcal{L}_m + \alpha_{\mathrm{div}}\,\mathcal{L}_d + \alpha_f\,\mathcal{L}_f
\end{aligned} \tag{8-1}
$$

> **符号速译**：$l_{g,v}$ 为帧 $\mathbf{z}_t$ 对第 $g$ 组第 $v$ 个码字的投影打分；$n_v = -\ln(-\ln u_v)$ 为独立标准 Gumbel 噪声，其中 $u_v \sim \mathcal{U}(0, 1)$；$T_g$ 为 Gumbel 退火温度；$\mathbf{c}_t$ 为掩码帧 $t \in \mathcal{M}$ 经 Transformer 输出的上下文向量，$\mathbf{q}_t$ 为同位置量化目标，$\operatorname{sim}(\mathbf{a}, \mathbf{b}) = \mathbf{a}^\top\mathbf{b}/(\|\mathbf{a}\|_2\|\mathbf{b}\|_2)$ 为余弦相似度；$\mathcal{Q}_t = \{\mathbf{q}_t\} \cup \{\tilde{\mathbf{q}}_1, \dots, \tilde{\mathbf{q}}_K\}$ 包含 1 个正例与 $K = 100$ 个同句掩码区负例，对比温度固定为 $T_{\mathrm{con}} = 0.1$；$\bar{p}_{g,v}$ 为当前批次所有帧无噪软概率的均值；$\alpha_{\mathrm{div}} = 0.1$ 为多样性权重，$\mathcal{L}_f = \frac{1}{BT}\sum_{b,t}\|\mathbf{z}_{b,t}\|_2^2$ 为 CNN 特征范数惩罚（$\alpha_f$ 常取 `10`）。

**1 分钟 1D 手算例（4 码批平均熵多样性损失与恢复梯度）**。设极简码本 $G = 1, V = 4$，考察三种码本分布代入式 (8-1) 中的 $\mathcal{L}_d$（最小化 $\mathcal{L}_d$ 等价于最大化批平均香农熵 $H(\bar{p}) = -\sum_v \bar{p}_v \ln \bar{p}_v$）：

- **健康均匀态** $\bar{\mathbf{p}} = [0.25, 0.25, 0.25, 0.25]$：批平均熵 $H = -4 \times 0.25 \ln 0.25 = \ln 4 \approx \mathbf{1.3863}$，$\mathcal{L}_d = -\frac{1}{4}\ln 4 \approx \mathbf{-0.3466}$；
- **偏斜退化态** $\bar{\mathbf{p}} = [0.70, 0.10, 0.10, 0.10]$：批平均熵跌至 $H \approx \mathbf{0.9404}$，$\mathcal{L}_d \approx \mathbf{-0.2351}$；
- **单码死锁坍缩态** $\bar{\mathbf{p}} = [1.0, 0.0, 0.0, 0.0]$：批平均熵暴跌为 $H = \mathbf{0.0000}$，$\mathcal{L}_d = \mathbf{0.0000}$。

对任意码字求偏导得 $\partial \mathcal{L}_d / \partial \bar{p}_v = (\ln \bar{p}_v + 1)/V$。在偏斜态下，高频码字 $\bar{p}_1 = 0.70$ 的梯度为 $(\ln 0.70 + 1)/4 \approx \mathbf{+0.1608} > 0$（梯度下降压低其选择率），而冷门码字 $\bar{p}_2 = 0.10$ 的梯度为 $(\ln 0.10 + 1)/4 \approx \mathbf{-0.3256} < 0$（梯度下降强力抬升其激活率），如同一根双向弹簧把拥挤在单码上的概率质量推回休眠码字。

**同句负采样为何必然导致隐蔽假负例碰撞（精确概率推导）**。wav2vec 2.0 规定 $K = 100$ 个负例全部从**同一条语音的其他掩码时间步**随机抽取。设单条 `10 s` 语音总计 `500` 帧，按 `49%` 掩码率共有 $N_{\mathcal{M}} \approx 245$ 个掩码帧。人类自然语流中一个长元音（如 `/a:/`）或静音停顿往往连续持续 `160–240 ms`（占 `8–12` 帧），且同一句内常多次重复相同高频音素或静音段。设同句其余掩码帧中与当前帧 $t$ 声学和音素完全一致的帧共有 $m$ 个，不放回随机抽取 $K$ 个负例时，至少抽中 1 个**真同类被误标为负例（隐蔽假负例碰撞）**的概率为：

$$
P_{\mathrm{coll}}(K, m, N_{\mathcal{M}}) = 1 - \prod_{j=0}^{K-1}\left(1 - \frac{m}{N_{\mathcal{M}} - 1 - j}\right) \approx 1 - \left(1 - \frac{m}{N_{\mathcal{M}} - 1}\right)^K \tag{8-2}
$$

> **符号速译**：$N_{\mathcal{M}}$ 为同句掩码帧总数；$m$ 为同句其余掩码帧中与目标帧 $t$ 属于同一音素稳态段或静音段的帧数；$K$ 为同句采样负例个数（wav2vec 2.0 默认 $K = 100$）；$P_{\mathrm{coll}}$ 为至少发生一次隐蔽碰撞的概率。

**10 秒手算碰撞率**：取 $N_{\mathcal{M}} = 245$、仅考虑当前长元音段内其余 $m = 8$ 个同音素掩码帧、抽 $K = 100$ 个负例，代入式 (8-2) 近似项得 $P_{\mathrm{coll}} \approx 1 - (1 - 8/244)^{100} \approx \mathbf{96.4\%}$（无放回超几何精确乘积为 **`98.6%`**）！也就是说，**超过九成六的训练步都在拿几乎一模一样的同类声学帧当负样本强行拉远**。这直接造成 InfoNCE 梯度内部互搏、拉低模型对同音素长程一致性的聚拢能力，也成为下一代 HuBERT 彻底抛弃对比负采样的根本动因。

<div class="sim-embed-card" data-sim-src="../assets/readme/lab/lab01_mel_rvq_codec.html?embed=1&amp;tab=vq" data-sim-title="Lab-01 交互实验室：向量量化码本使用率、死码坍缩与多样性均衡">
  <div class="sim-embed-bar">
    <div class="sim-embed-info">
      微模拟器：Lab-01 听觉前端与量化实验室——VQ 码本利用率与死码坍缩直觉
      <span class="sim-embed-sub">按需加载 · 直观观察连续声学向量在离散码本中的落点分布，体验死码坍缩与批平均熵多样性均衡</span>
    </div>
    <div class="sim-embed-actions">
      <button type="button" class="sim-activate-btn" aria-expanded="false">点击展开交互微模拟器</button>
      <a href="../assets/readme/lab/lab01_mel_rvq_codec.html?tab=vq" target="_blank" rel="noopener">新窗口打开</a>
    </div>
  </div>
  <div class="sim-embed-stage"></div>
</div>

<a name="sec-8-2-2"></a>

### 8.2.2 HuBERT：两阶段迭代聚类与仅掩码区交叉熵的语言学涌现机理

为彻底根治 wav2vec 2.0 的在线量化震荡与同句假负例碰撞，**HuBERT**（Hidden-Unit BERT，Hsu et al., `arXiv:2106.07447`）提出了一套极其稳健的解题范式：**把“离线发现离散声学单元”与“掩码预测上下文表征”在时间上彻底拆离，还原成无负采样的标准离散多分类填空**。

**输入张量与掩码协议**。HuBERT 沿用 wav2vec 2.0 同款 `16 kHz` 原始波形与 7 层 `320×` 步幅 CNN 前端，输出 `50 Hz` 潜序列 `(B, T, 512)` 进入 12 层（Base，`95M`）、24 层（Large，`317M`）或 48 层（X-Large，`1B`）Transformer。掩码参数微调为起始概率 $p = 0.08$、连续跨度 $M = 10$ 帧，平均覆盖约 `50%` 时间步。

**目标生成与防坍缩机制（两阶段离线迭代 K-means）**。在每一轮预训练启动前，目标伪标签由完全独立的离线 Mini-batch K-means 预先算出并刻成只读标签，神经网络在训练期零权限篡改出题器：

1. **阶段一（MFCC 冷启动，$K = 100$）**：对无标注语音提取经典 39 维 MFCC（13 维静态 + 一阶差分 + 二阶差分），离线聚成 $K = 100$ 个粗糙声学簇，得到静态帧级标签 $z_t^{(1)}$，从零训练第 1 代 HuBERT-Base。尽管 MFCC 只看单帧局部频谱包络、音素纯度偏低，但已足够提供跨话语一致的全局伪类别。
2. **阶段二（中层上下文特征重聚类，$K = 500$）**：第 1 代模型停训并冻结后，抽取全量语料**第 6 层**隐状态（经 6 层全局自注意力洗礼，音素纯度已远超原始 MFCC），离线重新聚类为 $K = 500$ 个精细隐单元 $z_t^{(2)}$，再从头训练第 2 代 HuBERT-Base 与 Large（在 `60,000 h` Libri-Light 上可进一步抽第 2 代第 9 层做第 3 轮精炼）。

![图96 三类自监督掩码预测机制对比：HuBERT/WavLM 离线聚类、BEST-RQ 随机投影量化与 Audio-MAE/BEATs 二维谱块建模](../figures/fig96_concept_ssl_masking_hubert_beats.png)

*图 96 横向对照离线迭代聚类（HuBERT / WavLM）、冻结随机投影（BEST-RQ）与二维谱块建模（Audio-MAE / BEATs）三类监考路径的结构差异。*

**精确损失公式与“仅在掩码区算交叉熵”的数学必然性**。HuBERT 在顶层输出 $\mathbf{o}_t \in \mathbb{R}^{d_c}$ 后接线性投影 $\mathbf{W}_p \in \mathbb{R}^{256 \times d_c}$，计算其与 $K$ 个可学习 256 维类别原型 $\mathbf{e}_c$ 的低温余弦相似度，定义掩码与非掩码加权交叉熵：

$$
\begin{aligned}
p(c \mid \mathbf{o}_t) &= \frac{\exp\!\bigl(\operatorname{sim}(\mathbf{W}_p \mathbf{o}_t,\, \mathbf{e}_c) / T_{\mathrm{hub}}\bigr)}{\sum_{k=1}^{K}\exp\!\bigl(\operatorname{sim}(\mathbf{W}_p \mathbf{o}_t,\, \mathbf{e}_k) / T_{\mathrm{hub}}\bigr)}, \\
\mathcal{L}_m &= -\sum_{t \in \mathcal{M}} \ln p(z_t \mid \mathbf{o}_t), \qquad
\mathcal{L}_u = -\sum_{t \notin \mathcal{M}} \ln p(z_t \mid \mathbf{o}_t), \qquad
\mathcal{L}_{\mathrm{HuBERT}} = \alpha\,\mathcal{L}_m + (1 - \alpha)\,\mathcal{L}_u
\end{aligned} \tag{8-3}
$$

> **符号速译**：$\mathbf{W}_p \in \mathbb{R}^{256 \times d_c}$ 为 256 维投影矩阵；$\mathbf{e}_c \in \mathbb{R}^{256}$ 为第 $c$ 个隐单元原型的可学习向量；$T_{\mathrm{hub}} = 0.1$ 为低温余弦缩放系数；$\mathcal{M}$ 为掩码帧集合，$z_t \in \{1, \dots, K\}$ 为离线冻结聚类号；$\alpha \in [0, 1]$ 平衡掩码损失 $\mathcal{L}_m$ 与非掩码损失 $\mathcal{L}_u$。

这里藏着两条决定成败的数学规律。**第一，余弦温度必须压至 $T_{\mathrm{hub}} = 0.1$**：由于余弦相似度值域被锁死在 $[-1, 1]$，设 $K = 100$ 类，即便模型把真类余弦拉到满分 `+1.0`、其余 `99` 类压至 `0.0`，不缩放（$T_{\mathrm{hub}} = 1.0$）时真类概率也仅有 $e^1/(e^1 + 99) \approx \mathbf{2.67\%}$，交叉熵损失高达 `3.62`；除以 $T_{\mathrm{hub}} = 0.1$ 后打分放大 10 倍，真类概率立刻跃升至 $e^{10}/(e^{10} + 99) \approx \mathbf{99.55\%}$，梯度锐度立竿见影。

**第二，正式训练必须锁定 $\alpha = 1$（仅在掩码区计算交叉熵）**：如果允许 $\alpha < 1$ 在可见帧 $t \notin \mathcal{M}$ 上也回传梯度，由于前端 CNN 已经完整携带着该帧的局部 MFCC 频谱指纹，Transformer 只需学会一条偷懒的浅层“恒等直通捷径”就能把 $\mathcal{L}_u$ 压到极低，完全不必整合左右上下文。只有强制 $\alpha = 1$ 屏蔽全部可见帧损失，令每一条梯度都从被涂黑的 `200 ms` 盲区反向涌出，网络才能被迫从前后音节的协同发音、词法搭配和句法结构去反推盲区音素——**语言学上下文建模由此被硬生生“逼”了出来**。

**反向梯度流与工程失效边界**。反向梯度仅由 $t \in \mathcal{M}$ 回流更新 $\mathbf{W}_p$、$\mathbf{e}_c$、Transformer 与 CNN，聚类目标 $z_t$ 侧恒为零梯度。其工程失效边界有二：① 超过 `100k h` 语料时，停训提中层特征落盘再跑分布式 K-means 会触发沉重 I/O 墙；② 预训练仅覆盖干净单人朗读，遇到多人抢话或咖啡馆强背景干扰时表征鲁棒性不足。

<a name="sec-8-2-3"></a>

### 8.2.3 WavLM：门控相对位置偏置（GRPB）与话语混叠去噪预训练

**WavLM**（Chen et al., `arXiv:2110.13900`）精准攻破了 HuBERT 面对真实多说话人混叠与背景噪声的软肋。它继承了 HuBERT 零坍缩的离线聚类骨架，但在数据构造与注意力算子上完成了两项教科书级改造，使其一举同时称霸语音识别、说话人验证与多说话人分离（详见第 14 章）全栈任务。

**在线话语混叠去噪协议（Utterance Mixing）**。WavLM 保留 `16 kHz` 波形与 7 层 `320×` CNN（`50 Hz`），在训练批次构造阶段以固定概率（如 `20%`）对主说话人干净语音 $x_{\mathrm{prim}}$ 动态混入环境噪声或同批次另一说话人干扰片段 $x_{\mathrm{sec}}$，但目标标签仍严格锁定为**混叠之前纯净主说话人的离线 HuBERT K-means 簇号 $z_t^{\mathrm{prim}}$**。为保证“谁是主说话人”永无二义性，协议施加一条硬几何约束——**干扰人声重叠时长必须严格小于主语音总时长的一半**（$\rho_{\mathrm{ovl}} < 0.5$）：

$$
x_{\mathrm{mix}}[n] = x_{\mathrm{prim}}[n] + \gamma_{\mathrm{mix}}\, x_{\mathrm{sec}}[n], \qquad
\gamma_{\mathrm{mix}} = \frac{\mathrm{RMS}(x_{\mathrm{prim}})}{\mathrm{RMS}(x_{\mathrm{sec}})} \cdot 10^{-\mathrm{SNR}_{\mathrm{dB}}/20}, \qquad
\rho_{\mathrm{ovl}} = \frac{L_{\mathrm{sec}}}{L_{\mathrm{prim}}} < 0.5 \tag{8-4}
$$

> **符号速译**：$x_{\mathrm{prim}}, x_{\mathrm{sec}}$ 分别为主说话人纯净波形与截取的干扰人声或噪声段；$\gamma_{\mathrm{mix}}$ 为按目标信噪比 $\mathrm{SNR}_{\mathrm{dB}}$（常在 `[-5, 5] dB` 或 `[-5, 20] dB` 随机抽样）计算的振幅缩放系数；$L_{\mathrm{sec}}, L_{\mathrm{prim}}$ 为干扰段与主话语时长，$\rho_{\mathrm{ovl}} < 0.5$ 确保主说话人在整段录音中时长严格占优。

这一反转设计的威力在于：当主说话人的某段 `200 ms` 恰好被遮蔽且叠着旁人插话时，编码器**必须先从前后未重叠区域锁定主说话人的声纹音色指纹，再在混叠区主动滤掉干扰说话人，才能猜中纯净主说话人的离散簇号**。一套权重由此同时练就了音素建模、声纹锁定与单通道去噪去混叠三项绝活。

**门控相对位置偏置（GRPB）精确推导与 1 分钟数值手算**。静态相对位置偏置对语音中所有帧施加相同距离衰减，然而清爆破音起音只需关注前后 `2–3` 帧，而锁定主说话人声纹往往要跨越上百帧。WavLM 因此在自注意力中引入**门控相对位置偏置（Gated Relative Position Bias, GRPB）**，由当前帧查询向量 $\mathbf{q}_i$ 动态门控静态桶偏置 $d_{i-j}$：

$$
\begin{aligned}
g_i^{(\mathrm{update})} &= \sigma\!\bigl(\mathbf{u}^\top \mathbf{q}_i\bigr), \qquad
g_i^{(\mathrm{reset})} = \sigma\!\bigl(\mathbf{w}_{\mathrm{rst}}^\top \mathbf{q}_i\bigr), \\
\tilde{r}_{i-j} &= \omega_{\mathrm{grpb}}\, g_i^{(\mathrm{reset})}\, d_{i-j}, \qquad
r_{i-j}^{\mathrm{gated}} = d_{i-j} + g_i^{(\mathrm{update})}\, d_{i-j} + \bigl(1 - g_i^{(\mathrm{update})}\bigr)\,\tilde{r}_{i-j}, \\
a_{ij} &= \frac{\mathbf{q}_i^\top \mathbf{k}_j}{\sqrt{d_k}} + r_{i-j}^{\mathrm{gated}}
\end{aligned} \tag{8-5}
$$

> **符号速译**：$\mathbf{q}_i, \mathbf{k}_j \in \mathbb{R}^{d_k}$ 为查询与键向量；$d_{i-j} \in \mathbb{R}$ 为按距离分桶查表得到的静态相对位置偏置；$\mathbf{u}, \mathbf{w}_{\mathrm{rst}} \in \mathbb{R}^{d_k}$ 为更新门与重置门的可学习投影向量；$\sigma(\cdot)$ 为 Sigmoid 激活；$\omega_{\mathrm{grpb}} \in \mathbb{R}$ 为可学习缩放标量；$a_{ij}$ 为注入门控偏置后的注意力打分。损失函数与式 (8-3) 同构（$\alpha = 1, T_{\mathrm{hub}} = 0.1$），输入换为混叠波形隐状态 $\mathbf{o}_t^{\mathrm{mix}}$、目标锚定纯净主说话人标签 $z_t^{\mathrm{prim}}$。

**1 分钟手算退化极限**：取某远距帧静态桶偏置 $d_{i-j} = -2.0$、缩放标量 $\omega_{\mathrm{grpb}} = -0.5$。若当前帧为需要强局部聚焦的辅音起音，更新门打开 $g_i^{(\mathrm{update})} = 1.0$，第三项归零，得 $r_{i-j}^{\mathrm{gated}} = -2.0 + (-2.0) = \mathbf{-4.0}$，远距衰减惩罚加倍，注意力锁死在局部窗内；若当前帧需要跨越干扰说话人去回溯百帧之外的主说话人音色，更新门关闭 $g_i^{(\mathrm{update})} = 0.0$ 且重置门打开 $g_i^{(\mathrm{reset})} = 1.0$，得 $\tilde{r}_{i-j} = (-0.5)(-2.0) = +1.0$，最终 $r_{i-j}^{\mathrm{gated}} = -2.0 + 1.0 = \mathbf{-1.0}$，远距惩罚直接减半，放行长程声纹对齐！

**多说话人对话、流式日志与同性别冒认真声对照试听（各段原始许可按 `MANIFEST_REAL.json` 分别标注，全组共享导出增益 `0.869503`；试听前请先调低音量）**。下面 5 段真实录音直观呈现了 WavLM 混叠预训练与 GRPB 门控在多语者自然轮转、快速切话、流式日志与同性别冒认上的核心声学挑战：

| 音频编号与直链 | 浏览器试听控件 | 时长 | 真实声学来源与说话人条件（`MANIFEST_REAL.json` 实盘口径） | SSL 表征听辨焦点 |
|---|---|---:|---|---|
| [rb_t2_01.ogg](../assets/audio/real_bench/part1/rb_t2_01.ogg) | <audio controls preload="none" src="../assets/audio/real_bench/part1/rb_t2_01.ogg"></audio> | `15.00 s` | MagicData-RAMC 真实中文双人面对面自然对话（公开数据集） | 真实环境下的自然话轮交替与两说话人音色对比标尺 |
| [rb_t2_03.ogg](../assets/audio/real_bench/part1/rb_t2_03.ogg) | <audio controls preload="none" src="../assets/audio/real_bench/part1/rb_t2_03.ogg"></audio> | `2.39 s` | Dynamic-SUPERB LibriTTS SpeakerCounting 4 说话人真实快速切换（公开数据集） | 短时高密度 4 语者切换与并发下，检验 GRPB 跨帧声纹锚定 |
| [rb_t2_04.ogg](../assets/audio/real_bench/part1/rb_t2_04.ogg) | <audio controls preload="none" src="../assets/audio/real_bench/part1/rb_t2_04.ogg"></audio> | `3.77 s` | 同语者近讲清晰注册样本（`Public Domain Mark 1.0`） | 作为近讲清晰参考，与下方同性别冒认负样本对照声纹区分度 |
| [rb_t2_05.ogg](../assets/audio/real_bench/part1/rb_t2_05.ogg) | <audio controls preload="none" src="../assets/audio/real_bench/part1/rb_t2_05.ogg"></audio> | `13.69 s` | NVIDIA Streaming Sortformer 官方多说话人流式日志测试录音（官方公开样本） | 跨段多说话人持续流式日志场景，检验长程声纹追踪与抗漂移 |
| [rb_t2_06.ogg](../assets/audio/real_bench/part1/rb_t2_06.ogg) | <audio controls preload="none" src="../assets/audio/real_bench/part1/rb_t2_06.ogg"></audio> | `3.47 s` | 跨语者同性别冒认负样本（`Public Domain Mark 1.0`） | 近音域同性别对照，检验中浅层声纹区分度 |

**工程失效边界**。WavLM 将单通道抗噪与全栈语音表征推上高峰，但仍有两处硬边界：① 底层 1D `16 kHz` 语音先验不擅处理宽带多声部音乐与非人声环境声景；② 离线 K-means 聚类流水线在突破百万小时、数百语种时依然存在沉重的分布式落盘与重聚类瓶颈。

---

<a name="sec-8-3"></a>

## 8.3 随机投影与超大规模多语派：BEST-RQ、Google USM、w2v-BERT 2.0 与 XEUS

当工业预训练规模从数万小时跃升至数百万甚至上千万小时、语种从英语扩展到数百乃至数千种语言时，HuBERT / WavLM 的多轮离线重聚类彻底变成了运维噩梦。工业界由此开辟出两大免离线重聚类的超大规模扩展体系：以 **BEST-RQ → Google USM** 为代表的冻结随机投影路线，以及以 **w2v-BERT 2.0 → XEUS** 为代表的在线双损失串联与多任务去噪路线。

<a name="sec-8-3-1"></a>

### 8.3.1 BEST-RQ：冻结随机投影与高信噪比伪标签的零跳步几何证明

**BEST-RQ**（BERT-based Speech pre-Training with Random-projection Quantizer，Chiu et al., `arXiv:2202.01855`）给出了自监督语音史上最具颠覆性的极简设计：**彻底取消离线聚类与可训练量化器——仅用一套随机初始化后终生冻结的投影矩阵与随机码本，就能把梅尔谱切分成高信噪比伪标签，单轮交叉熵平滑扩展至千万小时多语语料**。

![图 PF-V4-090：BEST-RQ 冻结随机投影矩阵与冻结随机码本自监督架构原图（源自 arXiv:2202.01855）](../figures/papers/v4_pool/PF-V4-090_best_rq.png)

*图 PF-V4-090 原图导读（Chiu et al., 2022，`arXiv:2202.01855`）：底部未遮蔽梅尔谱分走双路——左路经 `Masking` 涂白大块连续时频段送入 `ASR Encoder`（Conformer 骨干），在掩码位置预测离散索引序列（如 `897, 139, 23, 4981, 2750, 6079`）；右路将原始梅尔块送入蓝色标注为 `random init, frozen` 的 `Projection` 矩阵，再在同样 `random init, frozen` 的 `codebook` 中做最近邻查表产出目标 `index`，全过程右路零梯度、零更新。*

**输入张量与 25 Hz 帧对齐**。BEST-RQ 直接消费 `80` 维 `100 Hz` 对数梅尔频谱，先做逐维零均值单位方差归一化。标签支路把连续 `4` 帧沿通道拼接为 `320` 维、`25 Hz`（每步 `40 ms`）的块向量 $\mathbf{x}_t \in \mathbb{R}^{320}$；编码器支路将梅尔谱经 2 层步幅卷积（累计 `4×` 时间下采样）对齐到同样 `25 Hz` 后送入 Conformer 骨干。掩码协议按约 `400 ms`（`40` 帧）块长覆盖 `40%～60%` 时间轴，并用均值 `0`、标准差 `0.1` 的微小高斯噪声替换被遮蔽帧，既抹除原频谱线索，又防止大面积恒零破坏前端卷积与归一化统计。

![图10 五类典型音频卷积前端的累积帧步长、纯卷积感受野与帧间重叠因子对比](../figures/fig10_ch02_ssl_stride_rf_compare.png)

*图 10 对照 `320×` 波形 CNN 前端与梅尔谱 `4×` 步幅卷积前端在累积步长、感受野与帧间重叠倍率上的设计权衡。*

**零跳步证明：为什么冻结随机投影即可提供高信噪比伪标签？** 记冻结随机投影矩阵 $\mathbf{A} \in \mathbb{R}^{d_c \times 320}$（Xavier 初始化，常取 $d_c = 16$，也可取随机正交基）与冻结随机码本 $\mathbf{C} = \{\mathbf{c}_v\}_{v=1}^V \subset \mathbb{R}^{d_c}$（标准正态初始化，常取 $V = 8{,}192$）。BEST-RQ 对投影向量和全部码字同步施加 $\ell_2$ 单位球归一化并取欧氏最近邻作为硬标签 $y_t$：

$$
\begin{aligned}
\hat{\mathbf{u}}_t &= \frac{\mathbf{A}\mathbf{x}_t}{\|\mathbf{A}\mathbf{x}_t\|_2}, \qquad
\hat{\mathbf{c}}_v = \frac{\mathbf{c}_v}{\|\mathbf{c}_v\|_2}, \qquad
y_t = \arg\min_{v \in \{1, \dots, V\}} \left\|\hat{\mathbf{u}}_t - \hat{\mathbf{c}}_v\right\|_2 = \arg\max_{v \in \{1, \dots, V\}} \hat{\mathbf{u}}_t^\top \hat{\mathbf{c}}_v, \\
\mathcal{L}_{\mathrm{BEST\text{-}RQ}} &= -\frac{1}{|\mathcal{M}|}\sum_{t \in \mathcal{M}} \ln \operatorname{Softmax}\!\bigl(\mathbf{W}_{\mathrm{cls}}\mathbf{h}_t\bigr)_{y_t}
\end{aligned} \tag{8-6}
$$

> **符号速译**：$\mathbf{x}_t \in \mathbb{R}^{320}$ 为 4 帧堆叠并做过零均值单位方差归一化的梅尔块向量；$\mathbf{A} \in \mathbb{R}^{d_c \times 320}$ 与 $\mathbf{C} \in \mathbb{R}^{V \times d_c}$ 从第 0 步起终生冻结；$\hat{\mathbf{u}}_t, \hat{\mathbf{c}}_v \in \mathbb{S}^{d_c - 1}$ 为单位超球面向量；$\mathbf{h}_t$ 为编码器在掩码步 $t \in \mathcal{M}$ 输出的 `25 Hz` 隐状态；$\mathbf{W}_{\mathrm{cls}}$ 为线性分类头。

这套看似“掷骰子”的机制之所以能产出极高信噪比的伪标签，背后有三条严密的几何定理串联支撑：

1. **Johnson-Lindenstrauss（JL）保距不变性**：对独立同分布高斯或随机正交投影矩阵 $\mathbf{A}$，任意两段归一化声学特征 $\mathbf{x}_a, \mathbf{x}_b \in \mathbb{R}^{320}$ 在投影前后满足 $\mathbb{E}[\|\mathbf{A}(\mathbf{x}_a - \mathbf{x}_b)\|_2^2] \propto \|\mathbf{x}_a - \mathbf{x}_b\|_2^2$，且大概率保持成对夹角秩序。因此同一音素的不同发音实例（原本在梅尔空间紧挨成簇）经 $\mathbf{A}$ 投影后依然紧密聚拢，高概率落入同一个随机码字划定的超球面 Voronoi 胞腔；而清擦音 `/s/` 与浊元音 `/a/` 频谱距离悬殊，在投影后必然落入相距甚远的胞腔。
2. **单位超球面归一化消除响度噪声**：把 $\mathbf{A}\mathbf{x}_t$ 除以其 $\ell_2$ 范数，直接剥离了说话人距离麦克风远近、录音增益高低带来的纯标量幅值缩放 $\kappa > 0$（因为 $\frac{\mathbf{A}(\kappa \mathbf{x}_t)}{\|\mathbf{A}(\kappa \mathbf{x}_t)\|_2} \equiv \hat{\mathbf{u}}_t$ 精确不变），只保留频谱包络的“方向几何形状”，大幅抬高了标签信噪比。
3. **终生冻结彻底锁死坍缩**：$\mathbf{A}$ 与 $\mathbf{C}$ 零梯度、零通信，即使有 `70%` 随机胞腔在自然语音中从不命中，只要其余上千个活跃 Voronoi 胞腔构成稳定且几何一致的声学空间剖分，编码器为了在 `400 ms` 掩码黑洞内猜准胞腔号，就必须学透音素转移与长程语言规律。

**1 分钟 2D 单位圆手算验证**：设 $d_c = 2$、4 个冻结码字落在正交坐标轴 $\hat{\mathbf{c}}_1=(1,0), \hat{\mathbf{c}}_2=(0,1), \hat{\mathbf{c}}_3=(-1,0), \hat{\mathbf{c}}_4=(0,-1)$。设同音素两实例投影后为 $(3,4)$ 与 $(6,8)$（音量差 2 倍），异音素实例投影后为 $(-4,3)$。单位化后前两者完全重合于 $(0.6, 0.8)$，与 $\hat{\mathbf{c}}_2$ 内积最大（`0.8 > 0.6`），同获标签 **`2`**；第三样本单位化为 $(-0.8, 0.6)$，与 $\hat{\mathbf{c}}_3$ 内积最大（`0.8`），稳定获标签 **`3`**。

**工程失效边界**：BEST-RQ 对前端梅尔谱逐维均值方差归一化高度敏感——若遗漏归一化导致全部帧偏置在单一正象限，投影向量会扎堆撞进少数几个胞腔引发**静态码本偏斜**；工业改进版 **NVIDIA NEST**（Huang et al., `arXiv:2408.13106`）将 FastConformer `8×` 降采、BEST-RQ 随机投影与广义噪声混叠合体，并在实践中使用多组独立随机码本进一步压低切分方差。

<a name="sec-8-3-2"></a>

### 8.3.2 Google USM、w2v-BERT 2.0 与 XEUS：千万小时多语与四千语种统一底座

依托免重聚类的扩展红利，三款工业级超大规模多语 SSL 将语音表征边界一路推向数百至四千余种语言。

**Google USM（Universal Speech Model，Zhang et al., `arXiv:2303.01037`）**直接把 BEST-RQ 推至 **`2B` 参数、1,200 万小时无标注音频、覆盖 300+ 语种**的工业巅峰。USM 完整流水线分为三阶段：① **Stage 1（BEST-RQ 无监督预训练）**：在 `12M h` 跨 300+ 语种音频上以 16 组并行随机码本（每组 $V = 8{,}192$）训练 32 层 Conformer 编码器，零离线聚类开销；② **Stage 2（多目标有监督预训练 MOST）**：引入约 `28B` 句纯文本语料与语音-文本对齐模块联合训练，把大规模纯文本知识灌入声学编码器；③ **Stage 3（下游识别微调）**：按目标业务接入流式或非流式解码器（详见第 10 章），实现百余语种工业级高精度覆盖。

**w2v-BERT 2.0**（初代见 Chung et al., `arXiv:2108.06209`；2.0 版随 SeamlessM4T / Seamless 发布，`arXiv:2308.11596`, `arXiv:2312.05187`）采用另一条同样免离线重聚类的优雅思路：**在单一 `600M` 参数、24 层 Conformer 主干内，将 wav2vec 2.0 的在线对比量化与 HuBERT 的掩码预测前后串联，并在中间竖起一道 `stop_gradient` 单向防火墙**，在 **450 万小时、143 语种** 上一轮训完：

- **前 12 层（对比出题模块）**：入口未遮蔽卷积特征 $\mathbf{z}_t^{\mathrm{conv}}$ 经乘积量化（Gumbel-STE + 多样性损失）生成在线离散码 ID $z_t^{\mathrm{onl}}$，前 12 层掩码输出 $\mathbf{c}_t^{(12)}$ 与其计算对比损失 $\mathcal{L}_{\mathrm{con}} + \alpha_{\mathrm{div}}\mathcal{L}_{\mathrm{div}}$；
- **后 12 层（深层掩码预测模块）**：继续把前 12 层隐状态推至第 24 层得 $\mathbf{h}_t^{(24)}$，直接以被 `stop_gradient` 锁死的 $z_t^{\mathrm{onl}}$ 为标签计算掩码交叉熵 $\mathcal{L}_{\mathrm{mlm}}$：

$$
\begin{aligned}
z_t^{\mathrm{onl}} &= \operatorname{sg}\!\Bigl(\arg\max_{v}\, p_v\bigl(\mathbf{z}_t^{\mathrm{conv}}\bigr)\Bigr), \\
\mathcal{L}_{\mathrm{mlm}} &= -\frac{1}{|\mathcal{M}|}\sum_{t \in \mathcal{M}} \ln \operatorname{Softmax}\!\bigl(\mathbf{W}_{\mathrm{mlm}}\mathbf{h}_t^{(24)}\bigr)_{z_t^{\mathrm{onl}}}, \\
\mathcal{L}_{\mathrm{w2v\text{-}BERT}} &= \beta_c\bigl(\mathcal{L}_{\mathrm{con}} + \alpha_{\mathrm{div}}\mathcal{L}_{\mathrm{div}}\bigr) + \beta_m\,\mathcal{L}_{\mathrm{mlm}}
\end{aligned} \tag{8-7}
$$

> **符号速译**：$\operatorname{sg}(\cdot)$ 为停止梯度算子（阻断后 12 层掩码损失倒灌回前段量化器引发合谋坍缩）；$\mathbf{z}_t^{\mathrm{conv}}$ 为入口未遮蔽特征；$\mathbf{h}_t^{(24)}$ 为第 24 层掩码输出；$\beta_c, \beta_m$ 平衡前后两段损失权重（默认均取 `1.0`）。

面向 143 语种乃至上千语种的极端长尾时长分布（英语、中文动辄数十万小时，小语种不足十小时），w2v-BERT 2.0、MMS（`arXiv:2305.13516`，1,400+ 语种 1B 底座配 `2.5M` 轻量语种适配器）与 XEUS 均须在数据采样器中引入**温度重采样分布**：

$$
P_L = \frac{D_L^{\gamma}}{\sum_{j=1}^{N_{\mathrm{lang}}} D_j^{\gamma}}, \qquad \gamma \in [0.3,\; 0.5] \tag{8-8}
$$

> **符号速译**：$D_L$ 为第 $L$ 种语种的原始无标注语料时长，$N_{\mathrm{lang}}$ 为总语种数，$\gamma$ 为平滑温度指数。当 $\gamma = 1$ 时按原始时长比例采样，小语种梯度会被彻底淹没；当 $\gamma = 0$ 时完全均匀采样，极小语种会严重过拟合；取 $\gamma = 0.5$（平方根缩放）可将 `10,000 : 1` 的时长悬殊温和压至 `100 : 1`。

**XEUS（Cross-lingual Encoder for Universal Speech，Chen et al., Interspeech 2024）**进一步把开源多语自监督推向 **`4,057` 种语言、超 `1,000,000` 小时**的空前广度。它用 `19` 层 **E-Branchformer**（`arXiv:2210.00077`，并行全局自注意与局部深度卷积门控合并，约 `577M` 参数）替代传统 Transformer，并结合 HuBERT 掩码离散预测与**去混响/去噪波形特征重构双任务目标**：输入音频动态叠加真实背景噪声与房间冲激响应，编码器既要猜出掩码区干净离线聚类标签，又要借辅头预测干净对数梅尔谱，在低资源语种与真实带噪多语基准上展现出极强的跨语种泛化力。

**多语与汉语方言真实语音 SSL 听辨样本（试听前请先调低音量）**。下面 3 段来自公开多语基准 FLEURS 的实录音轨，直观展示不同语系与声调系统（声调语言普通话、九声六调粤语、重音节拍英语）对统一多语 SSL 声学空间覆盖的要求：

| 音频编号与直链 | 浏览器试听控件 | 时长 | 语种与声学特征 | 多语 SSL 听辨焦点 |
|---|---|---:|---|---|
| [v4_04_fleurs_zh_01.ogg](../assets/audio/v4_real/04_asr_simulst_ssl/v4_04_fleurs_zh_01.ogg) | <audio controls preload="none" src="../assets/audio/v4_real/04_asr_simulst_ssl/v4_04_fleurs_zh_01.ogg"></audio> | `10.39 s` | 普通话朗读语句 | 四声基频轮廓连续起伏，检验表征对声调辨义信息的保真 |
| [v4_04_fleurs_yue_01.ogg](../assets/audio/v4_real/04_asr_simulst_ssl/v4_04_fleurs_yue_01.ogg) | <audio controls preload="none" src="../assets/audio/v4_real/04_asr_simulst_ssl/v4_04_fleurs_yue_01.ogg"></audio> | `7.27 s` | 粤语自然语句 | 密集入声促调与多级音高，测试低资源变体共享码本分辨力 |
| [v4_04_fleurs_en_01.ogg](../assets/audio/v4_real/04_asr_simulst_ssl/v4_04_fleurs_en_01.ogg) | <audio controls preload="none" src="../assets/audio/v4_real/04_asr_simulst_ssl/v4_04_fleurs_en_01.ogg"></audio> | `10.57 s` | 英语自然语句 | 辅音连缀与弱读连音，检验跨语系音素空间对齐一致性 |

---

<a name="sec-8-4"></a>

## 8.4 通用音频掩码重建与迭代声学单元派：BEATs、Dasheng 1.2B 与 EAT

走出纯语音世界后，前面所有 1D 语音 SSL 都会在复杂声景中迅速碰壁。物理根源十分清晰：单人语音近似是一条沿时间推进的**一维单声部轨迹**（同一瞬时声道只发一个音素），把频率轴直接压进通道维极为自然；而自然环境音、街头交通、打击乐与影院声景是**二维时频平面上的多源并发纹理**——低频 `120 Hz` 引擎轰鸣、中频人声谈笑与高频 `6 kHz` 鸟鸣或击打瞬态在同一毫秒彼此穿透叠加。面向通用音频的自监督架构由此衍生出 BEATs、Dasheng 1.2B 与 EAT 三条风格鲜明的技术主线。

![图 8-ARCH-1：自监督听觉前端四大路线整机架构对比（WavLM / BEST-RQ / BEATs / EAT-MERT）](../figures/svg/svg_arch_ch02_ssl_wavlm_beats_mert.svg)

*图 8-ARCH-1 将纯语音一维路线（WavLM、BEST-RQ）与通用音频二维谱块路线（BEATs、EAT）并列对照，直观呈现 1D 时间帧 vs 2D 时频块几何以及监考目标的演化。*

<a name="sec-8-4-1"></a>

### 8.4.1 BEATs：16×16 二维谱块与交替反向特征蒸馏 Acoustic Tokenizer

**BEATs**（Bidirectional Encoder representation from Audio Transformers，Chen et al., `arXiv:2212.09058`）指出：像 Audio-MAE（Huang et al., `arXiv:2207.06405`）那样在二维谱图上做像素级重构，容易把大量模型容量消耗在高频随机微噪上；而通用声景又不能套用语音 MFCC 聚类。BEATs 因此构造了**声学离散单元器（Acoustic Tokenizer）与掩码音频模型交替迭代蒸馏**的双轮自举引擎。

![图 PF-V4-096：BEATs 声学 Tokenizer 与音频 SSL 模型交替迭代知识蒸馏闭环原图（源自 arXiv:2212.09058）](../figures/papers/v4_pool/PF-V4-096_beats.png)

*图 PF-V4-096 原图导读（Chen et al., 2023，`arXiv:2212.09058`）：中央 `Unlabeled Audio` 原始音频同时输入左侧 `Acoustic Tokenizer` 与右侧 `Audio SSL Model`；上方金色路径展示冻结的 Tokenizer 向 SSL 模型提供 `Discrete Labels` 训练掩码预测；下方蓝色路径展示停训冻结的 SSL 模型反过来经 `Knowledge Distillation` 指导新一代 Tokenizer 提纯码本，两阶段交替循环 3 轮即全面刷新声景理解纪录。*

**输入张量、75% 高掩码与交替迭代公式**。BEATs 将 `16 kHz` 音频转为 `128` 维、`100 Hz` 梅尔频谱（10 秒补齐为 `992×128` 或 `1024×128`），沿时间与频率双轴切分为互不重叠的 `16×16` 二维谱块（每块 `160 ms × 16` 梅尔带，10 秒共 `496` 块），送入 12 层双向 ViT（`~90M` 参数）。因为 2D 频谱沿频轴和时轴双向平滑冗余，掩码率必须从语音的 `49%` 大幅拉高至 **`75%`** 才能堵死局部插值捷径。

训练循环严格实行“单向冻结、交替演进”：① **第 1 轮冷启动**：借助随机投影 Tokenizer 为谱块打初始离散标，训出第 1 代编码器 $\mathrm{Enc}^{(1)}$；② **反向特征蒸馏训 Tokenizer**：冻结 $\mathrm{Enc}^{(r-1)}$ 当高层语义教师，训练离散码本 Tokenizer 重构教师高层输出 $\mathbf{o}_i^{(r-1)}$（反过来用深层语义洗净底层声学码本）；③ **冻结新 Tokenizer 训第 $r$ 代编码器**：按 75% 掩码交叉熵训练 $\mathrm{Enc}^{(r)}$（后续社区 **OpenBEATs** `arXiv:2507.14129` 进一步开源了全套多域训练配方）：

$$
\begin{aligned}
\mathcal{L}_{\mathrm{tok}}^{(r)} &= \sum_{i=1}^{N_p} \left( \left\| \hat{\mathbf{o}}_i^{(r)} - \operatorname{sg}\!\bigl(\mathbf{o}_i^{(r-1)}\bigr) \right\|_2^2 + \left\| \operatorname{sg}\!\bigl(\mathbf{h}_i^{\mathrm{tok}}\bigr) - \mathbf{e}_{z_i} \right\|_2^2 + \beta_{\mathrm{cmt}} \left\| \mathbf{h}_i^{\mathrm{tok}} - \operatorname{sg}\!\bigl(\mathbf{e}_{z_i}\bigr) \right\|_2^2 \right), \\
\mathcal{L}_{\mathrm{BEATs}}^{(r)} &= -\frac{1}{|\mathcal{M}|}\sum_{i \in \mathcal{M}} \ln P_{\mathrm{Enc}^{(r)}}\!\bigl(z_i^{(r)} \;\big|\; \mathbf{X}_{\setminus \mathcal{M}}\bigr)
\end{aligned} \tag{8-9}
$$

> **符号速译**：$N_p$ 为单条音频切出的 `16×16` 二维谱块总数；$\mathbf{o}_i^{(r-1)}$ 为冻结上一代编码器对第 $i$ 块提取的高层语义特征；$\hat{\mathbf{o}}_i^{(r)}$ 为 Tokenizer 量化后再解码重构的语义特征；$\mathbf{h}_i^{\mathrm{tok}}$ 为量化前编码向量，$\mathbf{e}_{z_i}$ 为查表命中的码本向量，$\beta_{\mathrm{cmt}}$ 为承诺权重（配合 EMA 码本更新防死码）；$\mathcal{M}$ 为 `75%` 掩码块索引集。

**工程失效边界**：BEATs 的 2D 切块把同一 `160 ms` 时间切片沿频轴拆为 `8` 块，既使 10 秒序列拉长至近 `500` 块，又破坏了严格时间递增序，难以直接改造成低延迟流式音频前缀。

<a name="sec-8-4-2"></a>

### 8.4.2 Dasheng 1.2B：全频 1D 时间块 MAE 与 75% 掩码 4×/16× 算力红利

为了同时兼顾通用声景的全频感知与一维严格时间对齐，**Dasheng**（Dinkel et al., `arXiv:2406.06992`，开源规模一路扩至 **`1.2B`** 参数，并支撑全景音频大模型 `MiDashengLM` `arXiv:2508.03983`）提出了一套极其干净的**全频 `64×4` 1D 时间块非对称 MAE** 方案。

![图 PF-88 Dasheng 全频 64×4 1D 时间块 MAE 预训练与下游评测架构原图（CC BY 4.0，源自 arXiv:2406.06992 Fig. 2）](../figures/papers/tier1/PF-88.png)

*图 PF-88 原图导读（Dinkel et al., 2024，`arXiv:2406.06992` Fig. 2，CC BY 4.0）：左侧 `64` 维梅尔频谱经 `Chunkify` 沿时间每 `4` 帧（`40 ms`）连同全频带切为 `25 Hz` 的 1D 竖条块（绿），线性投影并加位置编码 `P1..P6` 后仅将 `25%` 可见块（蓝 `V1, V4`）送入重量级 `DASHENG` 主干；虚线路径上的轻量 `Decoder` 仅在训练期拼回 `75%` 掩码块（橙 `M`）重构频谱计算损失；推理期撤掉解码器，实线直出 `25 Hz` 通用音频表征接下游线性探针（HEAR）或冻结 k-NN 评测。*

**全频 1D 切块与 4× 线性 / 16× 注意力省算账本**。`16 kHz` 音频提取 `64` 维 `100 Hz` 梅尔谱后，不沿频轴拆碎，而是按 `64×4` 整片切为 `25 Hz` 1D 块（10 秒仅 `250` 块，直接砍掉 BEATs 序列长度的一半）。更关键的是非对称 MAE 算力杠杆：预训练期随机遮蔽 **`75%`** 的块，重量级 1.2B 主干**只接收剩下的 `25%` 可见块**！对 10 秒音频（$N = 250$ 块）：

- **线性投影与前馈层（FFN）算力**：从处理 `250` 块骤降至仅处理 $\lceil 0.25 \times 250 \rceil = \mathbf{63}$ 块，**计算量与激活显存直接省 `4×`**；
- **自注意力二次配对算力**：从 $250^2 = \mathbf{62{,}500}$ 暴降至 $63^2 = \mathbf{3{,}969}$，**二次注意力算力缩减 $62{,}500 / 3{,}969 \approx \mathbf{15.7\times}$（理论渐近 $1 / 0.25^2 = \mathbf{16\times}$）**！

依托这笔硬核算力红利，Dasheng 得以在横跨语音、音乐与环境声的 **`272,356 h`** 大规模全领域语料上以块内归一化 MSE（仅对被遮蔽的 `75%` 块结算）训出 `1.2B` 通用音频底座：

$$
\mathcal{L}_{\mathrm{Dasheng}} = \frac{1}{|\mathcal{M}|}\sum_{t \in \mathcal{M}} \frac{1}{F \cdot W_t}\left\|\hat{\mathbf{X}}_t - \tilde{\mathbf{X}}_t\right\|_F^2, \qquad
\tilde{\mathbf{X}}_t = \frac{\mathbf{X}_t - \mu(\mathbf{X}_t)}{\sqrt{\sigma^2(\mathbf{X}_t) + \epsilon}} \tag{8-10}
$$

> **符号速译**：$\mathbf{X}_t \in \mathbb{R}^{64 \times 4}$ 为第 $t$ 个全频 1D 梅尔块（$F = 64, W_t = 4$）；$\tilde{\mathbf{X}}_t$ 为块内零均值单位方差归一化目标（防止高能量低频块垄断梯度）；$\hat{\mathbf{X}}_t$ 为轻量解码器重构输出；$\|\cdot\|_F^2$ 为 Frobenius 范数平方；$\mathcal{M}$ 为 `75%` 掩码块索引集。

**工程失效边界**：客观频谱目标天然免疫表征坍缩，但 `40 ms` 块粒度偏粗且像素级 MSE 偏重声学包络重构，在亚音素精细边界定位上弱于 `50 Hz` 纯语音 SSL；若把掩码率误降至 `50%` 以下，轻量解码器靠邻块插值即可压低 MSE，主干语义表征会迅速空心化。

<a name="sec-8-4-3"></a>

### 8.4.3 EAT：80% 逆块掩码、UFO 句/帧双蒸馏与 `M=16` 多克隆张量复用账本

**EAT**（Efficient Audio Transformer，Chen et al., `arXiv:2401.03497`）在潜空间自蒸馏路线上实现了精度与效率的双重突破：它用**80% 逆块掩码（Inverse Block Masking）+ 句级/帧级双蒸馏（UFO）+ `M = 16` 多克隆复用**三连招，将预训练端到端速度较同类 Audio-MAE 推高 **`> 5×`**，同时在 AudioSet-2M 上拿下顶流成绩。

![图 PF-V4-097：EAT 原始谱图、随机块掩码与 80% 逆块掩码三联对比原图（源自 arXiv:2401.03497）](../figures/papers/v4_pool/PF-V4-097_eat.png)

*图 PF-V4-097 原图导读（Chen et al., 2024，`arXiv:2401.03497`）：(A) `Original` 展示完整二维梅尔频谱网格；(B) `Random Masking` 虽遮掉大量块，但散落各处的深色孤立可见块仍像渔网一样分布全图，解码器易靠上下左右近邻内插蒙混过关；(C) `Inverse Block Masking` 反其道而行之，仅保留极少数成块聚拢的紧凑可见区（总占比 `20%`），把其余 `80%` 大片连续时频域彻底涂淡遮蔽，彻底封死局部插值捷径。*

**免梯度 EMA 教师与 UFO 句级/帧级双蒸馏公式**。EAT 维护一个与 12 层 ViT 学生结构相同、权重按高动量 $\eta$ 慢速追随学生的免梯度 EMA 教师。教师读取 100% 完整未遮蔽谱块，将顶 $K_L$ 层（常取全部 12 层）逐层归一化后取均值，得到每块的帧级潜目标 $\bar{\mathbf{h}}_t^{\mathrm{tea}}$，并对全块求均值作为整段音频的句级潜目标 $\bar{\mathbf{g}}^{\mathrm{tea}}$。学生编码器仅吞入 `20%` 可见块加全局 `<CLS>` 令牌，经轻量 2D 卷积解码器重构掩码块潜特征 $\hat{\mathbf{h}}_t^{\mathrm{stu}}$，并与 `<CLS>` 句级输出 $\hat{\mathbf{g}}^{\mathrm{stu}}$ 构成 **UFO（Utterance-Frame Objective）双均方误差目标**：

$$
\begin{aligned}
\boldsymbol{\theta}_{\mathrm{tea}} &\leftarrow \eta\,\boldsymbol{\theta}_{\mathrm{tea}} + (1 - \eta)\,\boldsymbol{\theta}_{\mathrm{stu}}, \qquad \eta \in [0.999,\; 0.9999], \\
\mathcal{L}_{\mathrm{EAT}} &= \frac{1}{|\mathcal{M}|}\sum_{t \in \mathcal{M}} \left\|\hat{\mathbf{h}}_t^{\mathrm{stu}} - \operatorname{sg}\!\bigl(\bar{\mathbf{h}}_t^{\mathrm{tea}}\bigr)\right\|_2^2 + \lambda_{\mathrm{utt}}\left\|\hat{\mathbf{g}}^{\mathrm{stu}} - \operatorname{sg}\!\bigl(\bar{\mathbf{g}}^{\mathrm{tea}}\bigr)\right\|_2^2
\end{aligned} \tag{8-11}
$$

> **符号速译**：$\eta$ 为 EMA 动量系数；$\bar{\mathbf{h}}_t^{\mathrm{tea}}$ 为教师全层归一化均值帧目标；$\bar{\mathbf{g}}^{\mathrm{tea}} = \frac{1}{N_p}\sum_{t=1}^{N_p}\bar{\mathbf{h}}_t^{\mathrm{tea}}$ 为教师句级全局池化目标；$\hat{\mathbf{h}}_t^{\mathrm{stu}}$ 与 $\hat{\mathbf{g}}^{\mathrm{stu}}$ 为学生轻量解码器帧预测与 `<CLS>` 句级预测；$\lambda_{\mathrm{utt}}$ 控制句级蒸馏权重（常取 `1.0`）。加入句级项后，学生被迫凭 `20%` 局部残片推断整段 10 秒声景语义重心，大幅抬升整段分类与检索线性探针性能。

**`M = 16` 多克隆张量复用加速精确账本**。在常规 EMA 师生框架中，学生只吃 `20%` 可见块速度飞快，但教师必须跑 `100%` 完整序列，导致教师前向反而占了 `80%` 计算时间！EAT 的破局绝招是**批内多克隆复用**：同一批音频，教师只做 **`1` 遍** 完整前向缓存好潜目标张量；随后把该批样本在显存中并行克隆 **`M = 16`** 份，施加 `16` 套互不相同的 `80%` 逆块掩码，一次性完成 `16` 路学生前反向更新！

设单份 100% 完整前向算力为 `1.0` 单位（则满序列前向+反向约为 `3.0` 单位）。学生仅吞 `20%` 可见块，其二次注意力算力降为 $0.2^2 = 4\%$、线性与 FFN 降为 `20%`，计入极轻 2D 卷积解码器后单份学生前向代价约 `0.083` 单位、含反向传播约 **`0.25`** 单位。不同克隆倍数 $M$ 下的精确归一化算力账本如下：

| 预训练方案配置 | 单视图摊薄教师前向 | 单视图学生前反向 | 单视图总归一化算力 | 教师开销占比 | 相对常规满序列 EMA 理论加速 |
|---|---:|---:|---:|---:|---:|
| 常规满序列 EMA 师生（无掩码裁剪） | `1.0000` | `3.0000` | `4.0000` | `25.0%` | `1.00×`（基准） |
| EAT 80% 逆块掩码（$M = 1$ 未克隆） | `1.0000` | `0.2500` | `1.2500` | **`80.0%`** | `3.20×` |
| EAT 80% 逆块掩码（$M = 4$ 克隆） | `0.2500` | `0.2500` | `0.5000` | `50.0%` | `8.00×` |
| EAT 80% 逆块掩码（$M = 8$ 克隆） | `0.1250` | `0.2500` | `0.3750` | `33.3%` | `10.67×` |
| **EAT 80% 逆块掩码（$M = 16$ 标准配置）** | **`0.0625`** | **`0.2500`** | **`0.3125`** | **`20.0%`** | **`12.80×`**（扣数据读取后实测 **`> 5×`**） |

实听通用音频非语音强瞬态冲击对照 [rb_t3_05.ogg](../assets/audio/real_bench/part1/rb_t3_05.ogg)（`4.01 s`，陶瓷非洲鼓高峰度敲击，`CC0-1.0`；试听前请调低音量）：<audio controls preload="none" src="../assets/audio/real_bench/part1/rb_t3_05.ogg"></audio>。毫秒级陡峭起音与全频带瞬态冲击完全不含人声共振峰，正是检验 BEATs、Dasheng 与 EAT 这类通用音频 SSL 表征能力的关键声学试金石。

![图13 主流语音与通用音频编码器的原生主干帧率与投影进入大语言模型的最终接口速率对照](../figures/fig13_ch02_audio_encoder_rates.png)

*图 13 汇总了 `50 Hz` 纯语音 SSL、`25 Hz` 通用块级编码器与低帧率压缩接口的原生速率分布，便于按延迟与上下文预算规划多模态接入方案。*

---

<a name="sec-8-5"></a>

## 8.5 潜空间联合嵌入预测派（JEPA）：Audio-JEPA、WavJEPA 与 GMM-S-JEPA

如果对比 Dasheng（像素谱图重构）与 EAT（潜空间预测），会发现一条更深层的第一性原理分水岭：真实麦克风录下的声音里，充斥着大量**本质上不可预测的高熵随机细节**——环境风噪的瞬时相位、空调白噪声的微弱起伏、房间早期反射的随机干涉波纹。任何在波形采样点或梅尔谱像素空间计算均方误差的生成/重构目标，都不可避免地强迫编码器浪费大量参数去背诵或猜测这些毫无语义的随机噪声；而基于文本监督或静态离线的聚类又会丢失非人声与连续韵律细节。

**潜空间联合嵌入预测架构（Joint-Embedding Predictive Architecture, JEPA）**直击这一本质矛盾：它绝不把特征解码回波形或梅尔像素，而是在**连续抽象潜空间**里，让在线上下文编码器 $f_\theta$ 只看未被遮蔽的局部音频上下文，再借一个轻量潜空间预测器 $g_\psi$（输入可见上下文潜表征 + 目标块的位置查询向量 $\mathbf{p}_m$）去预测由免梯度 EMA 目标编码器 $f_{\bar{\theta}}$ 对完整音频算出的潜表征 $\mathbf{z}_m^{\mathrm{tgt}}$。因为潜空间表征天然滤除了不可预测的随机相位与微噪，全部模型算力得以 100% 集中在高层声学与语义不变量上。

在音频与语音领域，2025–2026 年的 JEPA 家族形成了三套极具代表性的递进路线：

1. **Audio-JEPA（`arXiv:2507.02915`）**：将梅尔频谱块接入非对称上下文编码器与多目标块预测器，在 AudioSet 与环境声景基准上验证了纯潜空间块预测相比像素 MAE 更强的噪声不变性。
2. **WavJEPA（`arXiv:2509.23238`）**：直接作用于原始时域波形前端，彻底绕开梅尔谱手工频带假设，利用上下文编码器 + 轻量 Transformer 预测器 + EMA 目标编码器多层均值潜目标，证明纯潜空间预测能够解锁极高抗噪鲁棒性的原始波形通用音频基础模型。
3. **GMM-Anchored S-JEPA（`arXiv:2602.09040`）**：直面纯连续 JEPA 训练早期最棘手的**慢启动与潜空间漂移/半坍缩风险**。在纯 EMA 潜空间预测的最初数千步，教师和学生都还处于随机初始化状态，目标潜空间本身尚未形成清晰的声学结构，导致训练极易陷入缓慢震荡。GMM-Anchored S-JEPA 给出了优雅的两阶段锚定解药，如图 PF-V4-095 所示。

![图 PF-V4-095：GMM-Anchored S-JEPA 一次性冻结高斯混合锚定与两阶段潜空间预测架构原图（CC BY 4.0，源自 arXiv:2602.09040）](../figures/papers/v4_pool/PF-V4-095_gmm_anchored_s_jepa.png)

*图 PF-V4-095 原图导读（`arXiv:2602.09040`，CC BY 4.0）：左侧 `PHASE 1: GMM FITTING` 对对数梅尔谱**一次性拟合、终生冻结**含 $K = 1024$ 分量的 `Frozen GMM` 产出软后验 $q_{\mathrm{gmm}}$；右侧 `PHASE 2: JEPA TRAINING` 中 `Online Encoder + Predictor` 预测掩码潜向量 $z_{\mathrm{pred}}$ 对齐慢速 EMA `Target Encoder` 输出 $z_{\mathrm{target}}$（$\mathcal{L}_{\mathrm{JEPA}}$），同时 `Cluster Head` 经 KL 散度 $\mathcal{L}_{\mathrm{cluster}}$ 对齐 $q_{\mathrm{gmm}}$。右下角曲线标明权重 $\lambda(t)$ 由 `1.0` 衰至 `0.01`，实现“早期 GMM 稳态锚定防坍缩 → 后期 JEPA 主导语义演进”的平滑交棒。*

**平滑 L1 潜空间损失与 GMM 软后验锚定公式推导**。对标准 Audio-JEPA / WavJEPA，为防止个别突发脉冲噪声导致的潜空间异常离群点拉爆梯度，常用逐维 **Smooth L1（Huber）损失**替代普通 L2 误差：

$$
\mathcal{L}_{\mathrm{JEPA}}^{\mathrm{Huber}} = \frac{1}{|\mathcal{M}| d_z} \sum_{m \in \mathcal{M}} \sum_{j=1}^{d_z} \phi_\delta\!\Bigl(\hat{z}_{m,j}^{\mathrm{pred}} - \operatorname{sg}\!\bigl(\bar{z}_{m,j}^{\mathrm{tgt}}\bigr)\Bigr), \qquad
\phi_\delta(e) = \begin{cases}
\dfrac{1}{2\delta} e^2, & |e| \le \delta, \\[6pt]
|e| - \dfrac{\delta}{2}, & |e| > \delta
\end{cases} \tag{8-12}
$$

> **符号速译**：$\hat{\mathbf{z}}_m^{\mathrm{pred}} = g_\psi(f_\theta(\mathbf{x}_{\setminus\mathcal{M}}), \mathbf{p}_m) \in \mathbb{R}^{d_z}$ 为预测器在掩码位置 $m \in \mathcal{M}$ 输出的潜向量；$\bar{\mathbf{z}}_m^{\mathrm{tgt}}$ 为 EMA 目标编码器对完整音频输出的顶 $K_L$ 层归一化均值潜向量；$\delta > 0$ 为 Huber 拐点阈值（常取 `1.0` 或 `2.0`）：当残差 $|e| \le \delta$ 时呈平滑二次收敛，当遭遇异常噪声使 $|e| > \delta$ 时梯度幅值被严格截断在 `1.0` 以内防止发散。

在 GMM-Anchored S-JEPA 中，先对数梅尔帧 $\mathbf{m}_t$ 在冻结 $K = 1024$ 高斯混合模型下算出软后验 $q_{\mathrm{gmm}}(k \mid \mathbf{m}_t)$（相比硬 K-means 保留了音素过渡区的多峰不确定性），再与在线编码器聚类头输出 $p_{\mathrm{cluster}}(k \mid \mathbf{h}_t)$ 计算 KL 散度，并按单调衰减表 $\lambda(t)$ 联合优化：

$$
\begin{aligned}
q_{\mathrm{gmm}}(k \mid \mathbf{m}_t) &= \frac{\pi_k\,\mathcal{N}(\mathbf{m}_t \mid \boldsymbol{\mu}_k, \boldsymbol{\Sigma}_k)}{\sum_{r=1}^{K}\pi_r\,\mathcal{N}(\mathbf{m}_t \mid \boldsymbol{\mu}_r, \boldsymbol{\Sigma}_r)}, \\
\mathcal{L}_{\mathrm{cluster}} &= \frac{1}{|\mathcal{M}|}\sum_{t \in \mathcal{M}} \sum_{k=1}^{K} q_{\mathrm{gmm}}(k \mid \mathbf{m}_t) \ln \frac{q_{\mathrm{gmm}}(k \mid \mathbf{m}_t)}{p_{\mathrm{cluster}}(k \mid \mathbf{h}_t)}, \\
\mathcal{L}_{\mathrm{GMM\text{-}JEPA}}(t) &= \mathcal{L}_{\mathrm{JEPA}} + \lambda(t)\,\mathcal{L}_{\mathrm{cluster}}, \qquad \lambda(t): 1.0 \longrightarrow 0.01
\end{aligned} \tag{8-13}
$$

> **符号速译**：$\pi_k, \boldsymbol{\mu}_k, \boldsymbol{\Sigma}_k$ 为第 1 阶段一次性拟合后终生冻结的第 $k$ 个高斯分量权重、均值与对角协方差；$q_{\mathrm{gmm}}$ 为帧级平滑软后验概率；$p_{\mathrm{cluster}}$ 为在线编码器辅助聚类头输出；$\lambda(t)$ 为随训练进度从 `1.0` 指数或余弦衰减至 `0.01` 的锚定权重。

**1 分钟数值手算（Smooth L1 抑爆 + GMM 软后验交棒）**。① 设某异常噪声块造成潜空间单维误差 $e = 5.0$，阈值 $\delta = 1.0$：标准 L2 损失 $e^2 = \mathbf{25.0}$、梯度 $2e = \mathbf{10.0}$；Smooth L1 损失 $\phi_1(5) = 5 - 0.5 = \mathbf{4.5}$、梯度恒锁在 **`1.0`**，单帧离群脉冲冲击立降 `10×`！② 在第 0 步，若在线编码器陷入常值坍缩使 $p_{\mathrm{cluster}}$ 退化为均匀分布 $1/1024$，而真实梅尔帧集中激活某个 GMM 分量（熵近 0），此时 $\mathcal{L}_{\mathrm{cluster}} \approx \ln 1024 \approx \mathbf{6.93}$，在 $\lambda(0)=1.0$ 权重下提供巨大的反坍缩纠偏力；到训练后期潜空间充分展开后，$\lambda(t)$ 降至 `0.01`，编码器摆脱浅层梅尔 GMM 束缚，自由向高层语言与声学语义演化。

**退化极限与失效边界**：如果直接取消 EMA 目标编码器的动量隔离（令 $\eta = 0$，即目标直接等于学生当前输出）且关闭 GMM 锚定（$\lambda \equiv 0$），预测器只需与学生共谋输出全零常向量即可让 $\mathcal{L}_{\mathrm{JEPA}} \equiv 0$，模型会在几十步内彻底坍缩。

---

<a name="sec-8-6"></a>

## 8.6 音节级超低帧率、全领域统一蒸馏与层级信息瓶颈律

传统的 `50 Hz` 语音 SSL 存在两道长期未解的结构冗余与域割裂痛点：一是**帧率虚高**——人类正常口语每秒仅发出 `4～5` 个音节，`50 Hz` 帧流里超过 `85%` 都是相邻高度重复的稳态帧；二是**域割裂**——纯语音 SSL（WavLM/HuBERT）听不懂背景音效，通用音频 SSL（BEATs/EAT）又听不清精细音素。2024–2026 年三大突破 **Sylber**、**USAD 2.0** 与 **SPEAR** 正面击穿了这两道高墙。

<a name="sec-8-6-1"></a>

### 8.6.1 Sylber：无文本监督自发涌现 4.27 Hz 音节级分段表征

**Sylber**（Cho et al., `arXiv:2410.07168`）揭示了一项令人惊叹的涌现现象：**完全不依赖任何文本转录、词典或音节边界标注，仅靠自监督段内均值自蒸馏，编码器就能自发把 `50 Hz` 连续语音流折叠成与人类真实音节边界高度吻合的 `4.27 Hz` 阶梯状表征**；后续的 **Sylber 2.0**（`arXiv:2601.22306`）进一步将这一音节嵌入体系扩展至跨语种通用场景。

![图 PF-V4-093：HuBERT、SDHuBERT 与 Sylber 在同一句英语上的帧间余弦自相似矩阵对比原图（CC BY 4.0，源自 arXiv:2410.07168）](../figures/papers/v4_pool/PF-V4-093_sylber.png)

*图 PF-V4-093 原图导读（Cho et al., 2024，`arXiv:2410.07168`，CC BY 4.0）：横向对比同一句真实录音 `"to whom I had written wrote back"` 的帧间余弦相似度热图（越黄越接近 `1.0`，越紫越低）。左图 `HuBERT` 仅在主对角线附近呈细长渐变亮带，帧间平滑过渡缺乏清晰边界；中图 `SDHuBERT` 浮现出模糊的音节块轮廓，但块内外仍有大量杂散串扰；右图 `Sylber` 呈现出刀切般锐利的**分段常值亮黄方块**，每一个独立方块精准对应底部的真实音节（`T-UW`、`HH-UW-M`、`AY`、`HH-AE-D`、`R-IH`、`T-AH-N`、`R-OW-T`、`B-AE-K`），甚至两个发音相似的元音段在非对角线处也呈现清晰的亮黄语义对应。*

**两步线性时间音节切分与段平均自蒸馏算法拆解**。Sylber 以预训练 SSL（如 HuBERT）中层连续特征为起点，执行迭代自蒸馏精炼：

1. **无监督余弦谷底分段（Linear-Time Segmentation）**：取教师模型对纯净音频输出的 `50 Hz` 帧序列 $\mathbf{h}_1, \dots, \mathbf{h}_T$（逐帧 $\ell_2$ 归一化），计算相邻两帧余弦相似度 $s_t = \hat{\mathbf{h}}_t^\top \hat{\mathbf{h}}_{t+1}$。凡同时满足局部极小值（$s_t < s_{t-1}$ 且 $s_t \le s_{t+1}$）且低于阈值 $\theta_{\mathrm{syl}}$ 的时间步即判定为音节切分点，将全句切分为 $M_{\mathrm{seg}}$ 个连续段 $[a_m, b_m)$，再迭代合并过短残片，自然收敛至平均 **`4.27 Hz`**（每段约 `234 ms`，恰好等于自然英语语流音节平均时长）。
2. **段内均值广播与抗扰自蒸馏**：对每个分段 $[a_m, b_m)$ 计算段内平均向量 $\bar{\mathbf{h}}_m$，并将其作为**常值阶梯目标**广播回该段内的每一帧 $t \in [a_m, b_m)$。学生分支接收施加了时间掩码与轻微声学扰动的音频，强制其输出的每一帧向所属音节段的常值均值靠拢：

$$
\begin{aligned}
s_t &= \frac{\mathbf{h}_t^\top \mathbf{h}_{t+1}}{\|\mathbf{h}_t\|_2\,\|\mathbf{h}_{t+1}\|_2}, \qquad
\bar{\mathbf{h}}_m = \frac{1}{b_m - a_m} \sum_{t = a_m}^{b_m - 1} \mathbf{h}_t^{\mathrm{tea}}, \\
\mathcal{L}_{\mathrm{Sylber}} &= \frac{1}{T}\sum_{m=1}^{M_{\mathrm{seg}}} \sum_{t = a_m}^{b_m - 1} \left\| \mathbf{h}_t^{\mathrm{stu}} - \operatorname{sg}\!\bigl(\bar{\mathbf{h}}_m\bigr) \right\|_2^2
\end{aligned} \tag{8-14}
$$

> **符号速译**：$s_t$ 为相邻帧归一化余弦相似度；$[a_m, b_m)$ 为第 $m$ 个自动发现的音节时间区间，$M_{\mathrm{seg}}$ 为全句总音节段数；$\bar{\mathbf{h}}_m$ 为教师在区间 $[a_m, b_m)$ 内的特征均值；$\mathbf{h}_t^{\mathrm{stu}}$ 为学生分支对掩码/扰动音频的输出特征。经此蒸馏，同一音节内所有 10～12 个 `50 Hz` 帧在隐空间里坍缩为同一个紧凑聚类平台，而跨音节边界瞬间跃变，推理时仅需保留每个平台一个代表向量即可把帧率直降 **`11.7×`**（`50 Hz → 4.27 Hz`）！

**Sylber 3 路同源真实语音重构听辨对照（试听前请先调低音量）**。下面 3 段实存真实音频来自同源英语原句（`~6.5 s`），对比原始真声、`HuBERT 50 Hz` 离散单元重构与 `Sylber 4.27 Hz` 音节级重构，亲耳检验压缩近 `12×` 后语音可懂度、节奏与自然度的真实表现：

| 音频编号与直链 | 浏览器试听控件 | 时长 | 表征速率与路径 | 逐段听辨焦点 |
|---|---|---:|---|---|
| [v4_04_sylber_gt.ogg](../assets/audio/v4_real/04_asr_simulst_ssl/v4_04_sylber_gt.ogg) | <audio controls preload="none" src="../assets/audio/v4_real/04_asr_simulst_ssl/v4_04_sylber_gt.ogg"></audio> | `6.53 s` | 原始真实语音真值（GT） | 锚定原说话人的连读语流、清辅音起音与自然停顿节奏 |
| [v4_04_sylber_hubert50hz.ogg](../assets/audio/v4_real/04_asr_simulst_ssl/v4_04_sylber_hubert50hz.ogg) | <audio controls preload="none" src="../assets/audio/v4_real/04_asr_simulst_ssl/v4_04_sylber_hubert50hz.ogg"></audio> | `6.51 s` | `HuBERT 50 Hz`（每句约 `325` 步） | 语音清晰连贯，但每 20 ms 需输出 1 帧，长上下文序列负担沉重 |
| [v4_04_sylber_4hz.ogg](../assets/audio/v4_real/04_asr_simulst_ssl/v4_04_sylber_4hz.ogg) | <audio controls preload="none" src="../assets/audio/v4_real/04_asr_simulst_ssl/v4_04_sylber_4hz.ogg"></audio> | `6.51 s` | **`Sylber 4.27 Hz`**（每句仅约 **`28`** 个音节段） | 序列压短近 `12×` 后词句内容与韵律骨干依然完整可懂，仅极细微局部辅音微质感略有平滑 |

**工程失效边界**：Sylber 的超低帧率优势建立在人类口语音节节律之上，遇到快速器乐连奏、无音节结构的持续环境噪声（如雨声或引擎声）时，自相似切分边界失去物理锚点，因此它最适合作为纯语音语言模型的高效接口，而非通用环境声景分析器。

<a name="sec-8-6-2"></a>

### 8.6.2 全领域统一表征蒸馏：USAD 2.0 与 SPEAR

为了让单一听觉主干同时具备 WavLM 的语音精细度、EAT/BEATs 的环境声景判别力与音乐谐波感知力，2025–2026 年两条“多领域统一蒸馏 SSL”路线迅速成熟：

**USAD 与 USAD 2.0（Universal Speech and Audio Representation via Distillation，`arXiv:2506.18843`, `arXiv:2606.06444`）**打破了“语音/通用音频各训一套主干”的割裂现状。USAD 首先通过按域动态路由的多层连续特征蒸馏，让一套统一 Transformer 编码器在语音语料上对齐冻结语音教师（如 HuBERT / WavLM）多层特征、在环境与音乐语料上对齐冻结通用音频教师（如 ATST / EAT）；**USAD 2.0** 进一步把这一表示蒸馏范式扩展到更大模型与更广域语料，证明单一统一编码器可以在语音、环境音、副语言与音乐基准上同步逼近甚至反超各领域专用专家模型，且在多模态接入时免去维护多塔前端的显存翻倍负担。

**SPEAR（`arXiv:2510.25955`）**则从离散多码本掩码预测的角度打通了统一全领域预训练，其精确架构如图 PF-V4-099 所示。

![图 PF-V4-099：SPEAR 统一语音与通用音频多码本掩码预测双教师蒸馏架构原图（源自 arXiv:2510.25955）](../figures/papers/v4_pool/PF-V4-099_spear.png)

*图 PF-V4-099 原图导读（`arXiv:2510.25955`）：底部原始波形同时送入三路——左路虚线框内经 `Frontend Processor` 得序列 $\mathbf{X}$，经 `Masking` 将选定帧替换为掩码向量 $\mathbf{m}$ 得 $\hat{\mathbf{X}}$，过 `Feature Encoder` 得隐序列 $\mathbf{H} = (\mathbf{h}_1, \dots, \mathbf{h}_6)$ 后接入 `Multi-codebook Prediction Head`；中路进入带雪花冻结标记的 `Speech Teacher`，其连续特征 $\mathbf{E}_{\mathrm{speech}}$ 经多码本向量量化 `MVQ` 产出语音离散目标矩阵 $\mathbf{Z}_{\mathrm{speech}}$；右路进入带雪花冻结标记的 `Audio Teacher`，其特征 $\mathbf{E}_{\mathrm{audio}}$ 经 `MVQ` 产出通用音频离散目标矩阵 $\mathbf{Z}_{\mathrm{audio}}$；顶部由 `Multi-codebook Masked Prediction Loss` 对掩码帧同步执行双域多码本交叉熵监督。*

将语音教师的 $Q_s$ 组量化码本目标 $z_{t,q}^{\mathrm{sp}}$ 与音频教师的 $Q_a$ 组量化码本目标 $z_{t,q}^{\mathrm{au}}$ 统一在同一套掩码预测头下，SPEAR 的联合预训练目标可写为：

$$
\mathcal{L}_{\mathrm{SPEAR}} = -\frac{1}{|\mathcal{M}|}\sum_{t \in \mathcal{M}} \left(
\frac{w_{\mathrm{sp}}}{Q_s}\sum_{q=1}^{Q_s} \ln P_{q}^{\mathrm{sp}}\!\bigl(z_{t,q}^{\mathrm{sp}} \mid \mathbf{h}_t\bigr)
+ \frac{w_{\mathrm{au}}}{Q_a}\sum_{q=1}^{Q_a} \ln P_{q}^{\mathrm{au}}\!\bigl(z_{t,q}^{\mathrm{au}} \mid \mathbf{h}_t\bigr)
\right) \tag{8-15}
$$

> **符号速译**：$\mathbf{h}_t$ 为统一编码器在掩码步 $t \in \mathcal{M}$ 的隐向量；$z_{t,q}^{\mathrm{sp}}, z_{t,q}^{\mathrm{au}}$ 分别为冻结语音教师与冻结音频教师经多码本量化（MVQ）产出的第 $q$ 组离散码 ID；$P_q^{\mathrm{sp}}, P_q^{\mathrm{au}}$ 为对应预测头输出概率；$w_{\mathrm{sp}}, w_{\mathrm{au}}$ 控制语音域与通用声景域的动态平衡权重。相比直接回归两套量纲与维度完全不同的连续教师向量，MVQ 离散化天然把异构教师统一进同量纲的交叉熵空间，显著缓解了多域梯度冲突。

<a name="sec-8-6-3"></a>

### 8.6.3 分层探测规律、WavLM 实测权重图谱与可学习层融合

拿到上述任意预训练 SSL 权重后，工程师最常踩的一道隐蔽暗坑是直接抽出最顶层 `hidden_states[-1]` 接下游分类头或投影进语言模型——结果各项指标全线缩水。**SUPERB**（Yang et al., `arXiv:2105.01051`）与 **Pasad 等人**的跨层典型相关分析（CCA）及中心核对齐（CKA）探测（`arXiv:2107.04734`, `arXiv:2211.03929`）共同证实了一条横跨所有双向听觉 SSL 的**分层信息瓶颈演进律**：

- **浅层（如 12 层模型的第 0～4 层）**：紧邻波形 CNN 或梅尔谱入口，高保真保留局部声学谱包络、基频轨迹与说话人声道音色指纹，是说话人识别（SID）与说话人验证（ASV）的主力层区。
- **中高层（第 7～11 层，24 层模型的第 15～21 层）**：经多层全局自注意力剥离信道与说话人变异后，音素纯度与词级语义纯度双双攀上**倒 U 形峰值**，是语音识别、意图理解与低码率 Codec 语义蒸馏的黄金层区。
- **最顶层（第 12 层或第 24 层）**：因直接贴靠预训练监考头（原始 MFCC 聚类、局部波形量化或梅尔块重构），最顶层被迫把已经抽象出的高层语义“回折翻译”回贴近声学表面的预训练目标格式，导致音素与语义纯度陡然回落！

这一普适规律在 **WavLM-Base** 原论文实测的 13 层（Layer 0 入口特征 + Layer 1～12 编码器层）跨 8 大任务可学习权重热图中一目了然，如图 PF-V4-089 所示：

![图 PF-V4-089：WavLM-Base 13 层隐状态在 SUPERB 八大下游任务上的可学习层权重分布热图原图（源自 arXiv:2110.13900）](../figures/papers/v4_pool/PF-V4-089_wavlm.png)

*图 PF-V4-089 原图导读（Chen et al., 2022，`arXiv:2110.13900`）：纵轴自下而上依次为 8 项下游语音任务——说话人识别 `SID`、说话人验证 `ASV`、多说话人日志切分 `SD`（详见第 14 章）、关键词唤醒 `KS`、语音识别 `ASR`、音素识别 `PR`、意图分类 `IC` 与槽位填充 `SF`；横轴为编码器层号 `0` 至 `12`，色条越深权重越高（上限 `0.4`）。可以清晰读出三道阶梯式分工：① 底部说话人任务 `SID` 高度集中在 **Layer 4 与 Layer 6**，`ASV` 集中在 **Layer 0～5**，多说话人切分 `SD`（详见第 14 章）集中在 **Layer 3 与 Layer 5**；② 中部关键词 `KS` 跨越浅中层均匀分布；③ 上部语言学与语义任务全部跃迁至中高层——`ASR` 与槽位填充 `SF` 峰值陡然立于 **Layer 9～10**，`IC` 集中在 **Layer 8～11**，`PR` 集中在 **Layer 11～12**。若盲目只取 Layer 12 做说话人识别，核心信息早已被逐层洗空！*

![图11 12 音素合成编码器的分层音素纯度倒 U 曲线、说话人 U 形曲线与词表大小 K 饱和权衡](../figures/fig11_ch02_kmeans_purity_layers.png)

*图 11（可控教学仿真）进一步直观呈现音素纯度倒 U 形曲线（第 1 层 `32.4%` → 第 8 层峰值 `89.2%` → 第 12 层回落 `40.6%`）与说话人纯度 U 形曲线的镜像互补，以及聚类数 $K$ 超过音素总数后的饱和收益规律。*

因此，工程对接冻结 SSL 底座的黄金标准绝不是拍脑袋抽最后一层，而是按 SUPERB 协议为全部 $L$ 层分配可学习标量打分 $\lambda_l$，先逐层做 `LayerNorm` 统一特征幅值量纲，再经 Softmax 归一化做可微加权融合：

$$
\tilde{\mathbf{h}}_t = \sum_{l=1}^{L} w_l\,\operatorname{LayerNorm}\!\bigl(\mathbf{h}_t^{(l)}\bigr), \qquad
w_l = \frac{\exp(\lambda_l)}{\sum_{j=1}^{L}\exp(\lambda_j)} \tag{8-16}
$$

> **符号速译**：$\mathbf{h}_t^{(l)} \in \mathbb{R}^{d_a}$ 为第 $l$ 层编码器隐状态；$\lambda_l \in \mathbb{R}$ 为冷启动全零的可学习标量参数；$w_l \in (0, 1)$ 满足 $\sum_l w_l = 1$。微调结束后打印 $w_l$ 权重条形图，即可如同听诊器一般直观定位当前任务的声学/语义层位重心。此外，这一层级分工律同样适用于弱监督语音模型——例如 **Whisper-AT**（Gong et al., `arXiv:2307.03183`）发现冻结 Whisper（`arXiv:2212.04356`）编码器浅中层完整保留了背景环境声线索（将在第 9 章深入展开）；面向乐理和弦与移调对称性的音乐专用 SSL（如 **MERT** `arXiv:2306.00107` 与 **MuQ** `arXiv:2501.01108`）则将在第 16 章专题拆解。

---

<a name="sec-8-7"></a>

## 8.7 十二款主力 SSL 完整训练超参对比总表与工程选型卡

为了方便工程师查阅预训练实现细节与选型边界，下面将本章覆盖的六大范式、十二款核心听觉 SSL 拆分为“**表 8-1：架构、输入、掩码与预训练超参总表**”与“**表 8-2：监考目标、防坍缩机制、推荐层位与失效边界总表**”（表中未公开精确训练超参项均如实标注“原论文未全公开”）。

**表 8-1：十二款主力 SSL 架构、输入、掩码与训练超参对比总表**

| 模型与出处 | 输入域与原生帧率 | 骨干架构与参数规模 | 掩码策略与遮蔽率 | 典型预训练语料规模 | 典型训练超参（优化器 / 学习率 / 步数或调度） |
|---|---|---|---|---|---|
| **wav2vec 2.0** (`2006.11477`) | `16 kHz` 波形 → `50 Hz` | 7L CNN + 12/24L Transformer (`95M / 317M`) | `p=0.065, M=10`（`~49%`） | LibriSpeech `960 h` / Libri-Light `60k h` | Adam，峰值 LR `5e-4`（Base）/ `3e-3`（Large），400k 步，Gumbel $T_g: 2.0 \to 0.5$ |
| **HuBERT** (`2106.07447`) | `16 kHz` 波形 → `50 Hz` | 7L CNN + 12/24/48L Transformer (`95M–1B`) | `p=0.08, M=10`（`~50%`） | LibriSpeech `960 h` / Libri-Light `60k h` | Adam，峰值 LR `5e-4`（Base）/ `1.5e-3`（Large），400k 步，两轮离线聚类 |
| **WavLM** (`2110.13900`) | `16 kHz` 混叠波形 → `50 Hz` | 7L CNN + 12/24L GRPB Transformer (`95M / 317M`) | `p=0.08, M=10`（`~50%`）+ 20% 混叠 | `94k h`（Libri-Light + Giga + VoxPopuli） | Adam，Base 400k 步 / Large 700k 步，混叠 $\rho_{\mathrm{ovl}} < 0.5$ |
| **BEST-RQ** (`2202.01855`) | 80d 梅尔 4 帧堆叠 → `25 Hz` | 2L 步幅卷积 + Conformer (`0.6B` 起) | `400 ms` 块掩码配高斯噪（`40%–60%`） | Libri-Light `60k h` 至数百万小时 | Adam，冻结 $d_c=16, V=8192$ 随机投影与码本，单轮无重聚类 |
| **Google USM** (`2303.01037`) | 128d 梅尔 → `25 Hz` | 32L Conformer（**`2B`**） | BEST-RQ 多组随机码本掩码 | **`12M h` / `300+` 语种** 无标 + 文本 | 三阶段流水线：BEST-RQ 预训 → MOST 联合预训 → 下游微调 |
| **w2v-BERT 2.0** (`2308.11596`) | 80d 梅尔 → `50 Hz` | 24L Conformer（`~600M`，前 12+后 12） | 时间块掩码（`~50%`） | **`4.5M h` / `143` 语种** | AdamW，余弦退火，温度重采样 $\gamma \in [0.3, 0.5]$，前对比后掩码单轮 |
| **XEUS** (Interspeech 2024) | `16 kHz` 含噪混响波形 → `50 Hz` | 19L E-Branchformer（`577M`） | 掩码预测 + 去噪重构多任务 | **`>1M h` / `4,057` 语种** | AdamW，峰值 LR `1.5e-3`，400k 步，动态加噪混响多语温度采样 |
| **BEATs** (`2212.09058`) | 128d 梅尔 `16×16` 2D 块 | 12L 双向 ViT（`~90M`） | 2D 随机高掩码（**`75%`**） | AudioSet-2M（`~5,800 h`） | AdamW，峰值 LR `5e-4`，每轮 400k 步，3 轮交替反向蒸馏 |
| **Dasheng 1.2B** (`2406.06992`) | 64d 梅尔 `64×4` 1D 块 → **`25 Hz`** | 1D ViT 编码器（`86M / 0.6B / 1.2B`） | MAE **`75%`**（主干仅吃 `25%` 块） | **`272k h`** 全领域音频 | AdamW，余弦调度，仅掩码块算归一化 MSE，算力降 `4×/16×` |
| **EAT** (`2401.03497`) | 128d 梅尔 `16×16` 2D 块 | 12L ViT 学生 + EMA 教师（`~88M`） | **`80%` 逆块掩码 + `M=16` 克隆** | AudioSet-2M（`~5,800 h`） | AdamW，峰值 LR `5e-4`，400k 步，EMA $\eta: 0.999 \to 0.9999$ |
| **WavJEPA / GMM-S-JEPA** (`2509.23238` / `2602.09040`) | 原始波形或梅尔谱块 | 上下文编码器 + 轻量预测器 + EMA 教师 | 多目标块掩码（纯潜空间预测） | AudioSet-2M / LibriSpeech 等多域 | AdamW，EMA 慢动量更新，GMM-S-JEPA 配冻结 $K=1024$ 与 $\lambda: 1.0 \to 0.01$ |
| **Sylber / USAD 2.0 / SPEAR** (`2410.07168` / `2606.06444` / `2510.25955`) | 波形 → **`4.27 Hz`**（Sylber）或统一 `25–50 Hz` | Transformer / 统一多域编码器 | 段平均自蒸馏或双域多码本掩码 | Libri-Light / 多域语音+声景+音乐 | 冻结单/双域教师蒸馏（连续多层特征或 MVQ 多码本交叉熵） |

**表 8-2：十二款主力 SSL 监考目标、防坍缩机理、推荐层位与工程边界卡**

| 模型家族 | 监考范式归类 | 防坍缩核心机理 | 推荐抽取层与核心优势 | 核心可证伪工程失效边界 |
|---|---|---|---|---|
| **wav2vec 2.0** | 在线对比量化 | Gumbel-STE + 批平均熵多样性损失 $\mathcal{L}_d$ | 中高层（7–10 / 15–21 层）；少样本语音识别 | 同句掩码区负采样假负例碰撞率超 90%，抗噪弱 |
| **HuBERT** | 离线迭代聚类 | 冻结两阶段 K-means 标签 + $\alpha=1$ 仅掩码回传 | 中高层音素纯度极佳；浅层保留音色 | 超 100k h 停训重聚类 I/O 成本过高；怕多人混叠 |
| **WavLM** | 离线聚类 + 混叠去噪 | 冻结纯净主说话人标签 + GRPB 门控偏置 | 浅层声纹 / 中层日志 / 高层语音全栈领跑 | 1D `16 kHz` 先验不擅宽带音乐与并发环境声景 |
| **BEST-RQ / USM** | 冻结随机投影 | JL 保距 + 单位球归一化 + 终生冻结码本 | 零重聚类直扩千万小时与 300+ 语种底座 | 漏做输入零均值单位方差归一将触发静态码本偏斜 |
| **w2v-BERT 2.0** | 在线对比 + 掩码串联 | 前 12 层对比出题 + `stop_gradient` + 后 12 层掩码 | 143 语种识别、语种判别与多语翻译底座 | 单步显存开销高于 BEST-RQ；长尾语种须温度重采样 |
| **XEUS** | 多任务去噪多语 SSL | 冻结多语聚类 + 去噪梅尔重构双任务 | 4,057 语种极广覆盖，低资源与抗噪表现突出 | 专注人声语音域，非人声通用声景定位非其强项 |
| **BEATs** | 交替语义蒸馏 | 冻结编码器反向蒸馏语义 Tokenizer 交替锁死 | AudioSet / ESC-50 声景分类与声景双塔 | 2D 切块破坏时间递增对齐，难直接做因果流式 |
| **Dasheng 1.2B** | 全频 1D 块 MAE | 75% 高遮蔽客观频谱像素重构（零合谋） | **25 Hz 1D 直连多模态模型**，跨域通用强 | `40 ms` 块偏粗，亚音素细边界弱于 `50 Hz` 语音 SSL |
| **EAT** | EMA 潜空间预测 | 免梯度高动量 EMA 教师 + 逆块掩码 + `M=16` | 训练极快（`>5×`），声景分类与检索双优 | EMA 动量与归一化敏感；2D 架构非因果流式 |
| **Audio/Wav/GMM-S-JEPA** | 潜空间联合嵌入预测 | 免像素重构 + EMA 目标 + 冻结 GMM 软后验锚定 | 过滤随机相位/微噪干扰，强噪原始波形鲁棒 | 撤去 EMA 隔离与 GMM 锚定将数十步内全零坍缩 |
| **Sylber / Sylber 2.0** | 音节段平均自蒸馏 | 无监督自相似谷底分段 + 段内常值广播目标 | **`4.27 Hz` 音节级压缩**，序列直缩 `11.7×` | 依赖人类音节节律，无音节稳态环境声无法有效切分 |
| **USAD 2.0 / SPEAR** | 全领域统一蒸馏 | 语音+音频双域教师连续多层对齐或 MVQ 统一交叉熵 | 单一编码器打通语音、环境音与音乐三域 | 上限受限于教师质量与多域采样配比平衡 |

---

<a name="sec-8-8"></a>

## 8.8 失效边界总表、配套练习题干与延伸阅读

<a name="sec-8-8-1"></a>

### 8.8.1 全章核心机制失效边界总表

| 机制模块 | 一句话可证伪失效边界 | 工程替代或补救手段 |
|---|---|---|
| **wav2vec 2.0 同句负采样** | 长元音或重复音节在同句掩码区抽 `K=100` 负例碰撞率超 `90%`，造成 InfoNCE 梯度内耗 | 切换离线全局聚类（HuBERT / WavLM）或冻结随机投影（BEST-RQ） |
| **HuBERT 非掩码损失泄露** | 设置 $\alpha < 1$ 允许可见帧回传梯度时，主干学出局部恒等直通，跨帧语言学表征严重退化 | 严格锁定 $\alpha = 1$ 仅在掩码区算交叉熵，并保持 $T_{\mathrm{hub}} = 0.1$ |
| **WavLM 干扰时长越界** | 在线混叠中干扰人声占比达到或超过 `50%` 时，主说话人身份失锚导致声纹表征混乱 | 数据管线刚性锁死 $\rho_{\mathrm{ovl}} < 0.5$，确保主说话人时长严格占优 |
| **BEST-RQ 缺频谱归一化** | 输入梅尔谱未做逐维零均值单位方差归一时，投影落点挤向单一象限触发静态码本偏斜 | 前端强制全局统计归一化，并采用多组独立随机码本压低切分方差 |
| **w2v-BERT 漏设断隔墙** | 移除前 12 层离散 ID 与后 12 层掩码损失之间的 `stop_gradient`，掩码梯度倒灌立刻击穿码本 | 强制对在线离散目标施加 `stop_gradient`，保持对比多样性独立约束 |
| **Dasheng / EAT 掩码率过低** | 将 2D/全频块掩码率调低至 `50%` 以下时，解码器靠邻域内插降下损失导致主干语义空心化 | 维持 `75%` MAE 遮蔽或 `80%` 逆块掩码配 `M=16` 多克隆复用 |
| **JEPA 去 EMA 与锚定隔离** | 将目标编码器动量 $\eta$ 设为 `0` 且无 GMM 软后验锚定时，潜空间预测迅速坍缩为全零常解 | 保持 $\eta \in [0.999, 0.9999]$ 慢动量更新，冷启动期接入冻结 GMM 衰减锚定 |
| **盲目抽取 SSL 最顶层** | 直接把预训练最顶层接入下游任务，因顶层回折贴近局部重构头而丢失音素或声纹信息 | 按式 (8-16) 接入带 `LayerNorm` 的可学习全层加权融合，或在验证集逐层探测 |

> **接力棒 → 第 9 章（Vol.1 收官）**：本章系统拆解了从纯语音对比/聚类、千万小时多语随机投影，到通用音频高掩码 MAE/EMA、潜空间 JEPA 与音节级统一编码器的无标注表征基石。然而，现实听觉世界除了通用无标表征之外，还面临三道极其具体的环境感知硬题：如何在算力受限下设计面向二维声谱图的专用声景编码器（PANNs / AST / PaSST / HTS-AT / Whisper-AT）？如何在几乎没有逐帧人工起止标注的现实中，用弱监督、半监督与开放词汇方法精准定位多种并发声音事件的起止秒数？又如何让声音与自然语言在联合空间里自由双向检索并突破 10 秒定长裁切失真？上述三道硬题详见下一章 [第 9 章 · 通用声景编码器、弱/半监督与开放词汇声音事件检测（SED）及音文对比（CLAP）](09_general-audio-sed-clap.md)，第 9 章将为《卷一》声学感知与表征基石卷画上圆满句号（流式语音识别解码核心引擎则紧随其后开启《卷二》[第 10 章](10_streaming-asr-core-algorithms.md)）。

<a name="sec-8-8-2"></a>

### 8.8.2 配套动手练习题干（E08-01 ～ E08-06）

1. <a id="q-v4-ch08-01"></a>**`[E08-01 · ★ 基础手算]` Gumbel-Softmax 多样性损失与同句负采样碰撞率**：在 $G = 1, V = 8$ 的单组码本上，分别计算批平均分布为完全均匀（各占 `1/8`）、半数死码（前 4 码各占 `1/4`）与单码坍缩三种状态下的香农熵 $H(\bar{p})$ 与式 (8-1) 多样性损失 $\mathcal{L}_d$；再依据式 (8-2) 计算 $N_{\mathcal{M}} = 200, m = 6, K = 100$ 时的同句假负例碰撞概率。
2. <a id="q-v4-ch08-02"></a>**`[E08-02 · ★ 基础手算]` HuBERT 低温余弦分类头与 $\alpha = 1$ 退化验证**：在 $K = 500$ 类离线聚类头中，设真类余弦相似度为 `+0.8`、其余 `499` 类均为 `0.0`，分别计算温度 $T_{\mathrm{hub}} = 1.0$ 与 $T_{\mathrm{hub}} = 0.1$ 下的真类 Softmax 概率与交叉熵损失；并从梯度流角度说明为何设置 $\alpha = 0.5$ 会削弱语言学上下文建模能力。
3. <a id="q-v4-ch08-03"></a>**`[E08-03 · ★★ 进阶推导]` WavLM 混叠缩放与 GRPB 门控边界**：某 `8 s` 主语音（$\mathrm{RMS} = 0.20$）需按 `3 dB` 目标信噪比混入一段干扰人声（$\mathrm{RMS} = 0.10$），依据式 (8-4) 计算合法最大干扰时长上限与振幅缩放系数 $\gamma_{\mathrm{mix}}$；随后在式 (8-5) 中取 $d_{i-j} = -1.5, \omega_{\mathrm{grpb}} = -0.4$，分别算出更新门与重置门取值 `(1,1)`、`(0,0)` 与 `(0,1)` 时的门控偏置值。
4. <a id="q-v4-ch08-04"></a>**`[E08-04 · ★★ 进阶验证]` BEST-RQ 单位球几何与未归一化静态偏斜反例**：编写不超过 40 行纯 NumPy 脚本，随机生成冻结投影矩阵 $\mathbf{A} \in \mathbb{R}^{16 \times 320}$ 与码本 $\mathbf{C} \in \mathbb{R}^{1024 \times 16}$，对比零均值单位方差输入与均值偏移 `+5.0`、标准差 `0.2` 输入在 10,000 帧上的活跃码字覆盖率与分布熵，量化静态码本偏斜幅度。
5. <a id="q-v4-ch08-05"></a>**`[E08-05 · ★★ 进阶算账]` Dasheng 1.2B 1D 块、EAT `M=16` 克隆与 Sylber 帧率压缩**：对一段 `30 s` 通用音频，分别计算 BEATs（`16×16` 2D 块）、Dasheng（`64×4` 1D 块）与 Sylber（`4.27 Hz` 音节段）的总表征步数；再计算 Dasheng `25%` 可见块相对满序列的注意力压缩比，以及 EAT 在 $M \in \{1, 4, 16\}$ 时教师前向开销占比变化。
6. <a id="q-v4-ch08-06"></a>**`[E08-06 · ★★★ 系统设计]` 跨模态多域前端选型与层级融合方案**：假设你要构建一款同时处理中文远场多人会议转写、说话人注册验证与环境异常声警报的边缘 AI 终端，GPU 预算仅允许挂载至多两路冻结听觉编码器（或单一统一蒸馏编码器）。结合表 8-1、表 8-2、图 PF-V4-089 与式 (8-16)，给出具体编码器选型、各任务层融合配置及对应的一句话可证伪验收判据。

---

## 延伸阅读与核心文献

1. **对比量化与离线语音聚类**：Jang, E. et al. (2017), *Categorical Reparameterization with Gumbel-Softmax* ([arXiv:1611.01144](https://arxiv.org/abs/1611.01144)); Baevski, A. et al. (2020), *wav2vec 2.0* ([arXiv:2006.11477](https://arxiv.org/abs/2006.11477)); Hsu, W.-N. et al. (2021), *HuBERT* ([arXiv:2106.07447](https://arxiv.org/abs/2106.07447)); Chen, S. et al. (2022), *WavLM* ([arXiv:2110.13900](https://arxiv.org/abs/2110.13900))。
2. **随机投影与超大规模多语扩展**：Chiu, C.-C. et al. (2022), *BEST-RQ* ([arXiv:2202.01855](https://arxiv.org/abs/2202.01855)); Zhang, Y. et al. (2023), *Google USM: Scaling Automatic Speech Recognition Beyond 100 Languages* ([arXiv:2303.01037](https://arxiv.org/abs/2303.01037)); Chung, Y.-A. et al. (2021), *w2v-BERT* ([arXiv:2108.06209](https://arxiv.org/abs/2108.06209)); Barrault, L. et al. (2023), *SeamlessM4T / w2v-BERT 2.0* ([arXiv:2308.11596](https://arxiv.org/abs/2308.11596), [arXiv:2312.05187](https://arxiv.org/abs/2312.05187)); Chen, W. et al. (2024), *Towards Robust Speech Representation Learning for Thousands of Languages (XEUS)* (Interspeech 2024, E-Branchformer [arXiv:2210.00077](https://arxiv.org/abs/2210.00077)); Huang, H. et al. (2024), *NVIDIA NEST* ([arXiv:2408.13106](https://arxiv.org/abs/2408.13106)); Pratap, V. et al. (2023), *MMS* ([arXiv:2305.13516](https://arxiv.org/abs/2305.13516))。
3. **通用音频掩码重建与迭代声学单元**：Huang, P.-Y. et al. (2022), *Audio-MAE* ([arXiv:2207.06405](https://arxiv.org/abs/2207.06405)); Chen, S. et al. (2023), *BEATs* ([arXiv:2212.09058](https://arxiv.org/abs/2212.09058)); Chen, W. et al. (2024), *EAT* ([arXiv:2401.03497](https://arxiv.org/abs/2401.03497)); Dinkel, H. et al. (2024), *Dasheng* ([arXiv:2406.06992](https://arxiv.org/abs/2406.06992)); *OpenBEATs* ([arXiv:2507.14129](https://arxiv.org/abs/2507.14129)); *MiDashengLM* ([arXiv:2508.03983](https://arxiv.org/abs/2508.03983))。
4. **潜空间 JEPA、音节表征、全领域统一与层级探测**：*Audio-JEPA* ([arXiv:2507.02915](https://arxiv.org/abs/2507.02915)); *WavJEPA* ([arXiv:2509.23238](https://arxiv.org/abs/2509.23238)); *GMM-Anchored S-JEPA* ([arXiv:2602.09040](https://arxiv.org/abs/2602.09040)); Cho, C. J. et al. (2024/2026), *Sylber / Sylber 2.0* ([arXiv:2410.07168](https://arxiv.org/abs/2410.07168), [arXiv:2601.22306](https://arxiv.org/abs/2601.22306)); *USAD / USAD 2.0* ([arXiv:2506.18843](https://arxiv.org/abs/2506.18843), [arXiv:2606.06444](https://arxiv.org/abs/2606.06444)); *SPEAR* ([arXiv:2510.25955](https://arxiv.org/abs/2510.25955)); Yang, S.-W. et al. (2021), *SUPERB* ([arXiv:2105.01051](https://arxiv.org/abs/2105.01051)); Pasad, A. et al. (2021/2022), *Layer-wise Analysis of SSL Speech Models* ([arXiv:2107.04734](https://arxiv.org/abs/2107.04734), [arXiv:2211.03929](https://arxiv.org/abs/2211.03929)); Gong, Y. et al. (2023), *Whisper-AT* ([arXiv:2307.03183](https://arxiv.org/abs/2307.03183)); Radford, A. et al. (2022), *Whisper* ([arXiv:2212.04356](https://arxiv.org/abs/2212.04356)); 音乐专精延伸（详见第 16 章）：*MERT* ([arXiv:2306.00107](https://arxiv.org/abs/2306.00107)), *MuQ* ([arXiv:2501.01108](https://arxiv.org/abs/2501.01108))。
