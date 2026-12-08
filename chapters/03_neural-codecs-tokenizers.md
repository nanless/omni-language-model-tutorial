# 第 3 章 · 神经音频编解码器、离散 Tokenizer 与流式声码器

🌐 **简体中文** ｜ [English](../chapters_en/03_neural-codecs-tokenizers.md)

> **适用范围与复现提示**：本章对应 **关卡 2a（Gate 2a）**，承接第 0 章 [§0.3](00_math-foundations.md#sec-0-3) 量化数学与第 2 章听觉前端。本章系统剖析 **Mimi、Qwen-TTS-Tokenizer-12Hz、S3 Tokenizer、X-Codec 2.0 与 Code2Wav** 的核心结构；多码本自回归排布见第 4 章，全双工状态机见第 9 章，评测总账见第 13 章，无 Tokenizer 连续方案见第 15 章。全章 18 道零 GPU 实验与 8 段音频见 [`chapter03_experiments.py`](../codes/chapters/ch03/chapter03_experiments.py) 与 [`MANIFEST.json`](../codes/chapters/ch03/audio/MANIFEST.json)，交互可视化见 [Lab 1](../assets/readme/lab/lab01_mel_rvq_codec.html)。

第 2 章解决了“听见声波”的问题，但只要模型需要**开口发声或在统一离散词表内兼顾听说**，就必须走通对称的双向离散通路：编码器把声波压为极低码率整数符号，解码器或声码器再在数十毫秒内无咔哒地还原为高保真波形。本章依次拆解目标函数与量化梯度、声学编解码器与无查表量化、语义-声学解耦 Tokenizer、超低与变帧率前沿、以及流式声码器架构。

> **最小操作指标盒 #1（编解码器重建质量速查，完整定义与红线 → 第 13 章）**
>
> - **`PESQ-WB / PESQ-NB ↑`**：ITU-T P.862 侵入式语音质量分，宽带上限 $4.64$、窄带上限 $4.55$，强依赖逐样本时间与相位对齐。
> - **`STOI ↑`**：短时客观可懂度，取值 $[0, 1]$，衡量重建语音与参考语音时频包络的相关性。
> - **`UTMOS ↑`**：神经网络免参考自然度预测器（$1\sim 5$）；仅作代理分，**不等同于真人盲听 MOS**，且跨听测面板绝对分不可直比。
> - **`dWER ↓`**：解码词错误率（%），将重建波形送入冻结 ASR 模型转写并与真值比对，检验语言内容保真。
> - **`WavLM SIM ↑`**：用说话人验证微调后的 WavLM 嵌入计算重建与参考音频的余弦相似度，取值 $[0, 1]$（或 $0\sim 100\%$）。

阅读本章定量表时请同步牢记两条红线：代理指标高分可能掩盖局部金属伪影，须结合听感与域外探针核查；`streaming` 与 `strictly causal` 含义不同，延迟必须拆清分块、前瞻与计算开销（四条红线详见第 13 章）。

---

<a name="sec-3-1"></a>

## 3.1 神经编解码器目标函数：多分辨率 STFT、对抗 GAN 与量化梯度

训练高保真神经音频编解码器首先面对双重障碍：时域均方误差会被人耳无感的微小相移击垮，产生发闷均值声波；离散最近邻查找又会在 $\arg\min$ 处彻底切断反向梯度流。本节逐项推导解决这两大障碍的核心公式。

<a name="sec-3-1-1"></a>

### 3.1.1 多分辨率 STFT 损失：为何时域 L2 会被相位偏移击垮

**物理直觉**。人耳对稳态元音的整体相位平移几乎无感，只要谐波幅值包络与局部群延迟保持一致，听感就接近原声。但在时域波形空间中，正弦波平移半个周期即令逐样本 $L_2$ 误差增至原能量的四倍，迫使网络在相位难测的高频段输出趋零均值。

因此，神经编解码器与声码器普遍采用**多分辨率 STFT 损失（MR-STFT）**。记真实与重建波形为 $x[n]$、$\hat{x}[n]$，选定 $M$ 组涵盖短窗与长窗的 STFT 配置 $\{(N_{\mathrm{fft}}^{(m)}, H^{(m)}, N_{\mathrm{win}}^{(m)})\}_{m=1}^{M}$。设第 $m$ 尺度线性幅度谱为 $\mathbf{S}_m = |X_m[k,\ell]|$ 与 $\hat{\mathbf{S}}_m = |\hat{X}_m[k,\ell]|$，单尺度**谱收敛损失**与**对数幅度 $L_1$ 损失**定义为：

$$\mathcal{L}_{\mathrm{sc}}^{(m)}(x, \hat{x}) = \frac{\|\mathbf{S}_m - \hat{\mathbf{S}}_m\|_{F}}{\|\mathbf{S}_m\|_{F} + \varepsilon}, \qquad \mathcal{L}_{\mathrm{mag}}^{(m)}(x, \hat{x}) = \frac{1}{N_m}\left\|\ln(\mathbf{S}_m + \varepsilon) - \ln(\hat{\mathbf{S}}_m + \varepsilon)\right\|_{1} \tag{3-1}$$

其中 $\|\cdot\|_F$ 为弗罗贝尼乌斯范数，$N_m$ 为时频网格元素总数，$\varepsilon = 10^{-7}$ 防止对数溢出。跨 $M$ 个尺度取平均即构成总 MR-STFT 损失：

$$\mathcal{L}_{\mathrm{MR\text{-}STFT}}(x, \hat{x}) = \frac{1}{M}\sum_{m=1}^{M}\left(\mathcal{L}_{\mathrm{sc}}^{(m)}(x, \hat{x}) + \mathcal{L}_{\mathrm{mag}}^{(m)}(x, \hat{x})\right) \tag{3-2}$$

**互补机理与退化检验**。$\mathcal{L}_{\mathrm{sc}}^{(m)}$ 侧重高能量基频与低频共振峰收敛；$\mathcal{L}_{\mathrm{mag}}^{(m)}$ 在对数刻度放大微弱高频泛音与擦音误差。短窗锁住清塞音瞬态，长窗锁住精细谐波间距。当 $\hat{x} \equiv x$ 时，$\mathbf{S}_m \equiv \hat{\mathbf{S}}_m$，各项损失严格归零。

**算例验证（`E03-01`）**。在 $f_s = 16\ \mathrm{kHz}$ 下取 $2048$ 点双谐波参考 $y_{\mathrm{clean}} = 0.6\sin(2\pi\cdot 220 t_{\mathrm{c}}) + 0.3\sin(2\pi\cdot 880 t_{\mathrm{c}})$。对比两项扰动：仅叠加 $+0.8 / -1.1\ \mathrm{rad}$ 相移的 $y_{\mathrm{phase}}$，与将高频改为 $0.12\sin(2\pi\cdot 1200 t_{\mathrm{c}})$ 的包络畸变 $y_{\mathrm{env}}$。

在 $(256,64,256)$、$(512,128,512)$、$(1024,256,1024)$ 三尺度下，核心函数 `multi_resolution_stft_loss` 输出：

- 恒等输入：总损失精确为 **`0.0`**；
- 纯相位平移：谱收敛项仅 **`0.0021`**（对相移高度鲁棒），总损失 **`0.3490`**；
- 频谱包络畸变：谱收敛项升至 **`0.4814`**（放大逾 $229\times$），总损失升至 **`1.3313`**。

<a name="sec-3-1-2"></a>

### 3.1.2 对抗 GAN Hinge 损失、特征匹配与梯度平衡

> **前置微桥接：GAN Hinge 对抗与 DiT / 流匹配直觉**。在读入式 (3-3) 与 §3.5.2 之前，先把握两类生成原语：**对抗 Hinge GAN**（在离散编解码中由 VQGAN `arXiv:2012.09841` 与音频编解码器普及）让判别器给真样本打分超过 $+1$、假样本低于 $-1$，生成器则借特征匹配锚定中层声学统计量；**扩散 Transformer（DiT）与条件流匹配（CFM）**则把纯噪声沿学得的速度场分步积分为清晰梅尔谱或波形（完整 ODE 推导见第 6 章与第 8 章），适合离线高保真还原，却会带来多步采样与滑窗缓冲延迟。

幅度谱丢弃了细微相位耦合，在 $1\sim 3\ \mathrm{kbps}$ 下单靠 MR-STFT 易产生金属嗡鸣。主流编解码器均引入多判别器对抗训练，常联合**多周期波形判别器（MPD）**审查基频周期，与**多尺度复谱判别器（MS-STFTD）**审查实部虚部相位。

记 $K_D$ 个判别器为 $\{\mathcal{D}_{\phi, k}\}_{k=1}^{K_D}$（全局符号 `N6`），生成波形为 $\hat{x} = \mathcal{G}_\theta(x)$。铰链对抗目标写作：

$$\begin{aligned}
\mathcal{L}_{\mathcal{D}}^{\mathrm{hinge}} &= \frac{1}{K_D}\sum_{k=1}^{K_D}\left(\mathbb{E}_{x}\!\left[\max\!\left(0,\, 1 - \mathcal{D}_{\phi, k}(x)\right)\right] + \mathbb{E}_{\hat{x}}\!\left[\max\!\left(0,\, 1 + \mathcal{D}_{\phi, k}(\hat{x})\right)\right]\right), \\
\mathcal{L}_{\mathcal{G}}^{\mathrm{codec}} &= \frac{1}{K_D}\sum_{k=1}^{K_D}\mathbb{E}_{\hat{x}}\!\left[\max\!\left(0,\, 1 - \mathcal{D}_{\phi, k}(\hat{x})\right)\right], \qquad
\mathcal{L}_{\mathcal{G}}^{\mathrm{std}} = -\frac{1}{K_D}\sum_{k=1}^{K_D}\mathbb{E}_{\hat{x}}\!\left[\mathcal{D}_{\phi, k}(\hat{x})\right]
\end{aligned} \tag{3-3}$$

SoundStream、EnCodec 与 Mimi 采用带间隔截断的 $\mathcal{L}_{\mathcal{G}}^{\mathrm{codec}}$：一旦合成样本超过阈值 $1$ 即停止施加对抗梯度，避免过度追分损毁音质；Lim–Ye 形式 $\mathcal{L}_{\mathcal{G}}^{\mathrm{std}}$ 则无上界截断。

为把判别器隐层听觉特征反哺生成器，还需加入跨中间层的**归一化特征匹配损失**。设第 $k$ 个判别器第 $\ell$ 层特征为 $\mathcal{D}_{\phi,k}^{(\ell)}$（共 $L_k$ 层）：

$$\mathcal{L}_{\mathrm{FM}}(\mathcal{G}_\theta) = \frac{1}{K_D}\sum_{k=1}^{K_D}\frac{1}{L_k}\sum_{\ell=1}^{L_k} \frac{\left\|\mathcal{D}_{\phi, k}^{(\ell)}(x) - \mathcal{D}_{\phi, k}^{(\ell)}(\hat{x})\right\|_{1}}{\left\|\mathcal{D}_{\phi, k}^{(\ell)}(x)\right\|_{1} + \varepsilon} \tag{3-4}$$

EnCodec（`arXiv:2210.13438`）进一步引入**梯度损失平衡器**：在解码输出处按各项梯度范数均值做归一化重加权，使重建、对抗与特征匹配比例与绝对量纲解耦。Mimi（`arXiv:2410.00037`）更在 $1.1\ \mathrm{kbps}$ 下证明，去掉逐点重建损失、仅靠纯对抗 Hinge + 特征匹配 + 语义蒸馏，可生成更锐利自然的语音。

**手算玩具例（`E03-02`）**。设判别器真样本打分为 $[1.2, 0.8, 0.5, 1.5]$，弱假样本为 $[-0.9, -0.4, -1.3, -0.2]$，强假样本为 $[0.8, 0.9, 1.1, 0.7]$：

1. 真样本铰链均值为 $\operatorname{mean}([0, 0.2, 0.5, 0]) = 0.175$；弱假样本为 $\operatorname{mean}([0.1, 0.6, 0, 0.8]) = 0.375$，合计 $\mathcal{L}_{\mathcal{D}}^{\mathrm{hinge}} = \mathbf{0.55}$；
2. 弱生成器 `codec_hinge` 为 $\operatorname{mean}([1.9, 1.4, 2.3, 1.2]) = \mathbf{1.70}$；强生成器降至 $\operatorname{mean}([0.2, 0.1, 0, 0.3]) = \mathbf{0.15}$；
3. 两层特征图第一层真实绝对均值 $1.25$、$L_1$ 差 $0.125$（比值 $0.10$），第二层对应 $0.50$ 与 $0.10$（比值 $0.20$），平均得 $\mathcal{L}_{\mathrm{FM}} = \mathbf{0.15}$。

<a name="sec-3-1-3"></a>

### 3.1.3 量化梯度流：STE 精确反传、EMA 死码重启、SimVQ 与旋转技巧

标准 **VQ-VAE**（`arXiv:1711.00937`）在实际音频编解码器训练中存在两大顽疾：**码本坍缩**（大量码字失活，如 CosyVoice 1 早期 VQ 仅用约 $23\%$）以及 **STE 恒等雅可比抹平几何偏差**。2023～2025 年形成四代系统化修复方案。

![图98 VQ-VAE 前向离散不可微断点与反向直通估计、旋转技巧及 SimVQ 梯度流](../figures/fig98_concept_vq_ste_gradient.png)

读**图 98** 时顺着红色虚线梯度流与底部三框即可掌握全貌：前向最近邻 $\arg\min$ 导数几乎处处为零，STE 将 $\partial\mathcal{L}/\partial\mathbf{z}_q$ 直接复制给 $\mathbf{z}_e$；底栏三块对应（1）码本/承诺损失与 EMA 重启、（2）修正方向与模长的旋转技巧、（3）线性耦合全体码字的 SimVQ 与无查表量化。

#### 1. VQ-VAE 逐元素解析梯度核验（`E03-03`）

设潜特征 $\mathbf{Z}_e \in \mathbb{R}^{T \times D}$ 与码本 $\mathbf{E} \in \mathbb{R}^{V \times D}$，记最近邻索引 $k_t^* = \arg\min_k \|\mathbf{z}_{e,t} - \mathbf{e}_k\|_2^2$、量化输出 $\mathbf{z}_{q,t} = \mathbf{e}_{k_t^*}$。按跨全部 $TD$ 元素取均值的归一化口径，前向代理、辅助损失与解析梯度为：

$$\begin{aligned}
\mathbf{z}_{q,t}^{\mathrm{STE}} &= \mathbf{z}_{e,t} + \operatorname{sg}\!\left[\mathbf{z}_{q,t} - \mathbf{z}_{e,t}\right], \\
\mathcal{L}_{\mathrm{cb}} &= \frac{1}{TD}\sum_{t=1}^{T}\left\|\operatorname{sg}[\mathbf{z}_{e,t}] - \mathbf{e}_{k_t^*}\right\|_2^2, \qquad
\mathcal{L}_{\mathrm{cmt}} = \frac{\beta_{\mathrm{cmt}}}{TD}\sum_{t=1}^{T}\left\|\mathbf{z}_{e,t} - \operatorname{sg}[\mathbf{e}_{k_t^*}]\right\|_2^2, \\
\frac{\partial \mathcal{L}}{\partial \mathbf{z}_{e,t}} &= \frac{\partial \mathcal{L}_{\mathrm{rec}}}{\partial \mathbf{z}_{q,t}} + \frac{2\beta_{\mathrm{cmt}}}{TD}\left(\mathbf{z}_{e,t} - \mathbf{e}_{k_t^*}\right), \qquad
\frac{\partial \mathcal{L}_{\mathrm{cb}}}{\partial \mathbf{e}_k} = -\frac{2}{TD}\sum_{t:\, k_t^* = k}\left(\mathbf{z}_{e,t} - \mathbf{e}_k\right)
\end{aligned} \tag{3-5}$$

**手算验证**。取 $T=2, D=2, \beta_{\mathrm{cmt}}=0.25$，令 $\mathbf{z}_{e,0} = [1.2, -0.7]^\top$、$\mathbf{z}_{e,1} = [-0.8, 0.9]^\top$，码本 $\mathbf{e}_0 = [1, -1]^\top$、$\mathbf{e}_1 = [-1, 1]^\top$、$\mathbf{e}_2 = [0, 0]^\top$。最近邻命中 `[0, 1]`，前向差为精确 $0.0$。

两帧误差平方和依次为 $0.2^2 + 0.3^2 = 0.13$ 与 $0.2^2 + (-0.1)^2 = 0.05$，除以 $TD = 4$ 得 $\mathcal{L}_{\mathrm{cb}} = \mathbf{0.045}$。承诺项对 $z_{e,0,0}$ 的解析偏导为 $\frac{2\times 0.25}{4}\times 0.2 = 0.025$，与中心有限差分误差仅 **$2.75 \times 10^{-12}$**。

#### 2. 码本坍缩诊断与 EMA 死码重启（`E03-04`）

诊断码本健康度须同步监测**活跃利用率 $U$** 与**码本困惑度 $\mathrm{PPL}$**。记批内命中频率为 $p_k$：

$$U = \frac{1}{V}\sum_{k=1}^{V}\mathbb{I}(p_k > 0), \qquad H = -\sum_{k:\, p_k > 0} p_k \ln p_k, \qquad \mathrm{PPL} = \exp(H) \in [1, V] \tag{3-6}$$

全均匀使用时 $H = \ln V$、$\mathrm{PPL} = V$。SoundStream 与 EnCodec 采用在线 $k$-均值 EMA 更新、拉普拉斯平滑分母与死码重启阈值 $N_{\mathrm{dead}}$：

$$\begin{aligned}
N_k^{(t)} &= \gamma N_k^{(t-1)} + (1 - \gamma)\, n_k^{(t)}, \qquad \mathbf{m}_k^{(t)} = \gamma \mathbf{m}_k^{(t-1)} + (1 - \gamma)\sum_{i:\, k_i^* = k} \mathbf{z}_{e,i}, \\
\tilde{N}_k^{(t)} &= \frac{N_k^{(t)} + \varepsilon}{N_{\mathrm{tot}}^{(t)} + V\varepsilon}\, N_{\mathrm{tot}}^{(t)}, \qquad \mathbf{e}_k^{(t)} = \frac{\mathbf{m}_k^{(t)}}{\max(\tilde{N}_k^{(t)}, \varepsilon)}, \qquad N_k^{(t)} < N_{\mathrm{dead}} \implies \mathbf{e}_k^{(t)} \leftarrow \mathbf{z}_{e, r_k}
\end{aligned} \tag{3-7}$$

其中 $r_k$ 从当批活跃编码特征中随机抽样。在 `E03-04` 的 $V=32, D=4$ 漂移模拟中，初始 $28$ 个码字偏离流形，朴素查找仅 $4/32$ 活跃（$U = \mathbf{0.125}$，$\mathrm{PPL} = \mathbf{3.595}$）；经 4 步 EMA 与死码重启（累计重置 **$33$** 次），利用率升至 **$1.0$**，困惑度跃至 **$29.021$**。

![图15 活跃码本利用率与归一化信息熵在朴素 VQ、EMA 死码重启与 FSQ 下的演化对比](../figures/fig15_ch03_codebook_collapse_vs_fsq.png)

读**图 15** 时，先看左图利用率与右图归一化熵的动态反差：面对特征漂移，朴素 VQ-VAE 因落选码字零梯度，活跃率长期滞留在 $44\%\sim 65\%$；引入 EMA 死码重启后，活跃率迅速拉升至 $90\%\sim 98\%$、归一化熵逼近 $95\%$。

相比之下，采用隐式格点的 FSQ（$L=[4,4,4]$）自第 0 步起即稳定保持 $95\%\sim 100\%$ 的活跃码本利用率与 $93\%\sim 98\%$ 的归一化信息熵，无须码本参数与重启机制。实现偶数刻度 $L_j=4$ 时，须按 §3.2.4 式 (3-15) 先加半宽 $h_j=1.5$ 再取整，避免银行家舍入将 4 档误塌缩为 2 档。

#### 3. SimVQ：单层线性重参数化耦合全体码字（`E03-05`）

由式 (3-5) 末行可见标准 VQ 坍缩的代数根源：梯度 $\partial\mathcal{L}_{\mathrm{cb}}/\partial\mathbf{e}_k$ 仅在当批命中码字处非零，其余码字原地停滞。Zhu 等人在 **SimVQ**（ICCV 2025，`arXiv:2411.02038`）中冻结随机基矩阵 $\mathbf{C} \in \mathbb{R}^{V \times D_c}$，仅经单一共享线性层 $\mathbf{W} \in \mathbb{R}^{D_c \times D}$ 生成有效码本 $\mathbf{C}_{\mathrm{eff}} = \mathbf{C}\mathbf{W}$。

记有效码本直接梯度为 $\mathbf{G}_{\mathrm{eff}} = \frac{\partial \mathcal{L}}{\partial \mathbf{C}_{\mathrm{eff}}}$，按矩阵链式法则推导 $\mathbf{W}$ 的梯度及步长 $\eta$ 下全体有效码本的同步位移：

$$\mathbf{C}_{\mathrm{eff}} = \mathbf{C}\mathbf{W}, \qquad \frac{\partial \mathcal{L}}{\partial \mathbf{W}} = \mathbf{C}^\top \mathbf{G}_{\mathrm{eff}}, \qquad \Delta \mathbf{C}_{\mathrm{eff}} = \mathbf{C}\left(\mathbf{W} - \eta \frac{\partial \mathcal{L}}{\partial \mathbf{W}}\right) - \mathbf{C}\mathbf{W} = -\eta\left(\mathbf{C}\mathbf{C}^\top\right)\mathbf{G}_{\mathrm{eff}} \tag{3-8}$$

**代数洞察与退化检验**。只要基矩阵各行非两两正交，格拉姆矩阵 $\mathbf{C}\mathbf{C}^\top$ 就几乎处处稠密。哪怕当步仅命中**唯一 $1$ 个码字**，梯度流经共享 $\mathbf{W}$ 后也会牵动**全部 $V$ 个有效码字协同旋转与缩放**。

在 `E03-05`（$V=16, D=4$，单帧仅命中 1 个码字）中，直接 VQ 只移动 **$1$** 个码字，SimVQ 同步移动了全部 **$16/16$** 个有效码字。退化检验：若 $\mathbf{C} = \mathbf{I}_V$，则 $\mathbf{C}\mathbf{C}^\top = \mathbf{I}_V$，式 (3-8) 严格退化为孤立更新的标准 VQ。与之互补的 **IBQ**（索引反向传播量化，`arXiv:2412.02692`）对全体码字的软相似分布执行直通反传，同样实现全码本联合梯度更新。

#### 4. 旋转技巧（Rotation Trick）：保角保模梯度传输（`E03-06`）

标准 STE 强设 $\partial \mathbf{z}_q / \partial \mathbf{z}_e = \mathbf{I}$，忽略了 $\mathbf{z}_e$ 与 $\mathbf{z}_q$ 之间的夹角与模长比。Fifty 等人在 **Rotation Trick**（ICLR 2025，`arXiv:2410.06424`）中为每帧构造唯一正交旋转 $\mathbf{R}$ 与模长缩放 $\lambda$，使 $\mathbf{z}_q = \lambda\mathbf{R}\mathbf{z}_e$ 精确成立，再对 $\lambda\mathbf{R}$ 施加停止梯度。

记单位向量 $\hat{\mathbf{z}}_e = \mathbf{z}_e / \|\mathbf{z}_e\|_2$、$\hat{\mathbf{z}}_q = \mathbf{z}_q / \|\mathbf{z}_q\|_2$ 与角平分单位向量 $\hat{\mathbf{r}} = \frac{\hat{\mathbf{z}}_e + \hat{\mathbf{z}}_q}{\|\hat{\mathbf{z}}_e + \hat{\mathbf{z}}_q\|_2}$。

反向退化情形 $\hat{\mathbf{z}}_q = -\hat{\mathbf{z}}_e$ 在 $D \ge 2$ 维下任取单位向量 $\hat{\mathbf{u}} \perp \hat{\mathbf{z}}_e$，经两次正交反射构造真旋转 $\mathbf{R} = \mathbf{I} - 2\hat{\mathbf{z}}_e\hat{\mathbf{z}}_e^\top - 2\hat{\mathbf{u}}\hat{\mathbf{u}}^\top \in \mathrm{SO}(D)$（$D=2$ 时化为 $-\mathbf{I}$）。一般情形利用两步豪斯霍尔德反射构造：

$$\begin{aligned}
\lambda &= \frac{\|\mathbf{z}_q\|_2}{\|\mathbf{z}_e\|_2}, \qquad \mathbf{R} = \mathbf{I} - 2\hat{\mathbf{r}}\hat{\mathbf{r}}^\top + 2\hat{\mathbf{z}}_q\hat{\mathbf{z}}_e^\top, \\
\mathbf{z}_q^{\mathrm{rot}} &= \operatorname{sg}\!\left[\lambda \mathbf{R}\right]\mathbf{z}_e, \qquad \frac{\partial \mathcal{L}}{\partial \mathbf{z}_e} = \left(\lambda \mathbf{R}\right)^\top \frac{\partial \mathcal{L}}{\partial \mathbf{z}_q} = \lambda \mathbf{R}^\top \frac{\partial \mathcal{L}}{\partial \mathbf{z}_q}
\end{aligned} \tag{3-9}$$

**零跳步证明**。记 $c = \hat{\mathbf{z}}_e^\top \hat{\mathbf{z}}_q$，有 $\|\hat{\mathbf{z}}_e + \hat{\mathbf{z}}_q\|_2^2 = 2(1 + c)$，从而 $\hat{\mathbf{r}}^\top \hat{\mathbf{z}}_e = \hat{\mathbf{r}}^\top \hat{\mathbf{z}}_q = \sqrt{(1 + c)/2}$。逐项展开 $\mathbf{R}\hat{\mathbf{z}}_e$ 与 $\mathbf{R}^\top \mathbf{R}$：

$$\begin{aligned}
\mathbf{R}\hat{\mathbf{z}}_e &= \hat{\mathbf{z}}_e - 2\left(\hat{\mathbf{r}}^\top \hat{\mathbf{z}}_e\right)\hat{\mathbf{r}} + 2\hat{\mathbf{z}}_q\left(\hat{\mathbf{z}}_e^\top \hat{\mathbf{z}}_e\right) = \hat{\mathbf{z}}_e - (\hat{\mathbf{z}}_e + \hat{\mathbf{z}}_q) + 2\hat{\mathbf{z}}_q = \hat{\mathbf{z}}_q, \\
\mathbf{R}^\top \mathbf{R} &= \left(\mathbf{I} - 2\hat{\mathbf{r}}\hat{\mathbf{r}}^\top + 2\hat{\mathbf{z}}_e\hat{\mathbf{z}}_q^\top\right)\left(\mathbf{I} - 2\hat{\mathbf{r}}\hat{\mathbf{r}}^\top + 2\hat{\mathbf{z}}_q\hat{\mathbf{z}}_e^\top\right) \\
&= \mathbf{I} + 2\hat{\mathbf{z}}_e\hat{\mathbf{z}}_q^\top + 2\hat{\mathbf{z}}_q\hat{\mathbf{z}}_e^\top - 4(\hat{\mathbf{r}}^\top\hat{\mathbf{z}}_q)\hat{\mathbf{r}}\hat{\mathbf{z}}_e^\top - 4(\hat{\mathbf{z}}_q^\top\hat{\mathbf{r}})\hat{\mathbf{z}}_e\hat{\mathbf{r}}^\top + 4\hat{\mathbf{z}}_e\hat{\mathbf{z}}_e^\top \\
&= \mathbf{I} + 2\hat{\mathbf{z}}_e\hat{\mathbf{z}}_q^\top + 2\hat{\mathbf{z}}_q\hat{\mathbf{z}}_e^\top - 2(\hat{\mathbf{z}}_e + \hat{\mathbf{z}}_q)\hat{\mathbf{z}}_e^\top - 2\hat{\mathbf{z}}_e(\hat{\mathbf{z}}_e + \hat{\mathbf{z}}_q)^\top + 4\hat{\mathbf{z}}_e\hat{\mathbf{z}}_e^\top = \mathbf{I}
\end{aligned} \tag{3-10}$$

两端同乘 $\|\mathbf{z}_q\|_2$ 得到前向恒等式 $\lambda \mathbf{R}\mathbf{z}_e = \mathbf{z}_q$。退化检验：若 $\mathbf{z}_e = \mathbf{z}_q$，则 $\lambda=1$、$\hat{\mathbf{r}} = \hat{\mathbf{z}}_e$、$\mathbf{R} = \mathbf{I}$，旋转技巧平滑退化回标准 STE。

**3D 手算例（`E03-06`）**。取第 0 帧 $\mathbf{z}_e = [2.0, 0, 0]^\top$、$\mathbf{z}_q = [0, 1.5, 0]^\top$、上游梯度 $\mathbf{g} = [1.0, 0, 0]^\top$。算得 $\lambda = 1.5 / 2.0 = \mathbf{0.75}$，$\hat{\mathbf{r}} = \frac{1}{\sqrt{2}}[1, 1, 0]^\top$，$\mathbf{R}$ 将 $x$ 轴逆时针转 $+90^\circ$ 至 $y$ 轴。

实测正交误差与前向误差均为 **$4.44 \times 10^{-16}$**；反向梯度经顺时针转回并缩放得 $\lambda \mathbf{R}^\top \mathbf{g} = \mathbf{[0.0, -0.75, 0.0]^\top}$，精准保留了相对几何信息，而非像 STE 那样盲传 $[1.0, 0, 0]^\top$。

> **本节失效边界**：多判别器训练若缺乏梯度平衡器且对抗权重过高，会诱发高频嘶声与内容失真；大词表（$V \ge 4096$）上使用无 EMA 重启、无 SimVQ 且无球面归一化的朴素 VQ，码本利用率常在数千步内跌破 $25\%$。

---

<a name="sec-3-2"></a>

## 3.2 声学编解码器谱系：RVQ、量化器 Dropout 与无查表标量量化

2021～2026 年，声学编解码器沿两条主轴演进：码率从 $6\sim 24\ \mathrm{kbps}$ 压至亚千比特单码本，量化机理从显式查找表转向**隐式无查表标量量化**。

<a name="sec-3-2-1"></a>

### 3.2.1 离散码率算术、张量轴序桥接与多级 RVQ 衰减

设编解码器采样率为 $f_s$、累积步长为 $S$，则帧率 $f_r = f_s / S$。若每帧输出 $Q$ 层码本、各层词表大小为 $V_q$，其十进制比特率 $R$（单位 `bps`，规范 `N7`）为：

$$f_r = \frac{f_s}{S}, \qquad R = f_r \sum_{q=1}^{Q} \log_2(V_q)\ \mathrm{bps} \tag{3-11}$$

**张量轴序桥接（规范 `N9`）**。语言模型训练代码普遍采用时间优先布局 `(B, T, Q)`，而 EnCodec、DAC 与 Mimi 等编解码器仓库接口常返回码本优先布局 `(B, Q, T)`。本章 `vq_rvq_fsq.py` 提供 `swap_time_codebook_axes` 显式转换，避免将码本轴误送入时间注意力。

**多级 RVQ 与量化器随机丢弃（Quantizer Dropout）**。训练期对每条样本均匀抽样截断深度 $Q_{\mathrm{drop}} \sim \mathcal{U}\{1, \dots, Q\}$，仅累加前 $Q_{\mathrm{drop}}$ 级送入解码器：

$$\begin{aligned}
\mathbf{r}_0 &= \mathbf{z}_e, \qquad \mathbf{q}_q = \mathcal{Q}_q(\mathbf{r}_{q-1}), \qquad \mathbf{r}_q = \mathbf{r}_{q-1} - \mathbf{q}_q, \\
\hat{\mathbf{z}}_{1:Q_{\mathrm{drop}}} &= \sum_{q=1}^{Q_{\mathrm{drop}}}\mathbf{q}_q, \qquad \mathrm{SNR}_q = 10\log_{10}\frac{\mathbb{E}[\|\mathbf{z}_e\|_2^2]}{\mathbb{E}[\|\mathbf{r}_q\|_2^2]}
\end{aligned} \tag{3-12}$$

量化器 Dropout 带来双重红利：单权重即可在推理期弹性截断切换码率，同时强迫浅层优先吸收最大方差骨架，形成严格的由粗到细排序。在 `E03-08` 中，$128 \times 8$ 特征经 8 级 $K=8$ RVQ，截取 $Q=1,2,4,8$ 级信噪比依次达 **`[2.256, 4.482, 8.975, 18.116]` dB**，前 4 级截断与全解第 4 级误差完全吻合，转置形状为 `[8, 128]`。

![图14 RVQ 残差能量随码本深度的几何衰减与累积信噪比边际收益递减](../figures/fig14_ch03_rvq_residual_decay.png)

读**图 14** 时对照左右两栏（25 Hz, $K=8$, 每级 $75\ \mathrm{bps}$ 的四元音对数梅尔潜特征）：左图残差能量比沿每级衰减因子 $\rho = 0.63$ 呈几何下降；右图显示前两级分别贡献 $+5.4\ \mathrm{dB}$ 与 $+4.4\ \mathrm{dB}$，第 $4\sim 8$ 级边际收益递减至约 $+1.4\ \mathrm{dB}$/级（累积达 $19.4\ \mathrm{dB}$）。这解释了为何语言模型主干多只直接预测浅层码本。

<a name="sec-3-2-2"></a>

### 3.2.2 声学编解码器演进：SoundStream、EnCodec、DAC 与组/多尺度拓扑

早期声学编解码器优先追求全频段波形保真，覆盖语音、音乐与环境声：

- **SoundStream（Google，2021，`arXiv:2107.03312`）与 EnCodec（Meta，2022，`arXiv:2210.13438`）**：确立因果 SEANet + RVQ + Quantizer Dropout + 多判别器 GAN 范式。EnCodec 24 kHz 单声道为严格因果模型，编码器下采样步长 $(2,4,5,8)$（解码器逆序上采样 $(8,5,4,2)$），总步长 $S = 320$ 对应 $75\ \mathrm{Hz}$ 帧率与 $13.33\ \mathrm{ms}$ 帧期，配 2 层 LSTM 与 $V=1{,}024$ 码本，$Q \in \{2,\dots,32\}$ 覆盖 $1.5\sim 24\ \mathrm{kbps}$；而 **48 kHz 立体声版（$150\ \mathrm{Hz}$）为非因果模型**。
- **Descript Audio Codec（DAC，2023，`arXiv:2306.06546`）**：通用音频高保真标杆，44.1 kHz 版步长 $(2,4,8,8)=512$ 对应 $86.13\ \mathrm{Hz}$、$Q=9, V=1024$（约 $7.75\sim 8.0\ \mathrm{kbps}$）。DAC 通过三项改进把码本利用率推至近 $100\%$：BigVGAN Snake 激活（§3.5.1）、升级多判别器，以及源于 **ViT-VQGAN**（`arXiv:2110.04627`）的**低维因子化 $\ell_2$ 归一化码本**。

**推导 DAC 球面恒等式与尺度不变性（`E03-07`）**。DAC 先用 $\mathbf{W}_{\mathrm{in}} \in \mathbb{R}^{D \times d_c}$ 把特征压至低维（如 $d_c=8$），再将投影向量 $\mathbf{u}_t = \mathbf{z}_{e,t}\mathbf{W}_{\mathrm{in}}$ 与码字 $\mathbf{e}_k$ 归一化到单位超球面 $\mathbb{S}^{d_c-1}$：

$$\hat{\mathbf{u}}_t = \frac{\mathbf{u}_t}{\|\mathbf{u}_t\|_2}, \qquad \hat{\mathbf{e}}_k = \frac{\mathbf{e}_k}{\|\mathbf{e}_k\|_2}, \qquad \|\hat{\mathbf{u}}_t - \hat{\mathbf{e}}_k\|_2^2 = \|\hat{\mathbf{u}}_t\|_2^2 + \|\hat{\mathbf{e}}_k\|_2^2 - 2\langle \hat{\mathbf{u}}_t, \hat{\mathbf{e}}_k \rangle = 2 - 2\langle \hat{\mathbf{u}}_t, \hat{\mathbf{e}}_k \rangle \tag{3-13}$$

对任意正标量 $\alpha > 0$，输入缩放为 $\alpha\mathbf{z}_{e,t}$ 后单位化结果仍为 $\hat{\mathbf{u}}_t$，最近邻查找等价于最大化余弦相似度，彻底免疫范数漂移。在 `E03-07` 中，球面恒等误差仅 **$8.88 \times 10^{-16}$**，输入放大 $5\times$ 索引完全一致。但 DAC 在极低码率下会崩溃：LibriSpeech `test-clean` 上截断至 $1\ \mathrm{kbps}$（`DAC-1k`）时，`PESQ-WB` 从 `DAC-4k` 的 $2.59$ 跌至 $1.25$，`SIM` 跌至 $0.44$。

三类声学拓扑进一步扩展了码本深度与频宽：

- **HiFi-Codec（2023，`arXiv:2305.02765`）组残差量化（GRVQ）**：沿通道将潜向量切分为 $G$ 组并行运行浅层 $Q'$ 级 RVQ，将总深度压至 4 层（50 Hz, $2.0\ \mathrm{kbps}$）：
  $$\mathbf{z}_e = \left[\mathbf{z}_e^{(1)},\, \dots,\, \mathbf{z}_e^{(G)}\right], \qquad \hat{\mathbf{z}}_e^{(g)} = \sum_{q=1}^{Q'} \mathcal{Q}_{g,q}\!\left(\mathbf{r}_{q-1}^{(g)}\right), \qquad \hat{\mathbf{z}}_e = \left[\hat{\mathbf{z}}_e^{(1)},\, \dots,\, \hat{\mathbf{z}}_e^{(G)}\right] \tag{3-14}$$
- **APCodec / APCodec+（2024，`arXiv:2402.10533`、`2410.22807`）**：在 ConvNeXt v2 骨干上并行编解码幅度谱与相位谱并经 iSTFT 还原，以 $4.5\sim 6.0\ \mathrm{kbps}$（$150\ \mathrm{Hz}$）直达 **48 kHz**；流式版 APCodec-S 借助非因果到因果蒸馏压低延迟。
- **SNAC（2024，`arXiv:2410.14411`）**：多尺度 RVQ 为不同层级分配递进时间分辨率。24 kHz 语音采用 12 Hz、23 Hz、47 Hz 三档层级，合计约 $0.98\ \mathrm{kbps}$。
- **FlowDec（2025，`arXiv:2503.01485`）与 Stable Audio Open Oobleck VAE（2024，`arXiv:2407.14358`）**：FlowDec 以非对抗离散全频（48 kHz）编解码器搭配少步条件流匹配随机后置滤波器，在无 GAN 判别器下恢复高感知音质；Stable Audio Open 的 Oobleck VAE 则是 44.1 kHz 立体声连续潜空间标杆，构成离散 DAC 的重要连续对照（详参第 8/15 章）。

<a name="sec-3-2-3"></a>

### 3.2.3 单码本浪潮：WavTokenizer、BigCodec 与 Single-Codec

为消除多码本展平或延迟模式复杂度（见第 4 章），2024 年起三条路线验证了**单层码本（$Q=1$）**在亚千比特上的可行性：

1. **WavTokenizer（2024，`arXiv:2408.16532`）**：单码本（$Q=1, V=4{,}096$）搭配 Vocos 风格 iSTFT 注意力解码器，把 24 kHz 通用音频压至 **$40\ \mathrm{Hz}$**（$0.48\ \mathrm{kbps}$）或 **$75\ \mathrm{Hz}$**（$0.90\ \mathrm{kbps}$）。LibriTTS `test-clean` 上，$0.5 / 0.9\ \mathrm{kbps}$ 分别达 `UTMOS` $4.0186 / 4.2580$、`PESQ` $2.1142 / 2.4923$（真值 `UTMOS` $4.3794$）。
2. **BigCodec（东京大学与微软研究院，2024，`arXiv:2409.05377`）**：非因果架构，将编解码器参数扩增至 **$159\ \mathrm{M}$** 并引入 BiLSTM。其 16 kHz 单码本配置为 $Q=1, V=8{,}192$、$80\ \mathrm{Hz}$，码率 **$1.04\ \mathrm{kbps}$**；在 LibriSpeech `test-clean` 取得 `PESQ-WB` **$2.68$**、`STOI` **$0.93$**、`SIM` **$0.84$** 与 `MUSHRA` **$92.33$**（超越 6 kbps EnCodec 的 $70.33$），代价是偏离线高算力。
3. **Single-Codec（2024，`arXiv:2406.07422`）**：用 BLSTM 上下文加全局说话人参考编码器解耦音色与帧级内容。以 24 kHz、步长 $1{,}024$ 对应帧率 **$23.4375\ \mathrm{Hz}$** 与 $V=8{,}192$（$13\ \mathrm{bit}$）核算，精确码率低至 **$304.6875\ \mathrm{bps}$**（约 $304.7\ \mathrm{bps}$，见 `E03-11`）。

<a name="sec-3-2-4"></a>

### 3.2.4 无查表隐式标量量化（FSQ、LFQ、BSQ）与 NeuCodec

2024～2026 年，新一代单码本 Tokenizer 普遍舍弃显式 $V \times D$ 查找表，改用结构性免疫坍缩的**隐式整数格点量化**。

#### 1. 有限标量量化（FSQ，`arXiv:2309.15505`）的奇偶统一映射

为避免图 15 暴露的偶数阶银行家舍入坍缩，无论 $L_j \ge 2$ 为奇或偶，均须**先加半宽 $h_j = (L_j - 1)/2$ 再取整**，再以混合进制建立无损双射：

$$\begin{aligned}
u_j &= h_j \tanh(z_j) \in (-h_j,\, +h_j), \qquad
d_j = \operatorname{clip}\!\left(\operatorname{round}(u_j + h_j),\; 0,\; L_j - 1\right), \\
\hat{z}_j &= \frac{d_j - h_j}{h_j} \in [-1, +1], \qquad
\hat{z}_j^{\mathrm{STE}} = \frac{u_j}{h_j} + \operatorname{sg}\!\left[\hat{z}_j - \frac{u_j}{h_j}\right], \\
I &= \sum_{j=1}^{d_{\mathrm{fsq}}} d_j \prod_{r = j+1}^{d_{\mathrm{fsq}}} L_r, \qquad V_{\mathrm{FSQ}} = \prod_{j=1}^{d_{\mathrm{fsq}}} L_j
\end{aligned} \tag{3-15}$$

**奇偶自检**：$L_j=4$ 时 $h_j=1.5$，$u_j + h_j \in (0, 3)$ 均匀取整至全部 4 档 $\{0,1,2,3\}$，映射为均匀步距格点 $\{-1, -\frac{1}{3}, +\frac{1}{3}, +1\}$。`E03-09` 实测混合进制往返误差为精确 **$0.0$**。代表落地系统包括：

- **LFSC（NVIDIA，2024，`arXiv:2409.12117`）与 Stable Codec / TAAE（2024，`arXiv:2411.19842`）**：LFSC 以 $21.5\ \mathrm{Hz}$、$1.89\ \mathrm{kbps}$ 的 FSQ 加对抗训练证实低帧率 FSQ 可显著加速语音大模型训推；Stable Codec 采用 25 Hz 纯 Transformer 与 $[6]^6 = 46{,}656$（$400\ \mathrm{bps}$）或两级残差 FSQ $2\times [5]^6$（$700\ \mathrm{bps}$）。
- **NeuCodec（Neuphonic，2025，`arXiv:2509.09550`）**：面向商用语音大模型且全程基于 CC-BY/CC0 洁净数据训练（Apache-2.0）的 24 kHz 编解码器（含 42M 端侧蒸馏版 Distill-NeuCodec），工作于 **$50\ \mathrm{Hz}$**，8 维 FSQ 刻度 **`[4, 4, 4, 4, 4, 4, 4, 4]`** 对应 $V = 4^8 = \mathbf{65{,}536} = 2^{16}$（$16\ \mathrm{bits/frame}$），精确比特率 **$800.0\ \mathrm{bps}$**（$0.80\ \mathrm{kbps}$，见 `E03-09`）。在 CMU-Arctic 24 kHz 上，Distill-NeuCodec 达 `PESQ` $2.12$、`STOI` $0.91$、`WER` $2.8\%$（编码 RTF $0.003$）。

#### 2. 无查表量化（LFQ，`arXiv:2310.05737`）与熵正则化

令每维 $L_j=2$ 退化为 MAGVIT-v2 的二值 **LFQ**：$\hat{\mathbf{z}} = \operatorname{sign}(\mathbf{z}) \in \{-1, +1\}^d$（$V=2^d$）。温度 $T_{\mathrm{temp}}$ 下独立比特软概率为 $P(b_j=1\mid z_j) = \sigma(2z_j / T_{\mathrm{temp}})$，以双项熵正则兼顾帧内锐度与批边缘均匀度：

$$\mathcal{L}_{\mathrm{ent}} = \underbrace{\mathbb{E}_{\mathbf{z}}\!\left[H\!\left(q(c \mid \mathbf{z})\right)\right]}_{\text{sample certainty}} - \gamma\, \underbrace{H\!\left(\mathbb{E}_{\mathbf{z}}\!\left[q(c \mid \mathbf{z})\right]\right)}_{\text{batch diversity}} \tag{3-16}$$

`E03-09` 在 $d=6$ 上实测表明，各比特均匀活跃分布所承受的熵正则惩罚 $\mathcal{L}_{\mathrm{ent}}$ 严格低于坍缩码本分布，从而自发抑制码字闲置。

#### 3. 二值球面量化（BSQ，`arXiv:2406.07548`）与有界误差定理

标准 LFQ 的连续输入模长无界，可能导致量化误差失控。**BSQ**（ICLR 2025）先将特征投影至单位球面 $\mathbf{u} = \mathbf{z} / \|\mathbf{z}\|_2 \in \mathbb{S}^{d-1}$，再量化至内接顶点 $\hat{\mathbf{u}} = \frac{1}{\sqrt{d}}\operatorname{sign}(\mathbf{u})$。

因 $\|\mathbf{u}\|_2 = \|\hat{\mathbf{u}}\|_2 = 1$ 且 $u_j\operatorname{sign}(u_j) = |u_j|$，内积满足 $\langle\mathbf{u},\hat{\mathbf{u}}\rangle = \frac{1}{\sqrt{d}}\|\mathbf{u}\|_1$。再由范数基本不等式 $\|\mathbf{u}\|_1 \ge \|\mathbf{u}\|_2 = 1$（仅当 $\mathbf{u}$ 落在单一坐标轴取等），推出严格误差上界：

$$\hat{\mathbf{u}} = \frac{1}{\sqrt{d}}\operatorname{sign}\!\left(\frac{\mathbf{z}}{\|\mathbf{z}\|_2}\right), \qquad \|\mathbf{u} - \hat{\mathbf{u}}\|_2^2 = 2 - 2\langle \mathbf{u}, \hat{\mathbf{u}} \rangle = 2 - \frac{2}{\sqrt{d}}\|\mathbf{u}\|_1 \le 2\left(1 - \frac{1}{\sqrt{d}}\right) \tag{3-17}$$

**退化与检验（`E03-09`）**。$d=1$ 时上界为 $0$；$d=13$（FocalCodec，$V=8{,}192$）时理论最坏上界为 **$1.445300$**，`E03-09` 实测最大平方误差仅 **$0.665195$**。因工作在单位球面，BSQ 与 WavLM 余弦蒸馏高度契合。

<a name="sec-3-2-5"></a>

### 3.2.5 听觉对照（Group A）：RVQ 级数递增 vs. FSQ 格点密度

本组 6 段 16 kHz、2.56 秒确定性合成音频由 [`generate_ch03_audio.py`](../codes/chapters/ch03/examples/generate_ch03_audio.py) 生成，**共享同一导出增益 `0.585951`**（禁止逐文件峰值归一化；试听前请调低音量）：

| 试听文件（16 kHz, 2.56 s, 共享增益 `0.585951`） | RMS（dBFS） | Peak（dBFS） | MR-STFT 损失 | 听感特征与物理机制 |
|---|---:|---:|---:|---|
| [`ch03_ref_clean.wav`](../codes/chapters/ch03/audio/ch03_ref_clean.wav) | $-18.293$ | $-6.581$ | $0.0000$ | 洁净四元音共振峰与 $t=1.25\ \mathrm{s}$ 清擦音爆发基准 |
| [`ch03_rvq_q1_50bps.wav`](../codes/chapters/ch03/audio/ch03_rvq_q1_50bps.wav) | $-22.191$ | $-8.980$ | $1.0253$ | 25 Hz RVQ $Q=1$（50 bps）：粗轮廓伴块状阶梯与沉闷感 |
| [`ch03_rvq_q2_100bps.wav`](../codes/chapters/ch03/audio/ch03_rvq_q2_100bps.wav) | $-21.557$ | $-6.581$ | $0.9138$ | 25 Hz RVQ $Q=2$（100 bps）：共振峰轨迹清晰，损失降 $10.9\%$ |
| [`ch03_rvq_q4_200bps.wav`](../codes/chapters/ch03/audio/ch03_rvq_q4_200bps.wav) | $-20.470$ | $-6.264$ | $0.8268$ | 25 Hz RVQ $Q=4$（200 bps）：高频亮度回升，阶梯感大幅收敛 |
| [`ch03_fsq_3level.wav`](../codes/chapters/ch03/audio/ch03_fsq_3level.wav) | $-18.121$ | $-1.412$ | $1.0672$ | 25 Hz FSQ $[3]^6$（$V=729$）：3 档粗格点在滑音处产生台阶 |
| [`ch03_fsq_8level.wav`](../codes/chapters/ch03/audio/ch03_fsq_8level.wav) | $-20.344$ | $-4.849$ | $0.7873$ | 25 Hz FSQ $[8]^6$（$V=262{,}144$）：细密格点平滑自然、损失最低 |

---

<a name="sec-3-3"></a>

## 3.3 语义-声学解耦与统一语音 Tokenizer：Mimi、Qwen-TTS-12Hz、S3 Tokenizer 与 X-Codec 2.0

纯声学编解码器直接接入大语言模型时常引发高词错误率与吞字（*Codec Does Matter*，`arXiv:2408.17175`）：同一词语因混响或音色微变即产生迥异码元，稀释了语言模型的语义建模容量。**AudioLM**（`arXiv:2209.03143`）与 **SoundStorm**（`arXiv:2305.09636`）最早确立“语义 token（w2v-BERT）+ 声学 token（SoundStream）”分级范式及并行非自回归解码，随后语音 Tokenizer 围绕语义-声学解耦演进出多层解耦与纯 Transformer 缩放体系。

<a name="sec-3-3-1"></a>

### 3.3.1 串联蒸馏冲突与 Mimi 因果 Split-RVQ 深度剖析

**SpeechTokenizer**（`arXiv:2308.16692`）运行在 16 kHz、50 Hz、8 层 RVQ（$V=1024, 4.0\ \mathrm{kbps}$），率先将冻结 HuBERT 特征蒸馏进 RVQ-1；**FACodec**（NaturalSpeech 3，`arXiv:2403.03100`）则通过因子化向量量化与梯度反转显式拆解内容、韵律、音色与声学细节四项正交属性。然而 Kyutai 在构建 Moshi 时发现，**串联 RVQ 与语义蒸馏存在梯度冲突**：语义蒸馏迫使 RVQ-1 丢弃音色与音高，令后级残差 $\mathbf{r}_1$ 异常庞大，显著拉低波形重建的 `PESQ` 与 `UTMOS`。

**Mimi**（Kyutai，`arXiv:2410.00037`）以三项协同设计树立了 2024～2026 年流式语音编解码标杆：

#### 1. 严格因果步长链与感受野精确算术（`E03-10`）

输入 $24\ \mathrm{kHz}$ 单声道波形，Mimi 编码器全程零前瞻：先经因果 SEANet 四级下采样 $(4, 5, 6, 8)$ 至 $25\ \mathrm{Hz}$（通道扩至 $512$），再过 8 层因果 Transformer（$d=512$，8 头，250 帧滑窗），最后经步长 2 因果卷积降至 **$12.5\ \mathrm{Hz}$**（$80\ \mathrm{ms}$/帧）。留意该 250 帧滑窗位于 $25\ \mathrm{Hz}$ 段，严格等于 $10.0\ \mathrm{s}$，不宜按后级 $12.5\ \mathrm{Hz}$ 误算成 $20\ \mathrm{s}$。按核长 $k_\ell = 2 s_\ell$ 递推感受野：

$$\begin{aligned}
S_{\mathrm{Mimi}} &= 4 \times 5 \times 6 \times 8 \times 2 = \mathbf{1{,}920} \implies f_r = \frac{24{,}000}{1{,}920} = \mathbf{12.5\ \mathrm{Hz}}\ (80\ \mathrm{ms/\text{frame}}), \\
R_1 &= 8,\quad R_2 = 44,\quad R_3 = 264,\quad R_4 = 2{,}064,\quad R_5 = 2{,}064 + 3\cdot 960 = \mathbf{4{,}944\ \text{samples}}
\end{aligned} \tag{3-18}$$

解码器呈严格镜像：步长 2 因果转置卷积 → 8 层因果 Transformer → 逆序 $(8, 6, 5, 4)$ SEANet 上采样，逐帧无咔哒还原 24 kHz 波形。

#### 2. Split-RVQ 并行解耦与 WavLM 第 6 层余弦蒸馏

Mimi 在瓶颈处将 $\mathbf{z}_t \in \mathbb{R}^{512}$ 分别投影至 $d_q = 256$ 的**语义 1-VQ 分支**与**声学 $(Q-1)$-RVQ 分支**。关键在于声学分支直接量化原始 $\mathbf{z}_t$ 而非语义残差，两路投影回 $\mathbb{R}^{512}$ 后线性相加：

$$\begin{aligned}
v_{t,1} &= \arg\min_{k \in \{1,\dots,2048\}} \left\|\mathbf{z}_t \mathbf{W}_{\mathrm{in}}^{\mathrm{sem}} - \mathbf{e}_{1,k}\right\|_2^2, \qquad
\hat{\mathbf{z}}_t^{\mathrm{sem}} = \mathbf{e}_{1, v_{t,1}} \mathbf{W}_{\mathrm{out}}^{\mathrm{sem}}, \\
\mathbf{r}_t^{(1)} &= \mathbf{z}_t \mathbf{W}_{\mathrm{in}}^{\mathrm{ac}}, \qquad
v_{t,q} = \arg\min_{k \in \{1,\dots,2048\}} \left\|\mathbf{r}_t^{(q-1)} - \mathbf{e}_{q,k}\right\|_2^2, \qquad
\mathbf{r}_t^{(q)} = \mathbf{r}_t^{(q-1)} - \mathbf{e}_{q, v_{t,q}}\quad (q = 2,\dots,Q), \\
\hat{\mathbf{z}}_t^{\mathrm{ac}} &= \left(\sum_{q=2}^{Q}\mathbf{e}_{q, v_{t,q}}\right)\mathbf{W}_{\mathrm{out}}^{\mathrm{ac}}, \qquad
\hat{\mathbf{z}}_t = \hat{\mathbf{z}}_t^{\mathrm{sem}} + \hat{\mathbf{z}}_t^{\mathrm{ac}} \in \mathbb{R}^{512}
\end{aligned} \tag{3-19}$$

![图99 标准串联 RVQ 冲突与 Mimi 因果 Split-RVQ 并行语义-声学解耦架构](../figures/fig99_concept_split_rvq_mimi.png)

读**图 99** 对比 `(a)` 与 `(b)` 可见解耦机理：训练期仅对 Mimi 单级语义分支施加冻结 **WavLM-Large 第 6 层**监督。50 Hz 教师隐态 $\mathbf{h}_{\mathrm{WavLM}}^{(6)} \in \mathbb{R}^{4T\times 1024}$ 经 $4\times$ 平均池化对齐为 $12.5\ \mathrm{Hz}$ 的 $\bar{\mathbf{h}}_t^{(6)}$，再经线性投影 $\mathbf{P} \in \mathbb{R}^{512\times 1024}$ 计算余弦距离蒸馏损失：

$$\mathcal{L}_{\mathrm{distill}} = \frac{1}{T}\sum_{t=1}^{T}\left(1 - \frac{\left\langle \hat{\mathbf{z}}_t^{\mathrm{sem}}\mathbf{P},\; \bar{\mathbf{h}}_t^{(6)}\right\rangle}{\left\|\hat{\mathbf{z}}_t^{\mathrm{sem}}\mathbf{P}\right\|_2\, \left\|\bar{\mathbf{h}}_t^{(6)}\right\|_2}\right) \tag{3-20}$$

**验证（`E03-10`）**。在 8 维正交语义/声学玩具潜态上，并行 Split-RVQ 编码–解码验证准确复现了 Mimi 的核心时空参数与误差指标：总下采样步幅 $1920$ 采样点、输出帧率 $12.5\ \mathrm{Hz}$、感受野 $4944$ 采样点，并行量化重建均方误差为 $0.196548$，WavLM 余弦蒸馏损失为 $0.208828$。Mimi 自身算法延迟仅 $80\ \mathrm{ms}$，在 Moshi 中叠加 1 帧声学偏移 $\Delta_{\mathrm{ac}}=1$ 后理论延迟 $160\ \mathrm{ms}$、实测约 $200\ \mathrm{ms}$（Moshi 全双工详解见第 4/9 章）。

#### 3. 文献评测陷阱：Mimi 三档截断码率（0.83 / 1.10 / 2.20 kbps）

Mimi 官方权重支持最高 $Q=32$ 并可推理期截断。各论文截取层数不同极易造成跨表误比；代入式 (3-11)（$f_r=12.5\ \mathrm{Hz}, V_q=2048$，每码 11 bit）核算三档工作点：

$$\begin{aligned}
R_{\mathrm{Mimi}}(Q=6) &= 12.5 \times 6 \times 11 = \mathbf{825\ \mathrm{bps}}\ (\approx 0.83\ \mathrm{kbps},\ 75\ \mathrm{tok/s}), \\
R_{\mathrm{Mimi}}(Q=8) &= 12.5 \times 8 \times 11 = \mathbf{1{,}100\ \mathrm{bps}}\ (1.10\ \mathrm{kbps},\ 100\ \mathrm{tok/s},\ \text{Moshi default}), \\
R_{\mathrm{Mimi}}(Q=16) &= 12.5 \times 16 \times 11 = \mathbf{2{,}200\ \mathrm{bps}}\ (2.20\ \mathrm{kbps},\ 200\ \mathrm{tok/s},\ \text{Qwen-TTS matched})
\end{aligned} \tag{3-21}$$

![图17 Mimi 三档截断码率与 Qwen-TTS-12Hz 在同口径下的质量、可懂度与 token 速率对比](../figures/fig17_ch03_mimi_three_bitrates.png)

读**图 17** 一目了然：同一 Mimi checkpoint，截断至 6 码本（$0.83\ \mathrm{kbps}$）测得 `PESQ-WB` $1.99$、`UTMOS` $3.43$、`STOI` $0.89$；切到 Moshi 默认 8 码本（$1.10\ \mathrm{kbps}$）升至 $2.26 / 3.50 / 0.90$；放开到 16 码本（$2.20\ \mathrm{kbps}$）跃升至 $2.88 / 3.87 / 0.94$。唯有在右端同为 $2.20\ \mathrm{kbps}$（200 tok/s）的公平口径下，才看得出 Qwen-TTS-12Hz 的真实跃升。

<a name="sec-3-3-2"></a>

### 3.3.2 其余四大支柱：Qwen-TTS-12Hz、S3 Tokenizer、X-Codec 2.0 与 DualCodec

1. **Qwen-TTS-Tokenizer-12Hz（阿里，`arXiv:2601.15621`；与 Qwen3-Omni `2509.17765` 一脉相承）**：24 kHz、**$12.5\ \mathrm{Hz}$**、**$Q=16$ 层 RVQ**（$V=2048$，1 语义 + 15 声学，**$2.20\ \mathrm{kbps}$**）。在 LibriSpeech `test-clean` 同框架表 4 中，该因果编解码器达到 **`PESQ-WB` $3.21$、`PESQ-NB` $3.68$、`STOI` $0.96$、`UTMOS` $4.16$、`WavLM SIM` $0.95$**，全面领先同码率 Mimi 16-cb（$2.88 / 0.94 / 3.87 / 0.87$）。推理期主 Talker 生成第 0 层语义码，5 层 MTP 补齐余下 15 层，由因果 **Code2Wav** 首帧直解（§3.5.2）。
2. **S3 Tokenizer（CosyVoice 1/2/3，`2407.05407`、`2412.10117`、`2505.17589`）**：代表**有监督 ASR 瓶颈路线**，将离散瓶颈插入多语种 **SenseVoice-Large** 编码器内部。三代演进清晰：v1 为 $50/25\ \mathrm{Hz}$ VQ（$V=4096$），v2 改用 8 维 FSQ（**$3^8 = 6{,}561$**，近 $100\%$ 利用率）输出 16 kHz 单流 **$25\ \mathrm{Hz}$** 语义 token（**$316.9925\ \mathrm{bps}$**，`E03-11`），v3（CosyVoice 3）进一步引入多任务监督 FSQ 6561；因剥离了音色，需配合流匹配 Detokenizer 克隆声音（第 6 章）。同属监督 ASR 瓶颈的 **GLM-4-Voice**（`2412.02612`）与 **Kimi-Audio**（`2504.18425`）则在 Whisper 内插单 VQ，输出 $12.5\ \mathrm{Hz}, V=16{,}384$（**$175.0\ \mathrm{bps}$**）。
3. **X-Codec 2.0（Llasa，`arXiv:2502.04128`）**：在 X-Codec 1.0（`2408.17175`）融合 SSL 与声学特征的基础上，彻底弃用 8 层 RVQ，融合多语 **w2v-BERT 2.0** 并以单层 FSQ（**$4^8 = 65{,}536$**，利用率约 $99\%$）在 **$50\ \mathrm{Hz}$** 实现 **$0.80\ \mathrm{kbps}$** 扁平单流，让纯文本 Llama 无需多码本改造即可发声。LibriSpeech `test-clean` 取得 `PESQ-WB` $2.43\sim 2.44$、`UTMOS` $4.13$、HuBERT-L 重建 `WER` **$2.47\%$**；独立社区作者 Husein Zolkepli（`arXiv:2601.20185`）另在 `Scicom-intl/xcodec2-25TPS-24k` 提供了 **$25\ \mathrm{Hz}$ / 24 kHz** 多语微调变体。
4. **DualCodec（Amphion，`arXiv:2505.13000`）**：原生低帧率双流（SSL + 波形）RVQ，12.5 Hz 版支持至多 8 层（$V_1=16{,}384, V_{2..8}=4{,}096$），6 层配置（$0.93\ \mathrm{kbps}$）达 `PESQ-WB` $2.54$、`UTMOS` $4.11$、`MUSHRA` **$88.2$**；在统一 VALL-E 骨干的 Seed-TTS-Eval 上，英/中下游 `WER` 低至 **$4.40\% / 4.90\%$**，显著优于同骨干下的 Mimi（$8.16\% / 10.5\%$）。
5. **2025–2026 新一代因果 Transformer 与统一 Tokenizer 浪潮**：**MOSS-Audio-Tokenizer**（`arXiv:2602.10934`，Apache-2.0）摒弃卷积采用纯因果无 CNN 的同构 Transformer（CAT），在 1.6B（24 kHz）/ 2B（48 kHz 立体声）/ 22M Nano 规格下以 **$12.5\ \mathrm{Hz}$**、32 层因子化 RVQ（$0.125\text{–}4.0\ \mathrm{kbps}$）在 2.0 kbps（16-cb）刷新 `PESQ-WB` **$3.41$**、`SIM` **$0.95$**。**LongCat-Audio-Codec**（`arXiv:2510.15227`，MIT）以 $16.67\ \mathrm{Hz}$ 解耦语义+声学码本达成约 $100\ \mathrm{ms}$ 流式解码（LibriTTS-clean-b `UTMOS` $4.12$）。**Higgs Audio v2 Tokenizer**（Boson AI，自定义社区许可 `L16`）在 24 kHz、25 Hz 下以 8 层 RVQ（$2.0\ \mathrm{kbps}$）统一覆盖语音、音乐与音效（`PESQ-WB` $3.11$）。同属 12.5 Hz 多码本解耦路线的还有 **XY-Tokenizer**（`arXiv:2506.23325`，$8\times 1024$）与 **FireRedTTS-2**（`arXiv:2509.02020`，$16\times 2048$，流式约 $140\ \mathrm{ms}$）。

面向解耦控制与连续统一表征，还可关注四项分支：**BiCodec**（Spark-TTS，`2503.01710`）以 32 个全局音色 token 拼接 50 Hz 语义 token；**SemantiCodec**（`2405.00233`）以 Audio-MAE + 扩散覆盖音乐与环境声；**MingTok-Audio**（`2511.05516`，Apache-2.0，约 1B 纯因果无卷积 Transformer VAE）在 50 Hz 连续潜空间实现 Seed-EN `PESQ-WB` $4.04$、`STOI` $0.98$；**DashengTokenizer**（`2602.23765`）以 25 Hz 连续潜态配 Vocos，衔接第 15 章连续音频主干。

需特别警惕的是，过度语义蒸馏会削平汉语、越南语等声调语言的基频 $f_0$ 轮廓，跨语声调保真评测详见第 18 章 §18.1。

<a name="sec-3-3-3"></a>

### 3.3.3 同口径基准矩阵与码率–质量帕累托前沿

按本书八要素口径，下表分同框架组汇总 LibriSpeech `test-clean`（$N=2{,}620$，零样本重建）一手验证指标；跨下游识别、理解与生成的系统性编解码器评测可参阅 **Codec-SUPERB**（`arXiv:2402.13071`）与 **DASB**（`arXiv:2406.14294`）。超低码率生成式编解码器另列于 §3.4 表 3-2。

**表 3-1：LibriSpeech `test-clean` 神经音频编解码器重建基准（信号级 + 感知代理指标）**

| 编解码器 / Tokenizer | 同框架来源组 | 因果流式 / 延迟 | 采样率 / 帧率 | 码本 $Q \times V$ | 码率（kbps） | PESQ-WB $\uparrow$ | STOI $\uparrow$ | UTMOS $\uparrow$ | SIM $\uparrow$ | 备注（MUSHRA / WER） |
|---|---|---|---|---|---:|---:|---:|---:|---:|---|
| **Ground Truth（真值）** | X-Codec2 / BigCodec | — | 16 kHz / — | — | — | $4.64$ | $1.00$ | $4.09$ | $1.00$ | MUSHRA $91.84$；WER $1.96\%$ |
| **MOSS-Audio-Tokenizer** | MOSS 表（`2602.10934`） | **因果** / 80 ms | 24 kHz / 12.5 Hz | $16 \times 1024$（CAT） | $2.00$ | **$3.41$** | **$0.96$** | — | **$0.95$** | 1.6B 纯 Transformer；32-cb 达 $3.69$ |
| **Qwen-TTS-12Hz** | Qwen3-TTS 表 4（`2601.15621`） | **因果** / 80 ms | 24 kHz / 12.5 Hz | $16 \times 2048$ | $2.20$ | $3.21$ | **$0.96$** | **$4.16$** | **$0.95$** | PESQ-NB $3.68$；TTS 97 ms |
| **Higgs Audio v2 Tokenizer** | MOSS 对比表（Boson AI） | 非流式 | 24 kHz / 25.0 Hz | $8 \times 1024$ | $2.00$ | $3.11$ | $0.85$ | — | $0.90$ | 统一语音+音乐+音效；社区许可 |
| **Mimi（16-cb）** | Qwen3-TTS 表 4（`2601.15621`） | **因果** / 80 ms | 24 kHz / 12.5 Hz | $16 \times 2048$ | $2.20$ | $2.88$ | $0.94$ | $3.87$ | $0.87$ | PESQ-NB $3.42$；同码率基线 |
| **FireRedTTS-2**（`2509.02020`） | Qwen3-TTS 表 4（`2601.15621`） | **因果** | 24 kHz / 12.5 Hz | $16 \times 2048$ | $2.20$ | $2.73$ | $0.94$ | $3.88$ | $0.87$ | PESQ-NB $3.28$ |
| **X-Codec 1.0** | Qwen3-TTS 表 4（`2601.15621`） | 非流式 | 16 kHz / 50.0 Hz | $2 \times 1024$ | $1.00$ | $2.68$ | $0.86$ | $4.11$ | $0.84$ | SSL 融合 RVQ 基线 |
| **SpeechTokenizer** | Qwen3-TTS 表 4（`2601.15621`） | 非流式 | 16 kHz / 50.0 Hz | $8 \times 1024$ | $4.00$ | $2.60$ | $0.92$ | $3.90$ | $0.85$ | HuBERT 串联蒸馏 |
| **X-Codec 2.0** | `2601.15621` & `2502.04128` | 非流式 | 16 kHz / 50.0 Hz | $1 \times 65536$（FSQ） | $0.80$ | $2.43\sim 2.44$ | $0.92$ | $4.13$ | $0.82$ | HuBERT-L WER **$2.47\%$** |
| **XY-Tokenizer**（`2506.23325`） | Qwen3-TTS 表 4（`2601.15621`） | 非流式 | 16/24k / 12.5 Hz | $8 \times 1024$ | $1.00$ | $2.41$ | $0.91$ | $3.98$ | $0.83$ | 低帧率多码本对照 |
| **DualCodec 12.5 Hz** | DualCodec 表 3（`2505.13000`） | 非流式 | 24 kHz / 12.5 Hz | $6$（$16\mathrm{k}+4\mathrm{k}^5$） | $0.93$ | $2.54$ | $0.92$ | $4.11$ | — | MUSHRA **$88.2$**（75 tok/s） |
| **WavTokenizer 75 Hz** | DualCodec 表 3（`2505.13000`） | 非流式 | 24 kHz / 75.0 Hz | $1 \times 4096$ | $0.90$ | $2.05$ | $0.89$ | $3.87$ | — | MUSHRA $81.0$ |
| **Mimi（6-cb）** | DualCodec 表 3（`2505.13000`） | **因果** / 80 ms | 24 kHz / 12.5 Hz | $6 \times 2048$ | $0.83$ | $1.99$ | $0.89$ | $3.43$ | — | MUSHRA $72.8$（75 tok/s） |
| **Mimi（8-cb 默认）** | Moshi（`2410.00037`） | **因果** / 80 ms | 24 kHz / 12.5 Hz | $8 \times 2048$ | $1.10$ | $2.26$ | $0.90$ | $3.50$ | $0.70$ | 重建 WER $6.91\%$ |
| **BigCodec（159M）** | BigCodec 表 I（`2409.05377`） | 非因果 | 16 kHz / 80.0 Hz | $1 \times 8192$ | $1.04$ | $2.68$ | $0.93$ | — | $0.84$ | MUSHRA **$92.33$** |
| **EnCodec-6k（14M）** | BigCodec 表 I（`2409.05377`） | **因果** / 13.3 ms | 24 kHz / 75.0 Hz | $8 \times 1024$ | $6.00$ | $2.72$ | $0.94$ | — | $0.92$ | MUSHRA $70.33$ |
| **DAC-4k / DAC-1k** | BigCodec 表 I（`2409.05377`） | 非流式 | 16 kHz / 50.0 Hz | $8\times 1024$ / $2\times 1024$ | $4.00$ / $1.00$ | $2.59$ / $1.25$ | $0.93$ / $0.70$ | — | $0.91$ / $0.44$ | 揭示低码率退化 |

![图16 LibriSpeech test-clean 神经音频编解码器码率–PESQ 帕累托前沿与因果/离线对比](../figures/fig16_ch03_codec_bitrate_pesq_pareto.png)

读**图 16** 把握三条线索：青绿色虚线勾勒出由 `X-Codec 2.0 (0.80 kbps, 2.43)`、`DualCodec 12.5 Hz (0.93 kbps, 2.54)`、`BigCodec (1.04 kbps, 2.68)` 延展至因果流式 `Qwen-TTS-12Hz (2.20 kbps, 3.21)` 的帕累托前沿，显著支配早期 $4\sim 6\ \mathrm{kbps}$ 方案。

蓝色点线标出同一 Mimi 模型在 6 / 8 / 16 码本间的斜向漂移；方形（因果流式）与圆形（非流式）对比则表明，2025～2026 年的因果流式编解码器已在 $2.2\ \mathrm{kbps}$ 上反超昔日离线高码率模型。

---

<a name="sec-3-4"></a>

## 3.4 超低帧率、变帧率与声学 BPE 前沿

$12.5\ \mathrm{Hz}$（$80\ \mathrm{ms}$/帧）已成为 Mimi、Qwen3-Omni、GLM-4-Voice 与 Voxtral Realtime 的流式工业基准。2025～2026 年，前沿研究沿四条路径延伸至 $12.5\ \mathrm{Hz}$ 固定栅格之外：超低定帧率、动态变帧率（VFR）、文本/语言模型对齐，以及声学 BPE 压缩。

<a name="sec-3-4-1"></a>

### 3.4.1 帧率与延迟的物理下界

把帧率由 $f_{r,1}$ 降至 $f_{r,2}$ 可按平方削减下游自注意力计算，却同时抬高不可逾越的物理攒帧底线——编码器必须集齐一整帧样本才能吐出首个 token：

$$T_{\mathrm{frame}} = \frac{1}{f_r}, \qquad \frac{C_{\mathrm{attn}}(f_{r,1})}{C_{\mathrm{attn}}(f_{r,2})} = \left(\frac{f_{r,1}}{f_{r,2}}\right)^2 \tag{3-22}$$

核算 `E03-12` 的五档帧率底线：$50\ \mathrm{Hz}$ 为 $20.0\ \mathrm{ms}$，$25\ \mathrm{Hz}$ 为 $40.0\ \mathrm{ms}$，$12.5\ \mathrm{Hz}$ 为 $80.0\ \mathrm{ms}$，$6.25\ \mathrm{Hz}$ 为 **$160.0\ \mathrm{ms}$**，$5.0\ \mathrm{Hz}$ 达 **$200.0\ \mathrm{ms}$**。

降到 $6.25\ \mathrm{Hz}$ 虽把注意力再省 $4\times$，却在进入模型前已耗去 $160\ \mathrm{ms}$ 缓冲，紧贴人类约 $200\ \mathrm{ms}$ 对话停顿门槛。

<a name="sec-3-4-2"></a>

### 3.4.2 超低定帧率与流式进展：FocalCodec、ZipCodec、TaDiCodec 与 U-Codec

1. **FocalCodec 与 FocalCodec-Stream（Mila，2025，`arXiv:2502.04465`、`2509.16195`）**：基于焦点调制网络与 $d=13$ **BSQ**（$Q=1, V=2^{13}=8{,}192$），蒸馏自 WavLM。离线版在 16 kHz 上覆盖 $50 / 25 / 12.5\ \mathrm{Hz}$，最低码率 $12.5 \times 13 = \mathbf{162.5\ \mathrm{bps}}$（约 $0.16\ \mathrm{kbps}$，`E03-11`）；流式版 **FocalCodec-Stream** 经多阶段因果蒸馏，在 $0.55\sim 0.80\ \mathrm{kbps}$ 下实现 **$80\ \mathrm{ms}$** 理论算法延迟与 $97.0\%$ 音色相似度。
2. **ZipCodec（2026，`arXiv:2609.11642`）**：正面攻克超低帧率流式化。它结合大规模 WavLM 蒸馏、Transformer、标量球面量化与延迟感知流式解码器，在 **$6.25\ \mathrm{Hz}$**（$0.80\ \mathrm{kbps}$、**$160\ \mathrm{ms}$** 因果延迟）下录得 `UTMOS` **$3.89$** 与 `dWER` **$2.83\%$**；虽含 $842\ \mathrm{M}$ 参数，单路流式推理仍可在消费级 CPU 实时运行。
3. **TaDiCodec（2025，`arXiv:2508.16790`）**：文本感知扩散 Transformer 编解码器。单层 $d=14$ **BSQ**（$V=16{,}384$）在 **$6.25\ \mathrm{Hz}$** 实现 **$87.5\ \mathrm{bps}$**（$0.0875\ \mathrm{kbps}$，`E03-11`）24 kHz 重建；端到端训练向扩散解码器直接注入文本引导，无需 SSL 教师，适用离线场景。
4. **U-Codec（2025，`arXiv:2510.16718`）**：引入帧间长程 Transformer 与因子化残差量化（FRVQ），将定帧率压至 **$5.0\ \mathrm{Hz}$**（$200\ \mathrm{ms}$/帧），使下游自回归 TTS 提速约 $3\times$。

下表汇总超低码率生成式编解码器在 LibriSpeech `test-clean`（$N=2{,}620$）上的同口径指标。因极低码率生成式解码器放宽逐样本相位对齐以换取自然度，原作者刻意省略 `PESQ/STOI`，改用 `Whisper-small dWER`、`UTMOS` 与 `WavLM SIM` 评估：

**表 3-2：LibriSpeech `test-clean` 超低码率与流式生成式编解码器帕累托锚点**

| 编解码器变体 | 流式 / 延迟 | 帧率（Hz） | 量化器配置 | 码率（kbps） | UTMOS $\uparrow$ | dWER (%) $\downarrow$ | SIM (%) $\uparrow$ |
|---|---|---:|---|---:|---:|---:|---:|
| **Ground Truth（真值）** | — | — | — | — | $4.07\sim 4.09$ | $0.00$ | $100.0$ |
| **TaDiCodec**（`2508.16790`） | 离线（扩散） | **$6.25$** | $1\times 16384$ BSQ | **$0.0875$** | 另表口径 | 另表口径 | 另表口径 |
| **FocalCodec @12.5**（`2502.04465`） | 离线极低率锚点 | $12.5$ | $1\times 8192$ BSQ | $0.16$ | **$4.22$** | $7.94$ | $93.9$ |
| **FocalCodec-S @50-65k**（`2509.16195`） | **因果 / 80 ms** | $50.0$ | $1\times 65536$ BSQ | $0.80$ | $3.85$ | $3.68$ | **$97.0$** |
| **ZipCodec**（`2609.11642`） | **因果 / 160 ms** | **$6.25$** | 标量球面 + WavLM | $0.80$ | **$3.89$** | **$2.83$** | 未公开精确值 |

<a name="sec-3-4-3"></a>

### 3.4.3 变帧率（VFR）、文本/LM 对齐与声学 BPE

固定网格会在静音与稳态元音上浪费 token。三条非均匀压缩路线打破了定步长栅格：

1. **动态变帧率（VFR）**：**FlexiCodec**（ICLR 2026，`arXiv:2510.00981`）利用 ASR 辅助双流自适应合并相似相邻帧，支持推理期按需调控 **$3\sim 12.5\ \mathrm{Hz}$** 平均帧率；**VARSTok**（`2509.04685`）用密度峰值聚类与隐式时长编码削减至多 $23\%$ token；**DyCAST**（`2601.23174`）通过软字符对齐实现合成期显式时长调控。
2. **文本对齐与 LM 目标对齐（RDPP 四难权衡）**：传统编解码器只在“码率–失真–感知”三轴博弈，而语音大模型 Tokenizer 必须加入第四轴——**自回归可预测性（LM 困惑度）**，即 **RDPP 四难权衡**。**TASTE / TASTE-Streaming / TASTE2**（`2504.07053`、`2603.12350`、`2609.08956`）通过交叉注意力将语音聚合至文本 token 位置并保留韵律，2026 年拓展至因果 CTC 流式与全双工打断；**LLM-Codec**（`2604.17852`）在训练期引入未来 token 预测（FTP）与可微 Gumbel 语义对齐，零推理开销压低语言模型困惑度。
3. **声学 BPE（Acoustic BPE，`2310.14580`、`2407.03892`）**：对高频离散语音符号迭代执行字节对合并；开源 `codec_bpe` 把多级 RVQ 展平为 Unicode 并训练 BPE，可在未改动的 vLLM 栈上压缩 $2\sim 5\times$ 序列长度。

用压缩比统一度量变帧率合并与声学 BPE 的序列缩减倍率：

$$\rho_{\mathrm{VFR}} = \frac{T_{\mathrm{fixed}}}{T_{\mathrm{VFR}}}, \qquad \rho_{\mathrm{BPE}} = \frac{L_{\mathrm{raw}}}{L_{\mathrm{merged}}} \tag{3-23}$$

**手算算例（`E03-12`）**。20 帧序列 `[0,0,0,0,1,2,2,2,3,4,4,4,4,5,5,0,0,0,6,7]` 经上限 $L_{\max}=4$ 的稳态合并缩为 9 个单元，压缩比 $\rho_{\mathrm{VFR}} = 20 / 9 = \mathbf{2.2222}$。

另一段 14 token 序列 `[1,2,3,1,2,3,4,1,2,3,5,1,2,3]` 将出现 4 次的二元组 `(1,2)` 合并为单符号 `100` 后缩为 10 token，压缩比 $\rho_{\mathrm{BPE}} = 14 / 10 = \mathbf{1.4}$。

> **本节失效边界**：$5\sim 6.25\ \mathrm{Hz}$ 定帧率存在 $160\sim 200\ \mathrm{ms}$ 物理攒帧底线，难以独自承担亚 $200\ \mathrm{ms}$ 实时对话；跨多帧合并的 VFR 与声学 BPE 在跨度结束前无法判定边界，会引入变长前瞻抖动。

---

<a name="sec-3-5"></a>

## 3.5 神经声码器与流式还原：滑窗 DiT vs. 因果卷积 Code2Wav

无论上游输出梅尔谱、单流语义 token 还是 16 层多码本，最后一公里都由**神经声码器或 Detokenizer**还原为 $16\sim 48\ \mathrm{kHz}$ 波形。本节剖析声码器物理机理、2025 年流式架构转向及零咔哒流式工程。

<a name="sec-3-5-1"></a>

### 3.5.1 时域 GAN vs. 频域 iSTFT：棋盘混叠与 Snake 激活

- **HiFi-GAN（2020，`arXiv:2010.05646`）**：转置卷积上采样 + MRF 空洞残差 + MPD/MSD 判别器，确立实时基线，但易受棋盘混叠与域外音色退化困扰。
- **BigVGAN / v2（NVIDIA，2022/2024，`arXiv:2206.04658`）**：通用零样本时域标杆。AMP 模块执行“$2\times$ 上采样 → 周期 Snake 激活 → 凯泽低通抗混叠 → 下采样”；v2 版新增融合 CUDA 核与多尺度子带 CQT 判别器，支持 44.1 kHz 全频段。
- **Vocos（2023，`2306.00814`）与 APNet2（2023，`2311.11545`）**：摒弃转置卷积，全程在帧率上用 ConvNeXt 预测对数幅度与复相位后经 iSTFT 还原，彻底消除棋盘混叠且比 HiFi-GAN 快约 $10\times$；**HiFTNet**（`2309.09493`）融合基频 $f_0$ 源-滤波器与 iSTFT，担任 CosyVoice 1/2/3 声码骨干。

#### 1. 转置卷积棋盘混叠与整除判据（`E03-13`）

步长 $S$、核长 $K$ 的单位权重转置卷积作用在 $N_{\mathrm{in}}$ 帧输入上，输出采样 $n$ 的重叠核覆盖重数为：

$$m[n] = \sum_{t=0}^{N_{\mathrm{in}}-1} \mathbb{I}\!\left(tS \le n < tS + K\right) \tag{3-24}$$

当 $K \bmod S = 0$ 时，内部区域 $m[n] \equiv K/S$ 严格恒定；当 $K \bmod S \ne 0$ 时，$m[n]$ 以周期 $S$ 锯齿跳变，向波形注入 $f_s / S$ 及其倍频的周期性棋盘伪影。`E03-13` 验证 $K=5, S=2$ 内部重数在 **`[2.0, 3.0]`** 波动，而 $K=4, S=2$ 恒定为 **`[2.0, 2.0]`**。

#### 2. BigVGAN Snake 激活与单调性证明（`E03-13`）

语音与音乐由周期谐波构成，ReLU 缺乏周期归纳偏置。BigVGAN 采用可学习频率参数 $\alpha > 0$ 的 Snake 激活：

$$f_\alpha(x) = x + \frac{1}{\alpha}\sin^2(\alpha x), \qquad f_\alpha'(x) = 1 + \frac{2\alpha\sin(\alpha x)\cos(\alpha x)}{\alpha} = 1 + \sin(2\alpha x) \ge 0 \tag{3-25}$$

函数满足 $f_\alpha(0) = 0$ 且导数处处非负，严格单调不减，既注入可控周期基底又避免正弦激活的梯度翻转；当 $\alpha \to 0^+$ 时退化为恒等映射 $x$。`E03-13` 在 $\alpha=2.0$ 的数值网格上确认原点函数值精确为 $f_\alpha(0) = 0$，且一阶导数 $f_\alpha'(x) \ge 0$ 处处非负。

#### 3. 频域 iSTFT 复谱合成与流式尾部缓存（`E03-14`）

Vocos 与 HiFTNet 输出对数幅度 $\hat{a}[k,\ell]$ 与相位 $\hat{\phi}[k,\ell]$ 合成复谱；因窗长 $N_{\mathrm{fft}} > H$，流式 iSTFT 须跨块维护持久化 OLA 尾部累加缓存：

$$\hat{X}[k,\ell] = \exp\!\left(\hat{a}[k,\ell]\right)\left(\cos\hat{\phi}[k,\ell] + \mathrm{j}\sin\hat{\phi}[k,\ell]\right), \qquad L_{\mathrm{tail}} = N_{\mathrm{fft}} - H \tag{3-26}$$

`E03-14` 核算 $N_{\mathrm{fft}} = 1024, H = 256$ 时尾长精确为 **$768$** 采样点（16 kHz 下 $48\ \mathrm{ms}$）。

<a name="sec-3-5-2"></a>

### 3.5.2 2025 架构分叉：滑窗 DiT / 流匹配 vs. 因果卷积 Code2Wav

![图100 两阶段滑窗 DiT 流匹配 Detokenizer 与零前瞻单步因果直解 Code2Wav 路线对比](../figures/fig100_concept_code2wav_vs_dit.png)

读**图 100** 对比上下两条管线，即可看清 2024～2026 年 Detokenizer 端的架构转向：

1. **路线 A：两阶段生成式 Detokenizer**（单流语义 token → 滑窗 DiT / OT-CFM / 并行掩码解码 → 梅尔谱或全码本 → 声码器）。早期 **SoundStorm**（`arXiv:2305.09636`）以并行掩码迭代加速多码本补全，**FlowDec**（`arXiv:2503.01485`）则用少步 CFM 后置滤波器提升 48 kHz 音质。在语音大模型中，单流语义 token（S3 Tokenizer、GLM-4-Voice、Kimi-Audio、Qwen2.5-Omni）舍弃了音色细节，须借条件流匹配（第 6 章）恢复梅尔谱：**CosyVoice 2**（`2412.10117`）用分块因果 OT-CFM 加 2～3 token 前瞻与 HiFTNet 将 TTS 首包压至约 **$150\ \mathrm{ms}$**；**Qwen2.5-Omni**（`2503.20215`）用 **22 层滑窗 DiT**（`block_size=24`，注意窗 $[b-2, b+1]$）加约 10 步欧拉 ODE 与 BigVGAN，首块须攒齐 **48 token 窗**。
2. **路线 B：零前瞻单步因果直解**（多码本语义+声学 token → 因果卷积 / Transformer → 波形）。**Qwen3-Omni**（`2509.17765`）与 **Qwen3-TTS**（`2601.15621`）彻底弃用滑窗 DiT：MoE Talker 在 $12.5\ \mathrm{Hz}$ 生成第 0 层语义码，5 层轻量 MTP（约 80M）单帧补齐 16 层 RVQ，再由约 **200M 参数的严格因果卷积 Code2Wav** 一步直出 24 kHz 波形。Code2Wav 两级上采样 `[8,5,4,3]`（$480\times$）$\times$ `[2,2]`（$4\times$）精确等于 **$1{,}920\times$**（与 Mimi 解码器 `[2,8,6,5,4]` 同积），零前瞻零 ODE，实现约 **$97\ \mathrm{ms}$** TTS 首包与 **$234\ \mathrm{ms}$** 全模态冷启首包（234 ms 内部子项论文未公开）。

<a name="sec-3-5-3"></a>

### 3.5.3 零咔哒流式工程：因果环形缓存 vs. 互补 Hann OLA 交叉淡化

直接将非因果声码器按块零填充推理会在块边界产生刺耳相位咔哒声。生产系统依靠两套数学严格的工具治理边界：

#### 1. 严格因果 Conv1D 与逐层环形状态缓存（`E03-14`）

对核长 $K_\ell$、空洞率 $d_\ell$ 的第 $\ell$ 层严格因果卷积，仅左侧零填充 $P_{\mathrm{left},\ell} = (K_\ell - 1)d_\ell$（右侧填零为 $0$）：

$$\mathbf{y}_t^{(\ell)} = \mathbf{b}_\ell + \sum_{k=0}^{K_\ell - 1} \mathbf{W}_{\ell, k}\,\mathbf{x}_{t - (K_\ell - 1 - k)d_\ell}^{(\ell)}, \qquad C_\ell = (K_\ell - 1)d_\ell \tag{3-27}$$

**比特级等价证明**。每层维护长为 $C_\ell$ 的环形缓存 $\mathbf{B}_\ell$（初始清零）。新块 $\mathbf{X}_{\mathrm{chunk}}$ 抵达后，将其拼在缓存右侧形成窗口 $\mathbf{U} = [\mathbf{B}_\ell, \mathbf{X}_{\mathrm{chunk}}]$ 执行因果卷积，再用 $\mathbf{U}$ 末尾 $C_\ell$ 帧刷新 $\mathbf{B}_\ell$。

因为任意输出帧所需的全部 $K_\ell$ 个历史采样与离线全长完全一致，流式与离线输出在代数上逐比特相等，且**冗余计算严格为 $0\%$**。`E03-14` 在两层空洞因果卷积（缓存帧数 `[2, 4]`）上以不等长分块 `[1,3,5,7,11,13]` 流式运行，实测最大误差仅 **$4.44 \times 10^{-16}$**。

#### 2. 非因果分块的互补 Hann OLA 交叉淡化（`E03-15`）

复用非因果权重（如标准 HiFi-GAN / BigVGAN）时，须给每块附加重叠区 $L_{\mathrm{ovl}}$，裁去零填充边缘，再对相邻块重叠区施加**半 Hann 互补交叉淡化窗**：

$$\begin{aligned}
w_{\mathrm{in}}[n] &= \frac{1}{2}\!\left(1 - \cos\frac{\pi (n + 0.5)}{L_{\mathrm{ovl}}}\right), \qquad
w_{\mathrm{out}}[n] = 1 - w_{\mathrm{in}}[n] \implies w_{\mathrm{out}}[n] + w_{\mathrm{in}}[n] \equiv 1, \\
y_{\mathrm{seam}}[n] &= w_{\mathrm{out}}[n]\, y_{\mathrm{prev}}[n] + w_{\mathrm{in}}[n]\, y_{\mathrm{next}}[n], \qquad
\Omega(\rho) = \frac{\rho}{1 - \rho}
\end{aligned} \tag{3-28}$$

因 $w_{\mathrm{out}}[n] + w_{\mathrm{in}}[n] \equiv 1$ 逐点成立，同相拼接零增益纹波，异相跳变则被余弦包络平滑吸收。但记重叠占比 $\rho = L_{\mathrm{ovl}} / L_{\mathrm{chunk}}$，每推进有效步长 $(1-\rho)L_{\mathrm{chunk}}$ 须计算整块 $L_{\mathrm{chunk}}$，带来额外冗余算力 $\Omega(\rho) = \frac{\rho}{1-\rho}$（$\rho=50\%$ 时算力翻倍）。

`E03-15` 在 4 块含 $0.75\ \mathrm{rad}$ 相移的 240 Hz 信号上验证：窗和误差精确为 **`0.0`**；硬切最大边界差分 **`0.3435`**，128 点互补 OLA 降至 **`0.0677`**，咔哒压制 **`5.08×`**。

![图18 流式声码器分块边界连续性波形对比与 OLA 冗余算力代价曲线](../figures/fig18_ch03_vocoder_streaming_ola.png)

读**图 18** 时合看左右两栏：左图 $20.0\ \mathrm{ms}$ 边界处，无缓存硬切（红点线）出现明显垂直断崖，4 ms Hann OLA（蓝虚线）大幅平滑，因果环形缓存（青实线）则与离线完全重合；右图显示 OLA 重叠由 $0\%$ 提至 $50\%$ 时冗余算力升至 $100\%$，而严格因果状态缓存始终零冗余、零误差。

#### 3. 听觉对照（Group B）：硬切咔哒声 vs. 互补 Hann OLA

本组 16 kHz、2.56 秒谐波元音流（每 160 ms 块交替施加 $2.2\ \mathrm{rad}$ 相移）共享导出增益 **`0.861948`**（试听前请调低音量）：

| 试听文件（16 kHz, 2.56 s, 共享增益 `0.861948`） | RMS（dBFS） | Peak（dBFS） | 最大边界差分 | 咔哒比 | 听感特征 |
|---|---:|---:|---:|---:|---|
| [`ch03_chunk_hard_click.wav`](../codes/chapters/ch03/audio/ch03_chunk_hard_click.wav) | $-8.279$ | $-1.412$ | **$1.0580$** | **$57.377\times$** | 每 160 ms 出现刺耳周期性“哒、哒”电子爆音 |
| [`ch03_chunk_ola_smooth.wav`](../codes/chapters/ch03/audio/ch03_chunk_ola_smooth.wav) | $-8.445$ | $-1.412$ | **$0.0555$** | **$3.063\times$** | 16 ms 互补 Hann OLA 消除爆音，边界差分降 $19\times$ |

<a name="sec-3-5-4"></a>

### 3.5.4 流式首包延迟拆解：四类旗舰并排核算

合并单块缓冲、前瞻、声学偏移与计算四项，总首包延迟与 Code2Wav 上采样链写作：

$$L_{\mathrm{total}} = \underbrace{\frac{B_{\mathrm{blk}}}{f_r}}_{L_{\mathrm{chunk}}} + \underbrace{\frac{B_{\mathrm{la}}}{f_r}}_{L_{\mathrm{lookahead}}} + \underbrace{\frac{\Delta_{\mathrm{ac}}}{f_r}}_{L_{\mathrm{delay}}} + L_{\mathrm{compute}}, \qquad U_{\mathrm{Code2Wav}} = (8 \times 5 \times 4 \times 3) \times (2 \times 2) = 1{,}920 \tag{3-29}$$

![图19 因果直解与滑窗 DiT 首包延迟分解以及 NFE 步数与 CFG 计算放大倍数](../figures/fig19_ch03_causal_vs_dit_latency.png)

读**图 19** 并对照 `E03-16` 精确口径：

- **Qwen3-TTS-12Hz Code2Wav**：$80\ \mathrm{ms}$ 单帧 + 零前瞻 + 约 $17\ \mathrm{ms}$ 计算 = **`97.0 ms`**（零 ODE，算力恒为 $1\times$）；
- **Mimi + Moshi（$\Delta_{\mathrm{ac}}=1$）**：$80\ \mathrm{ms}$ 单帧 + $80\ \mathrm{ms}$ 声学偏移 = **`160.0 ms`** 理论算法延迟（实测约 $200\ \mathrm{ms}$）；
- **CosyVoice 2 Chunk OT-CFM**：$25\ \mathrm{Hz}$ 下 2 token 前瞻加计算约 **$150\ \mathrm{ms}$**（图 19a）；3 token 前瞻配置（`E03-16`）算法延迟为 $(1+3)\times 40 = \mathbf{160.0\ \mathrm{ms}}$；
- **Qwen2.5-Omni 滑窗 DiT（48 token 窗）**：按 50 Hz 时钟（图 19a）需 $960\ \mathrm{ms}$ 缓冲加约 $80\ \mathrm{ms}$ 计算，合计约 $1{,}040\ \mathrm{ms}$；若按 25 Hz 粗 token 时钟（`E03-16`）核算，48 帧窗口更达 **`1920.0 ms`**。右图（图 19b）还表明，10 步 ODE 配 CFG 双路前向会使声码算力较单步因果卷积放大约 $17\times$。

---

<a name="sec-3-6"></a>

## 3.6 失效边界、编解码器选型与 18 道练习（E03-01 ～ E03-18）

<a name="sec-3-6-1"></a>

### 3.6.1 红线 #4 域外伪影探针与全章失效边界总账

音频评测红线 #4 要求同步核查低码率编解码器在域外声学信号（多声部音乐、强擦音、笑声与声调）上的退化。仅在干净朗读语音上训练并经语音自监督蒸馏的编解码器（如 Mimi、BigCodec、S3 Tokenizer），其码本聚集在低频共振峰子空间，遇高频活跃域外样本易现和弦坍塌。定义域外信噪比跌落：

$$\Delta \mathrm{SNR}_{\mathrm{OOD}} = \mathrm{SNR}_{\mathrm{speech}} - \mathrm{SNR}_{\mathrm{OOD}} \tag{3-30}$$

在 `E03-17` 中，用低频前 4 维主导的语音数据训练 $K=16$ 码本，域内语音重建信噪比为 **`3.411 dB`**，高频活跃域外样本骤跌至 **`0.372 dB`**，系统性跌落 **`3.04 dB`**。下表收束全章六类机制的可证伪失效边界：

| 机制模块 | 适用前提 | 一句话可证伪失效边界 | 工程替代 / 补救 |
|---|---|---|---|
| **朴素 VQ + STE** | 低维小词表、平稳分布 | $V \ge 4096$ 且特征漂移时无 EMA/SimVQ/$\ell_2$ 归一，利用率常跌破 $25\%$ 且 STE 忽略角度偏差 | 换用 FSQ/BSQ，或启用 SimVQ + Rotation Trick + EMA 重启 |
| **偶阶 FSQ 映射** | 任意整数刻度 $L_j \ge 2$ | 对偶数 $L_j$ 若先取整再加半宽 $h_j$，银行家舍入会令每维半数格点永久失活 | 严格按式 (3-15) 先加 $h_j$ 平移再取整 |
| **串联 RVQ 蒸馏** | 统一语义与音质 | 将 SSL 直接蒸馏进串联 RVQ-1 会迫使首层丢弃音色、撑大残差并拉低 `PESQ/UTMOS` | 改用 Mimi 并行 Split-RVQ 或双流融合（DualCodec / X-Codec 2.0） |
| **Mimi 跨表横比** | 同码率、同 token 速率对比 | 忽略 Mimi 截断深度（6/8/16 层对应 $0.83 / 1.10 / 2.20\ \mathrm{kbps}$）混比会制造 $+0.89$ PESQ 假象 | 严格锁定八要素口径与码本层数后再横比 |
| **纯语音码本泛化** | 干净朗读或对话人声 | 纯语音蒸馏码本处理多声部音乐/音效时，因高频子空间未覆盖出现和弦坍塌（`E03-17`） | 通用音频选用 DAC 44.1k、APCodec 48k、SemantiCodec 或 DashengTokenizer |
| **非因果声码硬切** | 离线全句合成 | 将非因果 HiFi-GAN/BigVGAN 直接硬切流式输出，会在每块边界产生高出内区数十倍的咔哒爆音 | 换用因果环形缓存（Code2Wav / Mimi）或加互补 Hann OLA |

<a name="sec-3-6-2"></a>

### 3.6.2 工程选型矩阵：六类生产场景推荐起点

结合延迟预算、声学域与四层许可合规（锁表见 [`SOURCES.lock.json`](../codes/chapters/ch00/SOURCES.lock.json)，详表见第 13 章），下表给出六类典型场景的选型起点：

| 业务场景 | 推荐编解码器 / Tokenizer | 推荐声码器 / 解码方式 | 帧率 / 码率 / 延迟 | 核心权衡依据 |
|---|---|---|---|---|
| **超低延迟全双工对话** | **MOSS-Audio-Tokenizer** / **Mimi（8/16-cb）** / **Qwen-TTS-12Hz** | 内置因果解码器 / **Code2Wav** | 12.5 Hz · 1.1～2.2 kbps · 80～97 ms | 严格因果环形缓存零前瞻，首帧即播无咔哒（第 4/9 章） |
| **零样本高表现力 TTS** | **S3 Tokenizer（$3^8$）** / **Qwen-TTS-12Hz** / **LongCat-Audio-Codec** | **CosyVoice 2/3 OT-CFM + HiFTNet** / **Code2Wav** | 12.5～25 Hz · 0.32～2.2 kbps · 97～150 ms | 语义纯净易克隆，或以 16-cb MTP / 16.67 Hz 免去大窗 ODE（第 6 章） |
| **最小改动适配文本 LLM** | **NeuCodec（Apache-2.0）** / **X-Codec 2.0（$4^8$）** | 内置单流解码器 / **Vocos** | 25～50 Hz · 0.40～0.80 kbps | 单码本零坍缩，直接扩充词表即可训练；仅 NeuCodec 商用数据洁净（X-Codec 2.0 权重为 CC-BY-NC-4.0，仅限学术） |
| **极低带宽通信 / 归档** | **FocalCodec（BSQ）** / **TaDiCodec** / **ZipCodec** | 因果球面解码（ZipCodec）或扩散 | 6.25～12.5 Hz · 0.0875～0.80 kbps | 极致压缩；需接受 $\ge 160\ \mathrm{ms}$ 帧延迟或相位放宽 |
| **音乐与通用音效生成** | **DAC（44.1k）** / **Oobleck VAE** / **Higgs v2** / **FlowDec（48k）** | **BigVGAN v2** / **Vocos** / **CFM 后置滤波** | 25～150 Hz · 2.0～8.0 kbps 或连续 | 保全全频泛音与多声部相位，避开语音盲区（第 8 章）；注意 Higgs/Oobleck 许可边界 |
| **长篇有声书 / 高吞吐离线** | **FlexiCodec（VFR）** / **U-Codec（5 Hz）** / **Acoustic BPE** | 离线批处理或流式 OLA 声码器 | 3～6.25 Hz 动态或合并 | 显著压低长上下文二次算力，不追求亚百毫秒互动 |

<a name="sec-3-6-3"></a>

### 3.6.3 18 道零 GPU 练习与参考解答（`E03-01` ～ `E03-18`）

全部 18 道确定性实验（`seed=202603`，总耗时 $< 0.3\ \mathrm{s}$）算法核位于 [`vq_rvq_fsq.py`](../codes/chapters/ch03/core/vq_rvq_fsq.py) 与 [`vocoder_gan_flow.py`](../codes/chapters/ch03/core/vocoder_gan_flow.py)，统一入口见 [`chapter03_experiments.py`](../codes/chapters/ch03/chapter03_experiments.py)。在仓库根目录运行：

```bash
.venv/bin/python -m codes.chapters.ch03.chapter03_experiments
.venv/bin/python -m codes.chapters.ch03.examples.generate_ch03_audio --check
```

以下 $18$ 道练习按目标函数与量化机制、解耦编解码与流式声码器分为两层：

| 练习层级 | 涵盖题号 | 核心训练主题 | 对应正文 |
|---|---|---|---|
| **基础与核心练习** | [E03-01](#e03-01)～[E03-09](#e03-09) | MR-STFT、GAN Hinge 与特征匹配、VQ-VAE STE、EMA 重启、SimVQ、Rotation Trick、$\ell_2$-VQ、RVQ 与隐式量化器 | §3.1～§3.2 |
| **★ 进阶与前沿延伸练习** | [E03-10](#e03-10)～[E03-18](#e03-18) | Mimi Split-RVQ 与蒸馏、三档码率陷阱、超低/变帧率与 BPE、棋盘混叠、因果缓存、OLA、延迟预算与域外探针 | §3.3～§3.6 |

<a id="e03-01"></a>

#### E03-01：多分辨率 STFT 损失对相移与包络畸变的敏感度

**题目**：在 $f_s = 16\ \mathrm{kHz}$ 下生成长度 $2{,}048$ 采样点的双谐波参考信号 $y(t) = 0.6\sin(2\pi\cdot 220 t) + 0.3\sin(2\pi\cdot 880 t)$，并构造两路对比信号：纯相移信号（两谐波分别偏移 $+0.8$ 与 $-1.1\ \mathrm{rad}$）与包络畸变信号（将第二谐波替换为 $0.12\sin(2\pi\cdot 1200 t)$）。按式(3-1)与式(3-2)在三组 STFT 尺度 $(256, 64, 256)$、$(512, 128, 512)$、$(1024, 256, 1024)$ 上计算相同信号、纯相移与包络畸变下的谱收敛损失和总 MR-STFT 损失。

**参考答案**：代入三尺度平均谱收敛与对数幅度 $L_1$ 公式核验：

- **相同信号与纯相移**：相同信号的总 MR-STFT 损失严格归零（$0.0$）。纯相移仅在有限窗截断处诱发微小泄漏，其谱收敛损失仅 $0.0021$，总损失为 $0.349$（几乎全部来自低能量基底的对数幅度抖动）。
- **包络与谐波畸变**：更改高频谐波位置与幅值后，谱收敛损失骤升至 $0.4814$（放大逾 $200\times$），总 MR-STFT 损失跃升至 $1.3313$。

**物理启示**：MR-STFT 对人耳几乎无感的全局相移高度宽容，却对共振峰与谐波包络失真极度敏感，因此能有效避免时域均方误差导致的“发闷均值声波”。

<a id="e03-02"></a>

#### E03-02：GAN Hinge 对抗目标与归一化特征匹配损失手算核验

**题目**：设判别器对真实样本输出分数 $[1.2, 0.8, 0.5, 1.5]$，对弱生成样本输出 $[-0.9, -0.4, -1.3, -0.2]$，对强生成样本输出 $[0.8, 0.9, 1.1, 0.7]$。另给定两层特征图：第 1 层真值 $\begin{bmatrix}1.0 & -2.0\\ 0.5 & 1.5\end{bmatrix}$ 与生成 $\begin{bmatrix}0.9 & -1.8\\ 0.6 & 1.4\end{bmatrix}$，第 2 层真值 $[0.8, 0.2]$ 与生成 $[0.7, 0.3]$。按式(3-3)与式(3-4)手算弱生成器下的判别器 Hinge 损失、弱/强生成器的 Codec Hinge 损失与两层平均归一化特征匹配损失。

**参考答案**：逐项展开截断算子 $\max(0, \cdot)$ 与归一化 $L_1$ 误差：

- **判别器与生成器 Hinge 损失**：弱生成器下，真实分支 $\max(0, 1 - D(x)) = [0, 0.2, 0.5, 0]$（均值 $0.175$），伪造分支 $\max(0, 1 + D(\hat{x})) = [0.1, 0.6, 0, 0.8]$（均值 $0.375$），合计判别器损失 $0.175 + 0.375 = 0.55$。Codec 生成器 Hinge 损失 $\mathbb{E}[\max(0, 1 - D(\hat{x}))]$ 在弱生成器下为 $(1.9 + 1.4 + 2.3 + 1.2)/4 = 1.7$，在强生成器下大幅降至 $(0.2 + 0.1 + 0 + 0.3)/4 = 0.15$。
- **归一化特征匹配损失**：第 1 层平均绝对差 $0.125$ 除以真值绝对均值 $1.25$ 得 $0.10$；第 2 层平均绝对差 $0.10$ 除以真值绝对均值 $0.50$ 得 $0.20$；跨两层取平均得 $(0.10 + 0.20)/2 = 0.15$。

**物理启示**：Hinge 边界超过 $\pm 1$ 后自动截断梯度以防止判别器过强，而归一化特征匹配为生成器提供稳定的多尺度中层感知锚点。

<a id="e03-03"></a>

#### E03-03：VQ-VAE 直通估计前向等价与承诺损失解析梯度验证

**题目**：给定 $2 \times 2$ 编码器潜矩阵 $\mathbf{Z}_e = \begin{bmatrix}1.2 & -0.7\\ -0.8 & 0.9\end{bmatrix}$、三码字码本 $\mathbf{E} = \begin{bmatrix}1.0 & -1.0\\ -1.0 & 1.0\\ 0.0 & 0.0\end{bmatrix}$ 及承诺权重 $\beta_{\mathrm{cmt}} = 0.25$。

依据式 (3-5)，求最近邻索引、直通替代 $\mathbf{Z}_e + \mathrm{sg}[\mathbf{Z}_q - \mathbf{Z}_e]$ 与 $\mathbf{Z}_q$ 的前向最大偏差、码本均方损失，并用中心有限差分（$\epsilon = 10^{-6}$）核验 $z_{e,0,0}$ 的承诺损失解析梯度。

**参考答案**：逐帧求解欧氏最近邻并展开均方导数：

- **最近邻索引与前向等价**：第 $0$ 帧 $[1.2, -0.7]$ 距码字 $0$ 平方距离为 $0.04 + 0.09 = 0.13$（最小），第 $1$ 帧 $[-0.8, 0.9]$ 距码字 $1$ 平方距离为 $0.04 + 0.01 = 0.05$（最小），故索引为 $[0, 1]$。前向直通替代精确抵消 $\mathbf{Z}_e$，与 $\mathbf{Z}_q$ 的最大绝对差为 $0.0$。
- **码本损失与解析梯度校验**：跨全部 $TD = 4$ 个元素取平均得码本损失 $(0.13 + 0.05)/4 = 0.045$。承诺损失对 $z_{e,0,0}$ 的解析导数为 $\frac{2\beta_{\mathrm{cmt}}}{TD}(z_{e,0,0} - z_{q,0,0}) = \frac{0.5}{4} \times 0.2 = 0.025$，与中心有限差分之差仅 $2.75 \times 10^{-12}$。

**物理启示**：直通估计虽恢复了跨 $\arg\min$ 的梯度流，却把离散跳变当作恒等雅可比矩阵，因此必须依靠承诺损失把编码器输出紧紧拉向所选码字。

<a id="e03-04"></a>

#### E03-04：码本坍缩与 EMA 加死码过期重启机制修复

**题目**：设码本规模 $V = 32$、潜维 $D = 4$，训练批含 $160$ 帧零均值高斯特征（标准差 $0.5$），但初始化时将 $28$ 个码字整体偏移 $+6.0$ 使其脱离数据流形。按式(3-6)与式(3-7)，对比朴素最近邻查找与执行 $4$ 轮在线 EMA 更新（衰减 $\gamma = 0.8$、死码阈值 $1.5$、触发即重采样当前批潜向量）前后的码本利用率与困惑度，并记录累计重启次数。

**参考答案**：比较偏移流形下的初始坍缩态与重启修复态：

- **初始码本坍缩**：漂移的 $28$ 个码字完全无法赢得任何最近邻竞争，仅有 $4/32$ 个码字被激活，初始利用率为 $0.125$（$12.5\%$），有效困惑度仅 $3.595$。
- **EMA 死码重启修复**：经过 $4$ 轮迭代与累计 $33$ 次死码重采样后，全部 $32$ 个码字均回到数据流形内部，利用率恢复至 $1.0$（$100\%$），困惑度跃升至 $29.021$（接近理论满熵上限 $32$）。

**失效边界**：在纯梯度更新 VQ 中，未命中的死码梯度恒为零、永不复活；在线 EMA 配合死码阈值过期重启是高词表神经编解码器防坍缩的标准防线。

<a id="e03-05"></a>

#### E03-05：SimVQ 线性重参数化 $\mathbf{C}_{\mathrm{eff}} = \mathbf{C}\mathbf{W}$ 的全局耦合更新

**题目**：取冻结随机基底 $\mathbf{C} \in \mathbb{R}^{16 \times 4}$ 与可学习投影阵 $\mathbf{W} \in \mathbb{R}^{4 \times 4}$（初始 $\mathbf{W} = \mathbf{I}_4$），按式(3-8)构造有效码本 $\mathbf{C}_{\mathrm{eff}} = \mathbf{C}\mathbf{W}$。当单个输入潜向量仅命中第 $0$ 号码字并执行一步学习率 $0.5$ 的梯度下降时，对比传统直接 VQ 与 SimVQ 中发生位置更新的有效码字总数（词表共 $16$ 项）。

**参考答案**：对比直接查表梯度与低秩耦合投影梯度：

- **直接 VQ 的稀疏孤立更新**：码本损失梯度矩阵 $\mathbf{G}_{\mathrm{eff}}$ 仅在第 $0$ 行非零，因此直接更新码本时仅有 $1$ 个码字移动，其余 $15$ 个码字完全静止。
- **SimVQ 的全局耦合移动**：由式(3-8)的链式法则，$\partial\mathcal{L}/\partial\mathbf{W} = \mathbf{C}^\top\mathbf{G}_{\mathrm{eff}}$ 将第 $0$ 号码字的误差写入共享矩阵 $\mathbf{W}$，从而在更新 $\mathbf{W} \leftarrow \mathbf{W} - \eta\,\partial\mathcal{L}/\partial\mathbf{W}$ 后带动所有与 $\mathbf{c}_0$ 非正交的基底共同旋转平移，实测全部 $16/16$ 个有效码字同步移动。

**物理启示**：SimVQ 用单个轻量线性层打通全部码字的梯度耦合，无需启发式死码重启即可从根本上抑制大词表码本坍缩。

<a id="e03-06"></a>

#### E03-06：Rotation Trick 正交旋转等价性与反向梯度转角验证

**题目**：按照 Fifty 等人（ICLR 2025）的 Rotation Trick（式 (3-9) 与式 (3-10)），在第 $0$ 帧取 $\mathbf{z}_e = [2.0, 0.0, 0.0]^\top$、量化向量 $\mathbf{z}_q = [0.0, 1.5, 0.0]^\top$、上游梯度 $\mathbf{g} = [1.0, 0.0, 0.0]^\top$（同时配第 $1$ 帧一般三维向量验证）。计算第 $0$ 帧的范数缩放系数 $\lambda_0$、旋转矩阵 $\mathbf{R}_0$ 的正交误差与前向还原误差，并手算传回编码器的梯度 $\nabla_{\mathbf{z}_e}\mathcal{L}$。

**参考答案**：代入式(3-9)的双 Householder 反射构造与式(3-10)反向公式：

- **缩放系数与正交等价性**：第 $0$ 帧范数缩放为 $\lambda_0 = \|\mathbf{z}_q\| / \|\mathbf{z}_e\| = 1.5 / 2.0 = 0.75$。$\mathbf{R}_0$ 恰好将 $+x$ 轴逆时针旋转 $90^\circ$ 对齐 $+y$ 轴，实测正交误差 $\max|\mathbf{R}_0^\top \mathbf{R}_0 - \mathbf{I}_3|$ 与前向重构误差均为 $4.44 \times 10^{-16}$（机器零）。
- **梯度旋转缩放**：按式(3-10)得 $\nabla_{\mathbf{z}_e}\mathcal{L} = \lambda_0 \mathbf{R}_0^\top \mathbf{g} = 0.75 \cdot [0.0, -1.0, 0.0]^\top = [0.0, -0.75, 0.0]^\top$。相比 STE 直接原样回传 $[1.0, 0.0, 0.0]^\top$，Rotation Trick 精确保留了 $\mathbf{z}_e$ 与 $\mathbf{z}_q$ 之间的相对夹角和模长比。

**物理启示**：Rotation Trick 在保持前向离散输出严格不变的前提下，把量子化前后的几何角度信息注入反向梯度，显著改善高维码本利用率与重构保真度。

<a id="e03-07"></a>

#### E03-07：DAC 因子化 $\ell_2$ 归一化 VQ 的球面恒等与尺度不变性

**题目**：构造 $24$ 帧 $16$ 维潜态，经低维因子投影矩阵 $\mathbf{W}_{\mathrm{in}} \in \mathbb{R}^{16 \times 8}$ 映射后，在 $8$ 维、词表大小 $32$ 的码本上执行 $\ell_2$ 单位球面归一化 VQ（式 (3-13)）。核验：（1）单位球面欧氏平方距离与 $2 - 2\langle\hat{\mathbf{u}}_t, \hat{\mathbf{e}}_k\rangle$ 恒等式的最大数值误差；（2）将所有输入潜态整体放大 $5\times$ 后，最近邻离散索引序列是否逐帧严格一致。

**参考答案**：依据单位向量几何展开直接验证：

- **（1）球面距离恒等**：因 $\|\hat{\mathbf{u}}_t\|_2 = \|\hat{\mathbf{e}}_k\|_2 = 1$，展开平方范数可得 $\|\hat{\mathbf{u}}_t - \hat{\mathbf{e}}_k\|_2^2 = 2 - 2\langle\hat{\mathbf{u}}_t, \hat{\mathbf{e}}_k\rangle$；实测全部 $24 \times 32$ 个配对的最大数值偏差仅 $8.88 \times 10^{-16}$。
- **（2）严格正尺度不变性**：对任意正标量 $c = 5.0$，$(c\mathbf{u}_t)/\|c\mathbf{u}_t\|_2 \equiv \hat{\mathbf{u}}_t$，因此 $5\times$ 放大前后全部 $24$ 帧的码字索引 $100\%$ 严格一致。

**物理启示**：低维因子投影配合 $\ell_2$ 球面归一化消除了编码器输出模长漂移引起的码字失配，使 DAC 在极高利用率下保持紧致码本几何。

<a id="e03-08"></a>

#### E03-08：8 级 RVQ 残差信噪比递进、截断等价与轴序桥接

**题目**：对 $128$ 帧 $8$ 维高斯潜态训练 $8$ 级残差向量量化器（每级 $8$ 码字），按式(3-12)依次记录 $Q \in \{1, 2, 4, 8\}$ 级累积重构信噪比（$\mathrm{dB}$）。随后仅启用前 $Q_{\mathrm{drop}} = 4$ 级执行变码率截断推理，验证其重构 MSE 是否与完整 $8$ 级通路的第 $4$ 级严格相等；最后将时间优先索引矩阵 $(128, 8)$ 转换为码本优先布局并给出形状。

**参考答案**：逐级检视残差能量衰减与推理前缀兼容性：

- **多级信噪比递进**：随着残差逐级剥离，累积重构信噪比在 $Q = 1, 2, 4, 8$ 处依次单调攀升至 $2.256\ \mathrm{dB}$、$4.482\ \mathrm{dB}$、$8.975\ \mathrm{dB}$ 与 $18.116\ \mathrm{dB}$（平均每加一级稳定贡献约 $2.2\text{–}2.3\ \mathrm{dB}$ 增益）。
- **截断等价与轴序桥接**：由于前 $4$ 级残差计算不依赖后续层级，仅用前 $4$ 级的截断重构 MSE 与全 $8$ 级第 $4$ 级之差小于 $10^{-12}$（严格一致）。将规范时间优先形状 $(128, 8)$ 与 EnCodec/Mimi 惯用的码本优先轴序互换后，形状变为 $(8, 128)$。

**物理启示**：量化器 Dropout 训练出的单套权重可在部署期按网络带宽实时增减活跃码本数，实现无需重新训练的弹性码率传输。

<a id="e03-09"></a>

#### E03-09：隐式无查表量化器综合检验（FSQ、LFQ 与 BSQ 误差上界）

**题目**：按式 (3-15) 至式 (3-17) 完成四项隐式量化核验：（1）计算 S3 Tokenizer $[3]^8$、X-Codec 2.0 $[4]^8$ 与 NeuCodec $[4, 4, 4, 4, 4, 4, 4, 4]$ 的隐式词表规模及 NeuCodec 在 $50\ \mathrm{Hz}$ 下的十进制码率；（2）检验 NeuCodec 8 维规格下混合进制编码与逆解码的往返误差；（3）在 $d = 13$ 维 $64$ 帧随机潜态上运行 BSQ，对比实测最大平方误差与理论解析上界 $2(1 - 1/\sqrt{d})$；（4）在 $d = 6, \gamma = 1.0$ 下验证 LFQ 均匀分布样本的熵正则损失低于全常数坍缩输入。

**参考答案**：逐项对照隐式网格与球面二值解析界：

- **（1）FSQ 词表与码率**：隐式词表分别为 $3^8 = 6{,}561$（S3 Tokenizer）、$4^8 = 65{,}536$（X-Codec 2.0）与 $4^8 = 65{,}536$（NeuCodec 8 维 `[4]*8`）。NeuCodec 每帧携带 $\log_2(65{,}536) = 16\ \mathrm{bit}$，在 $50\ \mathrm{Hz}$ 下码率为 $50 \times 16 = 800.0\ \mathrm{bps}$。
- **（2）FSQ 无碰撞往返**：混合进制编解码构成双射，往返最大误差严格为 $0.0$。
- **（3）BSQ 理论界与 LFQ 熵正则**：$d = 13$ 时 BSQ 理论误差上界为 $2(1 - 1/\sqrt{13}) \approx 1.4453$，实测 $64$ 帧最大平方误差为 $0.665195 \le 1.4453$。LFQ 中均匀展开潜态拥有高批次边际熵 $H(\mathbb{E}_z[q(c\mid z)])$，其式(3-16)熵正则损失严格小于全部坍缩到单一顶点的常数输入。

**物理启示**：隐式量化器无需维护可学习的大码本查表矩阵，从结构上消除了码本坍缩并使超大规模单码本词表（$65{,}536$ 级）稳定可训。

<a id="e03-10"></a>

#### E03-10：Mimi 五级步长链、并行 Split-RVQ 解耦与 WavLM 余弦蒸馏

**题目**：Mimi 编码器在 $24\ \mathrm{kHz}$ 上采用五级因果下采样卷积链，各层 $(k_\ell, s_\ell, d_\ell)$ 为 $(8, 4, 1)$、$(10, 5, 1)$、$(12, 6, 1)$、$(16, 8, 1)$、$(4, 2, 1)$。随后用 $64 \times 8$ 潜态（前 $4$ 维语义子空间、后 $4$ 维声学子空间）构建并行 Split-RVQ（$1$ 级语义 VQ 并联 $3$ 级声学 RVQ，每级 $8$ 码字）。依据式 (3-18) 至式 (3-20)，求 Mimi 总步长、输出帧率、感受野采样点数，以及该玩具实验的 Split-RVQ 重构 MSE 和 WavLM-L6 余弦蒸馏损失。

**参考答案**：先复算前端时间几何，再检验并行解耦重构与蒸馏指标：

- **Mimi 前端步长与感受野**：总下采样步长为 $4 \times 5 \times 6 \times 8 \times 2 = 1{,}920$ 采样点，在 $24\ \mathrm{kHz}$ 下对应精确帧率 $24{,}000 / 1{,}920 = 12.5\ \mathrm{Hz}$；逐层递推得感受野 $4{,}944$ 采样点（$206.0\ \mathrm{ms}$）。
- **Split-RVQ 与余弦蒸馏**：语义支路与声学支路分别投影各自正交子空间并求和重构，得到总重构 MSE 为 $0.196548$；将语义量化向量投影后与目标语义特征按式(3-20)求平均余弦距离，得 WavLM 余弦蒸馏损失为 $0.208828$。

**物理启示**：并行 Split-RVQ 避免了串行 RVQ 中第一层被迫同时背负语义蒸馏与波形保真两项冲突梯度的弊端，是 $12.5\ \mathrm{Hz}$ 既懂语义又保音色的关键结构。

<a id="e03-11"></a>

#### E03-11：Mimi 三档码率评测陷阱与主流 Tokenizer 比特率算术

**题目**：严格按式(3-11)的十进制比特率口径（$1\ \mathrm{kbps} = 1{,}000\ \mathrm{bps}$）核对八组系统的标称码率：Mimi 在 $12.5\ \mathrm{Hz}, V_q = 2{,}048$ 下分别启用 $6$、$8$、$16$ 码本，以及 Qwen3-TTS-Tokenizer-12Hz（$12.5\ \mathrm{Hz}, 16 \times 2{,}048$）。

同时核算四套单流 Tokenizer：Single-Codec（$24{,}000/1{,}024\ \mathrm{Hz}, V = 8{,}192$）、S3 Tokenizer（$25\ \mathrm{Hz}, V = 3^8$）、FocalCodec（$12.5\ \mathrm{Hz}, V = 2^{13}$）与 TaDiCodec（$6.25\ \mathrm{Hz}, V = 2^{14}$）。

**参考答案**：将各系统帧率与每帧比特深度 $\sum_q \log_2 V_q$ 逐项相乘：

- **Mimi 三档与 Qwen3-TTS-12Hz**：每码本携带 $\log_2(2{,}048) = 11\ \mathrm{bit}$，故 Mimi 启用 $6$、$8$、$16$ 码本分别对应 $12.5 \times 6 \times 11 = 0.825\ \mathrm{kbps}$、$12.5 \times 8 \times 11 = 1.1\ \mathrm{kbps}$ 与 $12.5 \times 16 \times 11 = 2.2\ \mathrm{kbps}$；同为 $12.5\ \mathrm{Hz} \times 16$ 码本的 Qwen3-TTS-12Hz 亦精确等于 $2.2\ \mathrm{kbps}$。
- **超低码率单流 Tokenizer**：Single-Codec 为 $23.4375 \times 13 = 304.6875\ \mathrm{bps}$；S3 Tokenizer 为 $25 \times \log_2(6{,}561) \approx 316.9925\ \mathrm{bps}$；FocalCodec 为 $12.5 \times 13 = 162.5\ \mathrm{bps}$；TaDiCodec 低至 $6.25 \times 14 = 87.5\ \mathrm{bps}$。

**失效边界**：对比论文表格时必须先核对 Mimi 实际评测激活了 $6$、$8$ 还是 $16$ 个码本，否则会把跨度近 $2.7\times$ 的码率配置混为一谈。

<a id="e03-12"></a>

#### E03-12：超低固定帧率物理延迟底线、变帧率合并与声学 BPE 压缩

**题目**：（1）按式(3-22)计算 $50$、$25$、$12.5$、$6.25$ 与 $5\ \mathrm{Hz}$ 五档固定帧率的单帧物理延迟底线 $T_{\mathrm{frame}} = 1/f_r$（$\mathrm{ms}$）。

（2）将 $20$ 帧离散序列 `[0,0,0,0, 1, 2,2,2, 3, 4,4,4,4, 5,5, 0,0,0, 6, 7]` 按最大跨度 $4$ 合并相邻相同帧，求式(3-23)的 $\rho_{\mathrm{VFR}}$；（3）对 $14$ token 串 `[1,2,3, 1,2,3, 4, 1,2,3, 5, 1,2,3]` 合并高频相邻对 `(1, 2)`，求声学 BPE 压缩比 $\rho_{\mathrm{BPE}}$。

**参考答案**：逐项核算延迟底线与序列压缩倍率：

- **（1）单帧物理延迟底线**：即便模型零前瞻、零算力耗时，凑齐一帧也必须等待一个帧周期：$50\ \mathrm{Hz}$ 为 $20.0\ \mathrm{ms}$，$25\ \mathrm{Hz}$ 为 $40.0\ \mathrm{ms}$，$12.5\ \mathrm{Hz}$ 为 $80.0\ \mathrm{ms}$，$6.25\ \mathrm{Hz}$ 升至 $160.0\ \mathrm{ms}$，$5\ \mathrm{Hz}$ 达 $200.0\ \mathrm{ms}$。
- **（2）VFR 与声学 BPE 压缩比**：$20$ 帧稳态序列经游程合并后缩减为 $9$ 个变长单元，得 $\rho_{\mathrm{VFR}} = 20 / 9 \approx 2.2222\times$；$14$ token 串中共出现 $4$ 次相邻对 `(1, 2)`，合并后长度为 $10$，得 $\rho_{\mathrm{BPE}} = 14 / 10 = 1.4\times$。

**物理启示**：将固定帧率压低至 $5\text{–}6.25\ \mathrm{Hz}$ 虽能将离线二次注意力锐减数倍，却也把单帧延迟底线推至人类对话阈值边缘，因此超低帧率与 VFR/BPE 更适合离线长音频而非亚百毫秒全双工交互。

<a id="e03-13"></a>

#### E03-13：转置卷积棋盘混叠与 BigVGAN Snake 周期激活单调性

**题目**：（1）在输入长度 $N_{\mathrm{in}} = 8$、上采样步幅 $S = 2$ 下，依据式 (3-24) 分别计算不可整除核宽 $K = 5$ 与可整除核宽 $K = 4$ 的一维转置卷积输出重叠重数，比较去除首尾各 $4$ 点后的内部最小/最大重数；（2）在 $[-2, 2]$ 的 $9$ 点等距网格上验证参数 $\alpha = 2.0$ 的 BigVGAN Snake 激活函数（式 (3-25)）在零点处的取值及严格单调递增性。

**参考答案**：分别检验重叠均匀度与周期激活导数符号：

- **（1）棋盘重叠混叠验证**：当 $K = 5, S = 2$（$K \bmod S \neq 0$）时，内部输出采样点交替受到 $2$ 个与 $3$ 个卷积核叠加，最小/最大重叠重数为 $[2.0, 3.0]$，周期性增益起伏在 $f_s / S$ 处注入刺耳棋盘谐波伪影；改为整除核宽 $K = 4, S = 2$ 后，内部所有采样点重叠重数恒定为 $[2.0, 2.0]$，消除结构性周期纹波。
- **（2）Snake 零点与单调性**：代入式(3-25)得 $f_2(0) = 0 + \frac{1}{2}\sin^2(0) = 0.0$；因导数 $f_\alpha'(x) = 1 + \sin(2\alpha x) \ge 0$ 处处非负且仅在孤立点触零，网格相邻差分全为严格正值，函数保持全局单调递增并自带周期谐波归纳偏置。

**物理启示**：神经声码器设计通常坚持 $K$ 为 $S$ 的整数倍（如 $K = 2S$），并在 BigVGAN 中借助单调周期激活函数提升对域外基频与乐器泛音的外推能力。

<a id="e03-14"></a>

#### E03-14：两层空洞因果 Conv1D 环形缓存等价性与流式 iSTFT 尾长

**题目**：考虑长度 $T = 40$、通道 $C_{\mathrm{in}} = 3$ 的特征流，依次通过两层严格因果一维卷积：第 1 层核宽 $K_1 = 3$、空洞 $d_1 = 1$（输出 $4$ 通道），第 2 层核宽 $K_2 = 3$、空洞 $d_2 = 2$（输出 $2$ 通道）。按式(3-27)求两层各自的最小环形缓存帧数 $C_\ell = (K_\ell - 1)d_\ell$，并在按不等长分块 $[1, 3, 5, 7, 11, 13]$ 逐块流式推理后与整段离线因果卷积比对最大绝对误差；最后按式(3-26)计算 $N_{\mathrm{fft}} = 1{,}024, H = 256$ 流式 iSTFT 的最小重叠尾长。

**参考答案**：代入环形状态缓存公式与流式 iSTFT 边界条件：

- **缓存帧数与离线精确等价**：由式(3-27)，第 1 层需缓存 $(3 - 1) \times 1 = 2$ 帧历史输入，第 2 层需缓存 $(3 - 1) \times 2 = 4$ 帧历史输入。只要在相邻分块之间保留上述环形状态缓存，不等长流式分块输出与整段离线因果前向的最大绝对误差仅 $4.44 \times 10^{-16}$（双精度机器零）。
- **流式 iSTFT 最小尾长**：Vocos 类频域声码器执行实时逆短时傅里叶变换时，每帧合成波形跨越 $N_{\mathrm{fft}}$ 点而步进 $H$ 点，故须持久保留 $L_{\mathrm{tail}} = 1{,}024 - 256 = 768$ 个采样点的重叠相加尾缓冲。

**物理启示**：流式部署的工程底线是“任意分块切分与离线因果输出逐样本一致”；只要漏维护任一层卷积缓存或 iSTFT 尾缓冲，就会在块边界持续产生脉冲噪声。

<a id="e03-15"></a>

#### E03-15：块边界硬切 vs. 互补 Hann 窗 OLA 交叉淡化压制咔哒声

**题目**：在 $f_s = 16\ \mathrm{kHz}$ 下生成 $4$ 段幅值 $0.7$、频率 $240\ \mathrm{Hz}$ 的分块正弦波形（帧移 $640$ 采样点即 $40\ \mathrm{ms}$），并在奇数块人为注入 $0.75\ \mathrm{rad}$ 相位失配模拟非严格因果分块推理。使用长度 $128$ 采样点（$8\ \mathrm{ms}$）的互补半汉宁窗执行式(3-28)重叠相加交叉淡化，检验互补窗和误差 $\max|w_{\mathrm{out}} + w_{\mathrm{in}} - 1|$，并对比硬拼接与 OLA 交叉淡化的最大接缝一阶差分及咔哒压制倍率。

**参考答案**：对比分块边界的时域一阶跳变幅度：

- **单位互补恒等**：半汉宁淡出窗与淡入窗严格满足 $w_{\mathrm{out}}[n] + w_{\mathrm{in}}[n] = 1$，全段最大误差为 $0.0$，保证无相移平稳信号通过接缝时幅值零波动。
- **咔哒声压制效果**：在 $0.75\ \mathrm{rad}$ 相位跳变下，直接硬切拼接在块边界处产生高达 $0.3435$ 的剧烈一阶差分跳变（人耳可闻明显噼啪咔哒声）；改用 $8\ \mathrm{ms}$ 互补 Hann 交叉淡化后，接缝最大差分骤降至 $0.0677$，将瞬态咔哒幅度压低 $5.08\times$。

**物理启示**：对于非严格因果分块声码器或流式扩散块解码，维护冗余重叠区并实施互补窗交叉淡化是消除接缝爆音的最低成本工程方案。

<a id="e03-16"></a>

#### E03-16：流式声码器上采样链与四类旗舰系统首包延迟预算

**题目**：依据式(3-29)完成两组计算：（1）核对 Qwen3-Omni Code2Wav 上采样链 $(8, 5, 4, 3)$ 叠接两级 $(2, 2)$ 与 Mimi 解码器上采样链 $(2, 8, 6, 5, 4)$ 的总倍增倍率，验证两者均把 $12.5\ \mathrm{Hz}$ 恢复至 $24\ \mathrm{kHz}$。

（2）计算四套系统的算法或首包延迟：Mimi 在 Moshi 中取 $12.5\ \mathrm{Hz}, B_{\mathrm{blk}} = 1, B_{\mathrm{la}} = 0, \Delta_{\mathrm{ac}} = 1$；Code2Wav 演示取 $12.5\ \mathrm{Hz}, B_{\mathrm{blk}} = 1, B_{\mathrm{la}} = 0$ 加 $L_{\mathrm{compute}} = 17.0\ \mathrm{ms}$；

其余两套为：CosyVoice 2 取 $25\ \mathrm{Hz}, B_{\mathrm{blk}} = 1, B_{\mathrm{la}} = 3$；Qwen2.5-Omni 滑窗 DiT 取 $25\ \mathrm{Hz}, B_{\mathrm{blk}} = 24, B_{\mathrm{la}} = 24$。

**参考答案**：逐项核算上采样乘积与时间分项延迟：

- **（1）精确 $1{,}920\times$ 上采样**：Code2Wav 总倍率为 $(8 \times 5 \times 4 \times 3) \times (2 \times 2) = 480 \times 4 = 1{,}920$，Mimi 总倍率为 $2 \times 8 \times 6 \times 5 \times 4 = 1{,}920$，两者乘以 $12.5\ \mathrm{Hz}$ 均严格等于 $24{,}000\ \mathrm{Hz}$。
- **（2）四套系统首包延迟账本**：Mimi 在 Moshi 中受 $1$ 帧缓冲加 $1$ 帧声学延迟制约，算法延迟为 $(1 + 0 + 1) \times 80 = 160.0\ \mathrm{ms}$；严格因果 Code2Wav 仅需 $1$ 帧缓冲加 $17.0\ \mathrm{ms}$ 计算，总首包延迟低至 $80.0 + 17.0 = 97.0\ \mathrm{ms}$；CosyVoice 2（单帧 $40\ \mathrm{ms}$）因 $3$ 帧前瞻产生 $(1 + 3) \times 40 = 160.0\ \mathrm{ms}$ 算法延迟；Qwen2.5-Omni 滑窗 DiT 的 $24$ 帧块宽加 $24$ 帧前瞻窗口高达 $(24 + 24) \times 40 = 1{,}920.0\ \mathrm{ms}$。

**物理启示**：用轻量严格因果卷积替代大窗口扩散 DiT 后，流式声码器的算法缓冲窗口可压缩一个数量级以上，是实现百毫秒内全双工开口的关键工程路径。

<a id="e03-17"></a>

#### E03-17：红线 #4 域外伪影探针——语音码本在音乐与强擦音上的失真跌落

**题目**：在 $8$ 维合成声学潜空间中，令语音训练集能量集中于低频前 $4$ 维（标准差 $1.2$，后 $4$ 维仅 $0.1$）并拟合 $16$ 码字码本；再构造域内语音测试集与域外音乐/强擦音测试集（高频后 $4$ 维标准差升至 $1.5$，前 $4$ 维 $0.8$）。按式(3-30)计算该语音专用码本在域内语音与域外音乐上的量化信噪比（$\mathrm{dB}$）及域外信噪比跌落 $\Delta\mathrm{SNR}_{\mathrm{OOD}}$。

**参考答案**：对比同一码本在流形内外的量化残差功率：

- **域内 vs. 域外量化信噪比**：语音测试样本落在码本覆盖的低维主子空间内，量化信噪比达到 $3.411\ \mathrm{dB}$；而音乐与高频擦音激活了训练期几乎未被分配码字的后 $4$ 维正交方向，量化信噪比骤降至 $0.372\ \mathrm{dB}$。
- **域外跌落幅度**：按式(3-30)得 $\Delta\mathrm{SNR}_{\mathrm{OOD}} = 3.411 - 0.372 = 3.04\ \mathrm{dB}$。

**失效边界**：仅在干净语音语料上训练的低码率编解码器，哪怕在语音基准上取得高 UTMOS 与低 dWER，一旦遇到歌声、钢琴泛音或环境声仍会触发严重的金属电子音与高频塌陷。

<a id="e03-18"></a>

#### E03-18：全章端到端综合闭环校验

**题目**：将本章五大核心模块串联为一次端到端闭环回归验证，逐项核对五个关键健康门槛：（1）Mimi 风格 Split-RVQ 在 $64 \times 8$ 正交潜态上的重构 MSE；（2）$6$ 维 FSQ $[4]^6$（隐式词表 $4{,}096$）在 $64$ 帧潜态上的活跃码字数；（3）两层空洞因果 Conv1D 环形缓存不等长流式与离线最大绝对偏差；（4）互补 Hann 窗 OLA 与硬切拼接的接缝咔哒比（接缝峰值差分除以内部中位差分）；（5）$12.5\ \mathrm{Hz}$ 严格因果 Code2Wav 的端到端首包延迟。

**参考答案**：汇总五项跨模块闭环验收指标：

- **离散量化健康度**：Split-RVQ 在分离语义与声学子空间下保持重构 MSE $0.196548$；隐式 $6$ 维 FSQ 在 $64$ 帧内自然激活 $63$ 个互异码字，完全无码本坍缩迹象。
- **流式还原与延迟闭环**：两层因果环形缓存流式误差仅 $4.44 \times 10^{-16}$（与离线逐样本等价）；互补 Hann 窗 OLA 将块边界咔哒比从硬切的 $7.281$ 压低至接近平稳信号水平的 $1.469$；结合 $12.5\ \mathrm{Hz}$ 帧周期与 $17.0\ \mathrm{ms}$ 计算开销，端到端首包还原延迟锁定在 $97.0\ \mathrm{ms}$。

**物理启示**：只有当“语义-声学解耦量化 + 零坍缩高利用 + 机器零因果流式等价 + 无咔哒 OLA + 亚百毫秒首包延迟”五环全部通过定量验收，一套音频 Tokenizer 与声码器才具备接入实时全模态语言模型的生产条件。

---

## 原始资料与延伸阅读

1. **量化与梯度稳定化**：van den Oord, A. et al. (2017), *VQ-VAE* (`arXiv:1711.00937`); Esser, P. et al. (2020), *VQGAN* (`arXiv:2012.09841`); Yu, J. et al. (2021), *ViT-VQGAN* (`arXiv:2110.04627`); Mentzer, F. et al. (2023), *FSQ* (`arXiv:2309.15505`); Yu, L. et al. (2023), *LFQ / MAGVIT-v2* (`arXiv:2310.05737`); Zhao, Y. et al. (2024), *BSQ* (`arXiv:2406.07548`); Fifty, C. et al. (2024), *Rotation Trick* (`arXiv:2410.06424`); Zhu, Y. et al. (2024), *SimVQ* (`arXiv:2411.02038`); Shi, F. et al. (2024), *IBQ* (`arXiv:2412.02692`).
2. **声学编解码器谱系**：SoundStream (`arXiv:2107.03312`); EnCodec (`arXiv:2210.13438`); HiFi-Codec (`arXiv:2305.02765`); DAC (`arXiv:2306.06546`); APCodec / APCodec+ (`arXiv:2402.10533`, `2410.22807`); Single-Codec (`arXiv:2406.07422`); Evans, Z. et al. (2024), *Stable Audio Open* (`arXiv:2407.14358`); WavTokenizer (`arXiv:2408.16532`); Xin, D. et al. (2024), *BigCodec* (`arXiv:2409.05377`); Casanova, E. et al. (2024), *LFSC* (`arXiv:2409.12117`); SNAC (`arXiv:2410.14411`); Stable Codec (`arXiv:2411.19842`); Welker, S. et al. (2025), *FlowDec* (`arXiv:2503.01485`); Julian, H. et al. (2025), *Finite Scalar Quantization Enables Redundant and Transmission-Robust Neural Audio Compression at Low Bit-rates (NeuCodec)* (`arXiv:2509.09550`).
3. **语义-声学解耦、统一 Tokenizer 与基准**：Borsos, Z. et al. (2022/2023), *AudioLM & SoundStorm* (`arXiv:2209.03143`, `2305.09636`); SpeechTokenizer (`arXiv:2308.16692`); Wu, H. et al. (2024), *Codec-SUPERB* (`arXiv:2402.13071`); Ju, Z. et al. (2024), *NaturalSpeech 3 / FACodec* (`arXiv:2403.03100`); SemantiCodec (`arXiv:2405.00233`); Mousavi, P. et al. (2024), *DASB* (`arXiv:2406.14294`); CosyVoice 1/2/3 & S3 Tokenizer (`arXiv:2407.05407`, `2412.10117`, `2505.17589`); Ye, Z. et al. (2024/2025), *X-Codec 1.0 & 2.0* (`arXiv:2408.17175`, `2502.04128`); Zolkepli, H. (2026), *Improving X-Codec-2.0 for Multi-Lingual Speech* (`arXiv:2601.20185`); Moshi & Mimi (`arXiv:2410.00037`); GLM-4-Voice (`arXiv:2412.02612`); Spark-TTS / BiCodec (`arXiv:2503.01710`); Kimi-Audio (`arXiv:2504.18425`); DualCodec (`arXiv:2505.13000`); Gong, Y. et al. (2025), *XY-Tokenizer* (`arXiv:2506.23325`); Xie, K. et al. (2025), *FireRedTTS-2* (`arXiv:2509.02020`); Qwen3-Omni & Qwen3-TTS-12Hz (`arXiv:2509.17765`, `2601.15621`); Zhao, X. et al. (2025), *LongCat-Audio-Codec* (`arXiv:2510.15227`); Yan, C. et al. (2025), *Ming-UniAudio / MingTok-Audio* (`arXiv:2511.05516`); Gong, Y. et al. (2026), *MOSS-Audio-Tokenizer* (`arXiv:2602.10934`); DashengTokenizer (`arXiv:2602.23765`).
4. **超低帧率、变帧率与声学 BPE**：Acoustic BPE (`arXiv:2310.14580`, `2407.03892`); FocalCodec / Stream / ZipCodec (`arXiv:2502.04465`, `2509.16195`, `2609.11642`); TASTE / Streaming / TASTE2 (`arXiv:2504.07053`, `2603.12350`, `2609.08956`); TaDiCodec (`arXiv:2508.16790`); VARSTok (`arXiv:2509.04685`); FlexiCodec (`arXiv:2510.00981`); U-Codec (`arXiv:2510.16718`); DyCAST (`arXiv:2601.23174`); LLM-Codec (`arXiv:2604.17852`).
5. **神经声码器与流式还原**：HiFi-GAN (`arXiv:2010.05646`); BigVGAN (`arXiv:2206.04658`); Vocos (`arXiv:2306.00814`); HiFTNet (`arXiv:2309.09493`); APNet2 (`arXiv:2311.11545`); Qwen2.5-Omni Sliding-Window DiT (`arXiv:2503.20215`).
