# 配套习题册 · 第 3 章 · 神经音频编解码器、离散 Tokenizer 与流式声码器

🌐 **简体中文** ｜ [English](../exercises_en/ex03_neural-codecs-tokenizers.md)

> 本文档为 [第 3 章 · 神经音频编解码器、离散 Tokenizer 与流式声码器](../chapters/03_neural-codecs-tokenizers.md) 的独立配套习题与零 GPU 分层解析（共 **20** 道题：E03-01 ～ E03-20）。在 2.0 三卷结构中，全部章末练习已与主干正文物理分离，正文聚焦原理与直觉，本册统一归入《卷三：习题解析、微玩具与速查手册》。
>
> - **返回主干正文**：[第 3 章 · 神经音频编解码器、离散 Tokenizer 与流式声码器](../chapters/03_neural-codecs-tokenizers.md)
> - **一键核验填空**：`.venv/bin/python scripts/omni_lab.py check ch03`
> - **运行全章实验核**：`.venv/bin/python scripts/omni_lab.py run ch03 --list`

---

### 3.6.3 20 道零 GPU 练习：5 道核心必做 + 15 道分阶拓展（`E03-01` ～ `E03-20`）

全部 20 道确定性实验（`seed = 202603`，纯 CPU 耗时 `< 0.3 s`）算法核位于 [`vq_rvq_fsq.py`](../codes/chapters/ch03/core/vq_rvq_fsq.py)、[`vocoder_gan_flow.py`](../codes/chapters/ch03/core/vocoder_gan_flow.py) 与 [`tonal_pitch_collapse.py`](../codes/chapters/ch03/core/tonal_pitch_collapse.py)。在仓库根目录推荐优先使用统一语义入口 `scripts/omni_lab.py` 逐题运行并查看分步演算：

```bash
.venv/bin/python scripts/omni_lab.py run ch03 --list
.venv/bin/python scripts/omni_lab.py run E03-11 --trace
.venv/bin/python -m codes.chapters.ch03.examples.generate_ch03_audio --check
```

以下先列出首遍必做的 **5 道骨架核心题**，其余 15 道分阶推导与代码核验收入紧随其后的折叠抽屉（全部 20 个题号锚点完整保留）。

<a id="e03-03"></a>

#### E03-03（核心 1）：VQ-VAE 直通估计前向等价与承诺损失解析梯度验证

**题目**：给定 $\mathbf{Z}_e = \begin{bmatrix}1.2 & -0.7\\ -0.8 & 0.9\end{bmatrix}$、码本 $\mathbf{E} = \begin{bmatrix}1.0 & -1.0\\ -1.0 & 1.0\\ 0.0 & 0.0\end{bmatrix}$ 及 $\beta_{\mathrm{cmt}} = 0.25$。按式 (3-5) 求最近邻索引、直通替代与 $\mathbf{Z}_q$ 的前向最大偏差、码本损失，并用中心有限差分（$\epsilon = 10^{-6}$）核验 $z_{e,0,0}$ 的承诺损失解析偏导。

<details><summary>提示</summary>

按全张量均值口径分母取 $TD = 4$；承诺损失对 $z_{e,0,0}$ 求导系数为 $2\beta_{\mathrm{cmt}} / (TD)$。

</details>
<details><summary>关键一步</summary>

第 0 帧距码字 0 平方差 $0.13$ 最小，第 1 帧距码字 1 平方差 $0.05$ 最小，命中 `[0, 1]`，前向最大偏差 `0.0`。

</details>
<details><summary>最终答案</summary>

码本损失 $(0.13 + 0.05)/4 = \mathbf{0.045}$；解析偏导 $\frac{2\times 0.25}{4}\times 0.2 = \mathbf{0.025}$，与有限差分偏差仅 `2.75 × 10⁻¹²`。

</details>

<a id="e03-08"></a>

#### E03-08（核心 2）：8 级 RVQ 残差信噪比递进、截断等价与轴序桥接

**题目**：对 128 帧 8 维高斯潜态训练 8 级 RVQ（每级 8 码字），按式 (3-12) 记录 $Q \in \{1, 2, 4, 8\}$ 级累积重建 SNR（`dB`）。仅启用前 $Q_{\mathrm{drop}} = 4$ 级推理，核验其 MSE 与全 8 级第 4 级是否一致，并将 `(128, 8)` 转为码本优先布局。

<details><summary>提示</summary>

各向同性高斯特征每级理论增益约 $6.02 \times 3 / 8 \approx 2.26\ \mathrm{dB}$；语言模型惯用 `(T, Q)`，编解码接口常返回 `(Q, T)`。

</details>
<details><summary>关键一步</summary>

$Q = 1, 2, 4, 8$ 级累积 SNR 依次为 `2.256`、`4.482`、`8.975`、`18.116 dB`。

</details>
<details><summary>最终答案</summary>

前 4 级截断 MSE 与完整 8 级第 4 级差值 `< 10⁻¹²`（严格等价）；轴序转置后形状为 `(8, 128)`。

</details>

<a id="e03-11"></a>

#### E03-11（核心 3）：非均匀码本与混合 VQ+FSQ 的信息密度算术

**题目**：按十进制口径（式 3-11、式 3-14 与式 3-21），结合 `vq_rvq_fsq.py` 中的 `codec_bitrate_bps`、`nonuniform_rvq_bitrate` 与 `hybrid_vq_fsq_bitrate` 完成三组核算：（1）**混合 VQ+FSQ**：`Voxtral Codec`（`12.5 Hz`，1 级 `8,192` 语义 VQ + 36 维 `21` 档声学 FSQ）的语义/声学分项码率、总码率与语义信息占比；（2）**非均匀 RVQ**：`MiMo-Audio-Tokenizer`（`25 Hz`，`2×1024 + 18×128`）在 `4 / 8 / 12 / 20` 层截断下的码率及相比均匀 `1,024` 码本的节省比例；（3）**均匀基线对照**：`Mimi` 6/8/16/32-cb、`Qwen3-TTS-12Hz`（16-cb）与四套单流（Single-Codec、S3Tokenizer、FocalCodec、TaDiCodec）码率。

<details><summary>提示</summary>

先记每维比特数：$\log_2 8192 = 13$、$\log_2 21 \approx 4.3923$、$\log_2 1024 = 10$、$\log_2 128 = 7$、$\log_2 2048 = 11$；音频码率一律按 $1\ \mathrm{kbps} = 1{,}000\ \mathrm{bps}$ 换算。

</details>
<details><summary>关键一步</summary>

- **Voxtral 混合**：语义 `162.50 bps`（`7.60%`）+ 声学 `1,976.54 bps`（`92.40%`）= **`2,139.04 bps`（`2.14 kbps`）**；
- **MiMo 非均匀**：4/8/12/20-cb 依次为 **`0.85 / 1.55 / 2.25 / 3.65 kbps`**，相对均匀 `1,024` 码本依次省 **`15.0% / 22.5% / 25.0% / 27.0%`**。

</details>
<details><summary>最终答案</summary>

Mimi 6/8/16/32-cb 为 `0.825 / 1.10 / 2.20 / 4.40 kbps`（Qwen3-TTS-12Hz 同为 `2.20 kbps`）；单流理论载荷为 Single-Codec `304.6875 bps`、S3Tokenizer `316.9925 bps`（13-bit 定长打包为 `325 bps`）、FocalCodec `162.5 bps`、TaDiCodec `87.5 bps`。

</details>

<a id="e03-12"></a>

#### E03-12（核心 4）：超低帧率攒帧下界、破 6.25 Hz 辨析与 VFR / BPE 压缩

**题目**：（1）按式 (3-25) 核算 `50 / 25 / 12.5 / 7.5（VibeVoice）/ 6.25 / 5.0 / 3.125 / 1.5625 Hz` 的单帧物理攒帧底线（`ms`），并结合 `arXiv:2606.16969` 说明为何离线可破 `6.25 Hz` 而实时全双工仍受阻；（2）对 20 帧序列 `[0,0,0,0, 1, 2,2,2, 3, 4,4,4,4, 5,5, 0,0,0, 6, 7]` 按 $L_{\max}=4$ 合并求式 (3-26) 的 $\rho_{\mathrm{VFR}}$；（3）对 14 token 串 `[1,2,3, 1,2,3, 4, 1,2,3, 5, 1,2,3]` 合并 `(1,2)` 求 $\rho_{\mathrm{BPE}}$。

<details><summary>提示</summary>

物理攒帧底线为 $1{,}000 / f_r\ \mathrm{ms}$；区分“离线音素可重建性”与“实时因果等待延迟”两个维度。

</details>
<details><summary>关键一步</summary>

八档帧周期依次为 **`20.0 / 40.0 / 80.0 / 133.33 / 160.0 / 200.0 / 320.0 / 640.0 ms`**；`2606.16969` 证伪了 `6.25 Hz` 音素碰撞悬崖，离线可平滑下探至 `1.6～3.1 Hz`，但 `320～640 ms` 单帧攒帧时长超出实时全双工互动红线。

</details>
<details><summary>最终答案</summary>

VFR 合并缩为 9 单元得 $\rho_{\mathrm{VFR}} = 20 / 9 \approx \mathbf{2.2222\times}$；BPE 合并 4 次 `(1, 2)` 缩为 10 token 得 $\rho_{\mathrm{BPE}} = 14 / 10 = \mathbf{1.4\times}$。

</details>

<a id="e03-16"></a>

#### E03-16（核心 5）：流式上采样链与四类旗舰系统首包延迟账本

**题目**：按式 (3-32) 完成两组核算：（1）核对 `Code2Wav` `(8,5,4,3)` 叠 `(2,2)` 与 `Mimi` `(2,8,6,5,4)` 的总上采样倍率，验证均将 `12.5 Hz` 恢复至 `24 kHz`；（2）核算四套系统首包延迟：`Qwen3-TTS-Tokenizer-12Hz`（0.6B 实测 `93 ms` LM TTFP + `4 ms` 解码；1.7B 为 `101 ms`）、`Mimi + Moshi`（`12.5 Hz`, $B_{\mathrm{blk}}=1, B_{\mathrm{la}}=0, \Delta_{\mathrm{ac}}=1$）、`CosyVoice 2`（2-token 前瞻 `150 ms` 实测口径与 3-token 前瞻 `160 ms` 算法口径）及 `Qwen2.5-Omni` 滑窗 DiT（`50 Hz` 梅尔帧 `24 + 24` 帧 + `80 ms` ODE）。

<details><summary>提示</summary>

`Qwen2.5-Omni` 的 DiT 通过 `repeats = 2` 将 `25 Hz` Talker token 展成 `50 Hz` 梅尔帧，48 帧严格对应 `960 ms` 缓冲。

</details>
<details><summary>关键一步</summary>

`Code2Wav` $480 \times 4 = 1{,}920$、`Mimi` $2\times 8\times 6\times 5\times 4 = 1{,}920$，乘以 `12.5 Hz` 均得 `24 kHz`。

</details>
<details><summary>最终答案</summary>

`Qwen3-TTS-12Hz` **`97.0 ms`**（`93 + 4`，1.7B 为 `101 ms`）；`CosyVoice 2` 实测 **`150.0 ms`**（3-token 前瞻算法下界 `160.0 ms`）；`Mimi + Moshi` 算法下界 **`160.0 ms`**（含计算实测约 `200 ms`）；`Qwen2.5-Omni` 滑窗 DiT **`1,040.0 ms`**。

</details>

<details><summary>扩展阅读：其余 15 道分阶实验与参考解答（E03-01、02、04～07、09、10、13～15、17～20）</summary>

<a id="e03-01"></a>

#### E03-01：多分辨率 STFT 损失对相移与包络畸变的敏感度

**题目**：在 `16 kHz` 下生成 `2,048` 点双谐波信号 $0.6\sin(2\pi\cdot 220 t) + 0.3\sin(2\pi\cdot 880 t)$，对比相同信号、纯相移（$+0.8, -1.1\ \mathrm{rad}$）与高频包络畸变（改至 `0.12`, `1200 Hz`）在三尺度 `(256/512/1024)` 下的式 (3-1)～(3-2) 损失。

<details><summary>提示</summary>

纯相移下谱收敛几乎归零，对数幅度项受有限窗截断保留微弱基底。

</details>
<details><summary>最终答案</summary>

恒等信号为 `0.0`；纯相移谱收敛 `0.0021`（总损失 `0.3490`）；包络畸变谱收敛升至 `0.4814`（总损失 `1.3313`）。

</details>

<a id="e03-02"></a>

#### E03-02：GAN Hinge 对抗目标与归一化特征匹配损失手算核验

**题目**：设真样本打分 `[1.2, 0.8, 0.5, 1.5]`，弱假样本 `[-0.9, -0.4, -1.3, -0.2]`，强假样本 `[0.8, 0.9, 1.1, 0.7]`；第 1 层真/假特征为 $\begin{bmatrix}1.0 & -2.0\\ 0.5 & 1.5\end{bmatrix}$ 与 $\begin{bmatrix}0.9 & -1.8\\ 0.6 & 1.4\end{bmatrix}$，第 2 层真/假为 $[0.8, 0.2]$ 与 $[0.7, 0.3]$。按式 (3-3)～(3-4) 手算损失。

<details><summary>提示</summary>

特征匹配须先逐层做 $L_1$ 归一化再跨层平均。

</details>
<details><summary>最终答案</summary>

判别器 Hinge `0.55`（真 `0.175` + 假 `0.375`）；生成器 `codec_hinge` 从 `1.70` 降至 `0.15`；归一化特征匹配 `(0.10 + 0.20)/2 = 0.15`。

</details>

<a id="e03-04"></a>

#### E03-04：码本坍缩与 EMA 加死码过期重启机制修复

**题目**：设 $V = 32, D = 4$，160 帧零均值高斯特征（标准差 `0.5`），将 28 个码字偏移 `+6.0`。按式 (3-6)～(3-7) 对比朴素查找与 4 轮 EMA 重启（$\gamma = 0.8, N_{\mathrm{dead}} = 1.5$）。

<details><summary>最终答案</summary>

初始仅 `4/32` 活跃（利用率 `0.125`、困惑度 `3.595`）；经 4 轮累计 33 次重启后利用率回满 `1.0`、困惑度升至 `29.021`。

</details>

<a id="e03-05"></a>

#### E03-05：SimVQ 线性重参数化 $\mathbf{C}_{\mathrm{eff}} = \mathbf{C}\mathbf{W}$ 的全局耦合更新

**题目**：冻结 $\mathbf{C} \in \mathbb{R}^{16 \times 4}$，初始 $\mathbf{W} = \mathbf{I}_4$，按式 (3-8) 在单帧仅命中第 0 号码字时做一步学习率 `0.5` 更新，对比直接 VQ 与 SimVQ 移动的有效码字数。

<details><summary>最终答案</summary>

直接 VQ 仅移动 `1` 个码字；SimVQ 经格拉姆耦合 $\mathbf{C}\mathbf{C}^\top$ 同步移动全部 `16/16` 个码字。

</details>

<a id="e03-06"></a>

#### E03-06：Rotation Trick 正交旋转等价性与反向梯度转角验证

**题目**：按式 (3-9)～(3-10)，取 $\mathbf{z}_e = [2.0, 0, 0]^\top$、$\mathbf{z}_q = [0, 1.5, 0]^\top$、$\mathbf{g} = [1.0, 0, 0]^\top$，求 $\lambda_0$、正交与前向误差及反传梯度。

<details><summary>最终答案</summary>

$\lambda_0 = 0.75$；正交与前向误差均为零（机器精度级）；反传梯度 $\lambda_0\mathbf{R}_0^\top\mathbf{g} = [0.0, -0.75, 0.0]^\top$。

</details>

<a id="e03-07"></a>

#### E03-07：DAC 因子化 $\ell_2$ 归一化 VQ 的球面恒等与尺度不变性

**题目**：24 帧 16 维潜态降维至 8 维并在 32 码字上执行式 (3-13)，核验球面平方距离恒等误差与输入放大 $5\times$ 后的索引一致性。

<details><summary>最终答案</summary>

恒等误差为零（机器精度级）；输入放大 $5\times$ 后 24 帧索引 `100%` 一致。

</details>

<a id="e03-09"></a>

#### E03-09：隐式无查表量化器综合检验（FSQ、LFQ 与 BSQ 误差上界）

**题目**：按式 (3-15)～(3-17) 核验：（1）`[3]^8` 与 `[4]^8` 词表及 NeuCodec `50 Hz` 码率；（2）混合进制往返误差；（3）13 维 BSQ 实测最大误差 vs 理论上界 $2(1-1/\sqrt{13})$；（4）6 维 LFQ 均匀 vs 坍缩熵损失。

<details><summary>最终答案</summary>

词表分别为 `6,561` 与 `65,536`，NeuCodec 码率 `800.0 bps`，往返误差 `0.0`；13 维 BSQ 上界 `1.4453`、实测最大误差 `0.665195`；6 维 LFQ 均匀损失 `-3.6183` 远低于坍缩输入（约 `0`）。

</details>

<a id="e03-10"></a>

#### E03-10：Mimi 注意力前十层感受野、并行 Split-RVQ 与 WavLM 余弦蒸馏

**题目**：按式 (3-18) 核算 Mimi 注意力前 10 层因果 SEANet（对照简化 5 层与 EnCodec 10 层），再按式 (3-19)～(3-20) 检验 64 帧 8 维潜态的并行 Split-RVQ 重构 MSE 与 WavLM 余弦损失。

<details><summary>最终答案</summary>

Mimi 注意力前步幅 `960`（`25 Hz`）、感受野 `4,280` 点（`178.33 ms`），总步幅 `1,920`（`12.5 Hz`）；简化 5 层为 `1,920 / 4,944` 点，EnCodec 10 层为 `320 / 1,438` 点；Split-RVQ 重构 MSE `0.196548`，余弦蒸馏损失 `0.208828`。

</details>

<a id="e03-13"></a>

#### E03-13：转置卷积棋盘混叠与 BigVGAN Snake 周期激活单调性

**题目**：按式 (3-27) 比较 $N_{\mathrm{in}}=8, S=2$ 下 $K=5$ 与 $K=4$ 的内部重叠重数；按式 (3-28) 在 `[-2, 2]` 9 点网格验证 $\alpha=2.0$ 的 Snake 激活单调性。

<details><summary>最终答案</summary>

$K=5, S=2$ 内部重数在 `[2.0, 3.0]` 交替跳变，$K=4, S=2$ 恒为 `[2.0, 2.0]`；Snake 满足 $f_2(0)=0.0$ 且差分严格为正。

</details>

<a id="e03-14"></a>

#### E03-14：两层空洞因果 Conv1D 环形缓存等价性与流式 iSTFT 尾长

**题目**：40 帧 3 通道输入经 $(K_1=3, d_1=1)$ 与 $(K_2=3, d_2=2)$ 两层因果卷积，按式 (3-30) 求缓存帧数并比对分块 `[1,3,5,7,11,13]` 流式与离线误差；按式 (3-29) 求 $N_{\mathrm{fft}}=1024, H=256$ 的 iSTFT 尾长。

<details><summary>最终答案</summary>

两层缓存帧数分别为 `2` 与 `4`，不等长分块流式误差为零（机器精度级）；流式 iSTFT 最小尾长 `768` 点（`48 ms`）。

</details>

<a id="e03-15"></a>

#### E03-15：块边界硬切 vs. 互补 Hann 窗 OLA 交叉淡化压制咔哒声

**题目**：`16 kHz` 下 4 段 `40 ms` 分块 `240 Hz` 正弦波（奇数块相移 `0.75 rad`），按式 (3-31) 用 128 点（`8 ms`）互补 Hann OLA 拼接并比较最大边界差分。

<details><summary>最终答案</summary>

窗和误差 `0.0`；硬切最大边界差分 `0.3435`，经 OLA 降至 `0.0677`（咔哒压制 `5.08×`）。

</details>

<a id="e03-17"></a>

#### E03-17：域外伪影探针——语音码本在音乐与强擦音上的失真跌落

**题目**：用低频前 4 维主导语音拟合 16 码字码本，按式 (3-33) 比较域内语音与高频活跃域外音乐/擦音的量化 SNR。

<details><summary>最终答案</summary>

域内语音 `3.411 dB`，域外骤跌至 `0.372 dB`，净跌落 `3.04 dB`。

</details>

<a id="e03-18"></a>

#### E03-18：全章端到端综合校验

**题目**：运行 `chapter03_experiments --exercise E03-18`，一次性核对 Split-RVQ MSE、6 维 FSQ `[4]^6` 活跃码字数、因果环形缓存误差、互补 OLA 咔哒比与 `12.5 Hz` 首包延迟。

<details><summary>最终答案</summary>

Split-RVQ MSE `0.196548`；FSQ 64 帧自然激活 `63` 个互异码字；因果流式误差为零（机器精度级）；OLA 将咔哒比由硬切 `7.281` 压至 `1.469`；首包延迟锁定 `97.0 ms`。

</details>

<a id="e03-19"></a>

#### E03-19：普通话四声基频轮廓正交多项式刻画与跨说话人半音移调不变性

**题目**：按式 (3-22) 在 40 帧内合成普通话四声轮廓，对比男声 $f_{\mathrm{ref}}=130\ \mathrm{Hz}$ 与女声 $230\ \mathrm{Hz}$ 的正交矩签名、阴平绝对频率及半音重投影偏差。

<details><summary>最终答案</summary>

阴平 $c_0 = +7.0000\ \mathrm{st}$、阳平 $c_1 = +5.5953\ \mathrm{st}$、上声 $c_2 = +16.0000\ \mathrm{st}$、去声 $c_1 = -10.0132\ \mathrm{st}$；男女声阴平分别为 `194.78 Hz` 与 `344.61 Hz`，跨说话人半音偏差 `3.55 × 10⁻¹⁵ st`。

</details>

<a id="e03-20"></a>

#### E03-20：极低码率语义量化声调坍塌 vs. ToneUnit FSQ 与残差基频码本恢复

**题目**：在 120 条含共振峰干扰的四声样本上，按式 (3-23)～(3-24) 对比 4 簇粗语义 K-means（$w_{f_0}=0.05$）、`ToneUnit` $5\times 5\times 5$ FSQ 与叠加 16 码字残差基频 VQ 的 RMSE 与准确率。

<details><summary>最终答案</summary>

粗语义单码本仅留 `2.40%` 基频方差，RMSE `3.5378 st`（`353.8¢`）、准确率 `23.33%`；`ToneUnit` FSQ 与残差 VQ 均将准确率恢复至 `100.0%`，RMSE 依次降至 `1.4773 st`（`147.7¢`）与 `0.4768 st`（`47.7¢`）。

</details>

</details>

> **本章如果只记住 3 件事 & 下一章阅读导航**：
>
> 1. **离散量化的三道防线**：用直通估计（STE）加对称拉扯（式 `3-5`）打通反向传播；靠 EMA 重启、SimVQ 或无字典的 FSQ 格点（式 `3-15`）彻底告别码本坍缩；对普通话等声调语言须单列基频监督防止四声拉平（式 `3-22`）。
> 2. **语义-声学并行解耦与帧率边界**：Mimi 并行 Split-RVQ（式 `3-19`）与 Voxtral 混合 VQ+FSQ（式 `3-14`）避免了语义与声学梯度打架；离线可破 `6.25 Hz` 下探 `1.6～3.1 Hz`，但实时全双工因物理攒帧预算坚守 `12.5 Hz`（`80 ms`）甜点。
> 3. **零咔哒声码器与亚百毫秒首包**：转置卷积满足 $S \mid K$ 消棋盘伪影（式 `3-27`）；严格因果环形缓存（式 `3-30`）配合 16 码本直解 `Code2Wav` 将首包压至 `97 ms`，非因果分块则须用互补 Hann OLA（式 `3-31`）消除接缝爆音。
> - **下一章怎么读（为何第 4 章回接第 2 章，而第 5～6 章全面用本章）**：接下来进入[第 4 章（语音识别、语音翻译与说话人日志）](../chapters/04_asr-translation-speaker.md)——因为“听写转文字”只需要**单向听懂声音、不用把声音再合回去**，工业 ASR 会直接回接**第 2 章**零量化损失的连续梅尔谱与自监督前端；而从[第 5 章（语音合成与发声生成）](../chapters/05_tts-speech-generation.md)与[第 6 章（全模态多流主干架构）](../chapters/06_multistream-omni-architectures.md)开始，模型必须自己“开口说话”，届时本章的离散码本与因果声码器将全面上场。

---
