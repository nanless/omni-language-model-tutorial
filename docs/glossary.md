# 全模态与语音语言模型术语表（Bilingual Technical Glossary）

[English](#english) · [回到课程站导读](../chapters/00_overview.md) · 交互检索版：[中文](../site/glossary.html) / [English](../site_en/glossary.html)

> **收录规模与覆盖范围**：本术语表共收录全书 **151 个**核心专业术语（满足 $\ge 120$ 规范门槛），完整覆盖《全模态与语音语言模型教程》全书九卷主文档与附录（信息截止 `2026-12-25`）。每条术语统一提供**中文规范译名**、**英文规范全称与简称**、**一句话精确定义**以及**全书首次出现/主讲章节**；跨学科数学符号约定与跨仓库张量轴序桥接请同步查阅[附录 A（§A.1–§A.6）](../chapters/64_appendix-symbols-math.md#sec-64-6)。

## 主题分组快速导航

| 词条区间 | 技术板块 | 覆盖章节 | 词条数 |
|---|---|---|---:|
| [`#001–#030`](#group-1) | **一、信号处理、数学底座与听觉前端** | 导引卷、第 1～5 章 | `30` |
| [`#031–#047`](#group-2) | **二、神经音频编解码器、离散化与流式声码器** | 第 17 章 | `17` |
| [`#048–#078`](#group-3) | **三、多流全模态主干、识别翻译、语音合成与音视频生成** | 第 6～16、35～36 章 | `31` |
| [`#079–#092`](#group-4) | **四、数据工程、多模态预训练、偏好优化与音频强化学习** | 第 23～26、29 章 | `14` |
| [`#093–#109`](#group-5) | **五、全双工口语对话与实时语音智能体工程** | 第 3、18～21 章 | `17` |
| [`#110–#124`](#group-6) | **六、流式推理服务、边缘异构量化与评测基准体系** | 第 22、31～34 章 | `15` |
| [`#125–#151`](#group-7) | **七、空间声学、连续扩散、安全水印、具身数字人、临床科学声学与高阶定理** | 第 27～28、35、37 章、附录 A–C 及网站延伸 | `27` |

<a id="az-index"></a>

## 常用英文缩写 A–Z 速查索引

| 英文缩写 | 对应中文规范术语 | 首次出现章节 | 所属分组 |
|---|---|---|---|
| **`AEC/ERLE`** | 声学回声消除与返回损耗增强 | `Ch 3 §3.2 / Ch 18 §18.2` | [跳转分组](#group-5) |
| **`ALM`** | 听觉语言模型 | `Ch 1 §1.1` | [跳转分组](#group-1) |
| **`Audio-VLA`** | 具身听觉-视觉-语言-动作策略 | `Ch 37 §37.4` | [跳转分组](#group-7) |
| **`AudioSAE`** | 音频稀疏自编码器 | `Ch 16 §16.3` | [跳转分组](#group-3) |
| **`BC`** | 非打断倾听回馈词 | `Ch 18 §18.5` | [跳转分组](#group-5) |
| **`Bradley–Terry`** | Bradley–Terry 成对竞技场等级分 | `Ch 31 §31.4 / App C §C.4` | [跳转分组](#group-6) |
| **`BSQ`** | 二值球面量化 | `Ch 17 §17.3` | [跳转分组](#group-2) |
| **`CALM`** | 无离散分词连续自回归音频语言模型 | `Ch 35 §35.3` | [跳转分组](#group-7) |
| **`CF`** | 峰均比（波峰因数） | `Ch 2 §2.1` | [跳转分组](#group-1) |
| **`CFG`** | 无分类器引导 | `Ch 35 §35.2` | [跳转分组](#group-3) |
| **`CIF`** | 连续积分激发机制 | `Ch 4 §4.5 / Ch 6 §6.5` | [跳转分组](#group-1) |
| **`CLAP`** | 对比语言-音频预训练 | `Ch 10 §10.3` | [跳转分组](#group-3) |
| **`CMVN`** | 倒谱均值方差归一化 | `App A §A.6 / App B §B.3` | [跳转分组](#group-1) |
| **`COLA`** | 恒定重叠相加条件 | `Ch 2 §2.3` | [跳转分组](#group-1) |
| **`cpWER`** | 多说话人拼接最小置换词错率 | `Ch 9 §9.2 / Ch 31 §31.3` | [跳转分组](#group-6) |
| **`CTC`** | 连接主义时序分类 | `Ch 6 §6.2` | [跳转分组](#group-3) |
| **`CTMC`** | 连续时间马尔可夫轮次风险模型 | `App C §C.6` | [跳转分组](#group-5) |
| **`DiffRO`** | 可微奖励直通优化 | `Ch 26 §26.5` | [跳转分组](#group-4) |
| **`DiT`** | 自适应层归一化零门控扩散变换器 | `Ch 36 §36.1` | [跳转分组](#group-3) |
| **`DPO`** | 直接偏好优化 | `Ch 24 §24.5` | [跳转分组](#group-4) |
| **`Dual-CFG`** | 双条件无分类器引导 | `Ch 35 §35.2 / Ch 36 §36.1` | [跳转分组](#group-3) |
| **`DuplexPO`** | 关键窗口因子化全双工策略优化 | `Ch 26 §26.4` | [跳转分组](#group-4) |
| **`EOT`** | 语义轮次结束预测 | `Ch 18 §18.4` | [跳转分组](#group-5) |
| **`FAD-inf`** | 无偏渐近弗雷歇音频距离 | `Ch 31 §31.4 / App C §C.4` | [跳转分组](#group-6) |
| **`FOA`** | 一阶全景声（AmbiX 标准） | `Ch 37 §37.2` | [跳转分组](#group-7) |
| **`FSQ`** | 有限标量量化 | `Ch 17 §17.2` | [跳转分组](#group-2) |
| **`G2P`** | 字素到音素转换 | `Ch 17 §17.1 / Ch 35 §35.1` | [跳转分组](#group-3) |
| **`GOP-SF`** | 无强制切分发音优度 | `Ch 35 §35.2` | [跳转分组](#group-3) |
| **`GQA`** | 分组查询注意力 | `Ch 2 §2.6 / Ch 12 §12.5` | [跳转分组](#group-3) |
| **`GRPO`** | 群体相对策略优化 | `Ch 25 §25.3` | [跳转分组](#group-4) |
| **`GSPO`** | 群体序列策略优化 | `Ch 25 §25.3` | [跳转分组](#group-4) |
| **`HFP`** | 蓝牙免提窄带降级陷阱 | `Ch 18 §18.3 / Ch 21 §21.3` | [跳转分组](#group-5) |
| **`ITD/ILD`** | 双耳时间差与双耳声级差 | `Ch 37 §37.2` | [跳转分组](#group-7) |
| **`ITN`** | 逆文本归一化 | `Ch 8 §8.2` | [跳转分组](#group-3) |
| **`JB/PLC`** | 自适应抖动缓冲与丢包隐藏 | `Ch 18 §18.3` | [跳转分组](#group-5) |
| **`KL`** | Kullback–Leibler 散度 | `Ch 2 §2.6 / Ch 25 §25.2` | [跳转分组](#group-1) |
| **`L1–L4`** | 四层商用许可传染门禁 | `Ch 29 §29.1` | [跳转分组](#group-4) |
| **`LFQ`** | 无查表二值量化 | `Ch 17 §17.2` | [跳转分组](#group-2) |
| **`MDLM`** | 吸收态掩码离散扩散音频语言模型 | `Ch 35 §35.4` | [跳转分组](#group-7) |
| **`MER`** | 中英混说语码转换与混合错误率 | `Ch 8 §8.2 / Ch 31 §31.3` | [跳转分组](#group-3) |
| **`MFCC`** | 梅尔频率倒谱系数 | `Ch 2 §2.5` | [跳转分组](#group-1) |
| **`MGRD`** | 模态锚定推理蒸馏 | `Ch 26 §26.2` | [跳转分组](#group-4) |
| **`minDCF`** | 综合检测代价函数与对数似然比代价 | `Ch 28 §28.2` | [跳转分组](#group-7) |
| **`MoE`** | 稀疏混合专家路由 | `Ch 12 §12.4 / Ch 13 §13.2` | [跳转分组](#group-3) |
| **`MoLoRA`** | 模态隔离混合低秩专家 | `Ch 24 §24.2` | [跳转分组](#group-4) |
| **`MPD/MSD`** | 多周期/多尺度判别器 | `Ch 17 §17.2` | [跳转分组](#group-2) |
| **`MR-STFT`** | 多分辨率短时谱损失 | `Ch 17 §17.2` | [跳转分组](#group-2) |
| **`N1–N9`** | 全局符号与张量轴序消歧基准 | `App A §A.1` | [跳转分组](#group-7) |
| **`NOLA`** | 非零重叠相加条件 | `Ch 2 §2.3` | [跳转分组](#group-1) |
| **`OA`** | 增强-识别失配与观测叠加 | `Ch 37 §37.2` | [跳转分组](#group-7) |
| **`OLM`** | 全模态语言模型 | `Ch 1 §1.1` | [跳转分组](#group-1) |
| **`OT-CFM`** | 最优传输条件流匹配 | `Ch 35 §35.2` | [跳转分组](#group-3) |
| **`PAM/ASD`** | 被动声学监测与工业异常声检测 | `Web Ext §3–§4` | [跳转分组](#group-7) |
| **`PCM`** | 脉冲编码调制 | `Ch 2 §2.1` | [跳转分组](#group-1) |
| **`PIT`** | 置换不变训练 | `Ch 9 §9.2` | [跳转分组](#group-3) |
| **`Q-Former`** | 滑动窗口查询变换器 | `Ch 4 §4.5` | [跳转分组](#group-1) |
| **`RAS`** | 重复感知采样抑制 | `Ch 35 §35.1` | [跳转分组](#group-3) |
| **`RNN-T`** | 循环神经网络换能器 | `Ch 6 §6.4` | [跳转分组](#group-3) |
| **`RoPE`** | 旋转位置编码 | `Ch 2 §2.6 / Ch 12 §12.3` | [跳转分组](#group-1) |
| **`RTF`** | 实时率 | `Ch 1 §1.4` | [跳转分组](#group-1) |
| **`RVQ`** | 残差向量量化 | `Ch 17 §17.2` | [跳转分组](#group-2) |
| **`SARSteer`** | 正交安全拒绝投影 | `Ch 16 §16.4` | [跳转分组](#group-3) |
| **`SD`** | 说话人日志 | `Ch 9 §9.2` | [跳转分组](#group-3) |
| **`SDM`** | 口语对话模型 | `Ch 1 §1.1` | [跳转分组](#group-1) |
| **`SELD`** | 空间声源定位与事件检测 | `Ch 37 §37.2` | [跳转分组](#group-7) |
| **`SIM-o / SIM-r`** | 编解码染色相似度偏置（原始参考 vs. 重合成参考） | `Ch 31 §31.2` | [跳转分组](#group-6) |
| **`SimPO`** | 无参考长度归一化偏好优化 | `Ch 24 §24.5` | [跳转分组](#group-4) |
| **`SLM`** | 语音语言模型 | `Ch 1 §1.1` | [跳转分组](#group-1) |
| **`SOT`** | 串行输出训练 | `Ch 9 §9.2` | [跳转分组](#group-3) |
| **`Speech SSL`** | 自监督语音表征学习 | `Ch 5 §5.1` | [跳转分组](#group-1) |
| **`Split-RVQ`** | 分裂残差向量量化 | `Ch 17 §17.3` | [跳转分组](#group-2) |
| **`SQNR`** | 信号量化噪声比 | `Ch 2 §2.1` | [跳转分组](#group-1) |
| **`STE`** | 直通梯度估计器 | `Ch 17 §17.2` | [跳转分组](#group-2) |
| **`STFT`** | 短时傅里叶变换 | `Ch 2 §2.3` | [跳转分组](#group-1) |
| **`TCU/TRP`** | 轮次构造单元与转换相关位置 | `Ch 18 §18.2 / Ch 18 §18.5` | [跳转分组](#group-5) |
| **`TDM`** | 时分复用单流全双工 | `Ch 19 §19.3` | [跳转分组](#group-5) |
| **`TDT`** | 词与时长联合换能器 | `Ch 6 §6.4 / Ch 7 §7.3` | [跳转分组](#group-3) |
| **`TMRoPE`** | 三维时间对齐旋转位置编码 | `Ch 12 §12.3` | [跳转分组](#group-3) |
| **`TOR/BAR`** | 停顿误接管率与回馈恢复率 | `Ch 18 §18.5 / Ch 33 §33.4` | [跳转分组](#group-6) |
| **`TTFA`** | 首音频帧抵达时间 | `Ch 17 §17.4 / Ch 22 §22.1` | [跳转分组](#group-6) |
| **`V2V`** | 端到端语音往返延迟 | `Ch 1 §1.4` | [跳转分组](#group-1) |
| **`VAD`** | 声学语音活动检测 | `Ch 3 §3.4 / Ch 18 §18.4` | [跳转分组](#group-5) |
| **`VAP`** | 语音活动未来投影分布 | `Ch 18 §18.4` | [跳转分组](#group-5) |
| **`VQ-VAE`** | 向量量化变分自编码器 | `Ch 17 §17.2` | [跳转分组](#group-2) |
| **`VRPO`** | 对偶采样方差缩减偏好优化 | `Ch 35 §35.4` | [跳转分组](#group-7) |
| **`VSA`** | 元音空间三角形面积 | `Web Ext §1` | [跳转分组](#group-7) |
| **`WER/CER`** | 词错率 / 字错率 | `Ch 31 §31.3` | [跳转分组](#group-6) |


<a id="group-1"></a>

## 一、信号处理、数学底座与听觉前端（导引卷、第 1～5 章）

| # | 中文规范术语 | 英文规范术语（含简称） | 一句话定义 | 首次出现章节 |
|---:|---|---|---|---|
| `001` | **奈奎斯特采样定理** | Nyquist Sampling Theorem | 采样率须严格大于信号最高频率的两倍（$f_s > 2 f_{\max}$），否则高频分量将混叠折返为低频伪影。 | `Ch 2 §2.1` |
| `002` | **频谱混叠** | Spectral Aliasing | 欠采样导致高于奈奎斯特频率 $f_s/2$ 的频谱周期镜像折叠进基带的不可逆失真现象。 | `Ch 2 §2.1` |
| `003` | **脉冲编码调制** | Pulse-Code Modulation (PCM) | 将连续时间与连续幅值的模拟声波按固定采样率与均匀量化阶梯编码为离散整数序列的数字音频格式。 | `Ch 2 §2.1` |
| `004` | **信号量化噪声比** | Signal-to-Quantization-Noise Ratio (SQNR) | 有效信号功率与均匀量化舍入噪声功率的分贝比值，位深每增加 1 bit 理论提升约 $6.02\ \mathrm{dB}$。 | `Ch 2 §2.1` |
| `005` | **峰均比（波峰因数）** | Crest Factor (CF) | 波形峰值幅度与均方根（RMS）幅度之比，真实口语因停顿与爆破音常比满幅正弦高出 $9\sim 15\ \mathrm{dB}$。 | `Ch 2 §2.1` |
| `006` | **数值稳定 Softmax** | Numerically Stable Softmax | 求指数前先减去最大对数几率 $m = \max_k z_k$ 的等价恒等变换，彻底消除半精度浮点 `exp` 上溢。 | `Ch 2 §2.6` |
| `007` | **Kullback–Leibler 散度** | Kullback–Leibler Divergence (KL) | 衡量近似分布相对目标分布额外编码代价的非对称信息散度，前向重覆盖、反向重峰值集中。 | `Ch 2 §2.6 / Ch 25 §25.2` |
| `008` | **短时傅里叶变换** | Short-Time Fourier Transform (STFT) | 通过滑动加窗将非平稳一维声波映射为复数时频谱矩阵 $X[k,\ell]$ 的线性时频变换。 | `Ch 2 §2.3` |
| `009` | **非零重叠相加条件** | Nonzero Overlap-Add (NOLA) | 加权逆短时傅里叶变换完美重建时域波形的充要分母条件 $\sum_\ell w^2[n - \ell H] > 0$。 | `Ch 2 §2.3` |
| `010` | **恒定重叠相加条件** | Constant Overlap-Add (COLA) | 相邻帧窗函数权重（或平方窗权重）逐点累加恒等于常数的特殊无波纹重叠条件。 | `Ch 2 §2.3` |
| `011` | **对数梅尔频谱图** | Log-Mel Spectrogram | 将功率谱经模拟人耳临界频带的低密高疏三角滤波器组聚合并取对数压缩的经典听觉时频表征。 | `Ch 2 §2.4` |
| `012` | **一维因果空洞卷积** | Causal Dilated 1D Convolution | 仅向过去历史侧填充零点并按空洞率跨步采样的时序卷积算子，兼具严格因果性与大感受野。 | `Ch 2 §2.6` |
| `013` | **缩放点积注意力** | Scaled Dot-Product Attention | 按查询与键的内积除以 $\sqrt{d_k}$ 归一化权重并聚合值向量的序列交互核心算子。 | `Ch 2 §2.6` |
| `014` | **旋转位置编码** | Rotary Position Embedding (RoPE) | 将查询与键按二维复平面坐标对旋转位置角，使注意力内积仅依赖于相对位置偏移的位置编码机制。 | `Ch 2 §2.6 / Ch 12 §12.3` |
| `015` | **听觉语言模型** | Audio Language Model (ALM) | 原生接收并生成包含人类语音、音乐与自然环境声在内的广义音频序列的基础生成模型。 | `Ch 1 §1.1` |
| `016` | **语音语言模型** | Speech Language Model (SLM) | 聚焦于人类口语波形或离散口语表征输入输出的序列理解与生成模型。 | `Ch 1 §1.1` |
| `017` | **口语对话模型** | Spoken Dialogue Model (SDM) | 面向实时双向口语轮次、停顿、插话与副语言线索建模的端到端交互式对话模型。 | `Ch 1 §1.1` |
| `018` | **全模态语言模型** | Omni Language Model (OLM) | 在单一统一主干内原生对齐并实时生成文本、语音、通用音频、图像与视频流的任意到任意模型。 | `Ch 1 §1.1` |
| `019` | **模态速率鸿沟** | Modality Rate Mismatch | 原始波形（上万 Hz）、声学帧（$12.5\sim 100\ \mathrm{Hz}$）与文本（$2\sim 5\ \mathrm{tok/s}$）之间跨越数个数量级的序列密度落差。 | `Ch 1 §1.2` |
| `020` | **实时率** | Real-Time Factor (RTF) | 模型生成或处理一段音频所耗费的物理挂钟时间与该段音频自身物理时长之比（流式按新增帧移时长 $D_{\mathrm{hop}}$ 归一化，服务要求 $\mathrm{RTF} < 1$）。 | `Ch 1 §1.4` |
| `021` | **端到端语音往返延迟** | Voice-to-Voice Latency (V2V) | 从用户说完最后一个音节到听见系统回复首个可感知语音样本之间的端到端物理等待时间。 | `Ch 1 §1.4` |
| `022` | **语音税** | Voice Tax | 同一多模态基座在口语音频输入下的逻辑推理与指令遵循准确率显著低于等价纯文本输入的退化差值。 | `Ch 1 §1.4` |
| `023` | **倒谱均值方差归一化** | Cepstral Mean and Variance Normalization (CMVN) | 沿时间帧对声学特征减去均值并除以标准差以抵消麦克风增益和稳态信道失真的前端标准化操作。 | `App A §A.6 / App B §B.3` |
| `024` | **梅尔频率倒谱系数** | Mel-Frequency Cepstral Coefficients (MFCC) | 对对数梅尔谱施加正交离散余弦变换（DCT-II）去相关后截取低阶包络分量的紧凑声学特征。 | `Ch 2 §2.5` |
| `025` | **频谱增强掩码（频谱增强）** | SpecAugment | 在训练期随机遮蔽对数梅尔谱连续时间帧条带与连续频率通道条带的正则化数据增广方法。 | `Ch 10 §10.1` |
| `026` | **自监督语音表征学习** | Self-Supervised Speech Representation Learning (Speech SSL) | 无需人工转写标签、依靠掩码帧预测或聚类伪标签从海量无标注语音中学习音素与语义结构的预训练范式。 | `Ch 5 §5.1` |
| `027` | **二维卷积下采样前端** | 2D Convolutional Subsampling Front-End | 沿梅尔谱时间轴与频率轴同步跨步卷积降采样，将 $100\ \mathrm{Hz}$ 帧流压缩至 $25\sim 6.25\ \mathrm{Hz}$ 的编码器入口模块。 | `Ch 4 §4.1` |
| `028` | **跨模态投影适配器** | Cross-Modal Audio Adapter / Projector | 通过帧堆叠线性映射、卷积或交叉注意力将声学编码器特征下采样并对齐至语言模型隐空间的桥接层。 | `Ch 4 §4.5` |
| `029` | **连续积分激发机制** | Continuous Integrate-and-Fire (CIF) | 逐帧累加非负信息权重并在累积值跨过阈值 $1.0$ 时触发软对齐声学边界的动态帧压缩机制。 | `Ch 4 §4.5 / Ch 6 §6.5` |
| `030` | **滑动窗口查询变换器** | Window-Level Querying Transformer (Q-Former) | 在固定长度局部声学窗口内利用少量可学习查询向量经交叉注意力提取定长瓶颈表征的适配器。 | `Ch 4 §4.5` |

<a id="group-2"></a>

## 二、神经音频编解码器、离散化与流式声码器（第 17 章）

| # | 中文规范术语 | 英文规范术语（含简称） | 一句话定义 | 首次出现章节 |
|---:|---|---|---|---|
| `031` | **神经音频编解码器** | Neural Audio Codec | 利用编码器-量化器-解码器神经网络在低比特率下将波形压缩为紧凑离散音频 token 并高保真还原的模型。 | `Ch 17 §17.2` |
| `032` | **多分辨率短时谱损失** | Multi-Resolution STFT Loss (MR-STFT) | 联合多个不同窗长与帧移的频谱收敛度与对数幅度误差，兼顾精细谐波与瞬态冲击的波形重建损失。 | `Ch 17 §17.2` |
| `033` | **多周期/多尺度判别器** | Multi-Period & Multi-Scale Discriminator (MPD/MSD) | 分别按不同素数采样周期折叠波形与不同降采样尺度判别真伪，消除声码器周期相位伪影的对抗网络。 | `Ch 17 §17.2` |
| `034` | **向量量化变分自编码器** | Vector-Quantized Variational Autoencoder (VQ-VAE) | 通过最近邻码本查表将连续隐向量映射为离散索引以构建有限音频词表的自编码架构。 | `Ch 17 §17.2` |
| `035` | **直通梯度估计器** | Straight-Through Estimator (STE) | 前向执行不可导最近邻离散取整、反向传播将解码器输入梯度恒等复制回编码器输出的梯度近似算子。 | `Ch 17 §17.2` |
| `036` | **指数滑动平均码本更新** | EMA Codebook Update | 利用落入各码字簇的特征计数与特征和的指数滑动均值直接更新码本质心以稳定离散训练的策略。 | `Ch 17 §17.2` |
| `037` | **码本坍塌与死码重启** | Codebook Collapse & Dead-Code Reset | 码本中大量码字长期零命中致使有效词表熵骤降的退化现象，常通过将闲置码字重置到活跃样本来修复。 | `Ch 17 §17.2` |
| `038` | **残差向量量化** | Residual Vector Quantization (RVQ) | 级联 $Q$ 层码本令第 $q$ 层专门量化前 $q-1$ 层重建残差，以线性码本开销实现指数级组合表征精度的机制。 | `Ch 17 §17.2` |
| `039` | **有限标量量化** | Finite Scalar Quantization (FSQ) | 在低维潜空间逐维有界舍入到固定整数格点、以隐式笛卡尔积消除显式码本查表与坍塌的无码本量化器。 | `Ch 17 §17.2` |
| `040` | **无查表二值量化** | Lookup-Free Quantization (LFQ) | 将潜空间每维独立映射为二值符号 $\{-1, +1\}$ 并辅以熵正则激发全词表利用率的标量积量化方法。 | `Ch 17 §17.2` |
| `041` | **二值球面量化** | Binary Spherical Quantization (BSQ) | 先将特征投影至单位超球面再在归一化超立方体顶点执行二值量化的有界失真隐式量化机制。 | `Ch 17 §17.3` |
| `042` | **分裂残差向量量化** | Split Residual Vector Quantization (Split-RVQ) | 将首层语义蒸馏码本与并行多级声学残差码本在梯度路径上解耦，兼顾语言建模友好度与音质的架构。 | `Ch 17 §17.3` |
| `043` | **语义-声学解耦蒸馏** | Semantic-Acoustic Distillation | 使用 WavLM 等自监督教师约束首层码本聚焦语义内容，释放后续码本编码音色、韵律与环境的训练机制。 | `Ch 17 §17.3` |
| `044` | **极低码率声调基频坍塌** | Ultra-Low-Bitrate Tonal $f_0$ Collapse | 码率过度下探时语义瓶颈抹平基频斜率与拐点，导致汉语等声调语言四声混淆产生词义反转的失真陷阱。 | `Ch 17 §17.2` |
| `045` | **棋盘格上采样伪影** | Checkerboard Upsampling Artifact | 转置卷积核宽不能被步幅整除时因重叠覆盖不均引入周期性高频金属谐波杂音的声码器伪影。 | `Ch 17 §17.4` |
| `046` | **蛇形周期激活函数** | Snake Periodic Activation | 在单调线性趋势上叠加可学习正弦平方项以赋予声码器基频谐波外推归纳偏置的激活函数。 | `Ch 17 §17.4` |
| `047` | **互补重叠相加流式解码** | Complementary Overlap-Add Streaming Decoding | 流式分块声码器在相邻块交叠区施加和为 1 的淡入淡出窗以消除块边界相位跳变咔嗒声的拼接协议。 | `Ch 17 §17.4` |

<a id="group-3"></a>

## 三、多流全模态主干、识别翻译、语音合成与音视频生成（第 6～16、35～36 章）

| # | 中文规范术语 | 英文规范术语（含简称） | 一句话定义 | 首次出现章节 |
|---:|---|---|---|---|
| `048` | **分组查询注意力** | Grouped-Query Attention (GQA) | 令多个查询头共享同一组键值投影头，在保持推理精度的同时成倍削减流式 KV 缓存容量与访存带宽。 | `Ch 2 §2.6 / Ch 12 §12.5` |
| `049` | **多流展平交错模式** | Flattened Multi-Codebook Interleaving | 将每帧 $Q$ 层音频码本展开为单条长度为 $T\cdot Q$ 的一维因果序列，代价是注意力复杂度膨胀 $Q^2$ 倍。 | `Ch 12 §12.1 / Ch 19 §19.4` |
| `050` | **多码本延迟排布模式** | Multi-Stream Delay Pattern | 令第 $q$ 层声学码本相对第 1 层顺延 $q-1$ 个时间步并行输出，在不拉长主干步数的前提下保留层间条件依赖。 | `Ch 12 §12.1 / Ch 19 §19.1` |
| `051` | **层次时间-深度变换器** | RQ-Transformer (Temporal + Depth Transformer) | 用慢速时间主干建模跨帧上下文、再用轻量深度变换器在单帧内自回归展开 $Q$ 层码本的双级架构。 | `Ch 12 §12.1 / Ch 19 §19.1` |
| `052` | **内部独白文本前缀** | Inner Monologue Text Prefix | 在同一时间步先预测对齐的文本 token 再以此为条件生成语义与声学音频 token，锚定长程语义连贯性。 | `Ch 19 §19.1` |
| `053` | **思考者-发声者解耦架构** | Thinker–Talker Decoupled Architecture | 将负责跨模态推理与文本生成的重型主干（Thinker）同负责低延迟流式声学合成的轻量模块（Talker）解耦。 | `Ch 13 §13.2 / Ch 17 §17.1` |
| `054` | **三维时间对齐旋转位置编码** | Time-Aligned Multimodal RoPE (TMRoPE) | 把位置通道拆分为绝对物理时间轴与画面高宽三维并按真实毫秒时钟同步文本、音频与视频的旋转位置编码。 | `Ch 12 §12.3` |
| `055` | **稀疏混合专家路由** | Sparse Mixture-of-Experts (MoE) | 每步仅由门控网络激活 Top-$k$ 个前馈专家子网，以恒定单步激活算力换取数倍模型参数容量的稀疏架构。 | `Ch 12 §12.4 / Ch 13 §13.2` |
| `056` | **门控增量网络混合注意力** | Gated DeltaNet Hybrid Attention | 将线性复杂度状态空间增量更新层与周期性全局注意力层交替堆叠以支撑超长音视频上下文的混合主干。 | `Ch 12 §12.5` |
| `057` | **连接主义时序分类** | Connectionist Temporal Classification (CTC) | 引入空白符 $\varnothing$ 并通过前向动态规划对所有折叠等价单调帧路径边缘化求和的无强制对齐序列损失。 | `Ch 6 §6.2` |
| `058` | **循环神经网络换能器** | Recurrent Neural Network Transducer (RNN-T) | 通过声学编码器、预测网络与二维时间-标签联合网格支持单帧吐出多字的低延迟流式语音识别架构。 | `Ch 6 §6.4` |
| `059` | **词与时长联合换能器** | Token-and-Duration Transducer (TDT) | 在换能器输出端联合预测识别 token 与跨帧跳跃步长，跳过连续空白帧以成倍减少解码步数的加速机制。 | `Ch 6 §6.4 / Ch 7 §7.3` |
| `060` | **逆文本归一化** | Inverse Text Normalization (ITN) | 将口语读音形式的数字、日期、金额与缩略词确定性还原为标准书面符号格式的后处理模块。 | `Ch 8 §8.2` |
| `061` | **中英混说语码转换与混合错误率** | Code-Switching & Mixed Error Rate (MER) | 针对句内多语种交替发言，按汉字单字与英文整词混合切分编辑单元以避免空格切分失真的评测与建模体系。 | `Ch 8 §8.2 / Ch 31 §31.3` |
| `062` | **置换不变训练** | Permutation Invariant Training (PIT) | 对多说话人输出通道的所有排列枚举损失并取最小配对反传梯度，化解鸡尾酒会标签归属歧义的训练准则。 | `Ch 9 §9.2` |
| `063` | **串行输出训练** | Serialized Output Training (SOT) | 将重叠多说话人转写按首次开口时间顺序以特殊分隔符拼接为单条序列供注意力解码器生成的识别范式。 | `Ch 9 §9.2` |
| `064` | **说话人日志** | Speaker Diarization (SD) | 在多人对话录音中自动切分时间区间并聚类标注“谁在什么时间段说话”的时序归属任务。 | `Ch 9 §9.2` |
| `065` | **重复感知采样抑制** | Repetition-Aware Sampling (RAS) | 监测离散语音生成窗口内近期高频重复 token 并动态退避采样，阻断自回归合成死循环卡顿的解码策略。 | `Ch 35 §35.1` |
| `066` | **最优传输条件流匹配** | Optimal-Transport Conditional Flow Matching (OT-CFM) | 构造标准高斯噪声到目标声学特征的直线恒速条件概率路径，令网络直接回归确定性速度向量场的生成框架。 | `Ch 35 §35.2` |
| `067` | **摇摆时间步调度** | Sway Sampling Schedule | 将流匹配推理的均匀积分步向高曲率起音初段非线性加密，在少步欧拉积分下提升合成清晰度的采样调度。 | `Ch 35 §35.2` |
| `068` | **无分类器引导** | Classifier-Free Guidance (CFG) | 推理时将有条件预测沿偏离无条件预测的方向线性外推 $w_{\mathrm{cfg}}$ 倍以强化文本与音色依从性的机制。 | `Ch 35 §35.2` |
| `069` | **零样本音色克隆** | Zero-Shot Voice Cloning | 无需梯度微调，仅凭数秒参考语音提示即可提取或上下文延续说话人音色与韵律合成任意新文本的能力。 | `Ch 35 §35.1` |
| `070` | **字素到音素转换** | Grapheme-to-Phoneme Conversion (G2P) | 结合词法上下文将书面字符消歧映射为精确发音音素与声调序列（如多音字消歧）的前端语言学模块。 | `Ch 17 §17.1 / Ch 35 §35.1` |
| `071` | **无强制切分发音优度** | Segmentation-Free Goodness of Pronunciation (GOP-SF) | 免除脆弱的外部音素边界硬切分，直接在帧级声学后验格点上边缘化评估非母语发音准确度的评分指标。 | `Ch 35 §35.2` |
| `072` | **对比语言-音频预训练** | Contrastive Language-Audio Pretraining (CLAP) | 利用对称批内 InfoNCE 损失将配对音频与文本投影到共享单位超球面的跨模态检索与零样本分类基座。 | `Ch 10 §10.3` |
| `073` | **声学思维链倒置扩展** | Audio Chain-of-Thought Inverted Scaling | 冗长无声学锚定的纯文本推理链反而冲淡早期听觉注意力权重、导致音频问答准确率随链长下降的现象。 | `Ch 15 §15.1` |
| `074` | **音频稀疏自编码器** | Audio Sparse Autoencoder (AudioSAE) | 将混叠的多义隐藏层激活分解为过完备单义稀疏字典特征，用于幻觉诊断与免重训概念钳制的机理工具。 | `Ch 16 §16.3` |
| `075` | **正交安全拒绝投影** | Orthogonal Safety Refusal Steering (SARSteer) | 从拒绝引导向量中投影剔除良性音频任务子空间分量，在不误伤正常语音识别的前提下阻断越狱的干预法。 | `Ch 16 §16.4` |
| `076` | **自适应层归一化零门控扩散变换器** | Diffusion Transformer with AdaLN-Zero (DiT) | 以时间步与条件嵌入回归层归一化缩放偏置并将残差门控初始化为零的大规模连续音频/音视频生成主干。 | `Ch 36 §36.1` |
| `077` | **双条件无分类器引导** | Dual Classifier-Free Guidance (Dual-CFG) | 分别赋予文本语义条件与视频/参考音频同步条件独立引导系数，精细平衡语义遵循度与视听卡点精度的机制。 | `Ch 35 §35.2 / Ch 36 §36.1` |
| `078` | **提示驱动通用声源分离** | Promptable Universal Audio Separation | 支持通过自然语言描述、视频目标掩码或时间锚点提示从复杂混音中任意提取目标声源的通用分离范式。 | `Ch 36 §36.4` |

<a id="group-4"></a>

## 四、数据工程、多模态预训练、偏好优化与音频强化学习（第 23～26、29 章）

| # | 中文规范术语 | 英文规范术语（含简称） | 一句话定义 | 首次出现章节 |
|---:|---|---|---|---|
| `079` | **四层商用许可传染门禁** | Four-Layer Commercial License Gate (L1–L4) | 逐层核查代码、权重、原始音频分片与第四层合规边界（入库审说话人知情同意 `consent_proof`，仓审审第三方依赖 `embedded_deps`），遵循最短板逻辑与拦截污染的合规体系。 | `Ch 29 §29.1` |
| `080` | **声学 MinHash 近似去重与 LSH** | Acoustic MinHash Near-Deduplication & LSH | 提取梅尔指纹近似 Jaccard 相似度并经局部敏感哈希分桶碰撞，在线性时间内剔除百万小时重复音频片段的算法。 | `Ch 23 §23.1` |
| `081` | **零填充变长序列打包** | Zero-Padding Variable-Length Sequence Packing | 将多条不等长音频-文本样本紧凑拼接进定长上下文窗并用块对角因果掩码严格阻断跨样本注意力泄漏的加载层。 | `Ch 23 §23.3` |
| `082` | **温度缩放多域混合采样** | Temperature-Scaled Multi-Domain Mixing | 按各语料域规模的 $1/T_{\mathrm{mix}}$ 次幂重标采样概率，兼顾头部语料吞吐效率与稀缺语种不过拟合的配比法则。 | `Ch 23 §23.2` |
| `083` | **灾难性遗忘与文本回放锚定** | Catastrophic Forgetting & Text Replay Anchoring | 接入声学模态训练时按比例混入高质量纯文本指令与预训练语料（均衡 SFT 取 `15%～30%`，持续预训练或重音频 LoRA 约 `50%`），锁住基座语言推理能力的防退化策略。 | `Ch 23 §23.2 / Ch 24 §24.1` |
| `084` | **模态隔离混合低秩专家** | Modality-Routed Mixture of LoRA Experts (MoLoRA) | 冻结预训练文本主干权重，仅为音频与跨模态通路挂载独立低秩增量旁路以根除梯度冲突的参数高效架构。 | `Ch 24 §24.2` |
| `085` | **直接偏好优化** | Direct Preference Optimization (DPO) | 利用最优策略与奖励函数的闭式映射消去配分函数，直接在胜负成对语音样本上以二元交叉熵对齐偏好的算法。 | `Ch 24 §24.5` |
| `086` | **无参考长度归一化偏好优化** | Simple Preference Optimization (SimPO) | 省去高显存参考模型前向开销，直接以序列长度归一化的平均对数似然加目标间隔构造隐式奖励的对齐方法。 | `Ch 24 §24.5` |
| `087` | **群体相对策略优化** | Group Relative Policy Optimization (GRPO) | 免除独立价值评论家网络，对同一提示并行采样一组轨迹并以组内标准化相对得分作为优势估计的强化学习算法。 | `Ch 25 §25.3` |
| `088` | **群体序列策略优化** | Group Sequence Policy Optimization (GSPO) | 将重要性采样比率与裁剪提升至长度归一化的序列几何均值，滤除稀疏 MoE 逐步专家路由跳变毛刺的强化学习算法。 | `Ch 25 §25.3` |
| `089` | **零方差梯度坍塌** | Zero-Variance Advantage Collapse | 同组采样轨迹在二值奖励下全对或全错导致组内标准差为零、优势与策略梯度整批消失的强化学习退化现象。 | `Ch 25 §25.3` |
| `090` | **可微奖励直通优化** | Differentiable Reward Optimization (DiffRO) | 借助直通 Gumbel-Softmax 将离散音频 token 采样松弛为可微通路，直接反传冻结多任务判别奖励梯度的后训练方法。 | `Ch 26 §26.5` |
| `091` | **模态锚定推理蒸馏** | Modality-Grounded Reasoning Distillation (MGRD) | 强制要求推理链每一步显式引用可验证的局部声学时间戳与听觉证据，抑制纯文本先验幻觉的蒸馏框架。 | `Ch 26 §26.2` |
| `092` | **关键窗口因子化全双工策略优化** | Dynamics-Critical Window Duplex Policy Optimization (DuplexPO) | 仅在打断、接话与回馈等毫秒级关键交互窗口内激活四因子对话动力学强化学习梯度以保护语义智商的对齐法。 | `Ch 26 §26.4` |

<a id="group-5"></a>

## 五、全双工口语对话与实时语音智能体工程（第 3、18～21 章）

| # | 中文规范术语 | 英文规范术语（含简称） | 一句话定义 | 首次出现章节 |
|---:|---|---|---|---|
| `093` | **轮次构造单元与转换相关位置** | Turn-Constructional Unit & Transition-Relevance Place (TCU/TRP) | 会话分析学中构成完整语用意义的最小话语片段及其末尾最自然、低冲突的发言权交接时刻窗口。 | `Ch 18 §18.2 / Ch 18 §18.5` |
| `094` | **全双工五态决策状态机** | Five-State Full-Duplex FSM | 显式刻画空闲、倾听、等待、发言与双讲重叠五种瞬时会话态势及转移护栏的全双工形式化控制模型。 | `Ch 18 §18.4` |
| `095` | **非打断倾听回馈词** | Backchanneling (BC) | 听者在对方连续陈述间隙发出的“嗯、明白”等短促附和声，仅传递积极倾听信号而不争夺主发言权。 | `Ch 18 §18.5` |
| `096` | **声学语音活动检测** | Voice Activity Detection (VAD) | 逐帧实时判别输入音频流中是否包含有效人声并触发端点起止事件的超轻量前端分类器。 | `Ch 3 §3.4 / Ch 18 §18.4` |
| `097` | **语义轮次结束预测** | Semantic End-of-Turn Prediction (EOT) | 综合句法完整度、尾音降调与停顿时长区分句中思考换气与真正提问完毕，避免半路抢话的判别机制。 | `Ch 18 §18.4` |
| `098` | **用户打断与即时退让** | Barge-In & Immediate Yielding | 用户在系统播报中途突然插话时，系统在百毫秒级延迟内立刻清空下行播放缓冲并转入倾听的交互机制。 | `Ch 18 §18.1 / Ch 18 §18.5` |
| `099` | **双通道并行全双工流** | Dual-Channel Parallel Full-Duplex Stream | 在同一固定帧时钟上同步输入用户上行音频流与系统下行音频流，原生支持重叠双讲建模的架构范式。 | `Ch 19 §19.1` |
| `100` | **时分复用单流全双工** | Time-Division Multiplexing Full-Duplex (TDM) | 在单条自回归因果序列内按固定微时间片交替编排用户监听槽与系统发声槽以复用单流主干的全双工方案。 | `Ch 19 §19.3` |
| `101` | **连续时间马尔可夫轮次风险模型** | Continuous-Time Markov Chain Turn-Taking Hazard (CTMC) | 以四状态无穷小生成元速率矩阵解析刻画双人对话沉默、单讲、抢话与稳态驻留分布的随机过程模型。 | `App C §C.6` |
| `102` | **语音活动未来投影分布** | Voice Activity Projection (VAP) | 将未来数秒双人发声活跃度离散化为 $2^8 = 256$ 种组合状态并预测边缘交权与保持概率的前瞻轮次模型。 | `Ch 18 §18.4` |
| `103` | **实时语音智能体** | Real-Time Voice Agent | 将低延迟双工传输、语音理解合成、外部工具状态治理与打断一致性回滚闭环耦合的生产级交互系统。 | `Ch 21 §21.1` |
| `104` | **小脑-大脑解耦双系统智能体** | Cerebellum–Brain Dual-System Voice Agent | 由前端全双工小脑负责百毫秒级即时应答与打断控制、后台推理大脑异步执行慢工具与深度规划的协同架构。 | `Ch 21 §21.1 / Ch 21 §21.2` |
| `105` | **执行代际围栏与任务账本** | Execution-Generation Fencing & TaskLedger | 每次主意图改口递增任务代际号 $g_j$，在投递闸口静默丢弃所有旧代际 $r < g_j$ 迟到异步回包的并发安全机制。 | `Ch 21 §21.3` |
| `106` | **自适应抖动缓冲与丢包隐藏** | Adaptive Jitter Buffer & Packet-Loss Concealment (JB/PLC) | 吸收弱网数据包到达时间波动并在丢包间隙平滑外推波形以防止实时通话卡顿爆音的传输层恢复机制。 | `Ch 18 §18.3` |
| `107` | **蓝牙免提窄带降级陷阱** | Bluetooth Hands-Free Profile Downsampling Trap (HFP) | 蓝牙耳机启用上行麦克风时从高保真 A2DP 自动切换至 `8/16 kHz` 窄带通话编码导致音质骤降的硬件协议限制。 | `Ch 18 §18.3 / Ch 21 §21.3` |
| `108` | **声学回声消除与返回损耗增强** | Acoustic Echo Cancellation & Echo Return Loss Enhancement (AEC/ERLE) | 利用扬声器参考信号自适应滤除麦克风拾取的自发声回声，并以 `ERLE`（dB）度量回声抑制深度的前端处理。 | `Ch 3 §3.2 / Ch 18 §18.2` |
| `109` | **幻影未播上下文精确回滚** | Phantom Unplayed Context Rollback | 发生打断时依据声卡或网关播放确认游标，将服务端已生成但用户耳中尚未播出的文本与音频从历史中裁剪的同步协议。 | `Ch 21 §21.3 / Ch 22 §22.3` |

<a id="group-6"></a>

## 六、流式推理服务、边缘异构量化与评测基准体系（第 22、31～34 章）

| # | 中文规范术语 | 英文规范术语（含简称） | 一句话定义 | 首次出现章节 |
|---:|---|---|---|---|
| `110` | **计算-访存硬件瓶颈分析模型** | Prefill–Decode Hardware Roofline Model | 根据算术强度与硬件峰值算力/显存带宽拐点 $I^*$ 判定推理受限于矩阵算力还是显存带宽的性能边界模型。 | `Ch 22 §22.1` |
| `111` | **首音频帧抵达时间** | Time-to-First-Audio (TTFA) | 从服务端收到请求结束标记到吐出首个可播放音频分片之间的首包响应延迟，直接决定对话开口敏捷度。 | `Ch 17 §17.4 / Ch 22 §22.1` |
| `112` | **分块间抖动延迟** | Inter-Chunk Audio Jitter / Time-Between-Chunks | 流式合成连续音频块之间的生成间隔波动，一旦超过单块物理播放时长即引发客户端缓冲区欠载断音。 | `Ch 22 §22.1` |
| `113` | **解耦服务与流多处理器空间切分** | Disaggregated Serving & SM Spatial Partitioning | 将重 Prefill 的思考主干与高节拍声码模块拆分至独立设备或独立 GPU SM 分区以消除队头阻塞的服务架构。 | `Ch 22 §22.2` |
| `114` | **三子系统异构混合精度量化** | Three-Subsystem Heterogeneous Mixed-Precision Quantization | 依据听觉编码器、语言主干与声码器二阶曲率敏感度差异分配 `FP16 / INT4–8 / W8A16` 异构位宽的压缩策略。 | `Ch 22 §22.4` |
| `115` | **激活异常值平滑量化** | Activation-Weight SmoothQuant Equalization | 按通道几何均值缩放因子将激活尖峰平滑转移至静态权重，实现低损 `W8A8` 整数量化的等价重参数化技术。 | `App C §C.6` |
| `116` | **量化词义盲点** | Quantization Lexical Blindspot | 激进低比特量化下转写词错率（WER）保持平稳，但音高声调、情绪起伏与音色相似度已严重塌缩的评测盲区。 | `Ch 22 §22.4` |
| `117` | **均值流少步蒸馏** | MeanFlow / Consistency Few-Step Distillation | 直接学习时间区间上的平均速度场积分算子，将数十步流匹配 ODE 推理无损折叠为 `1～4` 步的实时加速技术。 | `Ch 22 §22.4 / Ch 35 §35.2` |
| `118` | **注意力沉降锚点与滑窗 KV 淘汰** | Attention Sink & Sliding-Window KV Eviction | 淘汰陈旧中间 KV 缓存时永久保留起始数个沉降锚点并同步重对齐剩余缓存 RoPE 相角的无限流式推理机制。 | `Ch 22 §22.5` |
| `119` | **词错率 / 字错率** | Word Error Rate / Character Error Rate (WER/CER) | 基于动态规划最小编辑距离统计替换、删除与插入操作总数并除以参考序列长度的标准转写误差指标。 | `Ch 31 §31.3` |
| `120` | **多说话人拼接最小置换词错率** | Concatenated Minimum-Permutation WER (cpWER) | 遍历预测说话人与真实说话人的全部一一配对并在最优置换下汇总拼接文本计算编辑距离的多人识别指标。 | `Ch 9 §9.2 / Ch 31 §31.3` |
| `121` | **编解码染色相似度偏置** | Codec Coloration Similarity Bias (SIM-o vs. SIM-r) | 用重合成参考语音（`SIM-r`）代替原始录音（`SIM-o`）评测音色克隆时因共享编解码器伪影导致劣质模型反超的偏置。 | `Ch 31 §31.2` |
| `122` | **无偏渐近弗雷歇音频距离** | Unbiased Asymptotic Fréchet Audio Distance (FAD-inf) | 沿样本量倒数 $1/n \to 0$ 做线性回归外推，消除有限测试集样本协方差迹估计正偏置的生成音质评估指标。 | `Ch 31 §31.4 / App C §C.4` |
| `123` | **停顿误接管率与回馈恢复率** | Pause Take-Over Rate & Backchannel Resumption Rate (TOR/BAR) | 分别量化全双工系统在用户句中换气时误抢话频率（越低越好）及发出附和词后不打断用户的礼仪指标。 | `Ch 18 §18.5 / Ch 33 §33.4` |
| `124` | **Bradley–Terry 成对竞技场等级分** | Bradley–Terry Pairwise Arena Rating | 由盲测成对胜负矩阵经极大似然拟合模型潜在实力对数几率并给出置信区间的众包主观评测统计模型。 | `Ch 31 §31.4 / App C §C.4` |

<a id="group-7"></a>

## 七、空间声学、连续扩散、安全水印、具身数字人、临床科学声学与高阶定理（第 27～28、35、37 章、附录 A–C 及网站延伸）

| # | 中文规范术语 | 英文规范术语（含简称） | 一句话定义 | 首次出现章节 |
|---:|---|---|---|---|
| `125` | **双耳时间差与双耳声级差** | Interaural Time & Level Difference (ITD/ILD) | 声波抵达左右耳的微秒级传播时差（低频主导）与头影遮挡幅度差（高频主导），构成双耳空间定位物理线索。 | `Ch 37 §37.2` |
| `126` | **前后锥混淆** | Cone of Confusion (Front–Back Ambiguity) | 刚性球或双麦克风轴对称几何下前向角 $\theta$ 与后向角 $\pi - \theta$ 产生完全相同双耳时差导致的方位模糊。 | `Ch 37 §37.2` |
| `127` | **一阶全景声（AmbiX 标准）** | First-Order Ambisonics (FOA) | 利用全向声压通道 $W_{\mathrm{FOA}}$ 与三个正交偶极梯度通道 $(Y, Z, X)$ 表征完整三维球谐声场的四通道编码标准。 | `Ch 37 §37.2` |
| `128` | **有功声强向量与声场扩散度** | Active Sound Intensity Vector & Diffuseness | 由全向声压与偶极通道共轭互谱实部导出的三维能量传播方向向量及衡量混响各向同性程度的无量纲比例。 | `Ch 37 §37.2` |
| `129` | **空间声源定位与事件检测** | Sound Event Localization and Detection (SELD) | 在多通道空间音频中同步识别活跃声音事件类别并连续追踪其三维方位角与俯仰角轨迹的空间听觉任务。 | `Ch 37 §37.2` |
| `130` | **增强-识别失配与观测叠加** | SE–ASR Mismatch & Observation Adding (OA) | 针对单通道激进降噪非线性伪影恶化下游识别的问题，按比例线性混回原始带噪语音以恢复识别鲁棒性的桥接技术。 | `Ch 37 §37.2` |
| `131` | **无离散分词连续自回归音频语言模型** | Tokenizer-Free Continuous Latent Audio LM (CALM) | 摒弃离散码本瓶颈，由因果主干直接配合局部流匹配或高斯采样头逐帧自回归生成连续声学潜向量的范式。 | `Ch 35 §35.3` |
| `132` | **吸收态掩码离散扩散音频语言模型** | Absorbing-Mask Discrete Diffusion Audio LM (MDLM) | 从全吸收态 `[MASK]` 序列出发经多步并行置信度去掩码双向生成离散音频 token 的非自回归语言模型。 | `Ch 35 §35.4` |
| `133` | **对偶采样方差缩减偏好优化** | Variance-Reduced Preference Optimization (VRPO) | 在离散扩散偏好对齐中令胜负样本共享掩码时间步并配对对偶均匀随机数 $(u, 1-u)$ 以数量级压缩梯度方差的算法。 | `Ch 35 §35.4` |
| `134` | **音频越狱与声学提示注入** | Audio Jailbreak & Acoustic Prompt Injection | 借助对抗频谱微扰、极端语速腔调或环境背景隐蔽混音绕过文本安全护栏诱导全模态模型违规输出的攻击向量。 | `Ch 27 §27.1` |
| `135` | **综合检测代价函数与对数似然比代价** | Detection Cost Function & Log-Likelihood-Ratio Cost (minDCF) | 结合先验攻击率与误报/漏报商业罚金评估鉴伪系统阈值校准质量的贝叶斯决策与信息论严格评分规则。 | `Ch 28 §28.2` |
| `136` | **局部伪造篡改时间定位** | Partial-Spoof Temporal Forgery Localization | 配合双阈值滞回状态机在真实长录音中帧级与段级精确定位被剪接替换伪造片段起止边界的鉴伪任务。 | `Ch 28 §28.1` |
| `137` | **潜空间内生音频水印** | Codec-Latent / Token-Intrinsic Audio Watermarking | 在声码器潜特征或离散采样分布内原生嵌入抗重压缩、抗裁剪且听觉透明的加密比特溯源签名的防护技术。 | `Ch 28 §28.2` |
| `138` | **说话人声纹匿名化** | Speaker Anonymization | 在完整保留语音语义内容与自然韵律的前提下不可逆抹除并替换原始说话人生物声纹身份特征的隐私保护技术。 | `Ch 28 §28.2` |
| `139` | **视听唇音同步偏移窗口** | Audio-Visual Lip-Sync Asynchrony Window | 人类视听感知对画面口型与语音包络时间错位的不对称容忍区间（音频超前严于音频滞后）及同步判别准则。 | `Ch 37 §37.3` |
| `140` | **流式音频驱动数字人** | Streaming Audio-Driven Talking Avatar | 在百毫秒因果前瞻预算内由实时语音流同步驱动三维高斯或扩散人脸口型、头部姿态与倾听微表情的生成系统。 | `Ch 37 §37.3` |
| `141` | **多时钟漂移重采样同步** | Multi-Clock Drift Compensation & Resampling | 消除声卡晶振、摄像头帧钟与网络包时钟微小频偏长期累积失步的自适应滑窗相位锁相与分数阶重采样机制。 | `Ch 2 §2.2 / Ch 37 §37.3` |
| `142` | **语音驱动图形界面与代码智能体** | Voice-Driven GUI & Software Engineering Agent | 将口语指代与屏幕视觉接地、浏览器 DOM 树或终端工具闭环结合并配备高危写操作语音确认闸门的智能体。 | `Ch 37 §37.4` |
| `143` | **具身听觉-视觉-语言-动作策略** | Embodied Audio-Vision-Language-Action Policy (Audio-VLA) | 融合接触碰撞声、摩擦纹理声与视觉观测以弥补遮挡盲区并指导机器人精细力控操作的具身多模态模型。 | `Ch 37 §37.4` |
| `144` | **元音空间三角形面积** | Vowel Space Area (VSA) | 由极限角元音 `/a/, /i/, /u/` 在第一、第二共振峰 $(F_1, F_2)$ 平面围成的三角形面积，定量表征构音障碍清晰度塌缩。 | `Web Ext §1` |
| `145` | **临床声学设备混杂捷径** | Clinical Acoustic Hardware Confounding Shortcut | 医疗声学模型误将诊室麦克风频响或病房底噪当作疾病生物标志物而在跨院外部验证时彻底失效的统计陷阱。 | `Ch 31 §31.4 / Web Ext §1` |
| `146` | **皮层脑机语音神经假体** | Intracortical / ECoG Speech Neuroprosthesis | 实时解码运动皮层微电极阵列或皮层脑电神经脉冲以高语速恢复失语患者音素文本及个性化合成语音的脑机系统。 | `Web Ext §2` |
| `147` | **被动声学监测与工业异常声检测** | Passive Acoustic Monitoring & Anomalous Sound Detection (PAM/ASD) | 利用自监督声学基础模型在野外生态录音与工业旋转机械工况噪声中开展零样本物种普查与早期故障预警。 | `Web Ext §3–§4` |
| `148` | **全局符号与张量轴序消歧基准** | Global Notation & Tensor Axis Bridge (N1–N9) | 严格隔离采样点、STFT 帧、token 步与连续流匹配时间并对齐跨开源仓库张量内存轴序的全书符号契约。 | `App A §A.1` |
| `149` | **值班线上故障症状分诊卡** | On-Call Production Symptom Triage Playbook | 从首音超时、相位爆音、声调反转或打断串台等线上表象逆向锁定最小数学根因与修复开关的排障指南。 | `App B §B.3` |
| `150` | **Pollaczek–Khinchine 排队尾延迟定律** | Pollaczek–Khinchine M/G/1 Queueing Waiting Law | 揭示流式推理排队等待与服务耗时方差线性正相关、证明消除内核抖动可直接砍半排队延迟的排队论定理。 | `App C §C.6` |
| `151` | **海森迹拉格朗日最优位宽分配律** | Hessian-Trace KKT Optimal Bit-Allocation Law | 证明最小化二阶扰动损失下各子系统最优量化位宽差与海森曲率迹灵敏度对数成正比的混合精度分配定理。 | `App C §C.6` |

## English

This bilingual glossary catalogs **151 core technical terms** across all nine volumes (44 chapters and appendices) of *Omni & Speech Language Model Tutorial* (cutoff `2026-12-25`). Chinese rows use `` `001`–`151` `` above; English rows below use `` `#001`–`#151` `` so cross-references distinguish the two tables unambiguously.

Jump to the [English A–Z acronym index](#en-az-index) (or the [Chinese A–Z index](#az-index)) or browse the seven English thematic groups: [Group 1](#en-group-1) (`#001–#030`, Vol.0 & Ch 1–5), [Group 2](#en-group-2) (`#031–#047`, Ch 17), [Group 3](#en-group-3) (`#048–#078`, Ch 6–16, 35–36), [Group 4](#en-group-4) (`#079–#092`, Ch 23–26, 29), [Group 5](#en-group-5) (`#093–#109`, Ch 3, 18–21), [Group 6](#en-group-6) (`#110–#124`, Ch 22, 31–34), and [Group 7](#en-group-7) (`#125–#151`, Ch 27–28, 35, 37, App A–C & Web Ext.).

For plain-language intuition cards, the nine global notation disambiguation rules (`N1–N9`), and cross-repository tensor axis conversion tables, see [Appendix A (§A.1–§A.6)](../chapters_en/38_appendix-symbols-math.md#sec-38-6).

<a id="en-az-index"></a>

### English Acronym A–Z Quick Index

| Acronym | Canonical English Term (`#ID`) | Canonical Ch. | Thematic Group |
|---|---|---|---|
| **`AEC/ERLE`** | Acoustic Echo Cancellation & Echo Return Loss Enhancement (`#108`) | `Ch 3 §3.2 / Ch 18 §18.2` | [Group 5](#en-group-5) |
| **`ALM`** | Audio Language Model (`#015`) | `Ch 1 §1.1` | [Group 1](#en-group-1) |
| **`Audio-VLA`** | Embodied Audio-Vision-Language-Action Policy (`#143`) | `Ch 37 §37.4` | [Group 7](#en-group-7) |
| **`AudioSAE`** | Audio Sparse Autoencoder (`#074`) | `Ch 16 §16.3` | [Group 3](#en-group-3) |
| **`BC`** | Backchanneling (`#095`) | `Ch 18 §18.5` | [Group 5](#en-group-5) |
| **`Bradley–Terry`** | Bradley–Terry Pairwise Arena Rating (`#124`) | `Ch 31 §31.4 / App C §C.4` | [Group 6](#en-group-6) |
| **`BSQ`** | Binary Spherical Quantization (`#041`) | `Ch 17 §17.3` | [Group 2](#en-group-2) |
| **`CALM`** | Tokenizer-Free Continuous Latent Audio LM (`#131`) | `Ch 35 §35.3` | [Group 7](#en-group-7) |
| **`CF`** | Crest Factor (`#005`) | `Ch 2 §2.1` | [Group 1](#en-group-1) |
| **`CFG`** | Classifier-Free Guidance (`#068`) | `Ch 35 §35.2` | [Group 3](#en-group-3) |
| **`CIF`** | Continuous Integrate-and-Fire (`#029`) | `Ch 4 §4.5 / Ch 6 §6.5` | [Group 1](#en-group-1) |
| **`CLAP`** | Contrastive Language-Audio Pretraining (`#072`) | `Ch 10 §10.3` | [Group 3](#en-group-3) |
| **`CMVN`** | Cepstral Mean and Variance Normalization (`#023`) | `App A §A.6 / App B §B.3` | [Group 1](#en-group-1) |
| **`COLA`** | Constant Overlap-Add (`#010`) | `Ch 2 §2.3` | [Group 1](#en-group-1) |
| **`cpWER`** | Concatenated Minimum-Permutation WER (`#120`) | `Ch 9 §9.2 / Ch 31 §31.3` | [Group 6](#en-group-6) |
| **`CTC`** | Connectionist Temporal Classification (`#057`) | `Ch 6 §6.2` | [Group 3](#en-group-3) |
| **`CTMC`** | Continuous-Time Markov Chain Turn-Taking Hazard (`#101`) | `App C §C.6` | [Group 5](#en-group-5) |
| **`DiffRO`** | Differentiable Reward Optimization (`#090`) | `Ch 26 §26.5` | [Group 4](#en-group-4) |
| **`DiT`** | Diffusion Transformer with AdaLN-Zero (`#076`) | `Ch 36 §36.1` | [Group 3](#en-group-3) |
| **`DPO`** | Direct Preference Optimization (`#085`) | `Ch 24 §24.5` | [Group 4](#en-group-4) |
| **`Dual-CFG`** | Dual Classifier-Free Guidance (`#077`) | `Ch 35 §35.2 / Ch 36 §36.1` | [Group 3](#en-group-3) |
| **`DuplexPO`** | Dynamics-Critical Window Duplex Policy Optimization (`#092`) | `Ch 26 §26.4` | [Group 4](#en-group-4) |
| **`EOT`** | Semantic End-of-Turn Prediction (`#097`) | `Ch 18 §18.4` | [Group 5](#en-group-5) |
| **`FAD-inf`** | Unbiased Asymptotic Fréchet Audio Distance (`#122`) | `Ch 31 §31.4 / App C §C.4` | [Group 6](#en-group-6) |
| **`FOA`** | First-Order Ambisonics (`#127`) | `Ch 37 §37.2` | [Group 7](#en-group-7) |
| **`FSQ`** | Finite Scalar Quantization (`#039`) | `Ch 17 §17.2` | [Group 2](#en-group-2) |
| **`G2P`** | Grapheme-to-Phoneme Conversion (`#070`) | `Ch 17 §17.1 / Ch 35 §35.1` | [Group 3](#en-group-3) |
| **`GOP-SF`** | Segmentation-Free Goodness of Pronunciation (`#071`) | `Ch 35 §35.2` | [Group 3](#en-group-3) |
| **`GQA`** | Grouped-Query Attention (`#048`) | `Ch 2 §2.6 / Ch 12 §12.5` | [Group 3](#en-group-3) |
| **`GRPO`** | Group Relative Policy Optimization (`#087`) | `Ch 25 §25.3` | [Group 4](#en-group-4) |
| **`GSPO`** | Group Sequence Policy Optimization (`#088`) | `Ch 25 §25.3` | [Group 4](#en-group-4) |
| **`HFP`** | Bluetooth Hands-Free Profile Downsampling Trap (`#107`) | `Ch 18 §18.3 / Ch 21 §21.3` | [Group 5](#en-group-5) |
| **`ITD/ILD`** | Interaural Time & Level Difference (`#125`) | `Ch 37 §37.2` | [Group 7](#en-group-7) |
| **`ITN`** | Inverse Text Normalization (`#060`) | `Ch 8 §8.2` | [Group 3](#en-group-3) |
| **`JB/PLC`** | Adaptive Jitter Buffer & Packet-Loss Concealment (`#106`) | `Ch 18 §18.3` | [Group 5](#en-group-5) |
| **`KL`** | Kullback–Leibler Divergence (`#007`) | `Ch 2 §2.6 / Ch 25 §25.2` | [Group 1](#en-group-1) |
| **`L1–L4`** | Four-Layer Commercial License Gate (`#079`) | `Ch 29 §29.1` | [Group 4](#en-group-4) |
| **`LFQ`** | Lookup-Free Quantization (`#040`) | `Ch 17 §17.2` | [Group 2](#en-group-2) |
| **`MDLM`** | Absorbing-Mask Discrete Diffusion Audio LM (`#132`) | `Ch 35 §35.4` | [Group 7](#en-group-7) |
| **`MER`** | Code-Switching & Mixed Error Rate (`#061`) | `Ch 8 §8.2 / Ch 31 §31.3` | [Group 3](#en-group-3) |
| **`MFCC`** | Mel-Frequency Cepstral Coefficients (`#024`) | `Ch 2 §2.5` | [Group 1](#en-group-1) |
| **`MGRD`** | Modality-Grounded Reasoning Distillation (`#091`) | `Ch 26 §26.2` | [Group 4](#en-group-4) |
| **`minDCF`** | Detection Cost Function & Log-Likelihood-Ratio Cost (`#135`) | `Ch 28 §28.2` | [Group 7](#en-group-7) |
| **`MoE`** | Sparse Mixture-of-Experts (`#055`) | `Ch 12 §12.4 / Ch 13 §13.2` | [Group 3](#en-group-3) |
| **`MoLoRA`** | Modality-Routed Mixture of LoRA Experts (`#084`) | `Ch 24 §24.2` | [Group 4](#en-group-4) |
| **`MPD/MSD`** | Multi-Period & Multi-Scale Discriminator (`#033`) | `Ch 17 §17.2` | [Group 2](#en-group-2) |
| **`MR-STFT`** | Multi-Resolution STFT Loss (`#032`) | `Ch 17 §17.2` | [Group 2](#en-group-2) |
| **`N1–N9`** | Global Notation & Tensor Axis Bridge (`#148`) | `App A §A.1` | [Group 7](#en-group-7) |
| **`NOLA`** | Nonzero Overlap-Add (`#009`) | `Ch 2 §2.3` | [Group 1](#en-group-1) |
| **`OA`** | SE–ASR Mismatch & Observation Adding (`#130`) | `Ch 37 §37.2` | [Group 7](#en-group-7) |
| **`OLM`** | Omni Language Model (`#018`) | `Ch 1 §1.1` | [Group 1](#en-group-1) |
| **`OT-CFM`** | Optimal-Transport Conditional Flow Matching (`#066`) | `Ch 35 §35.2` | [Group 3](#en-group-3) |
| **`PAM/ASD`** | Passive Acoustic Monitoring & Anomalous Sound Detection (`#147`) | `Web Ext §3–§4` | [Group 7](#en-group-7) |
| **`PCM`** | Pulse-Code Modulation (`#003`) | `Ch 2 §2.1` | [Group 1](#en-group-1) |
| **`PIT`** | Permutation Invariant Training (`#062`) | `Ch 9 §9.2` | [Group 3](#en-group-3) |
| **`Q-Former`** | Window-Level Querying Transformer (`#030`) | `Ch 4 §4.5` | [Group 1](#en-group-1) |
| **`RAS`** | Repetition-Aware Sampling (`#065`) | `Ch 35 §35.1` | [Group 3](#en-group-3) |
| **`RNN-T`** | Recurrent Neural Network Transducer (`#058`) | `Ch 6 §6.4` | [Group 3](#en-group-3) |
| **`RoPE`** | Rotary Position Embedding (`#014`) | `Ch 2 §2.6 / Ch 12 §12.3` | [Group 1](#en-group-1) |
| **`RTF`** | Real-Time Factor (`#020`) | `Ch 1 §1.4` | [Group 1](#en-group-1) |
| **`RVQ`** | Residual Vector Quantization (`#038`) | `Ch 17 §17.2` | [Group 2](#en-group-2) |
| **`SARSteer`** | Orthogonal Safety Refusal Steering (`#075`) | `Ch 16 §16.4` | [Group 3](#en-group-3) |
| **`SD`** | Speaker Diarization (`#064`) | `Ch 9 §9.2` | [Group 3](#en-group-3) |
| **`SDM`** | Spoken Dialogue Model (`#017`) | `Ch 1 §1.1` | [Group 1](#en-group-1) |
| **`SELD`** | Sound Event Localization and Detection (`#129`) | `Ch 37 §37.2` | [Group 7](#en-group-7) |
| **`SIM-o / SIM-r`** | Codec Coloration Similarity Bias (`#121`) | `Ch 31 §31.2` | [Group 6](#en-group-6) |
| **`SimPO`** | Simple Preference Optimization (`#086`) | `Ch 24 §24.5` | [Group 4](#en-group-4) |
| **`SLM`** | Speech Language Model (`#016`) | `Ch 1 §1.1` | [Group 1](#en-group-1) |
| **`SOT`** | Serialized Output Training (`#063`) | `Ch 9 §9.2` | [Group 3](#en-group-3) |
| **`Speech SSL`** | Self-Supervised Speech Representation Learning (`#026`) | `Ch 5 §5.1` | [Group 1](#en-group-1) |
| **`Split-RVQ`** | Split Residual Vector Quantization (`#042`) | `Ch 17 §17.3` | [Group 2](#en-group-2) |
| **`SQNR`** | Signal-to-Quantization-Noise Ratio (`#004`) | `Ch 2 §2.1` | [Group 1](#en-group-1) |
| **`STE`** | Straight-Through Estimator (`#035`) | `Ch 17 §17.2` | [Group 2](#en-group-2) |
| **`STFT`** | Short-Time Fourier Transform (`#008`) | `Ch 2 §2.3` | [Group 1](#en-group-1) |
| **`TCU/TRP`** | Turn-Constructional Unit & Transition-Relevance Place (`#093`) | `Ch 18 §18.2 / Ch 18 §18.5` | [Group 5](#en-group-5) |
| **`TDM`** | Time-Division Multiplexing Full-Duplex (`#100`) | `Ch 19 §19.3` | [Group 5](#en-group-5) |
| **`TDT`** | Token-and-Duration Transducer (`#059`) | `Ch 6 §6.4 / Ch 7 §7.3` | [Group 3](#en-group-3) |
| **`TMRoPE`** | Time-Aligned Multimodal RoPE (`#054`) | `Ch 12 §12.3` | [Group 3](#en-group-3) |
| **`TOR/BAR`** | Pause Take-Over Rate & Backchannel Resumption Rate (`#123`) | `Ch 18 §18.5 / Ch 33 §33.4` | [Group 6](#en-group-6) |
| **`TTFA`** | Time-to-First-Audio (`#111`) | `Ch 17 §17.4 / Ch 22 §22.1` | [Group 6](#en-group-6) |
| **`V2V`** | Voice-to-Voice Latency (`#021`) | `Ch 1 §1.4` | [Group 1](#en-group-1) |
| **`VAD`** | Voice Activity Detection (`#096`) | `Ch 3 §3.4 / Ch 18 §18.4` | [Group 5](#en-group-5) |
| **`VAP`** | Voice Activity Projection (`#102`) | `Ch 18 §18.4` | [Group 5](#en-group-5) |
| **`VQ-VAE`** | Vector-Quantized Variational Autoencoder (`#034`) | `Ch 17 §17.2` | [Group 2](#en-group-2) |
| **`VRPO`** | Variance-Reduced Preference Optimization (`#133`) | `Ch 35 §35.4` | [Group 7](#en-group-7) |
| **`VSA`** | Vowel Space Area (`#144`) | `Web Ext §1` | [Group 7](#en-group-7) |
| **`WER/CER`** | Word Error Rate / Character Error Rate (`#119`) | `Ch 31 §31.3` | [Group 6](#en-group-6) |

<a id="en-group-1"></a>

### 1. Signal Processing, Math Foundations and Acoustic Front-Ends (Vol.0 and Chapters 1–5)

| # | English Term (Abbrev.) | One-Sentence Definition & Pitfall | Canonical Ch. |
|---:|---|---|---|
| `#001` | **Nyquist Sampling Theorem** | Requires sampling rate $f_s > 2 f_{\max}$ strictly above twice the highest signal frequency; otherwise high-frequency energy folds irreversibly into false low-frequency aliases. | `Ch 2 §2.1` |
| `#002` | **Spectral Aliasing** | Irreversible distortion where undersampled frequencies above the Nyquist limit $f_s/2$ mirror periodically back into the baseband and masquerade as lower tones. | `Ch 2 §2.1` |
| `#003` | **Pulse-Code Modulation (PCM)** | Digital audio format that samples a continuous waveform at a fixed rate and uniformly quantizes each amplitude into discrete integer levels. | `Ch 2 §2.1` |
| `#004` | **Signal-to-Quantization-Noise Ratio (SQNR)** | Ratio in dB of signal power to uniform rounding-noise power, gaining roughly $6.02\ \mathrm{dB}$ per additional bit of PCM precision (`16-bit` reaches `~98.09 dB`). | `Ch 2 §2.1` |
| `#005` | **Crest Factor (CF)** | Ratio of peak waveform amplitude to RMS amplitude; natural speech with pauses and plosives typically exceeds a full-scale sine wave by $9\text{–}15\ \mathrm{dB}$. | `Ch 2 §2.1` |
| `#006` | **Numerically Stable Softmax** | Exact identity subtracting $m = \max_k z_k$ from logits before exponentiation, eliminating half-precision floating-point `exp` overflow without altering probabilities. | `Ch 2 §2.6` |
| `#007` | **Kullback–Leibler Divergence (KL)** | Asymmetric information divergence measuring extra coding cost of an approximation relative to a target distribution; forward KL is mass-covering while reverse KL is mode-seeking. | `Ch 2 §2.6 / Ch 25 §25.2` |
| `#008` | **Short-Time Fourier Transform (STFT)** | Linear time–frequency transform applying a sliding analysis window to map a non-stationary 1D waveform into complex spectral matrix $X[k,\ell]$. | `Ch 2 §2.3` |
| `#009` | **Nonzero Overlap-Add (NOLA)** | Necessary and sufficient denominator condition $\sum_\ell w^2[n - \ell H] > 0$ ensuring weighted inverse STFT can reconstruct the time-domain waveform everywhere. | `Ch 2 §2.3` |
| `#010` | **Constant Overlap-Add (COLA)** | Special overlap condition where shifted analysis/synthesis window weights (or squared weights) sum to a flat constant, guaranteeing ripple-free reconstruction. | `Ch 2 §2.3` |
| `#011` | **Log-Mel Spectrogram** | Classic auditory time–frequency representation aggregating power spectra through a triangular Mel filterbank (fine at lows, coarse at highs) followed by logarithmic compression. | `Ch 2 §2.4` |
| `#012` | **Causal Dilated 1D Convolution** | Sequence convolution that left-pads only past samples and skips inputs by a dilation factor, combining strict streaming causality with a wide receptive field. | `Ch 2 §2.6` |
| `#013` | **Scaled Dot-Product Attention** | Core sequence-mixing operator normalizing query–key inner products by $1/\sqrt{d_k}$ before aggregating value vectors; omitting the scale saturates softmax gradients. | `Ch 2 §2.6` |
| `#014` | **Rotary Position Embedding (RoPE)** | Rotates paired query and key dimensions in the 2D complex plane by position-dependent angles so attention dot products depend solely on relative offset. | `Ch 2 §2.6 / Ch 12 §12.3` |
| `#015` | **Audio Language Model (ALM)** | Foundation generative model that natively ingests and outputs general audio sequences encompassing speech, music, and environmental sound events. | `Ch 1 §1.1` |
| `#016` | **Speech Language Model (SLM)** | Sequence understanding and generation model focused specifically on human speech waveforms or discrete spoken representations. | `Ch 1 §1.1` |
| `#017` | **Spoken Dialogue Model (SDM)** | Interactive end-to-end conversational model tailored for live bidirectional turn-taking, pauses, barge-ins, and paralinguistic cues. | `Ch 1 §1.1` |
| `#018` | **Omni Language Model (OLM)** | Any-to-any foundation model aligning and generating text, speech, general audio, images, and video streams inside a single unified backbone. | `Ch 1 §1.1` |
| `#019` | **Modality Rate Mismatch** | Multi-order-of-magnitude sequence density gap separating raw waveforms (tens of kHz), acoustic frames ($12.5\text{–}100\ \mathrm{Hz}$), and text ($2\text{–}5\ \mathrm{tok/s}$). | `Ch 1 §1.2` |
| `#020` | **Real-Time Factor (RTF)** | Wall-clock compute time divided by audio duration (normalized strictly by new hop duration $D_{\mathrm{hop}}$ in streaming mode); real-time serving requires $\mathrm{RTF} < 1$. | `Ch 1 §1.4` |
| `#021` | **Voice-to-Voice Latency (V2V)** | End-to-end physical wait time from the user's final syllable to the first audible sample of the system's spoken reply (`<500 ms` natural target). | `Ch 1 §1.4` |
| `#022` | **Voice Tax** | Accuracy drop in reasoning or instruction following when the same multimodal backbone processes spoken audio rather than equivalent clean text. | `Ch 1 §1.4` |
| `#023` | **Cepstral Mean and Variance Normalization (CMVN)** | Per-utterance or streaming z-normalization across time frames that subtracts mean and divides by std to cancel microphone gain and steady channel tilt. | `App A §A.6 / App B §B.3` |
| `#024` | **Mel-Frequency Cepstral Coefficients (MFCC)** | Compact acoustic features formed by applying an orthogonal DCT-II transform to Log-Mel energies and keeping the low-order spectral envelope coefficients. | `Ch 2 §2.5` |
| `#025` | **SpecAugment** | Training-time regularization that randomly masks contiguous time-frame bands and frequency-channel bands on the Log-Mel spectrogram. | `Ch 10 §10.1` |
| `#026` | **Self-Supervised Speech Representation Learning (Speech SSL)** | Pre-training paradigm (e.g., HuBERT, WavLM) learning phonetic and semantic structure from unlabeled speech via masked frame prediction or pseudo-label clustering. | `Ch 5 §5.1` |
| `#027` | **2D Convolutional Subsampling Front-End** | Encoder entry block applying strided 2D convolutions across Mel time and frequency axes to compress $100\ \mathrm{Hz}$ frames down to $25\text{–}6.25\ \mathrm{Hz}$. | `Ch 4 §4.1` |
| `#028` | **Cross-Modal Audio Adapter / Projector** | Bridge module using frame-stacking linear layers, convolutions, or cross-attention to downsample acoustic encoder features into the LLM embedding space. | `Ch 4 §4.5` |
| `#029` | **Continuous Integrate-and-Fire (CIF)** | Dynamic frame-compression mechanism that accumulates nonnegative frame weights until crossing threshold $1.0$, emitting soft-aligned acoustic token boundaries. | `Ch 4 §4.5 / Ch 6 §6.5` |
| `#030` | **Window-Level Querying Transformer (Q-Former)** | Adapter that applies cross-attention with a few learnable query vectors inside fixed local audio windows to emit compact fixed-size bottleneck tokens. | `Ch 4 §4.5` |

<a id="en-group-2"></a>

### 2. Neural Audio Codecs, Discrete Quantizers and Streaming Vocoders (Chapter 17)

| # | English Term (Abbrev.) | One-Sentence Definition & Pitfall | Canonical Ch. |
|---:|---|---|---|
| `#031` | **Neural Audio Codec** | Encoder–quantizer–decoder neural network compressing waveforms into low-bitrate discrete audio tokens while reconstructing high-fidelity audio. | `Ch 17 §17.2` |
| `#032` | **Multi-Resolution STFT Loss (MR-STFT)** | Waveform reconstruction loss combining spectral convergence and log-magnitude errors across multiple window and hop sizes to balance harmonics and transients. | `Ch 17 §17.2` |
| `#033` | **Multi-Period & Multi-Scale Discriminator (MPD/MSD)** | Adversarial discriminators folding waveforms by prime periods and downsampling across scales to eliminate periodic phase artifacts in neural vocoders. | `Ch 17 §17.2` |
| `#034` | **Vector-Quantized Variational Autoencoder (VQ-VAE)** | Autoencoder mapping continuous latent vectors to discrete indices in a finite codebook via nearest-neighbor lookup to construct an audio vocabulary. | `Ch 17 §17.2` |
| `#035` | **Straight-Through Estimator (STE)** | Gradient approximation running non-differentiable nearest-neighbor rounding in the forward pass while copying decoder input gradients directly back to the encoder. | `Ch 17 §17.2` |
| `#036` | **EMA Codebook Update** | Training update replacing raw codebook gradients with exponential moving averages of assigned vector counts and sums to stabilize discrete latent learning. | `Ch 17 §17.2` |
| `#037` | **Codebook Collapse & Dead-Code Reset** | Degeneration where most codebook entries go unused and effective vocabulary entropy collapses, mitigated by re-seeding idle entries near active batch samples. | `Ch 17 §17.2` |
| `#038` | **Residual Vector Quantization (RVQ)** | Cascaded $Q$-stage quantizer where stage $q$ encodes the residual error left by stages $1\dots q-1$, achieving exponential capacity at linear codebook cost. | `Ch 17 §17.2` |
| `#039` | **Finite Scalar Quantization (FSQ)** | Codebook-free quantizer bounding and rounding each low-dimensional latent coordinate onto fixed integer levels, eliminating lookup tables and codebook collapse. | `Ch 17 §17.2` |
| `#040` | **Lookup-Free Quantization (LFQ)** | Scalar-product quantizer projecting each dimension independently onto binary signs $\{-1, +1\}$ with entropy regularization to drive full implicit vocabulary usage. | `Ch 17 §17.2` |
| `#041` | **Binary Spherical Quantization (BSQ)** | Implicit bounded-distortion quantizer projecting features onto the unit hypersphere before applying binary quantization at normalized hypercube vertices. | `Ch 17 §17.3` |
| `#042` | **Split Residual Vector Quantization (Split-RVQ)** | Architecture separating the first semantic-distillation codebook from parallel acoustic residual codebooks along distinct gradient paths (e.g., Mimi). | `Ch 17 §17.3` |
| `#043` | **Semantic-Acoustic Distillation** | Training scheme using SSL teachers such as WavLM to steer early codebook layers toward semantic content while freeing deeper layers for timbre and room tone. | `Ch 17 §17.3` |
| `#044` | **Ultra-Low-Bitrate Tonal $f_0$ Collapse** | Distortion trap at extreme bitrates where semantic bottlenecks flatten pitch slopes and contours, causing lexical tone confusion in languages like Mandarin. | `Ch 17 §17.2` |
| `#045` | **Checkerboard Upsampling Artifact** | Periodic high-frequency metallic buzz caused by uneven overlap when transposed-convolution kernel width is not divisible by its stride. | `Ch 17 §17.4` |
| `#046` | **Snake Periodic Activation** | Activation function $x + \alpha^{-1}\sin^2(\alpha x)$ adding a learnable periodic bias so neural vocoders extrapolate fundamental pitch harmonics cleanly. | `Ch 17 §17.4` |
| `#047` | **Complementary Overlap-Add Streaming Decoding** | Chunked streaming vocoder protocol applying fade-out/fade-in windows summing to `1` across chunk overlaps to suppress boundary phase clicks. | `Ch 17 §17.4` |

<a id="en-group-3"></a>

### 3. ASR, TTS, Multi-Stream Omni Backbones and Audio-Visual Generation (Chapters 6–16, 35–36)

| # | English Term (Abbrev.) | One-Sentence Definition & Pitfall | Canonical Ch. |
|---:|---|---|---|
| `#048` | **Grouped-Query Attention (GQA)** | Shares one key–value head across multiple query heads, slashing streaming KV-cache memory and bandwidth while preserving accuracy; expand with `repeat`, never `tile`. | `Ch 2 §2.6 / Ch 12 §12.5` |
| `#049` | **Flattened Multi-Codebook Interleaving** | Unrolls $Q$ codec streams per frame into one causal sequence of length $T\cdot Q$, trading simplicity for quadratic $Q^2$ attention growth. | `Ch 12 §12.1 / Ch 19 §19.4` |
| `#050` | **Multi-Stream Delay Pattern** | Staggers acoustic codebook stream $q$ by $q-1$ steps relative to stream 1 so parallel generation preserves causal inter-codebook conditioning without lengthening $T$. | `Ch 12 §12.1 / Ch 19 §19.1` |
| `#051` | **RQ-Transformer (Temporal + Depth Transformer)** | Two-level hierarchy pairing a slow temporal Transformer across frames with a lightweight depth Transformer expanding $Q$ codebooks inside each frame. | `Ch 12 §12.1 / Ch 19 §19.1` |
| `#052` | **Inner Monologue Text Prefix** | Predicts aligned text tokens just before semantic and acoustic audio tokens at each step, anchoring long-horizon semantic coherence and spelling accuracy. | `Ch 19 §19.1` |
| `#053` | **Thinker–Talker Decoupled Architecture** | Separates the heavy cross-modal reasoning backbone (Thinker) from the lightweight low-latency acoustic synthesis module (Talker) for independent scaling. | `Ch 13 §13.2 / Ch 17 §17.1` |
| `#054` | **Time-Aligned Multimodal RoPE (TMRoPE)** | Splits rotary dimensions across shared physical wall-clock time plus spatial height/width axes so text, audio, and video align on one real-time grid. | `Ch 12 §12.3` |
| `#055` | **Sparse Mixture-of-Experts (MoE)** | Routes each token to only Top-$k$ feed-forward experts, multiplying parameter capacity while keeping per-token active FLOPs roughly constant. | `Ch 12 §12.4 / Ch 13 §13.2` |
| `#056` | **Gated DeltaNet Hybrid Attention** | Interleaves linear-time gated state-space delta updates with periodic global attention layers to support ultra-long audio-visual contexts efficiently. | `Ch 12 §12.5` |
| `#057` | **Connectionist Temporal Classification (CTC)** | Alignment-free sequence loss introducing a blank symbol $\varnothing$ and summing all monotonic frame paths that collapse to the target transcript via dynamic programming. | `Ch 6 §6.2` |
| `#058` | **Recurrent Neural Network Transducer (RNN-T)** | Low-latency streaming ASR architecture combining acoustic encoder, prediction network, and 2D time–label joint grid to emit multiple tokens per frame. | `Ch 6 §6.4` |
| `#059` | **Token-and-Duration Transducer (TDT)** | Jointly predicts output tokens and frame-skip durations, jumping past consecutive blanks to accelerate decoding steps substantially. | `Ch 6 §6.4 / Ch 7 §7.3` |
| `#060` | **Inverse Text Normalization (ITN)** | Deterministic post-processing stage converting spoken ASR phrases for numbers, dates, currencies, and acronyms into standard written notation. | `Ch 8 §8.2` |
| `#061` | **Code-Switching & Mixed Error Rate (MER)** | Modeling and evaluation framework for intra-sentence multilingual speech, scoring Chinese characters individually and English words whole to avoid tokenization bias. | `Ch 8 §8.2 / Ch 31 §31.3` |
| `#062` | **Permutation Invariant Training (PIT)** | Resolves multi-speaker label ambiguity by evaluating all output-to-target channel permutations and backpropagating only the minimum-loss pairing. | `Ch 9 §9.2` |
| `#063` | **Serialized Output Training (SOT)** | Concatenates overlapping multi-speaker transcripts chronologically by utterance onset with special separators into a single sequence for attention decoders. | `Ch 9 §9.2` |
| `#064` | **Speaker Diarization (SD)** | Task of partitioning multi-speaker recordings into time segments and clustering them to answer 'who spoke when'. | `Ch 9 §9.2` |
| `#065` | **Repetition-Aware Sampling (RAS)** | Decoding guard monitoring recent token repetition windows and dynamically backing off sampling probabilities to prevent autoregressive speech loops. | `Ch 35 §35.1` |
| `#066` | **Optimal-Transport Conditional Flow Matching (OT-CFM)** | Generative framework defining straight constant-velocity paths from Gaussian noise to target audio features so networks regress velocity fields directly. | `Ch 35 §35.2` |
| `#067` | **Sway Sampling Schedule** | Non-uniform ODE time schedule concentrating integration steps near high-curvature onset regions to boost clarity during few-step Euler flow sampling. | `Ch 35 §35.2` |
| `#068` | **Classifier-Free Guidance (CFG)** | Inference extrapolation pushing conditional predictions away from unconditional predictions by scale $w_{\mathrm{cfg}}$ to strengthen text and timbre adherence. | `Ch 35 §35.2` |
| `#069` | **Zero-Shot Voice Cloning** | Synthesizing arbitrary new text in an unseen speaker's timbre and prosody from just a few seconds of reference audio without gradient fine-tuning. | `Ch 35 §35.1` |
| `#070` | **Grapheme-to-Phoneme Conversion (G2P)** | Linguistic front-end disambiguating written text in context (e.g., polyphones and heteronyms) into exact pronunciation phoneme and tone sequences. | `Ch 17 §17.1 / Ch 35 §35.1` |
| `#071` | **Segmentation-Free Goodness of Pronunciation (GOP-SF)** | Non-native pronunciation metric marginalizing frame-level acoustic posteriors directly without brittle external forced phoneme boundaries. | `Ch 35 §35.2` |
| `#072` | **Contrastive Language-Audio Pretraining (CLAP)** | Dual-encoder cross-modal retrieval and zero-shot classification backbone aligning paired audio and text onto a shared unit hypersphere via symmetric InfoNCE. | `Ch 10 §10.3` |
| `#073` | **Audio Chain-of-Thought Inverted Scaling** | Failure mode where verbose ungrounded text reasoning chains dilute early acoustic attention weights, lowering audio QA accuracy as chain length grows. | `Ch 15 §15.1` |
| `#074` | **Audio Sparse Autoencoder (AudioSAE)** | Mechanistic interpretability tool decomposing polysemantic hidden activations into overcomplete sparse dictionary features for hallucination diagnosis and steering. | `Ch 16 §16.3` |
| `#075` | **Orthogonal Safety Refusal Steering (SARSteer)** | Intervention projecting benign audio task subspaces out of refusal vectors so jailbreaks are blocked without degrading normal speech recognition. | `Ch 16 §16.4` |
| `#076` | **Diffusion Transformer with AdaLN-Zero (DiT)** | Scalable continuous audio/AV generation backbone modulating layer norm scale/shift from time and conditions with zero-initialized residual gates. | `Ch 36 §36.1` |
| `#077` | **Dual Classifier-Free Guidance (Dual-CFG)** | Assigns separate guidance weights to text semantics and video/reference-audio sync conditions to balance prompt fidelity against audiovisual alignment. | `Ch 35 §35.2 / Ch 36 §36.1` |
| `#078` | **Promptable Universal Audio Separation** | General separation paradigm isolating arbitrary target sound sources from complex mixtures using text prompts, visual masks, or temporal anchor points. | `Ch 36 §36.4` |

<a id="en-group-4"></a>

### 4. Data Engineering, Multimodal Pretraining, Preference Optimization and Audio RL (Chapters 23–26, 29)

| # | English Term (Abbrev.) | One-Sentence Definition & Pitfall | Canonical Ch. |
|---:|---|---|---|
| `#079` | **Four-Layer Commercial License Gate (L1–L4)** | Weakest-link compliance audit screening code, weights, raw audio shards, and layer-4 boundaries (`consent_proof` at data intake; `embedded_deps` in repo audits). | `Ch 29 §29.1` |
| `#080` | **Acoustic MinHash Near-Deduplication & LSH** | Computes compact Mel-shingle fingerprints approximating Jaccard similarity and bucket-collides via LSH to deduplicate million-hour audio corpora in linear time. | `Ch 23 §23.1` |
| `#081` | **Zero-Padding Variable-Length Sequence Packing** | Concatenates unequal-length audio–text samples into fixed context windows with block-diagonal causal masks (`cu_seqlens`) to prevent cross-sample leakage. | `Ch 23 §23.3` |
| `#082` | **Temperature-Scaled Multi-Domain Mixing** | Reweights corpus sampling probabilities proportional to domain size raised to $1/T_{\mathrm{mix}}$, balancing high-resource throughput against low-resource overfitting. | `Ch 23 §23.2` |
| `#083` | **Catastrophic Forgetting & Text Replay Anchoring** | Anti-regression strategy mixing high-quality pure text back during audio training (`15–30%` for balanced SFT; `~50%` for continual pretraining or heavy-audio LoRA) to preserve base reasoning. | `Ch 23 §23.2 / Ch 24 §24.1` |
| `#084` | **Modality-Routed Mixture of LoRA Experts (MoLoRA)** | Freezes pretrained text backbone weights and attaches separate low-rank adapter pathways for audio and cross-modal routing to prevent gradient interference. | `Ch 24 §24.2` |
| `#085` | **Direct Preference Optimization (DPO)** | Aligns preferences directly on chosen-vs-rejected speech pairs via binary cross-entropy by eliminating the partition function using the closed-form optimal reward mapping. | `Ch 24 §24.5` |
| `#086` | **Simple Preference Optimization (SimPO)** | Reference-free alignment objective saving reference-model VRAM by using length-normalized average log-likelihood plus a target reward margin. | `Ch 24 §24.5` |
| `#087` | **Group Relative Policy Optimization (GRPO)** | Critic-free RL algorithm sampling a group of rollouts per prompt and estimating advantages from group-standardized relative rewards. | `Ch 25 §25.3` |
| `#088` | **Group Sequence Policy Optimization (GSPO)** | Replaces noisy token-level importance ratios with length-normalized sequence geometric means, filtering sparse-MoE expert routing jitter. | `Ch 25 §25.3` |
| `#089` | **Zero-Variance Advantage Collapse** | RL degeneration under binary rewards when every rollout in a group succeeds or fails identically, driving within-group std and policy gradients to zero. | `Ch 25 §25.3` |
| `#090` | **Differentiable Reward Optimization (DiffRO)** | Relaxes discrete audio token sampling via straight-through Gumbel-Softmax so frozen multi-task discriminative reward gradients flow directly into the LM. | `Ch 26 §26.5` |
| `#091` | **Modality-Grounded Reasoning Distillation (MGRD)** | Distillation framework requiring each reasoning step to cite verifiable acoustic timestamps and heard cues, curbing hallucination from text priors alone. | `Ch 26 §26.2` |
| `#092` | **Dynamics-Critical Window Duplex Policy Optimization (DuplexPO)** | Activates four-factor turn-dynamics RL gradients strictly inside millisecond-level barge-in, handoff, and backchannel windows to protect semantic QA quality. | `Ch 26 §26.4` |

<a id="en-group-5"></a>

### 5. Full-Duplex Spoken Dialogue and Real-Time Voice Agent Engineering (Chapters 3, 18–21)

| # | English Term (Abbrev.) | One-Sentence Definition & Pitfall | Canonical Ch. |
|---:|---|---|---|
| `#093` | **Turn-Constructional Unit & Transition-Relevance Place (TCU/TRP)** | Minimal pragmatically complete utterance span and the natural low-friction seam at its end where speaker handoff occurs smoothly. | `Ch 18 §18.2 / Ch 18 §18.5` |
| `#094` | **Five-State Full-Duplex FSM** | Formal control model tracking idle, listening, waiting, speaking, and dual-talk overlap states with guarded transitions to prevent deadlocks or rude cut-ins. | `Ch 18 §18.4` |
| `#095` | **Backchanneling (BC)** | Brief listener acknowledgments ('uh-huh', 'got it') delivered during a speaker's ongoing turn to signal engagement without taking the floor. | `Ch 18 §18.5` |
| `#096` | **Voice Activity Detection (VAD)** | Ultra-lightweight frame-level classifier detecting human speech presence versus silence or noise to emit utterance onset/offset triggers. | `Ch 3 §3.4 / Ch 18 §18.4` |
| `#097` | **Semantic End-of-Turn Prediction (EOT)** | Combines syntactic completeness, falling pitch, and pause length to separate mid-thought breath pauses from finished questions and prevent premature cut-ins. | `Ch 18 §18.4` |
| `#098` | **Barge-In & Immediate Yielding** | Mechanism flushing downlink playback buffers within ~100 ms when the user interrupts mid-utterance and smoothly pivoting back to listening. | `Ch 18 §18.1 / Ch 18 §18.5` |
| `#099` | **Dual-Channel Parallel Full-Duplex Stream** | Architecture ingesting user uplink and system downlink audio streams simultaneously on a fixed frame clock to model overlapping double-talk natively. | `Ch 19 §19.1` |
| `#100` | **Time-Division Multiplexing Full-Duplex (TDM)** | Interleaves user-listening and system-speaking micro-slots along one causal autoregressive sequence so a single-stream backbone supports full-duplex interaction. | `Ch 19 §19.3` |
| `#101` | **Continuous-Time Markov Chain Turn-Taking Hazard (CTMC)** | Four-state infinitesimal generator rate-matrix model describing silence, single-talk, overlap, and stationary dwell distributions analytically. | `App C §C.6` |
| `#102` | **Voice Activity Projection (VAP)** | Lookahead turn-taking model discretizing future dual-speaker activity into $2^8 = 256$ joint states to estimate marginal shift versus hold probabilities. | `Ch 18 §18.4` |
| `#103` | **Real-Time Voice Agent** | Production interactive system closing the loop across low-latency duplex transport, speech understanding/synthesis, tool state governance, and barge-in rollback. | `Ch 21 §21.1` |
| `#104` | **Cerebellum–Brain Dual-System Voice Agent** | Splits fast sub-second conversational reflexes and interruption control ('cerebellum') from asynchronous slow tool execution and deep planning ('brain'). | `Ch 21 §21.1 / Ch 21 §21.2` |
| `#105` | **Execution-Generation Fencing & TaskLedger** | Concurrency safety guard incrementing task generation $g_j$ on every user pivot and silently discarding late async tool replies with stale $r < g_j$. | `Ch 21 §21.3` |
| `#106` | **Adaptive Jitter Buffer & Packet-Loss Concealment (JB/PLC)** | Transport recovery layers absorbing variable packet arrival times and smoothly extrapolating waveforms across dropped packets to prevent audio dropouts. | `Ch 18 §18.3` |
| `#107` | **Bluetooth Hands-Free Profile Downsampling Trap (HFP)** | Hardware protocol limitation dropping Bluetooth headsets from wideband A2DP down to `8/16 kHz` narrowband mode whenever the uplink mic activates. | `Ch 18 §18.3 / Ch 21 §21.3` |
| `#108` | **Acoustic Echo Cancellation & Echo Return Loss Enhancement (AEC/ERLE)** | Adaptively subtracts loudspeaker playback from the microphone signal using the reference feed; `ERLE` (dB) measures echo suppression depth (`>15–20 dB` target). | `Ch 3 §3.2 / Ch 18 §18.2` |
| `#109` | **Phantom Unplayed Context Rollback** | Synchronization protocol consulting sound-card playback cursors on barge-in to trim generated-but-unheard text and audio tokens from dialogue history. | `Ch 21 §21.3 / Ch 22 §22.3` |

<a id="en-group-6"></a>

### 6. Streaming Serving, Heterogeneous Edge Quantization and Evaluation Benchmarks (Chapters 22, 31–34)

| # | English Term (Abbrev.) | One-Sentence Definition & Pitfall | Canonical Ch. |
|---:|---|---|---|
| `#110` | **Prefill–Decode Hardware Roofline Model** | Performance-bound model using arithmetic intensity versus ridge point $I^*$ to diagnose whether serving is compute-bound or HBM memory-bandwidth-bound. | `Ch 22 §22.1` |
| `#111` | **Time-to-First-Audio (TTFA)** | First-packet latency from end-of-request receipt at the server to emitting the first playable audio chunk, governing perceived conversational responsiveness. | `Ch 17 §17.4 / Ch 22 §22.1` |
| `#112` | **Inter-Chunk Audio Jitter / Time-Between-Chunks** | Variance in inter-chunk generation interval during streaming synthesis; exceeding a chunk's physical playback duration triggers client buffer underrun glitches. | `Ch 22 §22.1` |
| `#113` | **Disaggregated Serving & SM Spatial Partitioning** | Separates heavy prefill reasoning from high-cadence vocoding across separate devices or GPU SM partitions to eliminate head-of-line tail-latency blocking. | `Ch 22 §22.2` |
| `#114` | **Three-Subsystem Heterogeneous Mixed-Precision Quantization** | Assigns `FP16 / INT4–8 / W8A16` bit widths independently to audio encoder, language backbone, and vocoder according to second-order curvature sensitivity. | `Ch 22 §22.4` |
| `#115` | **Activation-Weight SmoothQuant Equalization** | Exact reparameterization shifting outlier activation spikes into static weights via per-channel geometric-mean scaling to enable low-loss `W8A8` quantization. | `App C §C.6` |
| `#116` | **Quantization Lexical Blindspot** | Evaluation blindspot under aggressive low-bit quantization where clean ASR WER looks flat while pitch contours, emotion, and speaker similarity quietly collapse. | `Ch 22 §22.4` |
| `#117` | **MeanFlow / Consistency Few-Step Distillation** | Learns interval-averaged velocity operators to fold multi-dozen-step flow-matching ODE sampling into `1–4` real-time inference steps. | `Ch 22 §22.4 / Ch 35 §35.2` |
| `#118` | **Attention Sink & Sliding-Window KV Eviction** | Infinite-streaming KV management keeping the first few sink anchor tokens permanently while evicting stale middle keys and re-aligning remaining RoPE phases. | `Ch 22 §22.5` |
| `#119` | **Word Error Rate / Character Error Rate (WER/CER)** | Standard transcription error metric dividing minimum dynamic-programming edit counts (substitutions + deletions + insertions) by reference length. | `Ch 31 §31.3` |
| `#120` | **Concatenated Minimum-Permutation WER (cpWER)** | Multi-speaker ASR metric evaluating all one-to-one predicted-to-reference speaker permutations and reporting edit distance on the optimal concatenated pairing. | `Ch 9 §9.2 / Ch 31 §31.3` |
| `#121` | **Codec Coloration Similarity Bias (SIM-o vs. SIM-r)** | Evaluation bias where scoring cloned speaker similarity against codec-resynthesized prompts (`SIM-r`) instead of raw recordings (`SIM-o`) artificially favors shared codec artifacts. | `Ch 31 §31.2` |
| `#122` | **Unbiased Asymptotic Fréchet Audio Distance (FAD-inf)** | Linearly extrapolates FAD along $1/n \to 0$ to remove finite-sample covariance-trace positive bias on small evaluation sets. | `Ch 31 §31.4 / App C §C.4` |
| `#123` | **Pause Take-Over Rate & Backchannel Resumption Rate (TOR/BAR)** | Full-duplex etiquette metrics measuring false interruptions during mid-sentence breaths (`TOR`, lower better) and smooth resumption after backchannels (`BAR`). | `Ch 18 §18.5 / Ch 33 §33.4` |
| `#124` | **Bradley–Terry Pairwise Arena Rating** | Statistical ranking model fitting latent log-odds strengths and confidence intervals via MLE from blind pairwise win–loss comparisons. | `Ch 31 §31.4 / App C §C.4` |

<a id="en-group-7"></a>

### 7. Spatial Acoustics, Continuous Diffusion, Safety, Embodied Avatars, Clinical/Scientific Audio and Proofs (Chapters 27–28, 35, 37, App A–C and Web Ext.)

| # | English Term (Abbrev.) | One-Sentence Definition & Pitfall | Canonical Ch. |
|---:|---|---|---|
| `#125` | **Interaural Time & Level Difference (ITD/ILD)** | Microsecond arrival-time lag (low frequencies) and head-shadow amplitude gap (high frequencies) between left and right ears enabling binaural localization. | `Ch 37 §37.2` |
| `#126` | **Cone of Confusion (Front–Back Ambiguity)** | Azimuthal ambiguity under rigid-sphere or two-mic symmetry where front angle $\theta$ and rear angle $\pi - \theta$ produce identical interaural time differences. | `Ch 37 §37.2` |
| `#127` | **First-Order Ambisonics (FOA)** | Four-channel 3D spherical-harmonic format (AmbiX ACN/SN3D) pairing omnidirectional pressure $W_{\mathrm{FOA}}$ with three orthogonal dipoles $(Y, Z, X)$. | `Ch 37 §37.2` |
| `#128` | **Active Sound Intensity Vector & Diffuseness** | 3D energy-flow direction vector derived from real-part cross-spectra of pressure and dipoles, paired with a dimensionless ratio measuring isotropic reverb vs. direct sound. | `Ch 37 §37.2` |
| `#129` | **Sound Event Localization and Detection (SELD)** | Spatial listening task jointly identifying active sound event classes and tracking their continuous 3D azimuth and elevation trajectories in multichannel audio. | `Ch 37 §37.2` |
| `#130` | **SE–ASR Mismatch & Observation Adding (OA)** | Remediation for aggressive single-channel denoising artifacts that hurt ASR by linearly mixing back a small fraction of the raw noisy waveform. | `Ch 37 §37.2` |
| `#131` | **Tokenizer-Free Continuous Latent Audio LM (CALM)** | Bypasses discrete codebook bottlenecks by letting a causal backbone predict continuous acoustic latent frames autoregressively via local flow or Gaussian heads. | `Ch 35 §35.3` |
| `#132` | **Absorbing-Mask Discrete Diffusion Audio LM (MDLM)** | Non-autoregressive LM starting from all `[MASK]` tokens and unmasking high-confidence discrete audio tokens iteratively in parallel. | `Ch 35 §35.4` |
| `#133` | **Variance-Reduced Preference Optimization (VRPO)** | Discrete-diffusion preference alignment sharing mask timesteps across winner/loser pairs with antithetic uniforms $(u, 1-u)$ to slash gradient variance. | `Ch 35 §35.4` |
| `#134` | **Audio Jailbreak & Acoustic Prompt Injection** | Attack vector embedding adversarial spectral perturbations, extreme prosody, or covert background speech to bypass text guardrails in omni models. | `Ch 27 §27.1` |
| `#135` | **Detection Cost Function & Log-Likelihood-Ratio Cost (minDCF)** | Bayesian decision and proper-scoring calibration metrics weighting spoof priors against false-alarm and miss business costs. | `Ch 28 §28.2` |
| `#136` | **Partial-Spoof Temporal Forgery Localization** | Anti-spoofing task using frame-level scores and dual-threshold hysteresis to locate exact spliced or synthetic spans inside genuine recordings. | `Ch 28 §28.1` |
| `#137` | **Codec-Latent / Token-Intrinsic Audio Watermarking** | Embeds imperceptible cryptographic provenance signatures directly inside codec latents or token sampling so marks survive re-compression and cropping. | `Ch 28 §28.2` |
| `#138` | **Speaker Anonymization** | Privacy transformation irreversibly suppressing and replacing biometric speaker identity while preserving linguistic content and natural prosody. | `Ch 28 §28.2` |
| `#139` | **Audio-Visual Lip-Sync Asynchrony Window** | Asymmetric human perceptual tolerance for audio–lip misalignment (audio leading is penalized more strictly than audio lagging) and sync acceptance bounds. | `Ch 37 §37.3` |
| `#140` | **Streaming Audio-Driven Talking Avatar** | Real-time system driving 3D Gaussian or diffusion facial lip motion, head pose, and listening micro-expressions from live speech within ~100 ms lookahead. | `Ch 37 §37.3` |
| `#141` | **Multi-Clock Drift Compensation & Resampling** | Adaptive phase-locked sliding window and fractional resampling correcting long-term drift between audio crystal oscillators, camera frame clocks, and network clocks. | `Ch 2 §2.2 / Ch 37 §37.3` |
| `#142` | **Voice-Driven GUI & Software Engineering Agent** | Agent grounding spoken references in screen vision, browser DOM trees, or terminal tools with mandatory spoken confirmation gates for destructive writes. | `Ch 37 §37.4` |
| `#143` | **Embodied Audio-Vision-Language-Action Policy (Audio-VLA)** | Multimodal robotics policy fusing contact impacts, friction textures, and vision to overcome visual occlusion during fine force-controlled manipulation. | `Ch 37 §37.4` |
| `#144` | **Vowel Space Area (VSA)** | Area of the triangle spanned by corner vowels `/a/, /i/, /u/` in the $(F_1, F_2)$ formant plane, quantifying articulatory collapse in dysarthria. | `Web Ext §1` |
| `#145` | **Clinical Acoustic Hardware Confounding Shortcut** | Statistical failure where clinical audio models latch onto clinic microphone response or room noise instead of pathology, collapsing on external hospital validation. | `Ch 31 §31.4 / Web Ext §1` |
| `#146` | **Intracortical / ECoG Speech Neuroprosthesis** | Brain–computer interface decoding motor-cortex microelectrode or ECoG signals in real time to restore phoneme text and personalized speech for anarthria patients. | `Web Ext §2` |
| `#147` | **Passive Acoustic Monitoring & Anomalous Sound Detection (PAM/ASD)** | Applies self-supervised audio foundation models to wildlife field recordings and industrial rotating-machine noise for zero-shot species surveys and early fault alerts. | `Web Ext §3–§4` |
| `#148` | **Global Notation & Tensor Axis Bridge (N1–N9)** | Monograph-wide symbol contract separating sample, STFT, token, and continuous flow-time indices while bridging tensor memory layouts across open-source repos. | `App A §A.1` |
| `#149` | **On-Call Production Symptom Triage Playbook** | Diagnostic guide tracing live failure symptoms (TTFA timeouts, phase clicks, tone flips, crosstalk) back to minimal mathematical root causes and fixes. | `App B §B.3` |
| `#150` | **Pollaczek–Khinchine M/G/1 Queueing Waiting Law** | Queueing theorem proving streaming wait time scales linearly with service-time variance, showing why eliminating kernel jitter can halve tail latency. | `App C §C.6` |
| `#151` | **Hessian-Trace KKT Optimal Bit-Allocation Law** | Mixed-precision theorem proving optimal inter-subsystem bit-width differences scale logarithmically with Hessian-trace curvature sensitivity under second-order loss. | `App C §C.6` |
