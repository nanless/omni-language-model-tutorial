# 第 9 章 · 通用声景编码器、弱/半监督与开放词汇声音事件检测（SED）及音文对比（CLAP）

🌐 **简体中文** ｜ [English](../chapters_en/09_general-audio-sed-clap.md)

> **卷一收官定位与双人群导航（Skip-to-Delta）**：本章作为《卷一 · 声学物理、前端门控、神经编解码与通用表征》的压轴收官章，专攻非人声与复合声景的三大核心工程体系：① **通用声景编码器四代演进与算子张量流**（§9.2：`PANNs → AST → PaSST → HTS-AT → Whisper-AT`）；② **声景增强、弱/半监督声音事件检测与开放词汇定位**（§9.3–§9.4：`SpecAugment / Mixup`、多实例学习池化梯度推导、`Mean Teacher`、`PSDS1/PSDS2` 精确积分，以及 `DASM / FlexSED / COSED`）；③ **音文对比学习全栈剖析**（§9.5：对称 InfoNCE、`LAION-CLAP` 多分辨率特征融合、`MS-CLAP`、全局池化倒序盲区、`T-CLAP / MGA-CLAP` 与 `CLAP2 NaFlex` 变长缩放）。面向和声乐理的音乐信息检索将在 [第 16 章](16_music-mir-and-music-understanding-lms.md) 专题展开，通用音频语言模型架构演进将在 [第 22 章](22_omni-thinker-flagships-continuous-zero-forget.md) 系统剖析。
>
> - **视觉 / ViT 工程师**：可快速浏览 §9.2.2 的 2D 分块定义，重点研读 `AST` 通道求和迁移与 2D 位置插值、`PaSST` 结构化 Patchout 4× 加速、`HTS-AT` Token-Semantic 免帧标定位、弱监督池化负梯度聚焦（§9.3.2）、`FlexSED` 负类查询过滤（§9.4）与 `CLAP2 NaFlex` 动态纵横比打包（§9.5.4）。
> - **语音工程师**：重点关注 `Whisper-AT` 关于抗噪编码器保留 527 类背景声的反直觉机制（§9.2.5）、空气声压线性叠加为何天然契合 `Mixup`（§9.3.1）、`PSDS1` 如何击穿帧级指标盲区（§9.3.3）以及 `CLAP` 倒序不变反例（§9.5.3）。
> - **阅读时间预算**：速览 **25 min** ｜ 精读推导与手算 **55 min** ｜ 实听 12 段声景真声与看标注标本 **20 min**。

前八章依次打通了声学采样与时频前端、降噪与回声消除、关键词唤醒与端点检测、连续神经网络编码器、神经音频编解码器以及无标注自监督表征。然而在真实的家庭监护、车载紧急警报、智能座舱环境感知与具身机器人听觉场景中，窗口外突然响起的警笛、厨房里的玻璃碎裂、门外犬吠与室内键盘敲击往往在无任何人类开口讲话时发生——纯语音识别管线面对这些信号只会吐出一片空白。本章直面通用听觉感知的三道根本挑战：**声波在空气中直接线性相加构成多源复调声场；绝大多数开源声景语料缺少逐帧起止时间标注；开放世界的声音描述远超固定类别词表。**

> **最小操作指标盒（完整评测协议与榜单明细详见第 49 章）**
>
> - **片段级多标签音频标注（Audio Tagging）**：`mAP ↑`（均值平均精确率）衡量整段音频的类别排序精度，但完全不考核起止时间戳是否准确。
> - **事件级声音事件检测（Sound Event Detection, SED）**：**`PSDS1 ↑`（多音事件检测得分 1）**严苛考核事件起止边界精度与完整性；**`PSDS2 ↑`（多音事件检测得分 2）**放宽时间边界而重罚跨类误报混淆。
> - **音文跨模态检索与零样本分类**：双向检索报 `R@1 / R@5 / R@10 ↑`（前 1/5/10 召回率）；零样本单标签分类（ESC-50 / US8K）报 `Top-1 Acc ↑`，多标签分类（AudioSet / FSD50K）报 `mAP ↑`。

### 本章核心符号速查

| 符号 | 含义与工程直觉 | 首次出现 |
|---|---|---|
| $N_F,\ N_T,\ N_{\mathrm{patch}}$ | 梅尔谱频率分块数、时间分块数与二维总分块数 | §9.2.2 |
| $\mathbf{W}_{\mathrm{RGB}},\ \mathbf{W}_{\mathrm{aud}},\ \rho_{\mathrm{keep}}$ | ImageNet 三通道卷积核、迁移单通道音频核与 Patchout 保留比例 | §9.2.2 / §9.2.3 |
| $\lambda_{\mathrm{mix}},\ \mathbf{X}_{\mathrm{mix}},\ \mathbf{y}_{\mathrm{mix}}$ | Beta 分布混合系数、Mixup 混合频谱与凸组合标签 | §9.3.1 |
| $p_{t,c},\ \hat{y}_c^{\mathrm{lin}},\ w_{t,c}$ | 第 $t$ 帧对类 $c$ 的概率、线性 Softmax 聚合概率与注意力帧权重 | §9.3.2 |
| $\rho_{\mathrm{DTC}},\ \rho_{\mathrm{GTC}},\ \rho_{\mathrm{CTTC}},\ \alpha_{\mathrm{CT}}$ | PSDS 检测容差、真值容差、跨类触发容差与跨类误报惩罚权重 | §9.3.3 |
| $e_c^*,\ r_{\mathrm{eff}}(e),\ e_{\max}$ | 类别有效误报率、方差惩罚后有效真阳性率与积分上限 | §9.3.3 |
| $\hat{\mathbf{a}}_i,\ \hat{\mathbf{t}}_j,\ \tau_{\mathrm{logit}},\ \alpha_{\mathrm{aff}}$ | 单位音频嵌入、单位文本嵌入、可学习对比温度与特征融合门控 | §9.5.1 / §9.5.2 |

---

<a name="sec-9-1"></a>

## 9.1 通用声景的三维物理特性与真实复合声景盲听基准

从第 1 章的数据处理不等式可知，把真实声波强行坍缩为纯文字转写会永久丢失大量非语音残差互信息。语音、通用环境声景与音乐在发声物理机制上存在三条根本分岔：

1. **频带分布与谱结构**：人类语音核心辨义能量聚集在 `80 Hz～4 kHz` 共振峰与少量 `4–8 kHz` 擦音；而环境声覆盖从次声机械轰鸣到 `16 kHz` 以上高频碎裂冲击与鸟鸣啁啾，既含宽带类白噪平稳纹理，也含窄带调频扫频与瞬态冲击；音乐则遵循严格的十二平均律指数谐波几何（音乐专用表征详见第 16 章）。
2. **时间跨度与瞬态动态**：正常口语音素持续 `40–120 ms`、音节速率约 `3–5 Hz`；反观通用声景，玻璃碎裂与键盘敲击起音脉冲仅持续 `5–20 ms`，而雨声、咖啡馆人群漫射噪声与发动机嗡鸣可持续数十分钟保持统计平稳。
3. **空气声压线性叠加（无视觉遮挡）**：视觉图像中前景物体通常会遮挡背景像素，物体归属大致互斥；但声波在空气中服从波动方程的线性叠加原理，麦克风振膜在每毫秒录下的是全部声源气压之和 $x(t) = \sum_m s_m(t)$。多种事件在同一时频格内彼此穿透重叠，决定了通用声景天然是**复调、多标签、弱互斥**信号。

| 声学维度 | 人类语音 | 通用环境声景（本章核心） | 音乐（详见第 16 章） |
|---|---|---|---|
| **频带与谱结构** | `80 Hz～4 kHz` 共振峰与声调轨迹 | 次声至 `>16 kHz`：宽带噪声、窄带扫频与冲击 | 全频带严格指数谐波簇与十二平均律 |
| **时间动态尺度** | 音素 `40–120 ms`，句长数秒 | `5–20 ms` 瞬态脉冲至数十分钟稳态底噪 | 毫秒级起音、亚秒级节拍与分钟级曲式 |
| **多源并发形态** | 多数单人主讲，偶发双人重叠 | 强线性复调叠加，前景瞬态常埋于宽带底噪 | 高度结构化复调与多声部对位和谐 |
| **开源标注现状** | 大量句级转写与词级时间对齐 | 片段级弱标签占绝对多数，强时间框极稀缺 | 和弦、节拍网格与宏观风格描述 |

**实盘 10 联真实声景与并发事件盲听基准（试听前请先调低音量）**。以下 10 段实存真实音频横跨 `ESC-50`、`AudioSet`、`AudioCaps`、`Clotho` 与真实生活双事件并发录音，建议边听边对照右侧事件时间轴特征，建立对后文编码器、SED 与 CLAP 难点的直观体感：

| 音频编号与直链 | 浏览器试听控件 | 时长 | 来源域与声学事件内容 | 事件时间轴与建模听辨焦点 |
|---|---|---:|---|---|
| [v4_05_esc50_glass_break.ogg](../assets/audio/v4_real/05_omni_flagships_lalm/v4_05_esc50_glass_break.ogg) | <audio controls preload="none" src="../assets/audio/v4_real/05_omni_flagships_lalm/v4_05_esc50_glass_break.ogg"></audio> | `5.01 s` | ESC-50 玻璃碎裂瞬态告警声 | 极窄瞬态宽带冲击接高频碎片散落尾音，考验高时间分辨边界 |
| [v4_05_audioset_scene_01.ogg](../assets/audio/v4_real/05_omni_flagships_lalm/v4_05_audioset_scene_01.ogg) | <audio controls preload="none" src="../assets/audio/v4_real/05_omni_flagships_lalm/v4_05_audioset_scene_01.ogg"></audio> | `10.01 s` | AudioSet 标准 10 秒多标签声景 | 典型 10 秒片段级弱标签形态，背景底噪与多类瞬态前景交织 |
| [v4_05_audiocaps_01.ogg](../assets/audio/v4_real/05_omni_flagships_lalm/v4_05_audiocaps_01.ogg) | <audio controls preload="none" src="../assets/audio/v4_real/05_omni_flagships_lalm/v4_05_audiocaps_01.ogg"></audio> | `10.01 s` | AudioCaps 自然语言字幕复合声景 | 需将时变声学事件映射为连贯自然语言短语，检验 CLAP 跨模态对齐 |
| [v4_05_clotho_01.ogg](../assets/audio/v4_real/05_omni_flagships_lalm/v4_05_clotho_01.ogg) | <audio controls preload="none" src="../assets/audio/v4_real/05_omni_flagships_lalm/v4_05_clotho_01.ogg"></audio> | `21.17 s` | Clotho 长时长演化声景 | **超 `20 s` 变长音频**：固定 10 s 截断将腰斩后半事件，直击 AFF 与 NaFlex 必要性 |
| [v4_05_af1_sed_counting.ogg](../assets/audio/v4_real/05_omni_flagships_lalm/v4_05_af1_sed_counting.ogg) | <audio controls preload="none" src="../assets/audio/v4_real/05_omni_flagships_lalm/v4_05_af1_sed_counting.ogg"></audio> | `23.21 s` | 长窗多事件重复发生计数声景 | 同类事件多次间歇出现，考验事件起止切分与碎片合并后处理 |
| [rb_t3_08.ogg](../assets/audio/real_bench/part1/rb_t3_08.ogg) | <audio controls preload="none" src="../assets/audio/real_bench/part1/rb_t3_08.ogg"></audio> | `4.51 s` | 真实生活双事件并发（犬吠 + 键盘敲击） | 前景犬吠与零星高频键盘脉冲线性重叠，须同步检出并分离时间框 |
| [rb_t3_01.ogg](../assets/audio/real_bench/part1/rb_t3_01.ogg) | <audio controls preload="none" src="../assets/audio/real_bench/part1/rb_t3_01.ogg"></audio> | `4.01 s` | ESC-50 稳态宽带自然雨声 | 无明显基频与谐波的平稳宽带纹理，极易诱导均值池化误涂抹 |
| [rb_t3_02.ogg](../assets/audio/real_bench/part1/rb_t3_02.ogg) | <audio controls preload="none" src="../assets/audio/real_bench/part1/rb_t3_02.ogg"></audio> | `4.01 s` | ESC-50 窄带调频警笛扫频 | 强集中窄带慢变滑频轨迹，检验跨频带 2D 卷积与移位窗口追踪 |
| [rb_t3_03.ogg](../assets/audio/real_bench/part1/rb_t3_03.ogg) | <audio controls preload="none" src="../assets/audio/real_bench/part1/rb_t3_03.ogg"></audio> | `4.01 s` | 餐厅与咖啡馆远场人群底噪 | 多源混响漫射人声背景，易触发语音/环境事件跨类误报 |
| [rb_t3_06.ogg](../assets/audio/real_bench/part1/rb_t3_06.ogg) | <audio controls preload="none" src="../assets/audio/real_bench/part1/rb_t3_06.ogg"></audio> | `4.01 s` | 野生夜莺 `4–8 kHz` 高频生物啁啾 | 能量盘踞人声共振峰之上的高频快变扫频，窄带 `8 kHz` 采样将彻底致盲 |

在深入拆解四代声景编码器、事件定位与音文对比之前，先借图 9-ARCH-1 建立通用听觉理解在全书系统版图中的位置坐标：左侧 `CLAP` 双塔构成本章音文跨模态检索核心，而右侧保序帧级接入与长窗多模态主干则将在第 17 章与第 22 章继续展开。

![图 9-ARCH-1：通用音频理解与跨模态对齐架构全景（CLAP 双塔与后文多模态主干坐标对照）](../figures/svg/svg_arch_ch07_lalm_clap_af3_emotion2vec.svg)

*图 9-ARCH-1 勾勒出通用听觉系统版图：最左 `CLAP` 双塔全局对比构成本章 §9.5 主线；右侧向保序帧级理解大模型与长窗统一主干的延伸详见第 17 章与第 22 章。*

---

<a name="sec-9-2"></a>

## 9.2 通用声景编码器四代演进与算子张量全解

面对上述复杂二维时频纹理，通用声景编码器在六年里经历了从纯二维卷积、图像 ViT 迁移、频时解耦 Patchout、分层移位窗口到冻结 ASR 跨界复用的四代演进：

```mermaid
flowchart LR
    MEL["输入梅尔频谱 (B, 1, T=1000, F=128) @ 100 Hz"] --> G1
    MEL --> G2
    MEL --> G3
    MEL --> G4
    MEL --> G5

    subgraph G1["第一代: PANNs CNN14 / Wavegram"]
        P1["6 块 Conv2D 2x 池化 -> 全局 Mean+Max"]
        P2["优势: 极速轻量 | 痛点: 局部感受野难连数秒事件"]
    end

    subgraph G2["第二代: AST (16x16 重叠 ViT)"]
        A1["DeiT 3ch->1ch 求和迁移 + 2D 双线性插值"]
        A2["1,188 块 O(N^2) 显存墙 (>140 万注意力项)"]
    end

    subgraph G3["第三代: PaSST (结构化 Patchout)"]
        S1["频/时解耦位置 p_f + p_t"]
        S2["整行丢频带 + 整列丢时间步 -> 算力降 4x + 强正则"]
    end

    subgraph G4["第四代: HTS-AT (分层 Swin 窗口)"]
        H1["4 阶段 Patch-Merge: (T/P,F/P,D) -> (T/8P,F/8P,8D)"]
        H2["线性复杂度 + Token-Semantic CNN 免帧标出热力图"]
    end

    subgraph G5["跨界分支: Whisper-AT (<1% 额外算力)"]
        W1["冻结 Whisper 32 层编码器"]
        W2["浅中层加权 TL-TR 头: ASR 顺便检 527 类环境声"]
    end
```

<a name="sec-9-2-1"></a>

### 9.2.1 第一代 `PANNs`：CNN14 局部卷积与 Wavegram-Logmel 双流

**PANNs**（Pretrained Audio Neural Networks，Kong et al., `arXiv:1912.10211`）在 `AudioSet` 上确立了通用音频 2D 卷积的工业基线。其主力骨架 **`CNN14`** 将 `32 kHz` 波形提取为 `64` 维对数梅尔谱（`100 Hz`，10 秒张量形状 `(B, 1, 1000, 64)`），依次穿过 6 组双层 `3×3` 卷积块（通道数 `64 → 128 → 256 → 512 → 1024 → 2048`，每组末端配 `2×2` 平均池化），最终沿频轴取平均、沿时间轴执行 `Mean + Max` 双池化相加输出 `2048` 维全局嵌入。为弥补 STFT 幅度谱丢失高频相位与毫秒级瞬态的短板，PANNs 进一步构造了 **`Wavegram-Logmel-CNN`**：并行接入一条直接吃原始波形的一维跨步卷积支路生成可学习时频图（Wavegram），在通道维与 Log-Mel 拼接进入 CNN14，将 AudioSet mAP 推升至当时新高。

PANNs 至今仍以极快推理吞吐和稳定的音频嵌入空间广泛用于生成质量客观评估（详见第 49 章），但其固有瓶颈在于二维卷积受限于固定局部感受野——单层无法直接建立相隔 5 秒的“先踩刹车再发生碰撞”之间的长程因果依赖。

<a name="sec-9-2-2"></a>

### 9.2.2 第二代 `AST`：`16×16` 重叠分块、DeiT 通道求和迁移与 2D 位置插值

**AST**（Audio Spectrogram Transformer，Gong et al., `arXiv:2104.01778`）彻底甩掉卷积主干，首次把纯视觉 Transformer（ViT / DeiT）直接搬到梅尔频谱图上打通全图全局自注意力。设输入梅尔谱尺寸为 $F \times T$（AudioSet 10 秒取 `128 × 1000`），按 `16 × 16` 窗口、步幅 $S = 10$ 做**重叠二维分块**，总分块数与二次自注意力开销为：

$$
N_F = \left\lfloor\frac{F - P}{S}\right\rfloor + 1, \qquad
N_T = \left\lfloor\frac{T - P}{S}\right\rfloor + 1, \qquad
N_{\mathrm{patch}} = N_F \cdot N_T, \qquad
\mathcal{C}_{\mathrm{attn}} = O\!\bigl(N_{\mathrm{patch}}^2 \, d\bigr) \tag{9-1}
$$

> **符号速译**：$F, T$ 为梅尔谱频率维与时间帧数；$P = 16$ 为分块边长，$S = 10$ 为切分步幅；$N_F, N_T$ 为频率轴与时间轴分块数；$N_{\mathrm{patch}}$ 为二维总分块数；$d = 768$ 为 ViT 隐藏维度。

**30 秒手算显存墙**：代入 $F = 128, T = 1000, P = 16, S = 10$，频率轴分块 $N_F = \lfloor 112/10 \rfloor + 1 = \mathbf{12}$，时间轴分块 $N_T = \lfloor 984/10 \rfloor + 1 = \mathbf{99}$，二维总分块数高达 $N_{\mathrm{patch}} = 12 \times 99 = \mathbf{1{,}188}$ 块（加 `<CLS>` 与蒸馏令牌共 `1,190` 步，远超标准 `224×224` 视觉图的 `196` 块）。单层自注意力矩阵元素数达 $1190^2 \approx \mathbf{1.416 \times 10^6}$（约 `141.6 万` 项），显存与算力开销极易成为瓶颈。

**DeiT 跨模态迁移的两项核心外科手术**：纯 Transformer 缺乏卷积平移归纳偏置，若在音频集上从零随机初始化极易过拟合。AST 借用 ImageNet 预训练 `DeiT-Base` 权重，精准完成了两步跨模态适配：

1. **首层卷积核 3 通道求平均（通道求和迁移）**：图像首层分块投影卷积核形状为 $\mathbf{W}_{\mathrm{RGB}} \in \mathbb{R}^{d \times 3 \times 16 \times 16}$，而梅尔谱只有 `1` 个单通道灰度面。若直接丢弃 2 个通道或随机重初始化，会破坏预训练后层期望的激活方差分布；AST 将 3 个颜色通道权重沿通道维求和并除以 3（等价于把灰度图复制三份送入原网络），完整保住了低层边缘与纹理滤波器：

$$
\mathbf{W}_{\mathrm{aud}}[o, 0, u, v] = \frac{1}{3}\sum_{c=1}^{3} \mathbf{W}_{\mathrm{RGB}}[o, c, u, v], \qquad
\mathbf{z}_i = \operatorname{Flatten}(\mathbf{W}_{\mathrm{aud}})^\top \operatorname{Flatten}(\mathbf{X}_i) + \mathbf{b} \tag{9-2}
$$

> **符号速译**：$\mathbf{W}_{\mathrm{RGB}} \in \mathbb{R}^{768 \times 3 \times 16 \times 16}$ 为 DeiT 预训练 RGB 块投影核；$\mathbf{W}_{\mathrm{aud}} \in \mathbb{R}^{768 \times 1 \times 16 \times 16}$ 为单通道音频块投影核；$\mathbf{X}_i \in \mathbb{R}^{16 \times 16}$ 为第 $i$ 个梅尔谱块，$\mathbf{z}_i \in \mathbb{R}^{768}$ 为对应嵌入向量。

2. **2D 位置编码网格重塑与双线性插值/截断**：`DeiT` 预训练位置编码 $\mathbf{P}_{\mathrm{img}} \in \mathbb{R}^{196 \times d}$ 对应 $14 \times 14$ 方形图像网格，而音频网格为非对称矩形 $N_F \times N_T = 12 \times 99$。AST 将其重塑为 `(1, d, 14, 14)` 后，对频率维 `14 → 12` 直接居中切片截断（或在任意新高度上做双线性插值），对时间维 `14 → 99` 执行双线性插值扩展：

$$
\mathbf{P}_{\mathrm{aud}}(f, t) = \operatorname{BilinearInterp}\!\Bigl(\operatorname{Reshape}_{14 \times 14}\bigl(\mathbf{P}_{\mathrm{img}}\bigr);\; (N_F, N_T)\Bigr)_{f, t} \tag{9-3}
$$

> **符号速译**：$\mathbf{P}_{\mathrm{img}}$ 为去除 `<CLS>` 后的 2D 视觉位置编码表；$\operatorname{BilinearInterp}(\cdot; (N_F, N_T))$ 将源网格坐标 $(f_{\mathrm{src}}, t_{\mathrm{src}})$ 按比例映射至目标网格 $(f, t)$ 并对四角邻点加权插值。这一看似简单的跨模态手术将 AST 在 AudioSet-2M 上的表现大幅推升，但并未根治 `1,188` 块带来的 $O(N_{\mathrm{patch}}^2)$ 计算墙。

<a name="sec-9-2-3"></a>

### 9.2.3 第三代 `PaSST`：频时解耦位置编码与结构化 Patchout 4× 提速

**PaSST**（Patchout faSt Spectrogram Transformer，Koutini et al., `arXiv:2110.05069`）一针见血地指出 AST 的两大顽疾：其一，声谱图的频率轴（音高与共振峰）和时间轴（事件演进）物理意义截然不同，沿用耦合的 2D 图像位置表既死板又难泛化到变长录音；其二，全量保留 `1,188` 块在训练期既慢又极易过拟合。

PaSST 因此将 2D 位置编码分解为独立的**频率位置表 $\mathbf{p}_f \in \mathbb{R}^{N_F \times d}$** 与**时间位置表 $\mathbf{p}_t \in \mathbb{R}^{N_T \times d}$** 之和 $\mathbf{P}(f, t) = \mathbf{p}_f + \mathbf{p}_t$，并在训练期引入极具创造性的**结构化 Patchout**：不把丢弃的谱块填零继续送进网络，而是直接**整行随机删除 $k_f$ 条频率带、整列随机删除 $k_t$ 个时间步**，仅把剩余子集送进 Transformer 编码器！这一改动一箭双雕——既是比常规掩码更强的结构化正则化（逼迫网络在缺失整段频带或时间段时依然认出事件），又把显存与自注意力算力按**保留比例的平方**压缩：

$$
\rho_{\mathrm{keep}} = \left(1 - \frac{k_f}{N_F}\right)\left(1 - \frac{k_t}{N_T}\right), \qquad
\frac{\mathcal{C}_{\mathrm{PaSST}}}{\mathcal{C}_{\mathrm{AST}}} \approx \rho_{\mathrm{keep}}^2 \tag{9-4}
$$

> **符号速译**：$k_f, k_t$ 分别为训练期整行删除的频率块行数与整列删除的时间块列数；$\rho_{\mathrm{keep}}$ 为进入自注意力的有效分块保留比；$\mathcal{C}_{\mathrm{PaSST}} / \mathcal{C}_{\mathrm{AST}}$ 为自注意力二次算力缩减比。

**15 秒手算验证 4× 提速**：沿用标准 `12 × 99` 分块（或非重叠 `8 × 62` 分块），当频率轴与时间轴各随机删除 `30%` 块带时，有效保留比例 $\rho_{\mathrm{keep}} = 0.70 \times 0.70 = \mathbf{0.49}$，二次自注意力算力与激活显存直接跌至原来的 $0.49^2 \approx \mathbf{24.0\%}$（即提速超 **`4.1×`**），在消费级单卡上不到两天就能完成 AudioSet-2M 全量训练且 mAP 反超 AST！

<a name="sec-9-2-4"></a>

### 9.2.4 第四代 `HTS-AT`：分层移位窗口线性复杂度与 Token-Semantic 免帧标热力图

即便有了 Patchout，PaSST 在推理期仍须输入完整序列承受全局 $O(N_{\mathrm{patch}}^2)$ 复杂度，且缺少多尺度局部到全局的层级感受野。**HTS-AT**（Hierarchical Token-Semantic Audio Transformer，Chen et al., `arXiv:2202.00874`）借用 Swin Transformer 的四阶段分层移位窗口架构，将复杂度从二次降为线性，并用末端的 **Token-Semantic 卷积层**实现了“仅凭片段级弱标签训练，推理即出清晰时间事件热力图”，随后成为 `LAION-CLAP` 最核心的音频编码主干。

![图 PF-V4-128：HTS-AT 四阶段分层 Swin 移位窗口、Patch-Merge 维度演化与 Token-Semantic 输出热力图架构原图（源自 arXiv:2202.00874）](../figures/papers/v4_pool/PF-V4-128_hts_at.png)

*图 PF-V4-128 原图导读（Chen et al., 2022，`arXiv:2202.00874`）：最左 `Encode Audio Mel-Spectrogram` 将梅尔谱按 `time → frequency → window` 切入窗口 $w_1 \dots w_n$，经 `Patch-Embed` 输出 $\bigl(\frac{T}{P}\times\frac{F}{P}, D\bigr)$；中部穿过四组 `Swin Transformer + Patch-Merge` 级联阶段配 $M \times M$ 局部移位窗口自注意；最右 `Output` 经 `Token-Semantic CNN` 输出 $C$ 通道 `Event Presence Map` $\bigl(\frac{T}{8P}, \frac{F}{8P}, C\bigr)$，再平均池化得片段分类 `(1, C)`。*

逐级追踪 `Patch-Merge` 的张量维度演化：每经过一组下采样，时间与频率网格分辨率各自减半、通道维顺势翻倍，特征形状严格沿 $\bigl(\frac{T}{P}\times\frac{F}{P}, D\bigr) \to \bigl(\frac{T}{2P}\times\frac{F}{2P}, 2D\bigr) \to \bigl(\frac{T}{4P}\times\frac{F}{4P}, 4D\bigr) \to \bigl(\frac{T}{8P}\times\frac{F}{8P}, 8D\bigr)$ 收缩，既自然建立了从小到大的多尺度声学感受野，又大幅压低深层计算负载。

**线性复杂度账本与 Token-Semantic 定位机理**。在每一阶段内，HTS-AT 只在边长为 $M$（如 $M = 8$）的局部窗口内部计算自注意力，并通过相邻层的半窗移位（Shifted Window）实现跨窗信息连通。对总块数 $N$，全局自注意力与局部窗口自注意力的计算复杂度对比为：

$$
\mathcal{C}_{\mathrm{MSA}} = 4 N d^2 + 2 N^2 d, \qquad
\mathcal{C}_{\mathrm{W\text{-}MSA}} = 4 N d^2 + 2 M^2 N d, \qquad
\mathbf{E}_{\mathrm{map}} = \sigma\!\Bigl(\operatorname{Conv2D}_{3\times 3}\bigl(\mathbf{Z}^{(4)}\bigr)\Bigr) \in (0, 1)^{\frac{T}{8P} \times \frac{F}{8P} \times C} \tag{9-5}
$$

> **符号速译**：$N$ 为当前阶段分块总数，$d$ 为通道维，$M$ 为固定局部窗口边长（常数，与音频长度无关）；$\mathbf{Z}^{(4)} \in \mathbb{R}^{\frac{T}{8P} \times \frac{F}{8P} \times 8D}$ 为第 4 组输出潜特征图；$\mathbf{E}_{\mathrm{map}}$ 为 `Token-Semantic CNN` 生成的 $C$ 类时频事件存在热力图。由于 $M^2 \ll N$，注意力计算量随序列长度 $N$ 严格呈线性增长，仅需 `~31M` 参数（不足 AST `86M` 的四成）便在 AudioSet-2M 上超越 AST 与 PaSST，且无需逐帧强标即可沿时间轴把 $\mathbf{E}_{\mathrm{map}}$ 读作粗糙事件定位曲线。

<a name="sec-9-2-5"></a>

### 9.2.5 跨界分支 `Whisper-AT`：冻结 ASR 主干以 `< 1%` 算力顺便识别 527 类环境声

许多语音工程师曾有一个根深蒂固的直觉：像 `Whisper`（Radford et al., `arXiv:2212.04356`）这样在极强噪声下依然能精准转写人声的强抗噪 ASR 模型，一定在编码器浅层就把警笛、狗吠、雨声和音乐彻底滤成了零。**Whisper-AT**（Gong et al., `arXiv:2307.03183`）通过逐层线性探测揭开了截然相反的物理真相：**`Whisper` 从未在浅层抹除背景噪声，而是先在编码器浅中层精确编码并识别了背景声源类别，再在深层以背景声类型为条件将人类语音从混合声场中剥离！**

正因 `Whisper` 编码器中间各层隐状态 $\mathbf{H}^{(l)} \in \mathbb{R}^{T_w \times d_w}$ 完整保存着环境声指纹，`Whisper-AT` **完全冻结原版 Whisper 编码器**，仅外挂一个极轻量的时间-层级融合模块（`TL-TR`，Time and Layer-wise Transformer），先对全部 $L$ 层隐态做时间步降采样池化再执行可学习层级加权，即可在正常跑 ASR 语音转写的同时，以**不足 `1%` 的额外计算开销**顺带输出 `AudioSet` 527 类环境声音事件预测：

$$
\mathbf{H}_{\mathrm{TLTR}} = \operatorname{Trans}_{\mathrm{time}}\!\left(\sum_{l=1}^{L} \beta_l \, \operatorname{AvgPool}_{k_t}\!\bigl(\mathbf{H}^{(l)}_{\mathrm{whisp}}\bigr)\right), \qquad
\beta_l = \frac{\exp(v_l)}{\sum_{r=1}^{L}\exp(v_r)} \tag{9-6}
$$

> **符号速译**：$\mathbf{H}^{(l)}_{\mathrm{whisp}}$ 为冻结 `Whisper` 编码器第 $l$ 层输出（Large 版 $L = 32$）；$\operatorname{AvgPool}_{k_t}$ 沿时间轴做步幅降采样压缩序列长度以控制算力 `< 1%`；$v_l$ 为第 $l$ 层可学习标量权重，$\beta_l$ 为 Softmax 归一化层权；$\operatorname{Trans}_{\mathrm{time}}$ 为单层轻量时间自注意力与 527 类分类头。

此外，结合第 8 章的无标注自监督突破，现代声景流水线常把上述四代有监督骨干替换为自监督预训练底座（`BEATs`、`EAT` 与 `Dasheng 1.2B`，详参第 8 章 §8.4）以显著提升零标注泛化上限。

在细粒度时间定位与边缘低功耗两条垂直赛道上，社区还演化出两款高性价比专用底座：**`ATST-Frame`**（Shao et al., 2024，`arXiv:2309.08153`）借 `40 ms` 高分辨师生视角对比成为弱监督事件检测主力；**`CED`**（Dinkel et al., 2024，`arXiv:2308.11957`）则通过一致集成蒸馏把多教师大型编码器知识压缩进轻量 ViT，兼顾高精度与边缘实时吞吐。

**表 9-1：通用声景编码器四代骨干与自监督主力全维度对比卡**

| 编码器模型与出处 | 输入切块与维度演化 | 位置编码方式 | 复杂度与参数量 | 典型预训练与超参特征 | 核心优势与适用边界 |
|---|---|---|---|---|---|
| **`PANNs CNN14`** (`1912.10211`) | `64×1000` 梅尔，6 块 `2×2` 池化 | 卷积隐式局部位置 | $O(FT)$，`~81M` | AudioSet 有监督，SpecAugment + Mixup | 极速吞吐与稳健基线；缺跨秒长程交互 |
| **`AST`** (`2104.01778`) | `128×1000` → `16×16` 步幅 10（`1,188` 块） | 2D 双线性插值表 | $O(N^2 d)$，`~86M` | DeiT 通道求和迁移，AudioSet 有监督 | 开创全局声谱 ViT；显存墙与小集过拟合 |
| **`PaSST`** (`2110.05069`) | 切块后整行删 $k_f$ 频、整列删 $k_t$ 时 | 频/时解耦 $\mathbf{p}_f + \mathbf{p}_t$ | $O(\rho_{\mathrm{keep}}^2 N^2 d)$，`~86M` | AudioSet 有监督，Patchout 算力降 **`4×`** | 强正则、快收敛；推理期仍为全局二次方 |
| **`HTS-AT`** (`2202.00874`) | 4 阶段 Patch-Merge 至 `(T/8P, F/8P, 8D)` | 局部相对位置偏置 | $O(M^2 N d)$ 线性，**`~31M`** | AudioSet 有监督，配 `Token-Semantic` 层 | 轻快线性复杂度、免帧标出热力图、CLAP 主力 |
| **`Whisper-AT`** (`2307.03183`) | 冻结 Whisper `50 Hz` 多层隐态 | Whisper 既有位置编码 | 额外 **`< 1%`** 算力 | 冻结 ASR 主干，仅训 `TL-TR` 轻头 | 一次前向兼做 ASR + 527 类环境声检测 |
| **`BEATs / EAT / Dasheng`**（第 8 章） | 2D `16×16` 或全频 1D `64×4` 块 | 绝对或 2D 位置编码 | `88M ～ 1.2B` | 75%–80% 无标 SSL 预训练后微调 | 无标泛化最强，已成为现代声景 SOTA 底座 |
| **`ATST-Frame / CED`** (`2309.08153` / `2308.11957`) | `40 ms` 高分辨帧块 / 蒸馏轻 ViT | 解耦位置编码 | `10M ～ 86M` | 帧级师生对比 / 多教师一致集成蒸馏 | `ATST-Frame` 领跑弱监督 SED，`CED` 擅端侧 |

---

<a name="sec-9-3"></a>

## 9.3 声景数据增强、弱/半监督 SED 算法与 `PSDS1 / PSDS2` 零跳步推导

有了强悍的声景编码器，紧接着便撞上通用音频最残酷的数据现实：**标注员听一段 10 秒录音写下“有狗叫、有键盘声”只需 5 秒，但要精确拉出每次犬吠与敲击的 `0.1 s` 起止时间戳框耗时要高出一个数量级**。因此如何用数据增强撑住长尾分布、如何仅凭片段级弱标签逼出精准帧级起止边界、如何把海量无标录音转化为边界监督，以及如何科学验收检测质量，构成了声音事件检测（SED）的四大支柱。

<a name="sec-9-3-1"></a>

### 9.3.1 AudioSet 长尾训练三铁律：SpecAugment、Mixup 与类别均衡采样

在 `AudioSet`（208 万段、527 类，类别样本量从几十条到数十万条横跨四个数量级）上直接跑标准训练几乎必然过拟合头部大类。工业界沉淀出三条不可省略的训练铁律：

1. **频谱增强（SpecAugment，Park et al., `arXiv:1904.08779`）**：直接在对数梅尔频谱图上执行三种低开销几何变形——① **时间扭曲（Time Warping）**沿时间轴微幅弹性拉伸模拟语速/声源节奏变化；② **$m_F$ 条频率掩码**随机将宽度 $f \sim \mathcal{U}(0, F_m)$ 的连续梅尔频带置零（或置均值），迫使模型不依赖单一窄带谐波特征；③ **$m_T$ 条时间掩码**随机遮蔽宽度 $t \sim \mathcal{U}(0, T_m)$ 的连续时间段，强迫上下文补全局部缺失。
2. **线性混合增强（Mixup，Zhang et al., ICLR 2018）**：在计算机视觉里把猫和狗的像素半透明叠在一起会造出自然界不存在的“鬼影图像”，但在空气声学中，**两段声波线性相加正是真实物理世界多声源并发的精确规律**！Mixup 按对称 Beta 分布采样混合权重 $\lambda_{\mathrm{mix}}$，同步对两段输入波形（或线性幅度/功率谱）与多标签目标向量做凸组合：

$$
\lambda_{\mathrm{mix}} \sim \operatorname{Beta}(\alpha_{\mathrm{mix}}, \alpha_{\mathrm{mix}}), \qquad
\tilde{\mathbf{x}} = \lambda_{\mathrm{mix}}\,\mathbf{x}_i + (1 - \lambda_{\mathrm{mix}})\,\mathbf{x}_j, \qquad
\tilde{\mathbf{y}} = \lambda_{\mathrm{mix}}\,\mathbf{y}_i + (1 - \lambda_{\mathrm{mix}})\,\mathbf{y}_j \tag{9-7}
$$

> **符号速译**：$\alpha_{\mathrm{mix}}$ 为 Beta 分布形状参数（AudioSet 声景常取 `0.4` 或 `10.0`）；$\mathbf{x}_i, \mathbf{x}_j$ 为随机配对的两条样本波形或梅尔特征，$\mathbf{y}_i, \mathbf{y}_j \in \{0, 1\}^C$ 为对应多标签真值向量。注意在对数梅尔谱域做 Mixup 时，更贴近声压能量叠加的工程写法是先在波形或线性功率谱上加权混合再取对数。在传统卷积 SED 分支中，还可结合**频域动态卷积 `FDY-CRNN`**（Nam et al., Interspeech 2022），为不同频率带自适应分配动态卷积核权重，解决声谱图沿频轴不满足平移不变性的经典难题。

3. **逆频次类别均衡采样（Balanced Sampling）**：按每个样本所含最稀有类别的出现频次倒数赋采样权 $w_i \propto \sum_{c: y_{i,c}=1} 1 / N_c$，让长尾稀有事件（如玻璃碎裂、烟雾报警器）在每个训练轮次都能获得稳定梯度曝光。

<a name="sec-9-3-2"></a>

### 9.3.2 弱标签鸿沟、`AudioSet-Strong` 真实标本与 MIL 四类池化梯度手算

开源声音事件语料按标注粒度清晰分为三层：**片段级弱标**（`AudioSet` 2,084,320 条 10 s 片段 / 527 类，`FSD50K` `arXiv:2010.00475` 51,197 条 / 200 类）、**帧级强标**（`AudioSet-Strong` `arXiv:2105.07031` 补标了约 `103k` 训练 + `17k` 测试片段的 `0.1 s` 级起止时间框与显式负类）以及**混合半监督基准**（`DESED` 10 类家庭场景：合成强标 + 真实弱标 + 真实无标）。

为了建立对强标签时间结构的真实手感，直接检视仓库中实存的真实标注标本 [`assets/annotations/specimens/07_audioset_strong.tsv`](../assets/annotations/specimens/07_audioset_strong.tsv) 前 7 行（单位：秒，标签为 AudioSet Freebase MID 本体 ID）：

```tsv
segment_id          start_time_seconds  end_time_seconds  label
s9d-2nhuJCQ_30000   0.000               10.000            /m/04rlf
s9d-2nhuJCQ_30000   0.000               10.000            /m/026t6
s9d-2nhuJCQ_30000   2.140               4.870             /m/09x0r
s9d-2nhuJCQ_30000   5.634               6.649             /m/01w250
s9d-2nhuJCQ_30000   6.810               9.850             /m/09x0r
s9d-2nhuJCQ_30000   8.089               9.230             /m/01w250
```

从这份真实强标可以一眼看透复调重叠的严酷现实：同一段 10 秒录音 `s9d-2nhuJCQ_30000` 里，两个稳态背景标签（`/m/04rlf` 音乐、`/m/026t6` 鼓声）从 `0.000 s` 一直铺满到 `10.000 s`；同时人声 `/m/09x0r` 断续出现在 `[2.140, 4.870]` 与 `[6.810, 9.850]`，期间又与另一个短瞬态事件 `/m/01w250` 在 `[8.089, 9.230]` 发生长达 `1.14 s` 的精确重叠！试听仓库中共享增益 `0.55` 的双事件复调真实样本 [ch07_scene_rain_plus_chime.wav](../codes/chapters/ch07/audio/ch07_scene_rain_plus_chime.wav)（`2.40 s`，持续雨声铺底叠钢琴和声；试听前请调低音量）：<audio controls preload="none" src="../codes/chapters/ch07/audio/ch07_scene_rain_plus_chime.wav"></audio>，即可直观体会整段共现弱标与帧级精确时间框之间的巨大鸿沟。

当训练集只有整段弱标签 $y_c \in \{0, 1\}$ 时，弱监督 SED 构成典型的**多实例学习（Multiple Instance Learning, MIL）**问题：整段录音是“包（Bag）”，全部 $T$ 个时间帧是包内“实例（Instance）”。网络先产出逐帧概率 $p_{t,c} \in [0, 1]$，再经**时间池化算子**聚合为片段概率 $\hat{y}_c$ 去算二元交叉熵损失。四类主流池化算子的精确公式如下：

$$
\begin{aligned}
\hat{y}_c^{\mathrm{mean}} &= \frac{1}{T}\sum_{t=1}^{T} p_{t,c}, \qquad
\hat{y}_c^{\mathrm{max}} = \max_{1 \le t \le T} p_{t,c}, \\
\hat{y}_c^{\mathrm{lin}} &= \frac{\sum_{t=1}^{T} p_{t,c}^{2}}{\sum_{t=1}^{T} p_{t,c} + \epsilon}, \qquad
\hat{y}_c^{\mathrm{att}} = \frac{\sum_{t=1}^{T} w_{t,c}\, p_{t,c}}{\sum_{t=1}^{T} w_{t,c} + \epsilon}
\end{aligned} \tag{9-8}
$$

> **符号速译**：$p_{t,c} \in [0, 1]$ 为第 $t$ 帧对事件类 $c$ 的预测概率；$T$ 为总帧数；$\epsilon > 0$ 为防除零平滑项；$w_{t,c} = \operatorname{sigmoid}(g_c(\mathbf{h}_t))$ 或 $\operatorname{softmax}_t(g_c(\mathbf{h}_t))$ 为注意力池化独立分支学出的帧级权重。

**关键机理零跳步推导：为什么 Max Pooling 只更新 1 帧，而 Linear Softmax 自动抑制背景帧？** 记 $S_1 = \sum_{t=1}^T p_{t,c}$、$S_2 = \sum_{t=1}^T p_{t,c}^2$，直接对四种池化算子关于任意单帧概率 $p_{k,c}$ 求偏导：

$$
\frac{\partial \hat{y}_c^{\mathrm{mean}}}{\partial p_{k,c}} = \frac{1}{T}, \qquad
\frac{\partial \hat{y}_c^{\mathrm{max}}}{\partial p_{k,c}} = \mathbb{I}\!\bigl[k = t^*\bigr], \qquad
\frac{\partial \hat{y}_c^{\mathrm{lin}}}{\partial p_{k,c}} = \frac{2 p_{k,c} S_1 - S_2}{S_1^2} = \frac{2 p_{k,c} - \hat{y}_c^{\mathrm{lin}}}{S_1} \tag{9-9}
$$

> **符号速译**：$t^* = \arg\max_t p_{t,c}$ 为全局得分最高的唯一单帧索引；$\mathbb{I}[\cdot]$ 为示性函数。正标签（$y_c = 1$）下梯度上升要增大 $\hat{y}_c$，因此偏导数为正的帧会被拉高，偏导数为负的帧会被**压低**！

**1 分钟 1D 数值手算对拍**：设一段 `4` 帧音频在正标签类别 $c$（$y_c = 1$）上的当前帧概率为 $\mathbf{p} = [0.80,\ 0.50,\ 0.10,\ 0.00]$（前 2 帧是真实事件，后 2 帧是静音背景），代入式 (9-8) 与式 (9-9) 逐帧计算梯度分配：

| 池化算子 | 片段聚合分 $\hat{y}_c$ | 第 1 帧 `0.80` 偏导 | 第 2 帧 `0.50` 偏导 | 第 3 帧 `0.10` 偏导 | 第 4 帧 `0.00` 偏导 | 梯度行为诊断 |
|---|---:|---:|---:|---:|---:|---|
| **Mean Pooling** | `0.350` | `+0.250` | `+0.250` | **`+0.250`** | **`+0.250`** | 把正梯度硬塞给静音背景帧，事件边界糊成整段涂抹 |
| **Max Pooling** | `0.800` | `+1.000` | **`0.000`** | `0.000` | `0.000` | 仅更新最尖 1 帧，丢弃第 2 帧真实持续段，只学出孤立毛刺 |
| **Linear Softmax** | **`0.643`** | **`+0.684`** | **`+0.255`** | **`-0.316`** | **`-0.459`** | **超过 $\hat{y}_c/2 = 0.321$ 的真事件帧获正梯度拉升，低于门槛的背景静音帧自动获负梯度压向 0！** |
| **Attention Pooling** | 依赖 $w_{t,c}$ | 正比于 $w_{1,c}$ | 正比于 $w_{2,c}$ | 随 $w_{3,c} \to 0$ 衰减 | 随 $w_{4,c} \to 0$ 衰减 | 灵活聚焦任意多段事件，但需防注意力权重过早塌缩至单帧 |

这就是工业界弱监督 SED 广泛采用 **Linear Softmax** 与 **Attention Pooling** 的核心数学铁律：在 $S_1 = 1.40, S_2 = 0.90, \hat{y}_c^{\mathrm{lin}} = 0.643$ 时，Linear Softmax 不增任何额外参数，就自动以 $\hat{y}_c^{\mathrm{lin}}/2$ 为自适应分水岭，同步执行“拉升前景事件 + 压制背景静音”双向雕刻！

![图 9-SVG-1：通用音频三维声学差异、弱监督 SED PSDS1/2 碎片盲区与跨卷演进总览](../figures/svg/svg_v3_v2_01_sed_music_lalm.svg)

*图 9-SVG-1 上左与上中直观呈现三维声学分岔与弱监督 SED 的 `PSDS1/2` 容差带如何揭示帧级碎片盲区（右侧音乐表征详见第 16 章，底部多模态语言模型演进详见第 22 章）。*

<a name="sec-9-3-3"></a>

### 9.3.3 Mean Teacher 半监督一致性与 `PSDS1 / PSDS2` 零跳步推导

在 DESED 等真实场景中，无标注录音数量往往是弱标数据的十倍以上。**Mean Teacher**（Tarvainen & Valpola, NeurIPS 2017）将海量无标注真实音频无缝引入帧级边界学习：维护学生模型 $\boldsymbol{\theta}_s$ 与指数滑动平均（EMA）教师模型 $\boldsymbol{\theta}_t$；同一条音频分别施加**强声学扰动**（SpecAugment + Mixup + 时间微移 + 频响滤波）送给学生、施加**弱扰动**送给免梯度教师，在监督损失之外叠加**帧级与片段级双重一致性均方误差**：

$$
\begin{aligned}
\boldsymbol{\theta}_t &\leftarrow \alpha_{\mathrm{mt}}\,\boldsymbol{\theta}_t + (1 - \alpha_{\mathrm{mt}})\,\boldsymbol{\theta}_s, \qquad \alpha_{\mathrm{mt}} \approx 0.999, \\
\mathcal{L}_{\mathrm{MT}} &= \mathcal{L}_{\mathrm{BCE}}^{\mathrm{strong}} + \mathcal{L}_{\mathrm{BCE}}^{\mathrm{weak}} + \omega_{\mathrm{cons}}(e)\left(
\frac{1}{TC}\sum_{t,c}\left(p_{t,c}^{\mathrm{stu}} - \operatorname{sg}\bigl(p_{t,c}^{\mathrm{tea}}\bigr)\right)^2
+ \frac{1}{C}\sum_{c}\left(\hat{y}_c^{\mathrm{stu}} - \operatorname{sg}\bigl(\hat{y}_c^{\mathrm{tea}}\bigr)\right)^2
\right)
\end{aligned} \tag{9-10}
$$

> **符号速译**：$\alpha_{\mathrm{mt}}$ 为教师权重 EMA 平滑系数；$\mathcal{L}_{\mathrm{BCE}}^{\mathrm{strong}}, \mathcal{L}_{\mathrm{BCE}}^{\mathrm{weak}}$ 分别为有强标与有弱标样本的二元交叉熵；$\omega_{\mathrm{cons}}(e)$ 为随训练轮次从 `0` 缓升至峰值的 Sigmoid 升温权重（防冷启动初期教师不准带偏学生）；一致性项同时作用于有标与全部无标真实音频。

训练完成后，如何杜绝传统帧级 `mAP` 或逐帧 `F1` 掩盖“碎段误报”与“跨类混淆”的致命漏洞？**多音事件检测得分（PSDS，Polyphonic Sound Detection Score，Bilen et al., ICASSP 2020；阈值无关版本见 Ebbers et al., DCASE 2022）**通过三条显式物理交集容差准则，将事件框匹配与误报惩罚严格量化：

1. **检测容差准则（DTC，$\rho_{\mathrm{DTC}} \in (0, 1]$）**：检查单条预测框 $D_i$ 是否“纯净”。设同类别所有真值框集合为 $\mathcal{G}_c$，要求交集总时长占预测框自身时长比例 $\frac{|D_i \cap \bigcup_{G \in \mathcal{G}_c} G|}{|D_i|} \ge \rho_{\mathrm{DTC}}$；不达标则该预测框直接判为误报（FP）。
2. **真值容差准则（GTC，$\rho_{\mathrm{GTC}} \in (0, 1]$）**：检查单条真值框 $G_j$ 是否“被完整覆盖”。设通过 DTC 筛选的同类别预测框集合为 $\mathcal{D}_c^{\mathrm{valid}}$，要求交集总时长占真值框自身时长比例 $\frac{|G_j \cap \bigcup_{D \in \mathcal{D}_c^{\mathrm{valid}}} D|}{|G_j|} \ge \rho_{\mathrm{GTC}}$；达标方计为 1 个真正例（TP）。
3. **跨类触发容差（CTTC，$\rho_{\mathrm{CTTC}}$）与跨类惩罚 $\alpha_{\mathrm{CT}} \ge 0$**：对任一未通过 DTC 的误报预测框 $D_{\mathrm{fp}}$，若其与**其他类别**真值框 $G_{\tilde{c}}$ 的交集占自身时长比例 $\ge \rho_{\mathrm{CTTC}}$，即判定为一次**跨类触发（Cross-Trigger, CT）**（例如把吸尘器听成吹风机），并按 $\alpha_{\mathrm{CT}}$ 折算入有效误报率 $e_c^*$。

最终引入跨类表现均衡方差惩罚 $\alpha_{\mathrm{ST}}$ 构造有效真阳性率（eTPR）$r_{\mathrm{eff}}(e)$，并在每小时误报率区间 $[0, e_{\max}]$（标准取 `100` 次/小时）上求归一化积分：

$$
\begin{aligned}
e_c^* &= e_{\mathrm{FP}, c} + \alpha_{\mathrm{CT}}\, \bar{e}_{\mathrm{CT}, c}, \qquad
r_{\mathrm{eff}}(e) = \max\!\bigl(0,\; \mu_{\mathrm{TPR}}(e) - \alpha_{\mathrm{ST}}\,\sigma_{\mathrm{TPR}}(e)\bigr), \\
\mathrm{PSDS} &= \frac{1}{e_{\max}}\int_{0}^{e_{\max}} r_{\mathrm{eff}}(e)\,\mathrm{d}e
\end{aligned} \tag{9-11}
$$

> **符号速译**：$e_{\mathrm{FP}, c}$ 为类别 $c$ 每小时常规误报率，$\bar{e}_{\mathrm{CT}, c}$ 为类别 $c$ 对其他类的跨类误报均值，$e_c^*$ 为有效误报率（eFPR）；$\mu_{\mathrm{TPR}}(e)$ 与 $\sigma_{\mathrm{TPR}}(e)$ 分别为有效误报率 $e$ 下跨全部类别的真正率均值与标准差；$r_{\mathrm{eff}}(e)$ 为扣减偏科方差后的有效真阳性率（eTPR）；$e_{\max} = 100$ 次/小时为横轴积分上限。当模型全类别均衡（$\sigma_{\mathrm{TPR}} = 0$）且零跨类触发（$\alpha_{\mathrm{CT}} = 0$）时，PSDS 精确退化为宏观局部 ROC 曲线下面积。

DCASE 基准由此确立了两套物理目标截然不同的互补指标——解释为何 **`PSDS1` 偏重精准时间戳定位，而 `PSDS2` 偏重事件类别区分**：

| 场景协议 | $\rho_{\mathrm{DTC}}$ | $\rho_{\mathrm{GTC}}$ | $\rho_{\mathrm{CTTC}}$ | $\alpha_{\mathrm{CT}}$ | $\alpha_{\mathrm{ST}}$ / $e_{\max}$ | 物理考核重心与典型业务 |
|---|---:|---:|---:|---:|---:|---|
| **`PSDS1`**（精准时间定位优先） | **`0.7`** | **`0.7`** | `—` | **`0.0`** | `1.0` / `100` | 框纯度与覆盖率均要求 `>= 70%`，不额外罚跨类；适合实时告警、打点与工业故障定位 |
| **`PSDS2`**（精准类别区分优先） | `0.1` | `0.1` | **`0.3`** | **`0.5`** | `1.0` / `100` | 只需 `10%` 粗略重合即算命中心，但对 `>= 30%` 跨类混淆施加 `0.5×` 重罚；适合易混声源分类与监控 |

**15 秒口算反例（揭穿帧级指标盲区）**：设警报真值持续 `[2.0, 4.0] s`（总长 `2.0 s`）。① 模型 A 断续报出 4 个 `0.3 s` 碎段（合计 `1.2 s` 落在真值内），帧级精确率 `100%`、帧级召回率 `60%`，但在 `PSDS1` 下总覆盖 `1.2/2.0 = 0.60 < 0.70` 未达 GTC，直接记 **`0` 个 TP**；② 模型 B 报出一条两端各多溢 `0.5 s` 的过宽框 `[1.5, 4.5] s`（长 `3.0 s`），帧级召回 `100%`、精确率 `66.7%`，但在 `PSDS1` 下纯度 `2.0/3.0 = 0.667 < 0.70` 连第一道 DTC 都未过，直接判 **`1` 个 FP 且 `0` 个 TP**！而若直接把片段级弱标输出广播到全部 $T$ 帧（例如 `40` 帧中事件仅占 $T_{\mathrm{pos}} = 8$ 帧），帧级交并比与 F1 会立即塌缩为：

$$
\mathrm{IoU}_{\mathrm{frame}} = \frac{T_{\mathrm{pos}}}{T} = \frac{8}{40} = 0.20, \qquad
\mathrm{F1}_{\mathrm{frame}} = \frac{2 T_{\mathrm{pos}}}{T_{\mathrm{pos}} + T} = \frac{16}{48} \approx 0.33 \tag{9-12}
$$

> **符号速译**：$T_{\mathrm{pos}}$ 为真实事件持续帧数，$T$ 为整段音频总帧数。此外，面对像 `v4_05_af1_sed_counting.ogg` 这类快拍重复事件计数，任何 SED 或音频编码器的输出帧率 $f_r$ 还必须守住**事件计数奈奎斯特下界**（相邻事件间隔 $\Delta t_{\mathrm{event}}$ 之间至少留出 1 帧低谷，否则连续敲击会粘连合并）：

$$
f_r \ge \frac{2}{\Delta t_{\mathrm{event}}} \tag{9-13}
$$

> **符号速译**：$f_r$ 为帧级检测输出速率（`Hz`），$\Delta t_{\mathrm{event}}$ 为相邻瞬态事件的最小间隔（`s`）。若敲击间隔 `100 ms`，最低需要 `20 Hz` 输出速率；若下采过度压至 `10 Hz` 以下，波谷会被彻底填平导致计数崩塌（如图 161 所示）。

![图 161：高频脉冲多帧率时间池化合并曲线与多事件复调场景二维计数准确率塌陷热图](../figures/fig161_ch07_event_counting_polyphonic_blindspot.png)

*图 161 左栏直观刻画帧率从 `50 Hz` 降至 `12.5 Hz` 与 `3 Hz` 时高频脉冲波谷被填平的过程，右栏热图则揭示并发复调声源数 $K$ 从 `1` 增至 `4` 时的计数断崖。*

---

<a name="sec-9-4"></a>

## 9.4 开放词汇声音事件检测前沿：DASM、FlexSED 与 COSED

传统 SED 即使在 `DESED` 10 类或 `AudioSet-Strong` 400+ 类上把 `PSDS1` 做到极致，一旦上线遇到训练词表之外的新需求——例如“工厂传动带打滑异响”、“无人机螺旋桨靠近”或“铁门生锈吱呀声”——固定维度分类头就彻底失灵。2025 至 2026 年，**开放词汇声音事件检测（Open-Vocabulary Sound Event Detection, OV-SED）**借语言或音频查询动态驱动帧级定位，涌现出 **DASM**、**FlexSED** 与 **COSED** 三大代表架构。

<a name="sec-9-4-1"></a>

### 9.4.1 `DASM`（`arXiv:2507.16343`）：音文双模态查询与粗细双流解码器

**DASM**（Detect Any Sound Model，`arXiv:2507.16343`）统一了文本描述查询与音频示例查询两种开放交互模式，其精确模块流如图 PF-V4-131 所示：

![图 PF-V4-131：DASM 开放词汇多模态查询、粗细双流声学编码与跨模态事件解码器原图（源自 arXiv:2507.16343）](../figures/papers/v4_pool/PF-V4-131_dasm.png)

*图 PF-V4-131 原图导读（`arXiv:2507.16343`）：(b) 右上 `Query Generation Module` 支持用户任选文本提示（`"Sound of + Machine/Speech/Horn/Sheep"` 过 `CLAP text encoder`）或示例录音（过 `CLAP audio encoder`）生成开放事件查询向量；(a) 左侧 `Audio Encoder` 对输入梅尔谱分走双路——上方 `Backbone` 抽全局语义并经 `Upsample` 得 `Coarse-grained Audio Features`，下方轻量 `CNN` 保留高时间分辨 `Fine-grained Audio Features` 后逐帧相加；中部 `Dual-Stream Decoder` 由 `Cross-Modality Event Decoder`（详图 (c)：2 层 Self-Attention → Cross-Attention 以音频特征作 K/V → FFN）精炼查询向量，与 `Context Network` 帧特征逐点交互，同步输出包含 `Base Classes` 与 `Novel Classes` 的片段级与帧级预测。*

DASM 的核心工程洞见在于**粗细特征分工与查询精炼解耦**：单靠预训练 Transformer 骨干上采特征难以对齐毫秒级起止边，单靠浅层 CNN 又缺乏开放语义泛化力；将两者相加送入 `Context Network`，同时让静态 CLAP 查询先与当前整段音频的粗粒特征做 2 层跨注意力交互（适配当前录音的真实声学语境），显著缓解了未见新类别的域偏移问题。

<a name="sec-9-4-2"></a>

### 9.4.2 `FlexSED`（`arXiv:2509.18606`）：AdaLN 条件调制与 LLM 语义负类查询过滤

**FlexSED**（`arXiv:2509.18606`）将文本查询注入做得更加轻量优雅，并一举揪出了开放词汇 SED 训练期最隐蔽的一颗暗雷——**假负类查询污染**，完整机制如图 PF-V4-132 所示：

![图 PF-V4-132：FlexSED 冻结 CLAP 文本查询 AdaLN 条件解码器与训练期负类语义过滤策略原图（源自 arXiv:2509.18606）](../figures/papers/v4_pool/PF-V4-132_flexsed.png)

*图 PF-V4-132 原图导读（`arXiv:2509.18606`）：(a) `Overall Framework` 中混合音频先过 `FlexSED Encoder` 抽取无条件共享声学表征，再由冻结 `CLAP Text Encoder` 编码 `"The sound of {...}"` 得到查询向量 `Q`，通过自适应层归一化 `AdaLN` 注入 `FlexSED Decoder` 输出对应类别的逐帧起止预测；(b) `FlexSED Block` 细化虚线所示 decoder-only 算子——`Q` 经 `AdaLN` 映射为每层 `Self-Attention` 与 `MLP` 前后的 `scale, shift` 调制系数与残差 `gate` 门控；(c) 右侧 `Query Sampling Strategy Used During Training` 展示最关键的数据防污染策略——当音频已标正类为 `Children playing` 与 `Truck horn` 时，借助大语言模型语义过滤，将未标候选池里语义高度重叠的 `Kid speaking` 划掉剔除，仅保留真正语义无关的 `Rain` 作为负查询参与训练！*

试想如果没有图 (c) 的负类语义过滤：一段含 `Children playing` 的录音里十有八九伴随孩子说话声，只因原数据标注体系没勾选 `Kid speaking`，朴素随机采样便会把 `Kid speaking` 当作负例强行压成 `0`，直接撕裂开放文本嵌入空间！通过语义冲突过滤剔除近义/蕴含未标类，FlexSED 在零样本新类上的 `PSDS1` 与边界定位精度实现跃升。

<a name="sec-9-4-3"></a>

### 9.4.3 `COSED`（`arXiv:2609.30083`）：解耦定位与开放检索的新一代基准

**COSED**（`arXiv:2609.30083`）进一步反思了 DASM 与 FlexSED 共同面临的训练数据瓶颈：纯帧级强标数据（AudioSet-Strong）类别仍局限于数百个，而开放自然语言音频字幕数据集虽词汇海量却无帧时间戳。COSED 系统性地统一了强标、弱标与自然语言字幕多源监督，在架构上清晰解耦“声学事件边界分割提案”与“开放语言语义对齐评分”，使系统在保持高时间定位精度的同时能够平滑泛化至任意细粒度自由文本查询，确立了截至 2026 年的开放词汇 SED 新标杆。

| 开放词汇 SED 代表 | 支持查询模态 | 查询融合核心算子 | 攻克的核心工程痛点 | 适用边界 |
|---|---|---|---|---|
| **`DASM`** (`2507.16343`) | 文本提示 + 示例音频 | 粗细双流编码器 + 2 层 Cross-Modality Decoder | 支持“给一段示例音找同类声”，兼顾语义与边界 | 双流编码与跨注意解码计算开销略高 |
| **`FlexSED`** (`2509.18606`) | 开放自然语言文本 | 共享编码器 + 解码器 `AdaLN (scale/shift/gate)` | LLM 负类查询过滤根治近义未标假负例污染 | 每次新查询需跑轻量解码器分支 |
| **`COSED`** (`2609.30083`) | 任意细粒度开放文本 | 事件定位与语义检索解耦 + 多源强/弱/字幕联合 | 打破强标小词表天花板，大幅抬升新类定位基线 | 极短重叠微弱事件的零样本召回仍受限信噪比 |

上面三款开放词汇 SED 都不约而同地依赖同一个跨模态语义底座——**CLAP（Contrastive Language-Audio Pretraining）**。下一节我们彻底拆解音文对比学习从初代到 `CLAP2 NaFlex` 的全栈演进。

---

<a name="sec-9-5"></a>

## 9.5 音文对比学习（CLAP 家族）全栈剖析

对比语言-音频预训练（**CLAP**）彻底打破了固定类别线性分类头的束缚：通过双塔编码器把任意音频与任意自然语言描述投射到同一个单位超球面，将零样本分类、文本搜音效、音效配字幕以及开放词汇 SED 提示编码统一为一次余弦相似度点积。

<a name="sec-9-5-1"></a>

### 9.5.1 对称 InfoNCE 零跳步推导、可学习温度与批内假负例问题

设一个微批次包含 $B$ 对匹配的音频与文本描述，经音频编码器、文本编码器与投影头输出后执行 $L_2$ 单位球归一化，得单位向量 $\hat{\mathbf{a}}_i, \hat{\mathbf{t}}_j \in \mathbb{S}^{d-1}$。成对余弦相似度 $S_{ij} = \hat{\mathbf{a}}_i^\top \hat{\mathbf{t}}_j$ 除以可学习温度标量 $\tau_{\mathrm{logit}} > 0$ 得到对数几率矩阵 $L_{ij}$，再沿“音找文”行方向与“文找音”列方向计算对称交叉熵平均：

$$
\begin{aligned}
\hat{\mathbf{a}}_i &= \frac{\mathbf{a}_i}{\lVert\mathbf{a}_i\rVert_2}, \qquad
\hat{\mathbf{t}}_j = \frac{\mathbf{t}_j}{\lVert\mathbf{t}_j\rVert_2}, \qquad
L_{ij} = \frac{\hat{\mathbf{a}}_i^\top \hat{\mathbf{t}}_j}{\tau_{\mathrm{logit}}}, \\
\mathcal{L}_{\mathrm{CLAP}} &= -\frac{1}{2B}\sum_{i=1}^{B}\left(
\ln\frac{\exp(L_{ii})}{\sum_{k=1}^{B}\exp(L_{ik})}
+ \ln\frac{\exp(L_{ii})}{\sum_{k=1}^{B}\exp(L_{ki})}
\right)
\end{aligned} \tag{9-14}
$$

> **符号速译**：$\hat{\mathbf{a}}_i, \hat{\mathbf{t}}_j \in \mathbb{S}^{d-1}$ 为单位化音频与文本嵌入；$S_{ij} = \hat{\mathbf{a}}_i^\top \hat{\mathbf{t}}_j \in [-1, 1]$ 为余弦相似度；$\tau_{\mathrm{logit}} > 0$ 为可学习温度标量（收敛稳态典型值约 `0.07`）；$B$ 为当前批次音文配对数。退化自检：当所有向量彼此正交（$S_{ij} \equiv 0$）时，式 (9-14) 精确退化为随机均匀猜测熵 $\ln B$。

**15 秒手算温度边距与难负例 73× 聚焦**。设 $B = 2$，正配对余弦相似度 `0.8`、难负例 `0.6`（边距仅 `0.2`）。不缩放（$\tau_{\mathrm{logit}} = 1.0$）时正配对概率仅 $e^{0.2}/(1+e^{0.2}) \approx \mathbf{55.0\%}$；降到 $\tau_{\mathrm{logit}} = 0.1$ 后边距放大 `10×`，正配对概率跃升至 $e^{2.0}/(1+e^{2.0}) \approx \mathbf{88.1\%}$！在稳态 $\tau_{\mathrm{logit}} = 0.07$ 下，难负例（$S_{ij} = 0.35$，警笛 vs 警报）相对易负例（$S_{ik} = 0.05$，警笛 vs 钢琴）承受的排斥权重之比为 $\exp((0.35 - 0.05)/0.07) \approx \mathbf{72.7\times}$，自动将优化火力聚焦在易混边界上。

**温度下界硬截断纪律**。对式 (9-14) 关于温度 $\tau_{\mathrm{logit}}$ 求导可知：只要正配对相似度 $S_{ii}$ 高于当前批次的后验加权均值，梯度方向就恒将 $\tau_{\mathrm{logit}}$ 持续推向 `0`。若放任其无下界滑落，指数项 $\exp(L_{ii})$ 很快触发数值溢爆与梯度爆炸，因此工程实现**必须将 $\ln(1/\tau_{\mathrm{logit}})$ 截断在显式上限（常取 $\ln 100$，即锁死 $\tau_{\mathrm{logit}} \ge 0.01$）**。

![图 35：CLAP 批内音文余弦相似度矩阵与训练中段/后期 InfoNCE 温度梯度调控](../figures/fig35_ch07_clap_infonce_matrix.png)

*图 35 左栏红框标出决定超球面分类边界的难负例对（雨声/脚步、狗吠/警笛），右栏曲线显示训练中段难负例推力在 $\tau_{\mathrm{logit}} \approx 0.12$ 附近达峰，收敛后期在 `0.07` 处趋于平稳。*

**批内假负例（False Negatives）隐患**。对称 InfoNCE 默认矩阵全部非对角线元素 $(i, j)$（$i \neq j$）都是严格负样本。然而在大批次训练（例如单步 $B = 1{,}024$ 或 $4{,}096$）中，随机抽取的音频里极可能同时出现 5 条“雨声”或 8 条“人声谈笑”！标准 InfoNCE 却强迫第 1 条雨声嵌入与第 2 条雨声字幕在超球面上互相排斥，导致语义空间出现局部撕裂与泛化天花板——工程上常借助文本去重采样、软语义相似目标或 **MGA-CLAP / SigLIP** 式难负例过滤予以缓解。

<a name="sec-9-5-2"></a>

### 9.5.2 `LAION-CLAP` 与 `MS-CLAP`：超 10 秒变长特征融合（AFF）与关键词扩写

音文对比学习早期由 **`CLAP`**（Elizalde et al., `arXiv:2206.04769`）、开源旗舰 **`LAION-CLAP`**（Wu et al., `arXiv:2211.06687`）与微软扩展版 **`MS-CLAP`**（`arXiv:2309.05767`，将音文对扩至 `4.6M` 并强化多语与字幕泛化）共同奠基。如图 PF-63 所示，`LAION-CLAP` 精准攻破了早期音文预训练的两大工程死结：

1. **关键词扩写（Keyword-to-Caption Augmentation）**：早期纯字幕数据集规模极小（`AudioCaps` 仅约 `46k`、`Clotho` `arXiv:1910.09387` 仅数千条），绝大多数音频只有枯燥标签串（如 `"dog, bark, outdoor"`）。`LAION-CLAP` 利用语言模型将海量关键词自动改写为流畅自然语言句，把训练语料扩增至 `LAION-Audio-630K`（后续 `AudioSetCaps` `arXiv:2411.18953` 与 `ReCLAP` `arXiv:2409.09213` 更进一步用多模态大模型与描述改写提示提升语义密度）。
2. **超 10 秒变长音频的注意力特征融合（Attention Feature Fusion, AFF）**：面对像 `v4_05_clotho_01.ogg`（`21.17 s`）这类超过 10 秒的录音，简单截断前 10 秒会丢弃后半关键事件，直接把整段降采样压进 10 秒又会糊掉局部瞬态。`LAION-CLAP` 设计了双路融合：短于 `10 s` 走 `Repeat + Pad`；超过 `10 s` 则从前/中/后三段各随机切取 **`3` 段 `10 s` 局部切片**，同时将整段全局降采样为 **`1` 份 `10 s` 宏观概览**，经首层 `Conv2D` 与 `Merge Conv2D` 拼合后由 AFF 门控融为一体：

![图 PF-63：LAION-CLAP 跨模态对比预训练、关键词扩写与多分辨率特征融合架构原图（CC BY 4.0，源自 arXiv:2211.06687 Fig. 1）](../figures/papers/tier1/PF-63.png)

*图 PF-63 原图导读（Wu et al., 2022，`arXiv:2211.06687` Fig. 1，CC BY 4.0）：左上角清晰呈现 $T \le 10\ \mathrm{s}$ 的 `Repeat + Pad` 路径与 $T > 10\ \mathrm{s}$ 的 `3 × 10-sec` 局部切片加 `10-sec downsample` 全局双路径，经 `Merge Conv2D` 与 `Attention Feature Fusion` 送入 `Other Encoder Layers`（如 HTS-AT）和 `MLP Layer`；右上角展示 `Keyword-to-Caption Augmentation` 与 $n \times n$ 对称相似度矩阵；下半部分展示零样本分类提示匹配（`"This is a sound of ..."`）与有监督线性微调两种部署范式。*

记融合前局部切片特征图为 $\mathbf{X}_{\mathrm{loc}}$、全局降采样特征图为 $\mathbf{X}_{\mathrm{glob}}$，AFF 借局部逐点卷积分支 $\mathcal{B}_{\mathrm{loc}}$ 与全局平均池化分支 $\mathcal{B}_{\mathrm{glob}}$ 动态计算逐元素融合权重 $\alpha_{\mathrm{aff}} \in (0, 1)$：

$$
\alpha_{\mathrm{aff}} = \sigma\!\Bigl(\mathcal{B}_{\mathrm{loc}}(\mathbf{X}_{\mathrm{loc}} + \mathbf{X}_{\mathrm{glob}}) + \mathcal{B}_{\mathrm{glob}}(\mathbf{X}_{\mathrm{loc}} + \mathbf{X}_{\mathrm{glob}})\Bigr), \qquad
\mathbf{X}_{\mathrm{fused}} = \alpha_{\mathrm{aff}} \odot \mathbf{X}_{\mathrm{loc}} + (1 - \alpha_{\mathrm{aff}}) \odot \mathbf{X}_{\mathrm{glob}} \tag{9-15}
$$

> **符号速译**：$\sigma(\cdot)$ 为 Sigmoid 门控；$\mathcal{B}_{\mathrm{loc}}$ 提取局部时频细节上下文，$\mathcal{B}_{\mathrm{glob}}$ 提取整段宏观声场上下文；$\odot$ 为逐元素乘积。当局部出现突发清脆瞬态时 $\alpha_{\mathrm{aff}} \to 1$ 偏向高清切片，面对全局稳态背景时 $\alpha_{\mathrm{aff}} \to 0$ 偏向全局概览。

<a name="sec-9-5-3"></a>

### 9.5.3 全局池化倒序盲区、`T-CLAP` 与 `MGA-CLAP` 细粒度模态共享码本

尽管 `LAION-CLAP` 与 `MS-CLAP` 在整段检索与零样本分类上大获成功，但双塔架构末端习惯性的**全局平均池化**埋下了一道致命结构死穴——**时间顺序彻底蒸发（“倒序不变”盲区）**！设两段录音包含完全相同的声学事件帧集合，仅播放先后顺序颠倒（例如“先碎玻璃后惊呼”与“先惊呼后碎玻璃”），由于向量加法满足交换律，两者全局均值嵌入精确重合：

$$
\bar{\mathbf{a}}_{A\to B} = \frac{1}{T}\sum_{t=1}^{T}\mathbf{a}_{A\to B}[t]
= \frac{1}{T}\sum_{t=1}^{T}\mathbf{a}_{B\to A}[t] = \bar{\mathbf{a}}_{B\to A}, \qquad
\cos\!\bigl(\bar{\mathbf{a}}_{A\to B},\, \bar{\mathbf{a}}_{B\to A}\bigr) = 1.0 \tag{9-16}
$$

> **符号速译**：$\mathbf{a}_{A\to B}[t], \mathbf{a}_{B\to A}[t]$ 为两段倒序音频在第 $t$ 帧的特征向量。**10 秒纯整数手算**：设 2 帧特征，音频 1 为 `[(2,0), (0,2)]`，音频 2 倒序为 `[(0,2), (2,0)]`。全局平均池化后两者同为 **`(1, 1)`**，余弦恒等于 **`1.0`**，完全分不清先后；只有保留帧序列展平或引入时序感知对齐，两者点积才变为 `0`（完全正交可分）！试听共享增益 `0.55` 的真实人声时序对照 [ch07_temporal_order_ab_vs_ba.wav](../codes/chapters/ch07/audio/ch07_temporal_order_ab_vs_ba.wav)（`2.40 s`，前半“男声后女声” vs 后半“女声后男声”；试听前请调低音量）：<audio controls preload="none" src="../codes/chapters/ch07/audio/ch07_temporal_order_ab_vs_ba.wav"></audio>，人耳一听即分先后，而朴素全局平均池化对此几乎完全失明。

为破解“词袋倒序盲区”与“粗粒整段对齐不擅细粒度接地”两大痛点，社区相继推出两项关键升级：

- **`T-CLAP`（Temporal-Enhanced CLAP，Yuan et al., `arXiv:2404.17806`）**：在对比训练中专门构造**时序反转与事件换序硬负例**（例如把 `"A dog barks followed by a siren"` 改写为 `"A siren followed by a dog barking"`），同时强化音频端时序位置编码，迫使对比空间显式编码先后因果关系；另见 **`Text-Prompted CLAP`**（`arXiv:2607.25085`）将文本条件直接注入音频提取过程实现按需聚焦。
- **`MGA-CLAP`（Modality-shared Granularity-Adaptive CLAP，`arXiv:2408.07919`）**：如图 PF-V4-102 所示，它用三项精妙算子在不依赖任何帧级强标签的前提下同时打通了细粒度帧-词对齐与全局检索。

![图 PF-V4-102：MGA-CLAP 局部感知块、模态共享码本稀疏聚合与难负例引导对比架构原图（CC BY 4.0，源自 arXiv:2408.07919）](../figures/papers/v4_pool/PF-V4-102_mga_clap.png)

*图 PF-V4-102 原图导读（`arXiv:2408.07919`，CC BY 4.0）：(a) 总览流程中，文本经 `Text Encoder` 输出词级特征、音频经 `N-1` 层 `Vanilla Block` 接顶层 **`Locality-aware Block`**（详图 (c)：去掉全局跨帧注意力以保留单帧独立局部性，仅留线性投影与 FFN）输出高局部性帧特征；两路特征进入同一套 **`Modality-shared Codebook`** 驱动的 `Aggregator`（详图 (b)：词/帧特征与共享码字算内积矩阵 → 沿时间/词轴做 `Max pool` → 经 `Sparsemax` 筛出极稀疏的激活语义原语 → 加权码字输出 `Clip/Caption Features`）；右侧相似度矩阵配合 **`Hard-negative Guided Loss`** 加重语义相近负例惩罚，使单个音频帧天然能直接响应对应文本事件词！*

<a name="sec-9-5-4"></a>

### 9.5.4 `CLAP2 NaFlex` 与 `LAION-Audio-XL`（`arXiv:2611.11592`）：告别 10 秒定长裁剪的 Web 级缩放范式

即使 `LAION-CLAP` 引入了 3 切片 + 1 降采样的 `AFF` 融合，本质上仍是在 `10 s` 固定窗口里做妥协——面对 `2 s` 短脉冲（如玻璃碎裂）会填充大量无意义重复帧浪费算力，面对 `28 s` 复杂长声景又不得不丢失随机切片之间的连续演化信息。2026 年末发布的 **`LAION-Audio-XL` 与 `CLAP2 NaFlex`**（`arXiv:2611.11592`）从**十亿级数据管线**与**原生灵活分辨率打包架构**两头同时发力，将音文对比学习推入 Web-Scale 缩放新时代。

![图 PF-V4-105：LAION-Audio-XL 十亿级原始音频采集、三级去重、多模态双模型字幕与 3.65 亿最终语料管线原图（CC BY 4.0，源自 arXiv:2611.11592）](../figures/papers/v4_pool/PF-V4-105_laion_audio_xl_clap2.png)

*图 PF-V4-105 原图导读（`arXiv:2611.11592`，CC BY 4.0）：从左至右完整呈现 Web 级音文语料的六步工业炼钢链路——① 从 Zenodo、Internet Archive、Freesound、OpenSLR、YouTube、Common Crawl 等多元开源源采集并统一转为 `32 kHz 16-bit` 单声道切段，得初始池 **`1.48B` 样本 / `11.2M` 小时**；② 过滤静音段并经 `Hash matching + Fingerprint + SemDeDup` 三级去重且严格剔除全部评测集防泄露，收敛至 **`1.28B` 样本 / `7.96M` 小时**；③ 经分类体系、语种、说话人、情绪、音乐、物种六维元信息标注筛选出高多样性 **`500M` 样本 / `3.38M` 小时**；④ 由 `Qwen3-Omni` 与 `MOSS-Audio` 双大模型分别生成短字幕（`12 ± 3` 词）与长字幕（`29 ± 11` 词），共标注 `471M` 条并与已有优质人工标注合流为 `500M / 3.35M h`；⑤ 最终保留时长 `<= 30 s` 片段，沉淀出 **`365M` 样本 / `1.39M` 小时** 的 **`LAION-Audio-XL`** 超大音文语料库。*

在模型侧，**`CLAP2 NaFlex`（Native-Resolution / Flexible-Aspect ViT）** 彻底抛弃了“强行裁切或重复填充至 `10 s` 固定栅格”的历史包袱：

- **原生纵横比变长分块**：输入音频不再缩放或截断，按真实时长（从不足 `1 s` 到完整 `30 s`）提取梅尔谱并切分为与时长成正比的可变数量 $N_i$ 个二维 `16×16` 谱块，消除时间扭曲与重复拼接伪影；
- **2D 分数坐标旋转位置编码与无填充打包**：采用支持任意网格比例的 `2D` 分数坐标位置编码，并将批次内多条长短不一的音频谱块紧密拼接为紧凑变长序列，配合精确边界隔离计算注意力，彻底杜绝零填充算力浪费；
- **可预测的 Web-Scale 缩放律**：依托 `365M` 音文对与 `NaFlex ViT`（提供从轻量 `27M` 到旗舰 `340M` 多档容量），`CLAP2` 证明音文对比学习在跨越数亿对规模时依然遵循平滑幂律收益，在零样本声景分类、跨时长音频检索与多域通用表征上全面刷新开源 CLAP 家族上限。

**表 9-2：音文对比学习（CLAP 家族）七款代表架构全栈对比总表**

| CLAP 家族成员与出处 | 音频编码主干与变长机制 | 文本编码主干与字幕源 | 训练数据规模 | 核心创新机制 | 典型适用边界与局限 |
|---|---|---|---|---|---|
| **初代 `CLAP`** (`2206.04769`) | `CNN14` 固定窗口 | `BERT` | `128k` 音文对 | 首次系统验证自然语言监督零样本声景分类 | 数据规模较小，长音频与细粒度偏弱 |
| **`LAION-CLAP`** (`2211.06687`) | `HTS-AT / PANNs` + **`AFF`（3×10s + 降采样）** | `RoBERTa` + 关键词扩写 | `630K` 音文对 | 开源生态基石，AFF 缓解超 10 s 截断失真 | 全局池化丢失事件先后序；10 s 切片仍失连续性 |
| **`MS-CLAP`** (`2309.05767`) | 升级音频编码器（支持多变长窗口） | 大规模预训练语言底座 | **`4.6M`** 音文对 | 大规模多源音文扩充与多任务兼容 | 批内假负例与细粒度帧边界定位非设计重心 |
| **`T-CLAP`** (`2404.17806`) | 强化时序位置编码音频塔 | 时序对比文本塔 | AudioCaps / Clotho + 硬负例 | 构造事件倒序/换序硬负例破解词袋盲区 | 依赖合成时序硬负例覆盖面 |
| **`MGA-CLAP`** (`2408.07919`) | 顶层 **`Locality-aware Block`** | 共享码本稀疏聚合 | 开源音文对（无帧强标） | 模态共享码本 + Sparsemax + 难负例引导 | 极短重叠瞬态精度仍逊于强标监督 SED |
| **`ReCLAP / TP-CLAP`** (`2409.09213` / `2607.25085`) | 双塔或文本条件音频塔 | LLM 声学改写提示 / 文本引导 | 扩写增强音文对 | 借详细声学描写提示或文本条件提升零样本区分 | 依赖高质量文本提示改写模板 |
| **`CLAP2 NaFlex`** (`2611.11592`) | **`NaFlex ViT`（`27M–340M`）变长无裁切打包** | 多粒度短/长双字幕对齐 | **`365M` 样本 / `1.39M h`** | 消除 `10 s` 固定裁剪失真，验证十亿级音文缩放律 | 整段嵌入仍属判别式检索，多跳逻辑问答交后续大模型 |

---

<a name="sec-9-6"></a>

## 9.6 失效边界总表、卷一全卷收官、配套练习与延伸阅读

<a name="sec-9-6-1"></a>

### 9.6.1 全章核心机制失效边界总表

| 核心机制 | 一句话可证伪失效边界 | 工程替代或补救手段 |
|---|---|---|
| **`AST` 直接套 10 秒全谱** | `128×1000` 梅尔谱切出 `1,188` 块，二次注意力矩阵超 `141 万` 项触发显存与过拟合墙 | 切换 `PaSST` 结构化 Patchout（算力降 `~4×`）、`HTS-AT` 分层线性窗口或 `EAT/Dasheng` 高掩码底座 |
| **弱监督 SED 均值 / 最大池化** | 均值池化给静音帧送正梯度导致涂抹，最大池化只更新 1 帧导致长事件塌成孤立毛刺 | 改用线性 Softmax 池化（式 `9-8/9-9`，对背景帧自动给负梯度）或注意力池化，联合 `Mean Teacher` |
| **单看帧级指标验收 SED** | 4 个 `0.3 s` 碎段帧级召回 `60%` 却因未达 `GTC=0.7` 在 `PSDS1` 下完全归零 | 并报 `PSDS1`（精准时间边界）与 `PSDS2`（跨类区分），叠加中值滤波与强弱标联合训练 |
| **开放词汇 SED 随机采负查询** | 把未标但语义重叠的类别（如正类 `Children playing` 下采 `Kid speaking`）当负例污染梯度 | 采用 `FlexSED` LLM 语义冲突负类过滤，或 `COSED` 多源强/弱/字幕解耦对齐 |
| **全局池化 `CLAP` 做先后因果判断** | 两段倒序音频在式 `(9-16)` 下池化余弦恒等于 `1.0`，完全丧失事件先后时间序 | 检索切至 `T-CLAP` / `MGA-CLAP`，复杂多跳时序因果问答交由保序帧序列音频大模型（第 22 章起） |
| **固定 `10 s` 裁剪 `CLAP` 处理长短极端音频** | 截断 `20 s+` 声景腰斩后半事件，重复填充 `2 s` 脉冲浪费算力并引入周期伪影 | 采用 `LAION-CLAP` 多分辨率 `AFF`（式 `9-15`）或升级 `CLAP2 NaFlex` 变长动态打包 |
| **超低帧率前端做高频事件计数** | 敲击间隔 `100 ms` 需 `>= 20 Hz`（式 `9-13`），过低帧率必填平波谷导致漏数合并 | 遵守事件计数奈奎斯特下界，保持高帧率检测分支或按需局部高分辨率回看 |

> **《卷一》完美收官 & 跨卷导航接力棒**：至此，《卷一 · 声学物理、前端门控、神经编解码与通用表征》（第 1～9 章）圆满闭环——我们从物理声压、采样与时频前端出发，一路跨越了因果降噪与回声消除、低功耗唤醒与端点门控、五大连续神经编码器、四代神经音频编解码器与连续 Audio-VAE、六大无标注自监督表征与潜空间 JEPA，最终在本章彻底打通了通用声景编码器、弱/半监督与开放词汇 SED 以及音文对比学习 CLAP 全栈！接下来你可以按三条清晰路线继续攀登：
>
> - **开启《卷二》语音识别与多语核心主干**：紧接下一章 [第 10 章 · 流式与长音频语音识别核心算法引擎](10_streaming-asr-core-algorithms.md)，攻克流式转写、强制对齐（第 12 章）、同声传译（第 13 章）与多说话人分离（第 14～15 章）；
> - **深入音乐声学与乐理表征**：直奔 [第 16 章 · 音乐信息检索（MIR）与音乐理解大模型](16_music-mir-and-music-understanding-lms.md)，系统拆解十二平均律、对数恒定 Q 频谱变换、色度图与 `MERT / MuQ / Music-Flamingo`；
> - **迈向通用音频语言模型与全模态 Thinker**：衔接 [第 22 章](22_omni-thinker-flagships-continuous-zero-forget.md) 及后续全模态主干架构专章，看通用声学编码器与语言主干如何合体走向听懂万物的统一智能。

<a name="sec-9-6-2"></a>

### 9.6.2 本章核心练习题干（E09-01 ～ E09-05）

> 以下为本章 5 道防剧透核心题干（采用唯一 v4 章节锚点 `q-v4-ch09-01`～`05` 防跨卷撞号，完整解析见卷七对应独立习题册）。

<div id="q-v4-ch09-01"></div>

1. **`E09-01`（`AST` 显存墙、`PaSST` Patchout 提速与 `HTS-AT` 线性化账本）**：对一段 `10 s` 音频的 `128 × 1000` 梅尔谱，按 `P = 16, S = 10` 依据式 (9-1) 算出 `AST` 的总分块数 $N_{\mathrm{patch}}$；若在训练期启用 `PaSST` 结构化 Patchout，整行丢弃 `4` 条频率带、整列丢弃 `33` 个时间步，依据式 (9-4) 计算有效保留比例 $\rho_{\mathrm{keep}}$ 与二次自注意力压缩比；再结合式 (9-5) 说明 `HTS-AT` 在 $M = 8$ 局部窗口下为何将复杂度压为线性。
   <details><summary>可选思路提示</summary>先分别算出 $N_F = 12$ 与 $N_T = 99$，代入 $(12-4)/12 \times (99-33)/99$ 再平方；对比 $N^2$ 与 $M^2 N$。</details>

<div id="q-v4-ch09-02"></div>

2. **`E09-02`（MIL 四类池化梯度对比与 `PSDS1 / PSDS2` 碎片盲区）**：对 4 帧预测 $\mathbf{p} = [0.80, 0.50, 0.10, 0.00]$，依据式 (9-8) 与式 (9-9) 分别算出 Mean Pooling、Max Pooling 与 Linear Softmax Pooling 的聚合分及 4 帧偏导数，解释为何 Linear Softmax 能在不增参数的情况下主动压制后 2 帧静音虚警；随后构造一个 `2.0 s` 真值事件的过宽预测反例，证明其在帧级精确率与召回率均超 `65%` 时仍令 `PSDS1`（$\rho_{\mathrm{DTC}} = \rho_{\mathrm{GTC}} = 0.7$）归零。
   <details><summary>可选思路提示</summary>检查 $(2 p_{k,c} - \hat{y}_c^{\mathrm{lin}})/S_1$ 的变号门槛；过宽框反例可令预测框向左右各外溢 `0.5 s`。</details>

<div id="q-v4-ch09-03"></div>

3. **`E09-03`（`CLAP` 温度缩放边距、温度截断与倒序不变证明）**：在 $B = 2$ 下，设正配对余弦相似度为 `0.8`、难负例为 `0.6`，依据式 (9-14) 比较 $\tau_{\mathrm{logit}} = 1.0$ 与 $\tau_{\mathrm{logit}} = 0.1$ 时的正配对后验概率，并说明为何实现中必须对 $\ln(1/\tau_{\mathrm{logit}})$ 施加硬上限；随后利用式 (9-16) 证明全局平均池化为何无法分辨“先玻璃碎裂后犬吠”与“先犬吠后玻璃碎裂”。
   <details><summary>可选思路提示</summary>将差值 `0.2` 除以温度代入二元 Softmax；借助两帧特征 `[(2,0),(0,2)]` 与 `[(0,2),(2,0)]` 演示均值重合与展平正交。</details>

<div id="q-v4-ch09-04"></div>

4. **`E09-04`（开放词汇 SED 负类查询污染与 `FlexSED / MGA-CLAP` 对照）**：某弱标音频只标有正类 `Dog barking`，但实际伴随背景 `Animal whimpering`。解释为何开放词汇 SED 朴素负采样会损害零样本泛化，并对比 `FlexSED` 的 LLM 语义负类过滤与 `MGA-CLAP` 的模态共享码本稀疏聚合分别在哪个环节解决细粒度错配。
   <details><summary>可选思路提示</summary>对照图 PF-V4-132 (c) 与图 PF-V4-102 (b)，区分“训练样本采样级去伪负”与“表征聚合级稀疏原语对齐”。</details>

<div id="q-v4-ch09-05"></div>

5. **`E09-05`（超长变长声景工程系统设计：从 2 秒脉冲到 28 秒巡检录音）**：某工业声学安全系统需同时识别 `1.5 s` 高频玻璃碎裂告警（间隔 `80 ms` 连碎计数）与 `25 s` 长时段设备异响描述检索。结合 `Whisper-AT`、`PSDS1/2`、事件计数奈奎斯特下界（式 `9-13`）、`LAION-CLAP AFF`（式 `9-15`）与 `CLAP2 NaFlex`，设计一套兼顾实时告警边界、开放检索精度与算力预算的端到端通用声景架构，并给出可证伪验收判据。
   <details><summary>可选思路提示</summary>先用式 (9-13) 算出 `80 ms` 连击所需最低输出帧率 `25 Hz`；对比固定 `10 s` 裁剪、`AFF` 双路与 `NaFlex` 变长打包对短脉冲与长巡检的不同影响。</details>

---

## 延伸阅读与核心文献

1. **通用声景编码器四代演进与跨界复用**：Kong, Q. et al. (2020), *PANNs: Large-Scale Pretrained Audio Neural Networks for Audio Pattern Recognition* ([arXiv:1912.10211](https://arxiv.org/abs/1912.10211)); Gong, Y. et al. (2021), *AST: Audio Spectrogram Transformer* ([arXiv:2104.01778](https://arxiv.org/abs/2104.01778)); Koutini, K. et al. (2022), *Efficient Training of Audio Transformers with Patchout (PaSST)* ([arXiv:2110.05069](https://arxiv.org/abs/2110.05069)); Chen, K. et al. (2022), *HTS-AT: A Hierarchical Token-Semantic Audio Transformer for Sound Classification and Detection* ([arXiv:2202.00874](https://arxiv.org/abs/2202.00874)); Gong, Y. et al. (2023), *Whisper-AT: Noise-Robust Automatic Speech Recognizers are Also Strong General Audio Event Taggers* ([arXiv:2307.03183](https://arxiv.org/abs/2307.03183)); Chen, S. et al. (2023), *BEATs* ([arXiv:2212.09058](https://arxiv.org/abs/2212.09058)); Dinkel, H. et al. (2024), *CED* ([arXiv:2308.11957](https://arxiv.org/abs/2308.11957)) 与 *Dasheng* ([arXiv:2406.06992](https://arxiv.org/abs/2406.06992)); Shao, N. et al. (2024), *Fine-tune the Pretrained ATST Model for Sound Event Detection* ([arXiv:2309.08153](https://arxiv.org/abs/2309.08153)); Chen, W. et al. (2024), *EAT* ([arXiv:2401.03497](https://arxiv.org/abs/2401.03497))。
2. **数据增强、弱/半监督 SED 语料与 PSDS 评测**：Park, D. S. et al. (2019), *SpecAugment* ([arXiv:1904.08779](https://arxiv.org/abs/1904.08779)); Zhang, H. et al. (2018), *mixup: Beyond Empirical Risk Minimization* (ICLR 2018); Tarvainen, A. & Valpola, H. (2017), *Mean teachers are better role models* (NeurIPS 2017); Nam, H. et al. (2022), *Frequency Dynamic Convolution (FDY-CRNN)* (Interspeech 2022); Gemmeke, J. F. et al. (2017), *Audio Set* (ICASSP 2017); Fonseca, E. et al. (2021), *FSD50K* ([arXiv:2010.00475](https://arxiv.org/abs/2010.00475)); Hershey, S. et al. (2021), *AudioSet-Strong* ([arXiv:2105.07031](https://arxiv.org/abs/2105.07031)); Bilen, Ç. et al. (2020), *A Framework for the Robust Evaluation of Sound Event Detection (PSDS)* (ICASSP 2020); Ebbers, J. et al. (2022), *Threshold-Independent Evaluation of Sound Event Detection Scores* (DCASE 2022)。
3. **开放词汇声音事件检测前沿（2025–2026）**：*Detect Any Sound (DASM)* ([arXiv:2507.16343](https://arxiv.org/abs/2507.16343)); *FlexSED: Towards Open-Vocabulary Sound Event Detection* ([arXiv:2509.18606](https://arxiv.org/abs/2509.18606)); *COSED: Setting the Bar for Open-Vocabulary Sound Event Detection* ([arXiv:2609.30083](https://arxiv.org/abs/2609.30083))。
4. **音文对比学习（CLAP 家族）与 Web-Scale 缩放**：Drossos, K. et al. (2020), *Clotho* ([arXiv:1910.09387](https://arxiv.org/abs/1910.09387)); Elizalde, B. et al. (2023), *CLAP* ([arXiv:2206.04769](https://arxiv.org/abs/2206.04769)) 与 *MS-CLAP* ([arXiv:2309.05767](https://arxiv.org/abs/2309.05767)); Wu, Y. et al. (2023), *LAION-CLAP* ([arXiv:2211.06687](https://arxiv.org/abs/2211.06687)); Yuan, Y. et al. (2024), *T-CLAP* ([arXiv:2404.17806](https://arxiv.org/abs/2404.17806)); Li, Y. et al. (2024), *MGA-CLAP* ([arXiv:2408.07919](https://arxiv.org/abs/2408.07919)); *ReCLAP* ([arXiv:2409.09213](https://arxiv.org/abs/2409.09213)); *AudioSetCaps* ([arXiv:2411.18953](https://arxiv.org/abs/2411.18953)); *Text-Prompted CLAP* ([arXiv:2607.25085](https://arxiv.org/abs/2607.25085)); *LAION-Audio-XL & CLAP2 NaFlex* ([arXiv:2611.11592](https://arxiv.org/abs/2611.11592))。
