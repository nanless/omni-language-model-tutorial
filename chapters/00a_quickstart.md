# 入门前哨：15 分钟零 GPU 上手与学习路线指南

🌐 **简体中文** ｜ [English](../chapters_en/00a_quickstart.md)

> **前置与阅读指引**：前篇 [全书导读](00_overview.md) ｜ 后篇 [第 0 章 声音信号、信息论与序列注意力按需基石](00_math-foundations.md) ｜ [附录 C 高阶数学工具箱](23_appendix-advanced-math.md)。本篇不下载权重、不展开长定理，15 分钟内带你办妥三件事：免安装听懂编解码失真与全双工延迟、在普通笔记本 CPU 上跑通第一个可导出 `.wav` 试听的纯 NumPy 语音实验、选定贴合自身背景的学习轨道。

| 本章要点 | 核心内容 | 配套图示 / 交互 | 对应实验 / 练习 |
|---|---|---|---|
| 听觉直觉、速率悬崖与本地环境（[§1](#sec-1)） | 浏览器试听、6,000× 长度差、反讽意图损失与 `.venv` 配置 | 矢量全景图、微模拟器 | `Lab 1`、`Lab 4`、`E01-02`、`E01-11` |
| 15 分钟纯 NumPy 首实验（[§2](#sec-2)） | 四元音波形 → Log-Mel → RVQ 压缩 → 延迟预算与 4 项改参 | 图 165 | `omni_lab.py run quickstart`、`first_omni_lab.py` |
| 学习轨道与实验台自检（[§3](#sec-3)） | Track A–D 选型、试听安全提示与 4 条健康检查命令 | — | `E00-01` ～ `E00-08` |

---

<a name="sec-1"></a>

## 1. 先听见核心矛盾，再 5 分钟配好环境

初学者接触语音大模型时容易卡壳，往往不是公式太深，而是在还没亲耳听过量化失真和延迟冷场前，就被大量跨学科术语挡在门外。下面这张流程图先把全书最核心的一条主线摊开：声音如何一步步压缩成大模型能读写的离散 token，再低延迟地说出口。

![声音怎样变成大模型的 Token 并说出口：00a 快速上手全景流水线](../figures/svg/svg_00a_wave_to_token.svg)

- **怎么看**：从左到右跨过声学前端域（第 0、2 章）、编解码与主干域（第 3、6 章）和实时交互域（第 9 章）共五步卡片，底栏标出了本篇实验的观察锚点。
- **读哪个数**：盯紧卡片底部的速率跳降——`256 kbps` 原始声波经 `100 → 12.5 Hz` 降采样和 `>200×` 离散压缩进入统一主干；最右端对比 `1,150 ms` 半双工级联与 `320 ms` 原生全双工首响——前者像对讲机式串行（听完再想再说），后者像打电话式端到端（边听边说）。
- **证明什么**：语音大模型不是把麦克风波形硬塞进文字模型，而是先用声学前端与编解码器压短序列，再用端到端双流省去串行等待。

模型输出端生成的离散 token 本身只是一串整数编号，人耳无法直接听见。必须经过**声码器（Vocoder）**或编解码器的解码侧，把这些离散 token 或频谱特征反向还原成连续可播放的声波振幅，耳机才会发出声音（详见[第 3 章](03_neural-codecs-tokenizers.md)与[第 5 章](05_tts-speech-generation.md)）。

### 第一步：用耳朵建立直觉（3 分钟，免装 Python）

动手敲命令前，先直接点开下方内嵌的编解码微模拟器，或打开全屏浏览器实验室与首页四组失效对照。它们全部在本地浏览器内实时合成 16 kHz 音频，不申请麦克风权限，且默认关闭自动播放；点击播放前请先调低耳机或音箱音量。

<div class="sim-embed-card" data-sim-src="../assets/readme/lab/lab01_mel_rvq_codec.html?embed=1" data-sim-title="RVQ/FSQ 语音编解码实测模拟器">
  <div class="sim-embed-bar">
    <div class="sim-embed-info">微模拟器：RVQ（残差向量量化）/ FSQ（有限标量量化）语音编解码实测体验 · Lab 1<span class="sim-embed-sub">拖动码本层数 Q（1 → 8）并切换普通话四声反例，直接听辨低码率杂音退去与声调坍塌</span></div>
    <div class="sim-embed-actions">
      <button type="button" class="sim-activate-btn" aria-expanded="false">点击展开交互微模拟器</button>
      <a href="../assets/readme/lab/lab01_mel_rvq_codec.html">新窗口打开</a>
    </div>
  </div>
  <div class="sim-embed-stage"></div>
</div>

1. **Lab 1（码率与声调失真）**：[在线打开 Lab 1](https://nanless.github.io/omni-language-model-tutorial/assets/readme/lab/lab01_mel_rvq_codec.html) 或离线双击 [`lab01_mel_rvq_codec.html`](../assets/readme/lab/lab01_mel_rvq_codec.html)。把残差码本层数从 $Q=1$ 逐步调到 $2, 4, 8$，听清发闷的量化杂音逐渐消退；再开启**普通话四声反例**，感受极低码率抹平音高（基频 $f_0$）后的声调混同。
2. **Lab 4（全双工打断与延迟瀑布）**：[在线打开 Lab 4](https://nanless.github.io/omni-language-model-tutorial/assets/readme/lab/lab04_duplex_latency_bargein.html) 或离线双击 [`lab04_duplex_latency_bargein.html`](../assets/readme/lab/lab04_duplex_latency_bargein.html)。先听 `1,150 ms` 级联管线像对讲机一样的冷场，再切到 `320 ms` 原生全双工点击**立即打断**，最后打开**咖啡馆噪声与回馈词**反例。全部 14 枚离线交互工具（6 个综合实验室 + 8 枚章节微模拟器）见[交互工具总索引](../assets/readme/lab/README.md)。
3. **首页 4 组精选 A/B 失效对照**：打开[在线反例展区](https://nanless.github.io/omni-language-model-tutorial/site/#course-cases)或本地 [`site/index.html#course-cases`](../site/index.html#course-cases)，按【听哪几秒 → 坏掉的声音像什么 → 对应哪章原理】直听四类典型线上缺陷：
   - **Case 01（分块接缝爆音）**：听哪几秒——盯紧每隔 `0.16 s` 的拼接点（`0.16 s`、`0.32 s`、`0.48 s` 等规律节拍，母源为 16 kHz 真实英文女声 `en_female_clean.wav`）；坏掉的声音像什么——接缝处反复蹦出刺耳的“哒、哒”咔哒声（突跳强度 `94.71`），改用 `16 ms` 淡入淡出重叠拼接（Hann OLA）后骤降至 `3.48`（降 `27.2×`）；对应哪章原理——[第 3 章 §3.5.3](03_neural-codecs-tokenizers.md#sec-3-5-3)。
   - **Case 02（附和词 vs 真插话，建议戴耳机）**：听哪几秒——左耳是用户、右耳是助手，重点听用户插进轻声附和“嗯”（`320 ms`）以及真正开口抢话的瞬间；坏掉的声音像什么——好的系统听到“嗯”能保持双流并行（`DUAL` 态）流畅讲完，碰到真插话则在 `150 ms` 内立刻收声让出话筒，坏的系统则会把轻声附和误判成打断而反复卡顿；对应哪章原理——[第 9 章](09_full-duplex-dialogue.md)。
   - **Case 03（声码器粗量化电流噪）**：听哪几秒——通听整段 16 kHz 真实英文女声（`en_female_clean.wav`），重点听元音尾音与清晰齿擦音；坏掉的声音像什么——把声码器所有权重粗暴压成 4 位整数（全 `INT4`）时，人声发糙并伴随持续刺耳的高频金属电流蜂鸣，音质保真度（`SI-SDR`，越大越接近原音）仅 `7.43 dB`；改用中间层 8 位整数加尾段高精度浮点（`INT8 + FP32` 混合精度）后回升至 `34.72 dB`（净提升 `+27.29 dB`）；对应哪章原理——[第 14 章](14_streaming-serving-edge.md)。
   - **Case 04（普通话四声被压平）**：听哪几秒——依次听 `0.08 s`、`0.72 s`、`1.36 s`、`2.00 s` 四个 `/ma/` 音节（共振峰取自真实录音 `zh_four_tones.wav`）；坏掉的声音像什么——当音高曲线被压缩抹平成恒定 `192 Hz` 直线时，“妈、麻、马、骂”听起来全像一个平板机器音，声调辨义彻底消失；对应哪章原理——[第 3 章 §3.3.4](03_neural-codecs-tokenizers.md#sec-3-3-4)。

### 两组确定性数字：为什么不能把语音直接当文字处理？

刚从文本大模型转来的读者常有两个疑问：为什么不直接把麦克风采样数字送进 Transformer（主流注意力骨干架构）？或者先用语音识别（ASR）转成零差错文字再交给 LLM（大语言模型），难道不够用吗？下面两张算账表直接给出边界。

**第一组账：1 分钟日常口语的 `6,000×` 序列长度悬崖。** 正常口语每分钟约 `240` 个文本 token（约 `4 tok/s`，语义信息率 `~48–60 bps`），而同一段 60 秒单声道语音在各压缩层级上的序列长度 $N$ 与全注意力 $O(N^2)$ 相对代价相差悬殊：

| 60 秒同一段口语的表征层级 | 原始码率 / 帧率 | 60 秒离散单元数 $N$ | 相对文本长度倍率 | 全序列注意力 $N^2$ 代价 |
|---|---|---:|---:|---:|
| **24 kHz 16-bit 原始波形**（16 kHz 为 `256 kbps` / `960,000` 点） | `384 kbps`（`24,000` 点/秒） | `1,440,000` | `6,000.0×` | `36,000,000×`（16 kHz 为 `16,000,000×`） |
| **100 Hz 对数梅尔频谱**（10 ms 帧移） | `100` 帧/秒 | `6,000` | `25.0×` | `625×` |
| **50 Hz 自监督编码特征**（Whisper / HuBERT 级） | `50` 帧/秒 | `3,000` | `12.5×` | `156.25×` |
| **12.5 Hz 神经编解码时间步**（Mimi；8 层展平为 `6,000`） | `12.5` 步/秒（`1.65 kbps` 级） | `750` | `3.125×` | `9.77×` |
| **口语转写文本基准** | `~48–60 bps`（`4 tok/s`） | `240` | `1.0×` | `1.0×` |

直接把 1 分钟原始波形送进标准自注意力，矩阵规模会比等长文字暴涨 **1,600 万～3,600 万倍**，这是[第 2～3 章](02_acoustic-frontends-ssl.md)必须将声音压缩到 `50 Hz` 乃至 `12.5 Hz` 的直接物理原因。

**第二组账：即使语音转写做到 `0%` 错字，只看文字的猜意图准确率也会被锁死在 `75.0%`。** 设想同事加班时叹着气说“那可真是太棒了”。假设日常说话里字面夸奖和抱怨各占一半，其中 `25%` 的时候说话人会用反讽或打趣语调把意思翻个面。就算语音转写一字不差，转成纯文字后，真心夸奖和叹气反讽长得一模一样：

| 说话人的字面用词与语气 | 发生概率 | `0%` 错字转写文字 | 说话人真实意图 | 只看文字能怎么猜 |
|---|---:|---|---|---|
| 字面抱怨 + 真心语气 | `37.5%` | `“真是太糟了”` | 真不满 | 照字面猜“不满”（猜对） |
| 字面抱怨 + 调侃反讽 | `12.5%` | `“真是太糟了”` | 玩笑夸奖 | 语调没了只能猜“不满”（必错） |
| 字面夸奖 + 真心语气 | `37.5%` | `“真是太棒了”` | 真赞同 | 照字面猜“赞同”（猜对） |
| 字面夸奖 + 叹气反讽 | `12.5%` | `“真是太棒了”` | 反讽吐槽 | 语调没了只能猜“赞同”（必错） |

无论下游文字大模型参数量多大，面对一模一样的文字，最优策略也只能照字面猜，因此理论准确率天花板被硬锁在 `37.5% + 37.5% = 75.0%`——另外 `25%` 靠语气翻转的意图在“转文字”那一刻就已经永久蒸发（对应信息论中纯文本丢失 `81.13%` 的意图信息量）。想看这段现象如何用严谨的香农熵与数据处理不等式算出精确比特数，可直接点开下方折页，或在[第 1 章 §1.4.3](01_problem-definition.md#sec-1-4-3)逐行推导。

<details>
<summary>展开查看：互信息定量证明（0.1887 bit / ⊕ / 有噪信道 0.6010 bit，完整推导见第 1 章 §1.4.3）</summary>

把字面用词记为 $W \in \{0, 1\}$（`0` 负面、`1` 正面），语调标志记为 $S \in \{0, 1\}$（反讽率 $p_{\mathrm{irony}} = 25\%$），用异或（符号 $\oplus$，相同取 `0`、不同取 `1`）写为真实意图 $Y = W \oplus S$，零差错转写记为 $\hat{W} = W$，原始完整语音记为 $X$。互信息衡量观察到的信号能消除多少真实意图不确定性（二元等概率意图满分 `1 bit`）：完整语音携带 $I(Y; X) = 1.0000\ \mathrm{bit}$，零差错文字只剩 $I(Y; \hat{W}) = 0.1887\ \mathrm{bit}$，永久损失 `81.13%`。反讽率升到 `50%` 时纯文本互信息归零（`0.0000 bit`，准确率 `50.0%`）；有噪信道下（音频判别出错率 $\varepsilon_a=0.10$、文本判别出错率 $\varepsilon_w=0.05$）原生音频仍保留 `0.6010 bit`，是纯文本 `0.1515 bit` 的 `3.97×`。装好下方环境后可一行复算（详见[第 1 章 §1.2 与 §1.4.3](01_problem-definition.md#sec-1-2)）：

```bash
.venv/bin/python -m codes.chapters.ch01.chapter01_experiments --exercise E01-02,E01-11 --trace
```

</details>

### 第二步：5 分钟配好纯 NumPy 零 GPU 环境

仓库仅需记住 5 个顶层目录：`chapters/` 与 `chapters_en/`（26 篇双语主文档）、`codes/chapters/`（36 套纯 NumPy 内核、338 道练习、112 段确定性对照 WAV 与 8 篇手册）、`assets/readme/lab/`（14 枚离线交互工具：6 个综合实验室 + 8 枚章节微模拟器）、`figures/` 与 `figures_en/`（169 张双语编号原理图 + `svg/` 下 39 对章节教学矢量图）、`scripts/` 与 `tests/`（构建与自检工具）。根目录 `pyproject.toml` 与 `requirements.txt` 仅依赖 `numpy`、`matplotlib`、`Markdown`、`pypdf`、`pillow`、`fonttools` 六个轻量包，无需 PyTorch 或 CUDA。

在仓库根目录确认 Python 版本不低于 `3.12`，执行对应平台命令（Windows PowerShell 将首行换为 `py -3.13 -m venv .venv`，后续 `.venv/bin/python` 换为 `.\.venv\Scripts\python.exe`）：

```bash
python3 -m venv .venv && .venv/bin/python -m pip install --upgrade pip && .venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m codes.chapters.ch00.chapter00_exercises
```

第二条命令会跑完第 0 章全部 8 道零 GPU 练习（`E00-01` ～ `E00-08`）并以退出码 `0` 结束。若遇报错按表排查：

| 常见现象 | 常见原因 | 一步解决办法 |
|---|---|---|
| `python3: command not found` | 未装 Python 3.12+ 或 Windows 命令名不同 | 核对 `python --version >= 3.12` 或改用 `py -3.13` |
| `No module named 'codes'` | 不在仓库根目录运行，或漏写 `-m` | `cd` 回含 `requirements.txt` 的根目录并保留 `-m` |
| `pip install` 慢或超时 | 软件源网络波动 | 追加 `-i https://pypi.tuna.tsinghua.edu.cn/simple` |
| 找不到已装的 `numpy` | 调到了系统全局 `python` | 显式运行 `.venv/bin/python`（Windows 用 `.\.venv\Scripts\python.exe`） |

---

<a name="sec-2"></a>

## 2. 15 分钟第一个语音实验：波形、Log-Mel、RVQ 与全双工延迟

本节用纯 NumPy 一次串起语音大模型的四个物理环节：**四元音波形合成 → 梅尔时频压缩 → 多级残差向量量化（RVQ） → 端到端首响延迟对比**。先用一句人话认识马上会用到的基础词：

- **波形、谐波与共振峰**：**PCM** 指未经压缩的原始波形数字采样；**奈奎斯特频率**是采样率的一半，超过它就会混叠失真。声带振动的基本音高叫基频 $f_0$，其整数倍频率叫谐波；口腔共鸣箱把特定频段放大成能量峰，即**共振峰**（$F_1, F_2, F_3$），决定听到的是 `/a/`、`/i/`、`/u/` 还是 `/e/`。
- **时频切片与降帧**：**STFT**（短时傅里叶变换）把声音切小段做频率分解，每段长度叫**窗长**、相邻两段起点间隔叫**帧移**；**Log-Mel** 是按人耳对低频敏感、高频粗略的听感合并的对数频谱；**池化**则是把相邻几帧合为一帧以降低帧率。
- **RVQ 与度量单位**：**残差向量量化（RVQ）**在 **VQ**（向量量化，用 $k$-means 把相似语音帧归入有限码本编号）基础上多层叠加，第 1 级抓粗轮廓，后续各级专门拟合上一级剩下的残差；**bps / kbps** 指每秒比特/千比特，**SNR / dB** 指信噪比，分贝值越高越接近原音。
- **因果与首响延迟（TTFA）**：信号处理中的**因果**指只看当前与过去、不偷看未来帧；**首响延迟（TTFA）**指从用户话音落下到耳机响起助手第一个音节经过的毫秒数。

![图165 15 分钟入门实验信号流：元音波形、Log-Mel、降采样、RVQ 压缩与全双工首响对比](../figures/fig165_concept_quickstart_lab_pipeline.png)

- **怎么看**：按 ① → ⑤ 顺读数据流，再看底部绿色虚线——步骤 ② 产出的 100 Hz 固定参考 `ref` 会送到步骤 ④，用来统一核算不同池化与 RVQ 级数下的重建信噪比（SNR）。
- **读哪个数**：`40,960` 点波形（`2.56 s`）→ `40×254` 帧 Log-Mel → `2×` 池化得 `127` 帧（`20 ms/帧`）→ `Q=1..8` 阶梯码率 `0.15～1.20 kbps` → 最右对比 `320 ms` 与 `1,150 ms`（`3.59×`）。
- **证明什么**：同一段零依赖脚本把第 2 章声学前端、第 3 章码率压缩与第 9 章全双工延迟预算连成了可复算的完整链路。

### 跑脚本前先做两张 30 秒算术卡

**算术卡 1：RVQ 码率与名义输出步进**。采样率 $f_s = 16000\ \mathrm{Hz}$ 时，奈奎斯特频率为 $f_s/2 = 8000\ \mathrm{Hz}$；STFT 窗长 `400` 点（`25 ms`）、帧移 `160` 点（`10 ms`）得到 `100 Hz` 梅尔谱，再经 `2×` 池化变为 `50 Hz` token 帧。固定码本后各级在单帧内计算残差，下游自回归排程另见第 6 章：

$$
R = f_r \cdot Q \cdot \log_2 V_q = 50 \times Q \times 3 = 150\,Q\ \mathrm{bps}, \qquad
L_{\mathrm{buf}} = \frac{1}{f_r}.
$$

> **符号速译**：$R$ 为总码率（单位 `bps`）；$f_r$ 为 token 帧率（本实验默认 `50 Hz`，代码变量写作 `f_tok`）；$Q$ 为残差量化级数（整数 `1..8`）；$V_q$ 为每级码本大小（本实验取 `8`，故每个索引占 $\log_2 8 = 3\ \mathrm{bit}$，代码变量写作 `k_size`）；$L_{\mathrm{buf}}$ 为相邻 token 帧的名义步进（单位 `s` 或 `ms`）。

<!-- callout-sep -->

> **30 秒代入验算**：将 $Q \in \{1, 2, 4, 8\}$ 代入上式，码率依次为 **`0.15`、`0.30`、`0.60`、`1.20 kbps`**，相对 `16 kHz / 16-bit` 原始 PCM（`256 kbps`）压缩超 `200×`；名义步进 $L_{\mathrm{buf}} = 1/50 = 20.0\ \mathrm{ms}$ 与级数 $Q$ 无关。
>
> **一秒看懂有效帧数公式**：为什么不补零的窗口个数是 $1 + \lfloor (N - N_{\mathrm{win}})/H \rfloor$？用一把 10 个采样点的小尺子（$N=10$，窗宽 $N_{\mathrm{win}}=4$，帧移 $H=2$）就能数明白——第 1 帧先占掉 4 格，剩下 `10 - 4 = 6` 格还能向右滑 `6 / 2 = 3` 次，加上第 1 帧共 `1 + 3 = 4` 帧：
>
> ```text
> 采样点下标:  0  1  2  3  4  5  6  7  8  9
> 第 1 帧:   [0..3]
> 第 2 帧:         [2..5]
> 第 3 帧:               [4..7]
> 第 4 帧:                     [6..9]   -> 共 1 + (10 - 4) / 2 = 4 帧
> ```
>
> 把这套数法用到本实验的 `40,960` 点录音（窗宽 `400`、帧移 `160`）：共得 $1 + \lfloor (40{,}960 - 400)/160 \rfloor = 254$ 帧；凑齐首组池化帧需 `400 + (pool - 1) × 160` 个采样点——`2×` 池化得 `127` 帧，首组需 `560` 点即 `35 ms`；`8×` 池化得 `31` 帧，首组需 `1,520` 点即 `95 ms`，后续步进 `80 ms`。

<details>
<summary>顺带一提：16-bit 原始 PCM 的理论动态上限（第 0 章 §0.1.2 详推）</summary>

对满幅正弦波做 `16-bit` 均匀量化时，理论信噪比上限由公式 $6.0206 \times 16 + 1.7609 \approx 98.09\ \mathrm{dB}$ 给出，具体推导留到[第 0 章 §0.1.2](00_math-foundations.md#sec-0-1-2)展开。

</details>

**算术卡 2：半双工级联与原生全双工首响延迟比**：

$$
\frac{L_{\mathrm{cascade}}}{L_{\mathrm{duplex}}} = \frac{300 + 200 + 350 + 220 + 80}{80 + 100 + 60 + 80} = \frac{1150}{320} \approx 3.59\times.
$$

> **符号速译**：$L_{\mathrm{cascade}}$ 为传统半双工级联首响总耗时（单位 `ms`），由静音端点 `300` + 转写收尾 `200` + 大模型首词 `350` + 合成首包 `220` + 网络缓冲 `80` 串行相加；$L_{\mathrm{duplex}}$ 为原生全双工首响总耗时（单位 `ms`），由因果编解码 `80` + 双流主干 `100` + 因果声码 `60` + 网络缓冲 `80` 相加。

<!-- callout-sep -->

> **30 秒代入验算**：级联管线单是静音等待（`300 ms`）就接近全双工整条链路耗时（`320 ms`）；两者相除得 `1150 / 320 ≈ 3.59×`，与终端输出逐位一致。

### 一行命令直接跑通（15 行骨架 + 完整可复制脚本）

> **运行前先明确一点**：加 `--save-wav` 导出的 `first_vowel.wav` 是步骤 ① 生成的**原始合成四元音**（用来亲耳核对四个元音滑动），而图 165 步骤 ④ 的 RVQ 压缩只在频谱上核算 SNR 分贝数值、不重合成 WAV；想亲耳听“码本层数变少后声音怎么变糊”，请直接拖动上方 §1 的 **Lab 1** 滑块试听。

在仓库根目录执行第一条命令会导出四元音原始合成声波 `first_vowel.wav`，并在 Log-Mel 域打印完整 8 级 RVQ 读数；也可运行第二条统一语义入口 `omni_lab.py run quickstart`（对应 `quickstart_demo` 模块）复现[导读图 0](00_overview.md) 的轻量 `25 Hz / Q=1..4` 版本：

```bash
.venv/bin/python -m codes.chapters.ch00.first_omni_lab --save-wav
.venv/bin/python scripts/omni_lab.py run quickstart
```

整套实验只需下面 16 行骨架就能看清四步分工（想离线单文件修改参数并保存运行，点开下方折叠抽屉即可完整复制）：

```py
# 核心旋钮：fs=16000, dur=2.56, n_fft=400, hop=160, pool=2, bits=3, q_max=8, vad_eot=300.0
# 1. 合成四元音波形 (/a/ -> /i/ -> /u/ -> /e/)：27 阶谐波经 F1/F2/F3 共振峰包络调制
wav = synthesize_four_vowels(fs=16000, dur=2.56, f0_base=135.0, seed=2026)
if "--save-wav" in sys.argv: write_pcm16_wav("first_vowel.wav", wav, fs=16000)

# 2. 提取 100 Hz Log-Mel（40 带三角滤波，254 帧），保留零均值 ref 作统一评分标尺并池化至 50 Hz
ref = log_mel_100hz(wav, n_fft=400, hop=160, n_mels=40)             # shape: (40, 254)
f_tok = (fs / hop) / pool                                           # 50.0 Hz (对应公式 f_r)
t_tok = ref.shape[1] // pool                                        # pool=2 时 t_tok=127
x = ref[:, :t_tok * pool].reshape(40, t_tok, pool).mean(axis=2).T   # shape: (t_tok, 40)

# 3. 逐级拟合 Q=1..8 层残差码本（V_q=2**bits=8），累加重建并还原到 100 Hz 核算 SNR
residual, recon = x.copy(), np.zeros_like(x)
for q in range(1, q_max + 1):
    q_vec = fit_kmeans_and_quantize(residual, k_size=2**bits, iters=12)
    recon += q_vec; residual -= q_vec
    print_stage_snr(ref, np.repeat(recon.T, pool, axis=1), q, bitrate_kbps=f_tok * q * bits / 1000)

# 4. 汇总 5 段串行级联 (1150 ms) 与 4 段原生全双工 (320 ms) 首响预算，输出 3.59x 提速比
print_ttfa_budget(cascaded_ms=vad_eot + 850.0, duplex_ms=320.0)
```

<details>
<summary>参考脚本：完整零依赖纯 NumPy 实验脚本（131 行，点击展开复制；单文件运行仅接受 --save-wav）</summary>

```python
import sys
import wave
import numpy as np

if any(arg != "--save-wav" for arg in sys.argv[1:]):
    raise SystemExit("Only --save-wav is supported. Edit pool in the script or use the module CLI.")

# --- 核心实验参数（每次只改一行，对比终端输出变化） ---
fs = 16000          # 采样率 (Hz)：每秒采集 16,000 个声压点
dur = 2.56          # 音频时长 (秒) -> 共 40,960 个采样点
n_fft = 400         # STFT 分析窗长：400 点 = 25 ms
hop = 160           # STFT 帧移步长：160 点 = 10 ms（100 Hz 梅尔帧率）
n_mels = 40         # 三角梅尔频带数
pool = 2            # 时间池化倍率：100 Hz / 2 = 50 Hz token 帧率
bits = 3            # 每级码本比特数：码本大小 V_q = 2**3 = 8
q_max = 8           # 残差向量量化（RVQ）总层数
vad_eot = 300.0     # 传统级联的静音判停等待时长 (ms)

rng = np.random.default_rng(2026)

# 1. 合成 16 kHz 四元音连续波形 (/a/ -> /i/ -> /u/ -> /e/)
n = int(round(fs * dur))
t = np.arange(n, dtype=np.float64) / fs

# 构造平滑起伏的音高（基频 f0）轨迹与累积相位
f0 = 135.0 + 35.0 * np.sin(2.0 * np.pi * 0.75 * t) + 12.0 * np.cos(2.0 * np.pi * 1.9 * t)
phase = 2.0 * np.pi * np.cumsum(f0) / fs

# 四个元音的声道共振峰轨迹（F1、F2、F3，单位 Hz）
anchor_t = [0.0, 0.85, 1.71, dur]
f1 = np.interp(t, anchor_t, [730.0, 270.0, 300.0, 530.0])
f2 = np.interp(t, anchor_t, [1090.0, 2290.0, 870.0, 1840.0])
f3 = np.interp(t, anchor_t, [2440.0, 3010.0, 2240.0, 2480.0])

wav = np.zeros(n, dtype=np.float64)
for h in range(1, 28):
    harm_hz = h * f0
    formant_env = (
        1.0 / (1.0 + ((harm_hz - f1) / 85.0) ** 2)
        + 1.0 / (1.0 + ((harm_hz - f2) / 115.0) ** 2)
        + 1.0 / (1.0 + ((harm_hz - f3) / 175.0) ** 2)
    )
    wav += (formant_env / (h ** 0.7)) * np.sin(h * phase)

# 加入轻微气声底噪，并将最大振幅归一化到 0.7 防削波
wav += 0.025 * np.std(wav) * rng.standard_normal(n)
wav = 0.7 * wav / (np.max(np.abs(wav)) + 1e-12)

# 可选：传入 `--save-wav` 导出可播放的 16-bit 单声道 WAV 文件
if "--save-wav" in sys.argv:
    pcm16 = np.clip(np.round(wav * 32767.0), -32768, 32767).astype("<i2")
    with wave.open("first_vowel.wav", "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(fs)
        wf.writeframes(pcm16.tobytes())
    print("Saved playable audio: first_vowel.wav (16 kHz mono PCM16)")

# 2. 提取 100 Hz 对数梅尔频谱，并按 pool 池化至 f_tok = (fs / hop) / pool
win = 0.5 - 0.5 * np.cos(2.0 * np.pi * np.arange(n_fft) / n_fft)
n_frames = 1 + (n - n_fft) // hop
frames = np.empty((n_frames, n_fft), dtype=np.float64)
for i in range(n_frames):
    start = i * hop
    frames[i] = wav[start : start + n_fft] * win

power = np.abs(np.fft.rfft(frames, n=n_fft, axis=1).T) ** 2

# 构造 40 频带 HTK 三角梅尔滤波器组（0 Hz .. 奈奎斯特频率 fs/2）
max_mel = 2595.0 * np.log10(1.0 + (fs / 2.0) / 700.0)
mel_pts = np.linspace(0.0, max_mel, n_mels + 2)
hz_pts = 700.0 * (10.0 ** (mel_pts / 2595.0) - 1.0)
freqs = np.linspace(0.0, fs / 2.0, n_fft // 2 + 1)

fb = np.zeros((n_mels, freqs.size), dtype=np.float64)
for m in range(n_mels):
    left_hz, center_hz, right_hz = hz_pts[m], hz_pts[m + 1], hz_pts[m + 2]
    rising = (freqs - left_hz) / max(center_hz - left_hz, 1e-12)
    falling = (right_hz - freqs) / max(right_hz - center_hz, 1e-12)
    fb[m] = np.maximum(0.0, np.minimum(rising, falling))

log_mel = np.log(np.maximum(fb @ power, 1e-10))
f_tok = (fs / hop) / pool
t_tok = n_frames // pool

# 保留 100 Hz 零均值对数梅尔谱 (`ref`) 作为统一的重建评分标尺
ref = log_mel[:, : t_tok * pool].copy()
ref -= ref.mean(axis=1, keepdims=True)
x = ref.reshape(n_mels, t_tok, pool).mean(axis=2).T

# 3. 确定性多级残差向量量化（Q = 1..q_max，每级码本大小 V_q = 2**bits）
k_size = 2 ** bits
sig_pow = float(np.mean(ref ** 2))
residual = x.copy()
recon = np.zeros_like(x)

print(f"Waveform: {n} samples ({dur:.2f} s @ {fs} Hz) | Token rate: {f_tok:.1f} Hz ({t_tok} frames, K={k_size})")
first_group_samples = n_fft + (pool - 1) * hop
print(f"First group: {first_group_samples} samples ({1000 * first_group_samples / fs:.1f} ms of audio)")
for q in range(1, q_max + 1):
    # 从当前残差帧中随机抽取第 q 级码本的初始中心点
    init_idx = rng.choice(t_tok, size=k_size, replace=False)
    cb = residual[init_idx].copy()

    # 对当前残差执行 12 轮确定性 k-means 聚类更新码本
    for _ in range(12):
        sq_dist = np.sum((residual[:, None, :] - cb[None, :, :]) ** 2, axis=-1)
        nearest = np.argmin(sq_dist, axis=-1)
        for c in range(k_size):
            members = residual[nearest == c]
            if members.size > 0:
                cb[c] = members.mean(axis=0)

    # 量化本级残差、累加进重建结果，并将剩余误差传给下一级
    final_dist = np.sum((residual[:, None, :] - cb[None, :, :]) ** 2, axis=-1)
    q_vec = cb[np.argmin(final_dist, axis=-1)]
    recon += q_vec
    residual -= q_vec

    if q in (1, 2, 4, 8) or q == q_max:
        upsampled = np.repeat(recon.T, pool, axis=1)
        err_pow = max(float(np.mean((ref - upsampled) ** 2)), 1e-12)
        snr = 10.0 * np.log10(sig_pow / err_pow)
        bitrate_kbps = f_tok * q * bits / 1000.0
        frame_buf_ms = 1000.0 / f_tok
        print(f"  Q={q} | bitrate={bitrate_kbps:5.2f} kbps | 100 Hz Mel SNR={snr:5.2f} dB | frame_buf={frame_buf_ms:4.1f} ms")

# 4. 汇总首响延迟（TTFA）预算：传统串行级联 vs 原生全双工
cascaded_ms = vad_eot + 200.0 + 350.0 + 220.0 + 80.0
duplex_ms = 80.0 + 100.0 + 60.0 + 80.0
print(f"TTFA | Cascaded={cascaded_ms:.0f} ms | Full-Duplex={duplex_ms:.0f} ms | Speedup={cascaded_ms / duplex_ms:.2f}x")
```

</details>

默认种子（`2026`）下的终端输出如下。上述 `omni_lab.py run quickstart`（对应 `quickstart_demo`）使用更轻量的 `25 Hz / Q=4 / bits=2`（`50～200 bps`）并在 25 Hz 帧上计分，因此其 SNR 为 `3.35 dB → 9.43 dB`；本脚本则统一在 100 Hz 梅尔谱 `ref` 上计分，方便观察 8 级残差递进：

```text
Waveform: 40960 samples (2.56 s @ 16000 Hz) | Token rate: 50.0 Hz (127 frames, K=8)
First group: 560 samples (35.0 ms of audio)
  Q=1 | bitrate= 0.15 kbps | 100 Hz Mel SNR= 6.86 dB | frame_buf=20.0 ms
  Q=2 | bitrate= 0.30 kbps | 100 Hz Mel SNR= 8.99 dB | frame_buf=20.0 ms
  Q=4 | bitrate= 0.60 kbps | 100 Hz Mel SNR=12.22 dB | frame_buf=20.0 ms
  Q=8 | bitrate= 1.20 kbps | 100 Hz Mel SNR=15.19 dB | frame_buf=20.0 ms
TTFA | Cascaded=1150 ms | Full-Duplex=320 ms | Speedup=3.59x
```

> **听觉对照**：调低音量后播放 `first_vowel.wav`，按时间轴可听清三段共振峰滑动：`0.00 → 0.85 s` 从饱满的 `/a/` 滑向尖亮的 `/i/`（$F_1$ 从 `730 Hz` 降至 `270 Hz`，$F_2$ 从 `1090 Hz` 升至 `2290 Hz`）；`0.85 → 1.71 s` 回落为圆润的 `/u/`（$F_2$ 降至 `870 Hz`）；`1.71 → 2.56 s` 抬升至 `/e/`（$F_1 / F_2$ 升至 `530 / 1840 Hz`），全程叠加 `135 Hz` 附近起伏的音高 $f_0$。从终端输出还可收下三条规律：`254 → 127` 帧使全注意力元素数降为 $(127/254)^2 = 1/4$；RVQ 逐级增益递减（$Q=1 \to 2$ 涨 `+2.13 dB`，$Q=2 \to 4$ 每级 `+1.62 dB`，$Q=4 \to 8$ 每级仅 `+0.74 dB`）且名义步进恒为 `20.0 ms`；级联的慢主要卡在串行等待而非单次计算。

### 动手改一行参数：四个亲眼看崩坏的小实验

在模块命令 `.venv/bin/python -m codes.chapters.ch00.first_omni_lab` 后追加下表参数（或修改折叠脚本顶部对应变量），亲手验证四条硬权衡：

| 小实验 | 追加 CLI 参数（或改顶部一行） | 你会看到的实测变化 | 揭示的底层规律与详解章节 |
|---|---|---|---|
| **实验 A：只留 1 层码本** | `--q-max 1`（`q_max = 1`） | 码率降 8×（`1.20 → 0.15 kbps`），SNR 猛跌 `-8.33 dB`（`15.19 dB → 6.86 dB`），步进仍 `20.0 ms` | 单层最省比特却保不住音色与四声起伏（[第 3 章 §3.2](03_neural-codecs-tokenizers.md#sec-3-2)） |
| **实验 B：压到 12.5 Hz** | `--pool 8`（`pool = 8`） | 帧数 `127 → 31`，码率降 4×（`0.30 kbps`），SNR 仅微降 `-2.13 dB`（`15.19 dB → 13.06 dB`），首组升至 `95.0 ms`、步进 `80.0 ms` | 低帧率大幅省序列算力，但拉长输入攒帧窗（[第 6 章 §6.1](06_multistream-omni-architectures.md#sec-6-1)） |
| **实验 C：每级少 1 比特** | `--bits 2`（`bits = 2`） | 码本容量减半（$V_q=8 \to 4$），`Q=8` 码率 `0.80 kbps`、SNR 跌 `-2.98 dB`（`15.19 dB → 12.21 dB`），`Q=1` 跌至 `3.71 dB` | 每少 1 比特可用代表点腰斩，粗颗粒感立刻加剧（[第 3 章 §3.1](03_neural-codecs-tokenizers.md#sec-3-1)） |
| **实验 D：保守静音等待** | `--vad-eot 700`（`vad_eot = 700.0`） | 级联 TTFA 拉长 `+400 ms`（`1,150 → 1,550 ms`），全双工稳守 `320 ms`，提速比扩至 `4.84×` | 防误打断而加长静音等待会把对话拖慢，催生语义端点预测（[第 9 章 §9.2](09_full-duplex-dialogue.md#sec-9-2)） |

---

<a name="sec-3"></a>

## 3. 选定学习轨道与本地实验台自检

全书前置数学分三层按需排布：入门必读的**关卡 1A → 1B** 顺序排在[第 0 章](00_math-foundations.md)（4 段长证明折叠缓读），主干专用的**关卡 2a → 2b** 在第 3～6 章用时即推（映射见[§0.3.1](00_math-foundations.md#sec-0-3-1)），前沿所需的**关卡 3** 收在[附录 C](23_appendix-advanced-math.md)，首遍放心跳过。按你的时间与目标选定全站统一的四条轨道（分周计划与双背景跳读表见[导读第 3 节](00_overview.md#sec-3)）：

| 学习轨道 | 预计投入 | 推荐起点与主干 | 完成后能做到 |
|---|---|---|---|
| **Track A · 周末速览与工程选型** | `6～8 小时` | 关卡 1A（约 45 分钟直觉首通）→ 第 1、9～10 章、§11.2、§14.2～14.3、第 15 章 | 吃透六大范式、延迟成本与选型红线 |
| **Track B · 零基础核心主线** | `约 6 周` | 关卡 1A→2b 线性通关第 0～16 章（重点联动 §3.3.4 声调、§4.2.5 语码转换与 §4.3 同传）→ HB-07 | 复现核心算法并上线实时 Voice Agent |
| **Track C · DSP / LLM 精准直通** | `2～4 周` | 按[导读第 3 节](00_overview.md#sec-3)跳过已熟小节直攻盲区 | 快速补齐跨界声学或大模型短板 |
| **Track D · 前沿深研与全栈复现** | `10～14 周` | Track B + 附录 C 关卡 3 + 第 17～20 章 + 8 篇手册 | 推导前沿方法并开展多卡源码复现 |

阅读时建议先看图示与小数字算例再顺推导：遇到陌生符号查[附录 A](21_appendix-symbols-math.md)，遇到延迟突增、爆音或掉质查[附录 B §22.3 排障树](22_appendix-guide.md#sec-22-3)，准备搭建亚 400 ms WebRTC Voice Agent 与全模态微调则直接看 [HB-07 毕业实战](../codes/chapters/ch00/research/07_capstone_voice_agent_and_omni_sft.md)。

### 音频试听安全与本地实验台四项自检

> **听觉对照**：播放全书 139 段随仓 WAV 音频前请先调低音量，纯音、爆音与量化失真体感响度明显高于人声；第 9 章双声道全双工与第 18 章 3D 空间声场建议戴耳机。

在仓库根目录运行下面四条命令即可核验本地零 GPU 环境（Windows 将 `.venv/bin/python` 换为 `.\.venv\Scripts\python.exe`）；若需在浏览器顺畅试听音频并拖动进度条、或展开页面内嵌微模拟器，可额外运行 `.venv/bin/python scripts/serve_site.py` 启动本地 HTTP 206 预览服务并访问 `http://127.0.0.1:8877/site/index.html`：

```bash
.venv/bin/python -m codes.chapters.ch00.first_omni_lab --save-wav
.venv/bin/python scripts/omni_lab.py run quickstart
.venv/bin/python -m codes.chapters.ch00.chapter00_exercises
.venv/bin/python -m unittest discover -s tests -v
```

核对四项标志性读数即可继续：`first_omni_lab` 默认输出 `50.0 Hz / 127` 帧、首组 `35.0 ms`（加 `--pool 8` 为 `12.5 Hz / 31` 帧、首组 `95.0 ms`）；`omni_lab.py run quickstart`（对应 `quickstart_demo`）输出 `shape=(63, 40)` 与 `3.35 → 9.43 dB`；`chapter00_exercises` 以退出码 `0` 结束，首题宽动态信噪比输出 `65.0184 / 137.2656 dB`，STFT 与 RoPE（旋转位置编码）误差均小于 $10^{-13}$；`unittest` 结尾打印 `OK`。完整脚本说明见[`scripts/README.md`](../scripts/README.md)，338 题与 139 段随仓 WAV 索引见 [HB-05](../codes/chapters/ch00/research/05_exercises_audio_and_labs.md)，8 篇源码手册见 [HB-00](../codes/chapters/ch00/research/README.md)。

### 15 分钟通关自检

- 已亲耳分辨分块爆音、四声拉平、声码器量化失真与级联冷场，并记住 `6,000×` 速率悬崖与 `81.13%` 反讽意图损失。
- `.venv` 跑通 `chapter00_exercises` 与 `first_omni_lab`，并听过自己导出的 `first_vowel.wav`。
- 亲手改过 `q_max`、`pool`、`bits`、`vad_eot`，确认了码率、音质、帧率与延迟之间的硬权衡。
- 选定了 **Track A / B / C / D**，按对应起点进入[第 0 章关卡 1A](00_math-foundations.md#sec-0-1) 或[第 1 章](01_problem-definition.md)。

---

> 本篇信息：配图 2 张（全景矢量图 + 图 165） ｜ 前篇：[全书导读](00_overview.md) ｜ 后篇：[第 0 章 声音信号、信息论与序列注意力按需基石](00_math-foundations.md)
