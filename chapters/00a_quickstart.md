# 入门前哨：10 分钟听出声音崩塌与首个零 GPU 实验

🌐 **简体中文** ｜ [English](../chapters_en/00a_quickstart.md)

> **阅读节奏**：精读 15 分钟 · 试听 5 分钟 · 微玩具与实验 10 分钟
>
> **LLM 工程师快速差分通道（Skip-to-Audio-Delta）**：如果你已熟悉 Python 虚拟环境与标准 Transformer 序列建模，可直接跑完第 1 节的 `omni_lab.py doctor` 与 `toy 01 / 02` 建立听觉体感，再扫一眼 `6,000×` 序列长度悬崖与 `first_omni_lab` 的 4 项改参表，即可跳过其余基础铺垫直入[第 1 章](01_problem-definition.md)。

初学者学语音大模型常卡在第一步，不是因为公式太难，而是在还没亲耳听过“声波怎么崩塌”前，就被一连串声学缩写拦在了门外。本篇不下载大模型权重、也不展开长证明，只带你办妥三件事：用 10 秒体检脚本配好零 GPU 环境、拿 3.20 秒咖啡馆订单录音跑通 `toy 01 / 02` 亲耳听出混叠与电音失真、再运行全书第一个纯 NumPy 实验并亲手改 4 个参数。

---

<a name="sec-1"></a>

## 1. 先听见声音如何崩塌，再 3 分钟配好零 GPU 环境

把一段日常语音变成大模型能读写并低延迟说出口的信号，总共跨越五步：采样成波形 → 提时频特征 → 压缩成离散编号 → 交给多模态主干思考 → 用声码器还原成声波。

![声音怎样变成大模型的 Token 并说出口：00a 快速上手全景流水线](../figures/svg/svg_00a_wave_to_token.svg)

顺着上方流水线从左往右看，核心主线只有一条：先通过声学前端与神经编解码器，把 `256 kbps` 原始声波压成 `12.5 Hz` 低帧率离散序列；再靠端到端全双工省去串行转写等待，把首响从 `1,150 ms` 压到 `320 ms`。由于模型吐出的离散 token 本身只是一串整数编号，输出端必须交给**声码器（Vocoder）**或编解码器的解码侧，把编号反向还原成连续气压波形，耳机才会响起人声（详见[第 3 章](03_neural-codecs-tokenizers.md)与[第 5 章](05_tts-speech-generation.md)）。

### 第一步：试听 3.20 秒咖啡馆 Hero Clip 与浏览器反例

全书贯穿一套统一的测试母源——**3.20 秒咖啡馆订单语音**（16 kHz 单声道 PCM16，同组 `-18 dBFS` 共享导出增益），原话为：*“请帮我取消四十二号订单，嘶——算了，还是送到三楼咖啡馆吧。”* 这一句话麻雀虽小、五脏俱全，同时包含普通话四声、高频齿擦音、数字与句中反悔改口。

> **听觉对照**（点击播放前请先调低耳机或音箱音量）：
>
> - **干净参考母源（3.20 秒）**：[hero_zh_cafe_clean_3200ms.wav](../assets/audio/v2/hero/hero_zh_cafe_clean_3200ms.wav) —— 留意“四十二”“嘶——”等清脆齿擦音与句中改口停顿。
> - **咖啡馆轻度噪声版（+10 dB 信噪比）**：[hero_cafe_mix_snr10db.wav](../assets/audio/v2/hero/hero_cafe_mix_snr10db.wav) —— 背景谈笑隐约可闻，人声整体依然清晰可懂。
> - **咖啡馆强噪版（+5 dB 信噪比）**：[hero_cafe_mix_snr5db.wav](../assets/audio/v2/hero/hero_cafe_mix_snr5db.wav) —— 与公共领域餐厅人声底噪线性混合，听辨嘈杂环境下高频辅音如何被淹没。

紧接着，不装任何软件，先点开下方内嵌的 **Lab 1 编解码微模拟器**。把残差码本层数 $Q$ 从 `1` 拖到 `2, 4, 8`，感受发闷的金属量化杂音逐层消退，再勾上“普通话四声反例”亲耳听清极低码率如何把“妈、麻、马、骂”压成平板机器音。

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

如果想一次听完延迟冷场与另四类高频线上故障，可打开 [Lab 4（全双工打断与 1,150 ms vs 320 ms 延迟）](../assets/readme/lab/lab04_duplex_latency_bargein.html) 与首页 [4 组精选 A/B 失效对照](../site/index.html#course-play)（全部 17 枚离线交互工具见[`assets/readme/lab/README.md`](../assets/readme/lab/README.md)）：

| 首页失效对照 | 重点听哪几秒 | 坏掉的声音像什么（vs 修复后） | 对应原理章节 |
|---|---|---|---|
| **速听 1 · 分块硬切爆音** | 每隔 `0.16 s` 的拼接节拍 | 接缝处反复蹦出刺耳“哒、哒”咔哒声（改用 `16 ms` Hann OLA 后突跳降 `27.2×`） | [第 3 章 §3.5.3](03_neural-codecs-tokenizers.md#sec-3-5-3) |
| **速听 2 · 附和 vs 真插话** | 戴耳机，左耳用户“嗯”与真抢话瞬间 | 好系统遇轻声附和保持双流讲完、遇真插话 `150 ms` 停嘴；坏系统被“嗯”反复打断 | [第 9 章](09_full-duplex-dialogue.md) |
| **速听 3 · 声码器粗量化** | 通听元音尾音与齿擦音 | 全 `INT4` 伴随持续高频金属电流蜂鸣（混合精度回升 `+27.3 dB`） | [第 14 章](14_streaming-serving-edge.md) |
| **速听 4 · 四声被压平** | 依次听四个 `/ma/` 音节 | 音高曲线拉成恒定直线，“妈、麻、马、骂”混成一个平板机器音 | [第 3 章 §3.3.4](03_neural-codecs-tokenizers.md#sec-3-3-4) |

> **三个高频缩写一句话白话注**：**FSQ（有限标量量化，Finite Scalar Quantization）**不用训练字典，而是给每一维特征画上几格固定刻度尺并直接四舍五入，天生没有闲置死码；**OLA（重叠相加，Overlap-Add）**在相邻两块音频接缝处留出短暂重叠区，前块淡出、后块淡入平滑过渡，用来消除硬切咔哒声；**INT4（4 比特整数量化）**把原本占 16 比特小数的模型权重压缩成仅 16 档的 4 比特粗整数，大幅省显存，但放进敏感声码器层易引发高频电流杂音。

### 第二步：3 分钟装好 `.venv` 并跑通 `omni-lab doctor` 与 `toy 01 / 02`

本仓库只需先认清 5 个顶层目录：`chapters/`（26 篇中文主文档，英文在 `chapters_en/`）、`exercises/`（对应独立习题册）、`codes/`（纯 NumPy 核心代码与 `HB-00`–`HB-07` 位于 `codes/chapters/`，14 套单文件可听微玩具位于 `codes/toys/`）、`assets/audio/v2/` 与 `assets/readme/lab/`（Audio Pack v2 试听资产与 17 枚浏览器工具），以及 `scripts/`（统一入口 `omni_lab.py` 与本地预览服务）。

仅做零 GPU 学习、运行微玩具与 338 道纯 NumPy 练习时，只需用 `pip install -e .` 安装 `pyproject.toml` 声明的轻量核心依赖（仅需 `numpy>=1.26`）；如需离线重绘插图、构建课程站或导出 PDF，再安装根目录 `requirements.txt` 锁定的六个轻量包（`numpy`、`matplotlib`、`Markdown`、`pypdf`、`pillow`、`fonttools`），全程无需 PyTorch 或 GPU。在仓库根目录确认 Python 为 `3.10+`（推荐 `3.12+`）后，按平台执行安装与一键体检（Windows PowerShell 将首行换为 `py -3.12 -m venv .venv`，后续 `.venv/bin/python` 换为 `.\.venv\Scripts\python.exe`）：

```bash
python3 -m venv .venv && .venv/bin/python -m pip install --upgrade pip && .venv/bin/python -m pip install -e .
# 如需构建静态站、重绘插图或导出 PDF，再补装全量零 GPU 出版依赖：
# .venv/bin/python -m pip install -r requirements.txt
.venv/bin/python scripts/omni_lab.py doctor
.venv/bin/python scripts/omni_lab.py toy 01
.venv/bin/python scripts/omni_lab.py toy 02
```

三条 `omni_lab.py` 命令会在几秒内完成三项验证，直接把抽象概念变成耳机里的声音对照：

| 运行命令 | 默认母源与作用 | 你会立刻看到并听见的实测现象 |
|---|---|---|
| `omni_lab.py doctor` | 10 秒体检 Python、NumPy、播放器、18 段母源、Audio Pack v2 与 14 套微玩具 | 全部显示 `[PASS]`，确认 `hero_v2` 与 `14/14` 套微玩具就绪，耗时不足 `0.5 s` |
| `omni_lab.py toy 01` | 以 3.20 秒咖啡馆 Hero Clip 演示**欠采样混叠**与**STFT 窗长测不准** | 4 倍无抗混叠抽取跌至 **`-1.6 dB`**（高频折返怪音）；同等稀疏截断下 `32 ms` 甜点 **`+12.5 dB`**，`4 ms` 短窗跌至 **`+7.0 dB`**（频率粗糊），`128 ms` 长窗跌至 **`+10.2 dB`**（瞬态拖尾缝漏升 `28%`）；`25 ms` 无截断 WOLA 完美重建达 **`+101.6 dB`** |
| `omni_lab.py toy 02` | 以同一 3.20 秒 Hero Clip 演示**单层 RVQ 金属电音**与**硬切咔哒声 vs 50% WOLA** | `RVQ Q=1` 仅 **`4.6 dB`**（强量化金属噪）；升到 `Q=4` 回升至 **`9.8 dB`**（人声清晰）；`160 ms` 独立分块硬切接缝均跳 **`0.1038`**（咔哒爆音），换用 `50%` 重叠 `sqrt(Hann)` WOLA 后接缝跳变降至 **`0.0234`**（降跳 **`4.4×`**，SNR 升至 **`+9.7 dB`**） |

每运行一次 `toy`，脚本都会按同组 `-18 dBFS` 共享增益输出对照 `.wav` 文件（绝不各自归一化放大底噪，保证听感公平）。建议用下面两条带参数命令，把音频输出到固定文件夹方便依次双击对比，甚至换上你自己用手机录的一段 3 秒清声 WAV 亲自体验崩塌：

```bash
.venv/bin/python scripts/omni_lab.py toy 01 --out /tmp/toy01
.venv/bin/python scripts/omni_lab.py toy 02 --out /tmp/toy02 --in your_voice.wav
```

戴上耳机依次听完 `/tmp/toy01` 与 `/tmp/toy02` 里的对照音频时，重点捕捉四个典型听觉印记：`toy 01` 里 `4×` 无抗混叠抽取让清脆的“四十二”高频发尖变怪（高音折返成低频伪音），`128 ms` 长窗让爆破音拖出像水下回声一样的糊尾；`toy 02` 里 `RVQ Q=1` 让声音蒙上一层粗糙金属电音，`160 ms` 硬切则在固定节拍上反复蹦出“哒、哒”咔哒声。这些现象正好一一对应全书第 0、2、3、14 章的核心推导。若安装或运行报错，按下方常见排查处理：

| 常见现象 | 常见原因 | 一步解决办法 |
|---|---|---|
| `python3: command not found` | 未装 Python 3.10+（推荐 3.12+）或 Windows 命令名不同 | 核对 `python --version >= 3.10`（推荐 `3.12+`）或改用 `py -3.12` |
| `No module named 'codes'` | 不在仓库根目录运行，或漏写 `-m` | `cd` 回含 `requirements.txt` 的根目录并保留 `-m` |
| `pip install` 慢或超时 | 软件源网络波动 | 追加 `-i https://pypi.tuna.tsinghua.edu.cn/simple` |
| 找不到已装的 `numpy` | 调到了系统全局 `python` | 显式运行 `.venv/bin/python`（Windows 用 `.\.venv\Scripts\python.exe`） |

### 两组必算的底层账：为何不能把声音直接当文字处理？

还没读公式前，先把全书最关键的两笔直觉账装进脑子——它们直接解释了为什么语音不能硬塞进纯文本大模型，也不能靠“零错字语音识别”一劳永逸。

**第一笔账：1 分钟口语的 `6,000×` 序列长度悬崖。** 日常说话 1 分钟约 `240` 个汉字 token（`4 tok/s`），但同样 60 秒单声道声音在不同表征层级的单元数 $N$ 与全局自注意力 $O(N^2)$ 代价天差地别：

| 60 秒同一段口语的表征层级 | 帧率 / 码率 | 60 秒单元数 $N$ | 相对文本倍率 | 自注意力 $N^2$ 倍率 |
|---|---|---:|---:|---:|
| **24 kHz 16-bit 原始波形**（16 kHz 为 `256 kbps`） | `384 kbps`（`24,000` 点/s） | `1,440,000` | `6,000.0×` | `36,000,000×` |
| **100 Hz 对数梅尔频谱**（10 ms 帧移） | `100` 帧/s | `6,000` | `25.0×` | `625×` |
| **50 Hz 自监督编码特征**（Whisper / HuBERT 级） | `50` 帧/s | `3,000` | `12.5×` | `156.25×` |
| **12.5 Hz 神经编解码时间步**（Mimi；8 层展平为 `6,000`） | `12.5` 步/s（`1.1–1.65 kbps`） | `750` | `3.125×` | `9.77×` |
| **口语转写文本基准** | 约 `48–60 bps`（`4 tok/s`） | `240` | `1.0×` | `1.0×` |

直接把原始声波送进标准注意力，计算量比等长文字暴涨上千万倍。这就是[第 2～3 章](02_acoustic-frontends-ssl.md)拼命把帧率压向 `50 Hz` 乃至 `12.5 Hz` 的物理动因。

**第二笔账：哪怕语音识别做到 `0%` 错字，只看文字猜反讽意图的准确率也会封顶 `75%`。** 假设日常交流里字面夸奖和抱怨各占一半，其中 `25%` 的时候说话人用叹气反讽把意思翻个面。语音转写一字不差时，四种真实组合落到文字端变成两对一模一样的句子：

| 说话人的字面用词与语气 | 发生概率 | `0%` 错字转写文字 | 真实意图 | 只看文字的最优猜法 |
|---|---:|---|---|---|
| 字面抱怨 + 真心语气 | `37.5%` | “真是太糟了” | 真不满 | 照字面猜“不满”（猜对） |
| 字面抱怨 + 调侃反讽 | `12.5%` | “真是太糟了” | 玩笑夸奖 | 语调消失只能猜“不满”（必错） |
| 字面夸奖 + 真心语气 | `37.5%` | “真是太棒了” | 真赞同 | 照字面猜“赞同”（猜对） |
| 字面夸奖 + 叹气反讽 | `12.5%` | “真是太棒了” | 反讽吐槽 | 语调消失只能猜“赞同”（必错） |

无论下游文字大模型参数量多大，面对一模一样的文字只能按大概率照字面猜，因此必然错掉全部 `25%` 反讽句，准确率硬锁在 `37.5% + 37.5% = 75%`——在信息论里，这意味着转成纯文本那一刻就永久丢失了 **`81.13%`** 的意图信息（具体同句真声试听与香农熵推导见[第 1 章 §1.4.3](01_problem-definition.md#sec-1-4-3)）。

---

<a name="sec-2"></a>

## 2. 首个纯 NumPy 实验：四元音波形、梅尔谱、RVQ 与延迟预算

跑完 `toy 01 / 02` 听出崩塌后，我们再用 10 分钟亲手跑通仓库里的第一个完整端到端纯 NumPy 迷你管线——它把**四元音合成波形 → 100 Hz 对数梅尔谱 → 池化降帧 → 8 级残差量化（RVQ） → 端到端首响延迟（TTFA）对比**串在同一条脚本里。

先把实验里会碰到的几个声学基础词用一句人话对齐：**PCM** 是未压缩的原始声压采样点；声带振动的音高叫**基频** $f_0$，口腔共鸣腔把特定频段放大形成的能量峰叫**共振峰**（$F_1, F_2, F_3$），决定了人耳听到的是 `/a/`、`/i/`、`/u/` 还是 `/e/`；**STFT**（短时傅里叶变换）把声音切成小段做频率分解，每段长度叫**窗长**、相邻两段起点间隔叫**帧移**；**Log-Mel** 是按人耳低频细、高频粗的听感合并后的对数频谱；**RVQ** 则在向量量化基础上多层叠加，第 1 层抓大轮廓，后续每层专门拟合上一层剩下的误差。

![图165 15 分钟入门实验信号流：元音波形、Log-Mel、降采样、RVQ 压缩与全双工首响对比](../figures/fig165_concept_quickstart_lab_pipeline.png)

图 165 完整画出了脚本的 5 步流向：`40,960` 点合成波形（`2.56 s @ 16 kHz`）先压成 `40 × 254` 帧的 `100 Hz` 对数梅尔谱（同时保留为统一参考 `ref`），再经 `2×` 时间池化降为 `127` 帧 `50 Hz` token，最后逐级做 `Q = 1..8` 层 RVQ 量化并核对 `320 ms` vs `1,150 ms` 的首响延迟。

### 动手前先心算两条核心式子

第一条算**离散码率与相邻帧名义步进**：对 `16 kHz` 录音，窗长 `400` 点（`25 ms`）、帧移 `160` 点（`10 ms`）给出 `100 Hz` 梅尔谱，经 `2×` 池化变为 `50 Hz` token 帧率。每级码本有 $V_q = 8$ 个候选编号（每个编号占 $\log_2 8 = 3\ \mathrm{bit}$）：

$$
R = f_r \cdot Q \cdot \log_2 V_q = 50 \times Q \times 3 = 150\,Q\ \mathrm{bps}, \qquad
L_{\mathrm{buf}} = \frac{1}{f_r}.
$$

其中 $R$ 是总比特率（单位 `bps`），$f_r$ 是 token 帧率（默认 `50 Hz`），$Q$ 是残差量化层数（`1..8`），$V_q$ 是每层码本大小（默认 `8`），$L_{\mathrm{buf}}$ 是相邻 token 帧的步进周期（默认 `20 ms`）。把 $Q = 1, 2, 4, 8$ 代入，码率依次为 **`0.15`、`0.30`、`0.60`、`1.20 kbps`**，相对 `256 kbps` 原始 PCM 压缩超 `200×`。

顺手做一道工业级 **10 秒整除心算**：第 1 节流水线里的 `12.5 Hz` 流式编解码器（如 Mimi 8 层，每层 `2,048` 词表占 `11 bit`）总码率为 $12.5\ \mathrm{Hz} \times 8 \times 11\ \mathrm{bit} = \mathbf{1{,}100\ \mathrm{bps}}$（`1.1 kbps`）。拿标准 `16 kHz × 16 bit = 256,000 bps` 原始声波直接相除，压缩比恰为 $256{,}000 / 1{,}100 \approx \mathbf{233\times}$（若相对 `24 kHz × 16 bit = 384,000 bps` 更是压缩 `349×`），正是这逾两百倍的压缩让声音顺利走进大语言模型。

顺手记牢**不补零有效帧数的数法**：为什么总长 $N$ 点的录音切窗宽 $N_{\mathrm{win}}$、帧移 $H$ 时，总帧数等于 $1 + \lfloor (N - N_{\mathrm{win}}) / H \rfloor$？用一把 10 格小尺子（$N=10$、窗宽 $4$、帧移 $2$）就能一眼数清——第 1 帧先占掉 `4` 格，剩下 `6` 格还能向右滑 `6 / 2 = 3` 次，加上第 1 帧共 `4` 帧：

```text
采样点下标:  0  1  2  3  4  5  6  7  8  9
第 1 帧:   [0..3]
第 2 帧:         [2..5]
第 3 帧:               [4..7]
第 4 帧:                     [6..9]   -> 共 1 + (10 - 4) / 2 = 4 帧
```

把这套数法代入本实验的 `40,960` 点录音（`400` 窗长、`160` 帧移），恰得 `254` 帧；`2×` 池化得 `127` 帧，凑齐第 1 组需要 `400 + 160 = 560` 点（`35 ms`），而 `8×` 池化凑齐第 1 组需要 `400 + 7 × 160 = 1,520` 点（`95 ms`）。

第二条算**级联与原生全双工首响延迟比**：

$$
\frac{L_{\mathrm{cascade}}}{L_{\mathrm{duplex}}} = \frac{300 + 200 + 350 + 220 + 80}{80 + 100 + 60 + 80} = \frac{1150}{320} \approx 3.59\times.
$$

其中分子 $L_{\mathrm{cascade}}$ 是传统半双工五段串行耗时（静音判停 `300` + 转写 `200` + 大模型首词 `350` + 合成首包 `220` + 网络 `80 ms`），分母 $L_{\mathrm{duplex}}$ 是原生全双工四段耗时（因果编码 `80` + 双流主干 `100` + 因果声码 `60` + 网络 `80 ms`）。单是级联里的静音干等（`300 ms`），就几乎抵得上全双工跑完全程（`320 ms`）。

### 一行跑通并亲手改 4 个参数

在仓库根目录运行下面两条命令：第一条会导出合成四元音 `first_vowel.wav` 并打印 `Q = 1, 2, 4, 8` 级 RVQ 的码率与信噪比；第二条通过统一入口复现导读图 0 的 `25 Hz / Q = 1..4` 轻量版：

```bash
.venv/bin/python -m codes.chapters.ch00.first_omni_lab --save-wav
.venv/bin/python scripts/omni_lab.py run quickstart
```

完整源码位于 [`codes/chapters/ch00/first_omni_lab.py`](../codes/chapters/ch00/first_omni_lab.py)，在仓库根目录可直接复制以下 14 行 Python 代码运行并复现全部核心读数：

```python
from pathlib import Path
from codes.chapters.ch00.first_omni_lab import run_first_omni_lab

# 1. 运行四元音合成 -> 100 Hz Log-Mel -> 50 Hz 池化 -> Q=1..8 RVQ -> TTFA 预算对比
res = run_first_omni_lab(
    fs=16000, dur=2.56, n_fft=400, hop=160, pool=2,
    bits=3, q_max=8, vad_eot=300.0,
    save_wav_path=Path("first_vowel.wav"), quiet=True,
)
# 2. 打印帧率、Q=1/2/4/8 级码率与梅尔 SNR 及 3.59x 全双工首响提速
print(f"Token rate: {res['token_rate_hz']:.1f} Hz ({res['token_frames']} frames, first group {res['first_group_ms']:.1f} ms)")
for st in res["stages"]:
    if st["q"] in (1, 2, 4, 8):
        print(f"Q={st['q']}: {st['bitrate_kbps']:.2f} kbps | Mel SNR={st['mel_snr_db']:.2f} dB")
print(f"TTFA speedup: {res['speedup_x']:.2f}x ({res['cascaded_ms']:.0f} ms vs {res['duplex_ms']:.0f} ms)")
```

默认参数下，你会看到三条清晰规律：`50 Hz / 127` 帧（首组 `35.0 ms`）把全局自注意力矩阵压成原来的 `1/4`；RVQ 随层数呈边际递减——`Q=1` 得 `6.86 dB`、`Q=2` 涨到 `8.99 dB`（`+2.13 dB`）、`Q=4` 到 `12.22 dB`、`Q=8` 到 `15.19 dB`，而名义步进恒为 `20.0 ms`；首响加速比精确为 `3.59×`。调低音量播放 `first_vowel.wav`，可以依次听出 `/a/ → /i/ → /u/ → /e/` 四段共振峰滑动（想听不同层数码本的真实听感差异，继续拖动上方 Lab 1 滑块或重听 `toy 02`）。

现在在 `.venv/bin/python -m codes.chapters.ch00.first_omni_lab` 后分别追加下面 4 个开关，亲手触发四条核心工程权衡：

| 小实验 | 追加参数 | 实测读数变化 | 背后的硬权衡与主讲章节 |
|---|---|---|---|
| **实验 A · 只留 1 层码本** | `--q-max 1` | 码率降 `8×`（`1.20 → 0.15 kbps`），SNR 暴跌 `-8.33 dB`（`15.19 → 6.86 dB`），步进仍 `20 ms` | 单层极省码率但保不住音色与四声起伏（[第 3 章 §3.2](03_neural-codecs-tokenizers.md#sec-3-2)） |
| **实验 B · 压到 12.5 Hz** | `--pool 8` | 帧数 `127 → 31`，码率降 `4×`（`0.30 kbps`），SNR 微降 `-2.13 dB`（`13.06 dB`），首组拉长至 `95 ms`、步进 `80 ms` | 低帧率大幅解放序列算力，但拉长单帧攒帧等待（[第 6 章 §6.1](06_multistream-omni-architectures.md#sec-6-1)） |
| **实验 C · 每级少 1 比特** | `--bits 2` | 码本容量减半（$V_q = 8 \to 4$），`Q=8` SNR 跌 `-2.98 dB`（`12.21 dB`），`Q=1` 跌至 `3.71 dB` | 每少 1 比特候选代表点腰斩，粗颗粒感立刻加剧（[第 3 章 §3.1](03_neural-codecs-tokenizers.md#sec-3-1)） |
| **实验 D · 保守静音等待** | `--vad-eot 700` | 级联 TTFA 拉长至 `1,550 ms`，全双工稳守 `320 ms`，提速比扩至 `4.84×` | 调长静音等待防误打断会把对话拖慢，迫使系统改用语义端点（[第 9 章 §9.2](09_full-duplex-dialogue.md#sec-9-2)） |

---

<a name="sec-3"></a>

## 3. 实验台自检与选定起步点

如果你准备在浏览器里畅听全书随仓 WAV、拖动音频进度条并交互操作全部 17 枚浏览器工具（6 个综合实验室 + 11 枚分章微仿真器），可以在仓库根目录启动本地 HTTP 206 预览服务，再打开 `http://127.0.0.1:8877/site/index.html`：

```bash
.venv/bin/python scripts/serve_site.py
```

离开入门前哨前，用下面 4 条命令做一次完整验通（详细分轨与 4 周路线见[导读第 3 节](00_overview.md#sec-3)，338 题与音频清单见 [`HB-05`](../codes/chapters/ch00/research/05_exercises_audio_and_labs.md#sec-2)）：

```bash
.venv/bin/python scripts/omni_lab.py doctor
.venv/bin/python scripts/omni_lab.py toy 01
.venv/bin/python scripts/omni_lab.py toy 02
.venv/bin/python -m codes.chapters.ch00.chapter00_exercises
```

核对四项通关标志即可进入正文：

- `omni_lab.py doctor` 全部项打印 `[PASS]`，且你已听过 3.20 秒咖啡馆 Hero Clip 及其 `+5 dB` 混噪版。
- `toy 01` 与 `toy 02` 顺利输出共享增益 WAV，你已亲耳分辨高频混叠怪音、`128 ms` 长窗拖尾、`RVQ Q=1` 金属电音与 `160 ms` 硬切咔哒声。
- `first_omni_lab` 与 4 项改参全部跑通，你已听过 `first_vowel.wav` 并理解帧率、码本与延迟的联动制约。
- `chapter00_exercises` 以退出码 `0` 结束，确认本地零 GPU 算力环境健康无误。

刚才在 `toy 01`、`toy 02` 和 `first_omni_lab` 里，你已经亲耳听见高频折返、窗口拖尾与粗糙量化对人声的破坏。接下来的[第 0 章](00_math-foundations.md)把这些听觉现象翻译成几把趁手的数学尺子——用最朴素的整数算例讲清采样、量化、STFT、因果卷积、注意力与 RoPE。读完前半部分的关卡 1A（零复数、零求导），你就能直接开启[第 1 章](01_problem-definition.md)的全模态核心版图。

---

> 前篇：[导读与课程大纲](00_overview.md) ｜ 下一篇：[第 0 章 声音信号、信息论与序列注意力按需基石](00_math-foundations.md)
