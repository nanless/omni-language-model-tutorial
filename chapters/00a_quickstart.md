# 入门前哨：15 分钟零 GPU 上手与学习路线指南

🌐 **简体中文** ｜ [English](../chapters_en/00a_quickstart.md)

> 入门前哨 · 前篇：[全书导读](00_overview.md) ｜ 后篇：[第 0 章 声音信号、信息论与序列注意力按需基石](00_math-foundations.md) ｜ [附录 C 高阶数学工具箱](23_appendix-advanced-math.md)

---

刚读完[全书导读](00_overview.md)，准备翻开第 0 章数学预备前，先花 15 分钟亲耳听听语音大模型最核心的物理矛盾，并在普通笔记本 CPU 上跑通第一个端到端实验。初学者容易受挫，往往不是因为公式太难，而是在还没听见失真、也没见识过“6,000 倍速率悬崖”和“零字错率反讽坍塌”之前，就先被一堆跨学科记号拦住了脚步。

本篇不堆砌定理推导，也不下载任何模型权重，只帮你轻松办妥四件事：免安装听懂编解码失真与全双工延迟、用两组一眼看懂的数字建立底层动机、5 分钟搭好纯 NumPy 环境并跑通“波形 → 梅尔谱 → 残差量化 → 延迟预算”（支持导出 `.wav` 亲耳试听），最后选定贴合自己背景的学习轨道。

### 本章要点快速索引（要点 → 公式 / 配图 / 实验）

| 本章要点 | 对应公式 | 对应配图 | 对应实验 / 练习 |
|---|---|---|---|
| 零安装听觉直觉 + 速率失配与反讽坍塌钩子（[§1](#sec-1)） | —（前哨零定理） | —（浏览器合成） | `Lab 1`、`Lab 4`、`E01-02`、`E01-11` |
| 5 分钟纯 NumPy 本地环境与依赖自检（[§1](#sec-1)） | — | — | `pyproject.toml` |
| 15 分钟端到端脚本：波形→梅尔谱→RVQ→延迟（[§2](#sec-2)） | — | 图 165 | `first_omni_lab.py --save-wav` |
| 学习轨道选型与第 0 章测试台验收（[§3](#sec-3)） | — | — | `E00-01` ～ `E00-08` |

---

<a name="sec-1"></a>

## 1. 零安装听觉体验与 5 分钟本地环境配置

### 第一步：用耳朵建立直觉（3 分钟，无需装 Python）

打开终端之前，先点开仓库自带的两个免安装单文件浏览器实验室，再听完课程首页的 4 组 A/B 对照。它们都在本地浏览器里实时合成 16 kHz 音频，不申请麦克风权限，也默认关闭自动播放（点击播放前请先调低耳机或音箱音量）：

1. **Lab 1（压缩码率与失真）**：[在线打开 Lab 1](https://nanless.github.io/omni-language-model-tutorial/assets/readme/lab/lab01_mel_rvq_codec.html)，或克隆后离线双击 [`lab01_mel_rvq_codec.html`](../assets/readme/lab/lab01_mel_rvq_codec.html)。把残差码本层数从 $Q=1$ 逐步调到 $2, 4, 8$，亲耳听见发糊的金属量化杂音一点点退去；再打开**“普通话四声反例”**，感受极低码率抹平音高（基频 $f_0$）带来的声调混同。
2. **Lab 4（全双工打断与延迟瀑布）**：[在线打开 Lab 4](https://nanless.github.io/omni-language-model-tutorial/assets/readme/lab/lab04_duplex_latency_bargein.html)，或离线双击 [`lab04_duplex_latency_bargein.html`](../assets/readme/lab/lab04_duplex_latency_bargein.html)。先体验 1,150 ms 级联管线像“对讲机”一样的冷场等待，再切到 320 ms 原生全双工并点**“立即打断”**，最后打开**“咖啡馆噪声与回馈词”**反例。全部 6 个实验室见[实验室总索引](../assets/readme/lab/README.md)。
3. **首页 4 组精选 A/B 失效对照**：打开[在线反例展区](https://nanless.github.io/omni-language-model-tutorial/site/#course-cases)或本地 [`site/index.html#course-cases`](../site/index.html#course-cases)。每组 A/B 锁定完全相同的音量增益，方便直接听出四类真实线上毛病：
   - **Case 01（第 3 章）**：把流式音频切成 0.16 秒小块直接硬拼，接头处会发出刺耳的“咔哒”声（咔哒比衡量接缝突跳强度，高达 `57.38`）；改用淡入淡出重叠拼接（Hann OLA，让相邻块权重之和恒为 1）后，突跳降至 `3.06`（降 `18.7×`）。
   - **Case 02（第 9 章，建议戴耳机）**：左耳是你，右耳是助手。听辨轻声附和“嗯”（320 ms）时系统保持 `DUAL` 态流畅讲完，对比真正抢话时系统在 `150 ms` 内干脆收声让出话筒。
   - **Case 03（第 14 章）**：这组声码器教学模拟同时改变内部和尾段位宽。固定同一段五音节参考和 Snake 系数 5，内部/尾段从 4/4 位改为 8/32 位，SI-SDR 从 10.10 dB 升到 38.63 dB。指标越高，增益对齐后越接近参考。另两组对照为 4/32 位 14.62 dB、8/4 位 12.33 dB。尾段含多道运算，两段试听无法单独归因于末层。
   - **Case 04（第 3 章 §3.3.4）**：这组模拟保留普通话 `/ma/` 的元音共振峰，把四声的基频都设为 `192 Hz`，听听“妈、麻、马、骂”少了哪条线索。

### 先看两组数字：为什么不能把语音直接当成“更快一点的文字”？

很多刚从文本大模型转过来的读者会问两个直觉问题：① *“既然 Transformer 能喂文字，为什么不直接把麦克风采到的数字塞进大模型？”* ② *“就算不直接塞波形，先用现成语音识别（ASR）转成零差错文字再交给 LLM，难道还不够吗？”* 无需任何高深定理，下面两张确定性算账表直接给出答案：

**钩子一：1 分钟日常口语的 `6,000×` 序列长度悬崖。** 人类正常说话每分钟大约吐出 `240` 个文本 token（约 `4 tok/s`，有效语义信息率仅 `~48–60 bps`）。但同样 60 秒单声道语音，在逐级压缩前的序列长度与自注意力 $O(N^2)$ 算力倍率如下：

| 60 秒同一段口语的表征层级 | 原始码率 / 帧率 | 60 秒离散单元数 $N$ | 相对文本长度倍率 | 全序列注意力 $N^2$ 相对代价 |
|---|---|---:|---:|---:|
| **24 kHz 16-bit 原始波形**（16 kHz 为 `256 kbps` / `960,000` 点） | `384 kbps`（`24,000` 点/秒） | `1,440,000` | `6,000.0×` | `36,000,000×`（16 kHz 为 `16,000,000×`） |
| **100 Hz 对数梅尔频谱**（10 ms 帧移） | `100` 帧/秒 | `6,000` | `25.0×` | `625×` |
| **50 Hz 自监督编码特征**（Whisper / HuBERT 级） | `50` 帧/秒 | `3,000` | `12.5×` | `156.25×` |
| **12.5 Hz 神经编解码时间步**（Mimi；8 层展平为 `6,000`） | `12.5` 步/秒（`1.65 kbps` 级） | `750` | `3.125×` | `9.77×` |
| **口语转写文本基准** | `~48–60 bps`（`4 tok/s`） | `240` | `1.0×` | `1.0×` |

一眼就能看清：直接把 1 分钟原始波形塞进标准自注意力，计算矩阵会比同等文本暴涨 **1,600 万到 3,600 万倍**，连显卡显存的零头都装不下——这正是[第 2～3 章](02_acoustic-frontends-ssl.md)必须把声音一路压到 `50 Hz` 乃至 `12.5 Hz` 的物理根源。

**钩子二：哪怕语音识别做到 `0%` 字错率，纯文本瓶颈仍会弄丢 `81.13%` 的真实意图信息。** 假设同事加班时叹着气拉长音说了一句：*“那可真是太棒了。”* 字面用词 $W \in \{0, 1\}$（$0$ 为负面，$1$ 为正面） 正负各半（$P(W=1)=0.5$），而说话人有 $p_{\mathrm{irony}} = 25\%$ 的概率使用反讽语调（$S=1$ 时真实意图翻转，即异或关系 $Y = W \oplus S$）。假设你的 ASR 转写器达到了**神级 `0%` 字错率**（$\hat{W} = W$），只把字面文本交给下游 LLM：

| 字面用词 $W$ 与声学语调 $S$ | 发生概率 | `0%` 字错率转写文本 $\hat{W}$ | 说话人真实意图 $Y = W \oplus S$ | 只看文字的最优猜测 $\hat{Y}$ |
|---|---:|---|---:|---|
| 字面抱怨 $W=0$ + 真心直说 $S=0$ | `0.375` | `“真是太糟了”` | `0`（真不满） | `0`（猜对） |
| 字面抱怨 $W=0$ + 玩笑反话 $S=1$ | `0.125` | `“真是太糟了”` | `1`（实为调侃夸奖） | `0`（**语调丢失必错**） |
| 字面夸奖 $W=1$ + 真心直说 $S=0$ | `0.375` | `“真是太棒了”` | `1`（真赞同） | `1`（猜对） |
| 字面夸奖 $W=1$ + 叹气反讽 $S=1$ | `0.125` | `“真是太棒了”` | `0`（实为反讽吐槽） | `1`（**语调丢失必错**） |

看最后两列：因为“真心夸奖”和“叹气反讽”写下来都是完全相同的五个字 `“真是太棒了”`，哪怕把 LLM 换得再大，只看文字的贝叶斯理论准确率天花板也被死死锁在 `0.375 + 0.375 = 75.0%`！用信息论衡量，完整语音携带 $I(Y; X) = 1.0000\ \mathrm{bit}$ 意图信息，而 `0%` 字错率文本只剩 $I(Y; \hat{W}) = 0.1887\ \mathrm{bit}$，**单在文字瓶颈处就永久蒸发了 `81.13%` 的信息**。若反讽率升到 $50\%$，纯文本互信息彻底归零为 `0.0000 bit`（准确率跌成 `50.0%`）；即便在 $\varepsilon_a=0.10, \varepsilon_w=0.05$ 的有噪信道下，原生音频仍保留 `0.6010 bit`，是纯文本 `0.1515 bit` 的 **`3.97×`**。装好下方第二步的 `.venv` 后，只需一行命令即可亲手复算这两张表里的每一个数字（理论展开见[第 1 章 §1.2 与 §1.4.3](01_problem-definition.md#sec-1-2)）：

```bash
.venv/bin/python -m codes.chapters.ch01.chapter01_experiments --exercise E01-02,E01-11 --trace
```

### 第二步：认清 5 个目录，5 分钟配好零 GPU 环境

把仓库克隆到本地后，只需记住下面 5 个顶层目录，就能轻松找到全书所有正文、代码、插图与音频：

| 仓库目录 | 里面放了什么 | 常用场景 |
|---|---|---|
| `chapters/` 与 `chapters_en/` | 26 篇中英双语主文档（含导读、前哨与附录 A/B/C） | 日常阅读学习与随时查公式 |
| `codes/chapters/` | 36 个纯 NumPy 内核、338 道练习、112 段 WAV 与 8 篇实战手册 | 复算算例、跑练习、试听与查 GPU 配方 |
| `assets/readme/lab/` | 6 个免安装单文件双语浏览器实验室 | 零基础直觉试听或课堂演示 |
| `figures/` 与 `figures_en/` | 2 × 169 张中英文高清编号原理图 | 放大查看曲线、拐点与架构细节 |
| `scripts/` 与 `tests/` | 构建脚本、文风检查与自动化单元测试 | 核验本地环境健康或检查改动 |

接下来配置本地 Python 环境。根目录 `pyproject.toml` 与 `requirements.txt` 仅固定 `numpy`、`matplotlib`、`Markdown`、`pypdf`、`pillow` 与 `fonttools` 六个轻量依赖，无需安装 PyTorch 或 CUDA，通常半分钟就能装完。

在 **macOS / Linux** 仓库根目录先确认 `python3 --version` 不低于 `3.12`（若系统默认版本偏低，请将第一行替换为 `python3.13`），再依次执行：

```bash
python3 -m venv .venv
.venv/bin/python -m pip install --upgrade pip
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m codes.chapters.ch00.chapter00_exercises
```

在 **Windows PowerShell** 中从仓库根目录依次执行以下四条命令：

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m codes.chapters.ch00.chapter00_exercises
```

最后一条命令会运行第 0 章全部 8 道零 GPU 基础数学练习（`E00-01` ～ `E00-08`），以退出码 `0` 结束并打印各题确定性核对结果。首次配环境如果遇到报错，直接按下方四行速查表排查：

| 常见现象 | 常见原因 | 一步解决办法 |
|---|---|---|
| `python3: command not found` | 未安装 Python 3.12+，或 Windows 下命令名为 `py` / `python` | 运行 `python --version` 核对不低于 `3.12`，或改用明确路径 |
| `No module named 'codes'` | 在 `chapters/` 或 `codes/` 子目录运行，或漏掉 `-m` | `cd` 回到包含 `requirements.txt` 的仓库根目录并保留 `-m` |
| `pip install` 下载慢或超时 | 官方软件源网络波动 | 临时追加国内镜像，如 `-i https://pypi.tuna.tsinghua.edu.cn/simple` |
| 报找不到已安装的 `numpy` | 终端调用了系统全局 `python` 而非虚拟环境 | 始终显式执行 `.venv/bin/python`（Windows 用 `.\.venv\Scripts\python.exe`） |

第 0 章自检顺利通过后，就可以亲手跑通下方第一个端到端音频语言模型实验了。

---

<a name="sec-2"></a>

## 2. 15 分钟第一个语音实验：波形、Log-Mel、RVQ 与全双工延迟

下面我们用一段不依赖任何仓库模块的纯 NumPy 脚本，从零搭起一条完整的“迷你语音离散化与交互延迟实验台”，一次走通全书最核心的四个物理环节：**声波合成 → 梅尔时频压缩 → 多级残差向量量化 → 端到端首响延迟对比**。

开始读代码前，先用三句大白话认识马上会见到的三个核心名词：

- **谐波与共振峰（Harmonics & Formants）**：声带振动发出的基本音高叫基频 $f_0$，它的整数倍频率 $2f_0, 3f_0, \dots$ 叫谐波；而口腔张合与舌位变化就像共鸣箱，会把其中某几段频率放大成能量峰——这些峰就是**共振峰**（$F_1, F_2, F_3$），决定了人耳听到的是 `/a/`、`/i/`、`/u/` 还是 `/e/`。
- **残差向量量化（RVQ）与 $k$-means 聚类**：想把连续的语音特征变成离散编号，最直觉的办法是用 $k$-means 聚类把相似的语音帧归到 $K$ 个代表点（码本）里。第一级量化记下最粗的轮廓，再用下一级码本专门去拟合“上一级没拟合干净的剩菜（残差）”，一层层叠出清晰音质。
- **首响延迟（TTFA，Time-to-First-Audio）**：从你话音落下到耳机里响起助手第一个音节之间经过的毫秒数，直接决定对话像对讲机还是像打电话。

先看清信号流向与速率收敛图，让后面打印出来的每一个数字都能心算对上：

![图165 15 分钟入门实验信号流：元音波形、Log-Mel、降采样、RVQ 压缩与全双工首响对比](../figures/fig165_concept_quickstart_lab_pipeline.png)

### 运行前先用三步纸笔心算预测结果

1. **奈奎斯特频率与帧率算术**：采样率 $f_s = 16000\ \mathrm{Hz}$ 时，要保留任意相位，信号最高频率应严格低于奈奎斯特频率 $f_{\mathrm{Nyq}} = f_s / 2 = 8000\ \mathrm{Hz}$。STFT 帧移 $H = 160$ 个采样点对应时间间隔 $160 / 16000 = 10\ \mathrm{ms}$，即每秒 $100$ 帧（$100\ \mathrm{Hz}$）；再经 $2\times$ 时域平均池化，token 帧率变为 $f_r = 50\ \mathrm{Hz}$（每帧 $20\ \mathrm{ms}$）。
2. **RVQ 码率、帧移与原始 PCM 对比**。每级码本含 $V_q=8$ 个码字，每个索引占 3 位。码本固定后，各级只在同一帧内处理残差，无需等待下一帧。输出步进 $L_{\mathrm{buf}}$ 由帧率决定，下游自回归生成的排程另见第 6 章。

    $$
    R = f_r \cdot Q \cdot \log_2 V_q = 50 \times Q \times 3 = 150\,Q\ \mathrm{bps}, \qquad
    L_{\mathrm{buf}} = \frac{1}{f_r}.
    $$

    代入 $Q \in \{1, 2, 4, 8\}$，码率应依次等于 **$0.15$、$0.30$、$0.60$、$1.20\ \mathrm{kbps}$**，而 $50\ \mathrm{Hz}$ 下的名义帧间隔恒为 **$20.0\ \mathrm{ms}$**（与级数 $Q$ 无关）。对比 $16\ \mathrm{kHz}$、$16$-bit 原始 PCM 波形（$256\ \mathrm{kbps}$，理论满幅信噪比约 $98.09\ \mathrm{dB}$），$1.20\ \mathrm{kbps}$ 已经实现了超过 $200\times$ 压缩。

    无填充时，首组 $P$ 帧共需 $400+(P-1)\times160$ 个采样点。在 16 kHz 下，池化 2 帧、8 帧各需 560、1520 点，即 35、95 ms。以后各组才按 20、80 ms 步进（`frame_buf_ms`）。整段 40,960 点波形做无填充有效 STFT 共得 $1 + \lfloor (40{,}960 - 400)/160 \rfloor = 254$ 帧（因边界帧移比名义 256 帧少 2 帧），$2\times$ 池化后正好得到 $254 / 2 = 127$ 个 token。脚本用整句保留下来的帧做中心化并离线拟合码本，这两个时间量都不能用作实测首响。

3. **半双工级联与原生全双工 TTFA 预算**：传统级联必须串行等待静音端点（$300\ \mathrm{ms}$）、转写收尾（$200\ \mathrm{ms}$）、大模型首词（$350\ \mathrm{ms}$）、合成首包（$220\ \mathrm{ms}$）与网络抖动缓冲（$80\ \mathrm{ms}$），总计 $1150\ \mathrm{ms}$；原生全双工由因果编解码（$80\ \mathrm{ms}$）、双流主干（$100\ \mathrm{ms}$）、因果声码（$60\ \mathrm{ms}$）与网络缓冲（$80\ \mathrm{ms}$）按首包路径依次相加，总计 $320\ \mathrm{ms}$，理论提速比为：

$$
\frac{L_{\mathrm{cascade}}}{L_{\mathrm{duplex}}} = \frac{300 + 200 + 350 + 220 + 80}{80 + 100 + 60 + 80} = \frac{1150}{320} \approx 3.59\times.
$$

### 完整可运行教学脚本（支持 `--save-wav` 导出亲耳试听）

命令行实验请在仓库根目录运行 `.venv/bin/python -m codes.chapters.ch00.first_omni_lab --save-wav`，导出 16 kHz 的 `first_vowel.wav`。实验 B 在这条命令末尾加 `--pool 8`。下方独立脚本只接受 `--save-wav`，请另存到工作目录，直接修改顶部参数，例如把 `pool = 2` 改成 `pool = 8`。

```python
import sys
import wave
import numpy as np

if any(arg != "--save-wav" for arg in sys.argv[1:]):
    raise SystemExit("Only --save-wav is supported. Edit pool in the script or use the module CLI.")

# --- Core experiment parameters (edit one at a time to test!) ---
fs = 16000          # Audio sampling rate (Hz): 16,000 samples per second
dur = 2.56          # Utterance duration (seconds) -> 40,960 samples
n_fft = 400         # STFT analysis window: 400 samples = 25 ms
hop = 160           # STFT hop stride: 160 samples = 10 ms (100 Hz Mel rate)
n_mels = 40         # Number of triangular Mel frequency bands
pool = 2            # Temporal pooling factor: 100 Hz / 2 = 50 Hz token rate
bits = 3            # Bits per codebook stage: K = 2**3 = 8 centroids
q_max = 8           # Number of residual vector quantization (RVQ) stages
vad_eot = 300.0     # Cascaded silence-hangover wait time (ms)

rng = np.random.default_rng(2026)

# 1. Synthesize a 16 kHz four-vowel waveform (/a/ -> /i/ -> /u/ -> /e/)
n = int(round(fs * dur))
t = np.arange(n, dtype=np.float64) / fs

# Smooth pitch (fundamental frequency f0) contour and cumulative phase
f0 = 135.0 + 35.0 * np.sin(2.0 * np.pi * 0.75 * t) + 12.0 * np.cos(2.0 * np.pi * 1.9 * t)
phase = 2.0 * np.pi * np.cumsum(f0) / fs

# Vocal-tract formant trajectories (F1, F2, F3 in Hz) across four vowels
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

# Add subtle breath noise and normalize peak amplitude to 0.7
wav += 0.025 * np.std(wav) * rng.standard_normal(n)
wav = 0.7 * wav / (np.max(np.abs(wav)) + 1e-12)

# Optional: pass `--save-wav` to export a playable 16-bit mono WAV file
if "--save-wav" in sys.argv:
    pcm16 = np.clip(np.round(wav * 32767.0), -32768, 32767).astype("<i2")
    with wave.open("first_vowel.wav", "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(fs)
        wf.writeframes(pcm16.tobytes())
    print("Saved playable audio: first_vowel.wav (16 kHz mono PCM16)")

# 2. Compute 100 Hz Log-Mel spectrogram, then pool to f_tok = (fs / hop) / pool
win = 0.5 - 0.5 * np.cos(2.0 * np.pi * np.arange(n_fft) / n_fft)
n_frames = 1 + (n - n_fft) // hop
frames = np.empty((n_frames, n_fft), dtype=np.float64)
for i in range(n_frames):
    start = i * hop
    frames[i] = wav[start : start + n_fft] * win

power = np.abs(np.fft.rfft(frames, n=n_fft, axis=1).T) ** 2

# Build 40-band HTK triangular Mel filterbank (0 Hz .. Nyquist fs/2)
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

# Keep 100 Hz zero-mean Log-Mel as a fixed fidelity reference (`ref`)
ref = log_mel[:, : t_tok * pool].copy()
ref -= ref.mean(axis=1, keepdims=True)
x = ref.reshape(n_mels, t_tok, pool).mean(axis=2).T

# 3. Deterministic multi-stage RVQ (Q = 1..q_max, codebook size K = 2**bits)
k_size = 2 ** bits
sig_pow = float(np.mean(ref ** 2))
residual = x.copy()
recon = np.zeros_like(x)

print(f"Waveform: {n} samples ({dur:.2f} s @ {fs} Hz) | Token rate: {f_tok:.1f} Hz ({t_tok} frames, K={k_size})")
first_group_samples = n_fft + (pool - 1) * hop
print(f"First group: {first_group_samples} samples ({1000 * first_group_samples / fs:.1f} ms of audio)")
for q in range(1, q_max + 1):
    # Initialize stage-q centroids from random frames of the current residual
    init_idx = rng.choice(t_tok, size=k_size, replace=False)
    cb = residual[init_idx].copy()

    # Run 12 deterministic k-means iterations on the residual frames
    for _ in range(12):
        sq_dist = np.sum((residual[:, None, :] - cb[None, :, :]) ** 2, axis=-1)
        nearest = np.argmin(sq_dist, axis=-1)
        for c in range(k_size):
            members = residual[nearest == c]
            if members.size > 0:
                cb[c] = members.mean(axis=0)

    # Quantize current residual, accumulate reconstruction, pass leftover onward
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

# 4. Turn-taking TTFA latency budget: Cascaded vs Native Full-Duplex
cascaded_ms = vad_eot + 200.0 + 350.0 + 220.0 + 80.0
duplex_ms = 80.0 + 100.0 + 60.0 + 80.0
print(f"TTFA | Cascaded={cascaded_ms:.0f} ms | Full-Duplex={duplex_ms:.0f} ms | Speedup={cascaded_ms / duplex_ms:.2f}x")
```

在默认参数与固定种子（`2026`）下，终端会打印以下逐位一致的实测结果：

```text
Waveform: 40960 samples (2.56 s @ 16000 Hz) | Token rate: 50.0 Hz (127 frames, K=8)
First group: 560 samples (35.0 ms of audio)
  Q=1 | bitrate= 0.15 kbps | 100 Hz Mel SNR= 6.86 dB | frame_buf=20.0 ms
  Q=2 | bitrate= 0.30 kbps | 100 Hz Mel SNR= 8.99 dB | frame_buf=20.0 ms
  Q=4 | bitrate= 0.60 kbps | 100 Hz Mel SNR=12.22 dB | frame_buf=20.0 ms
  Q=8 | bitrate= 1.20 kbps | 100 Hz Mel SNR=15.19 dB | frame_buf=20.0 ms
TTFA | Cascaded=1150 ms | Full-Duplex=320 ms | Speedup=3.59x
```

如果你加了 `--save-wav` 并点开播放 `first_vowel.wav`（播放前先调低音量），按时间轴能清晰听出三处与代码逐行对应的声音变化：

- **0.00 s → 0.85 s（从 `/a/` 滑向 `/i/`）**：第一共振峰 $F_1$ 从 `730 Hz` 降到 `270 Hz`，第二共振峰 $F_2$ 从 `1090 Hz` 抬升到 `2290 Hz`，音色从开口饱满的“啊”平滑过渡到明亮尖细的“衣”。
- **0.85 s → 1.71 s（从 `/i/` 滑向 `/u/`）**：$F_2$ 迅速回落至 `870 Hz`，声音变得圆润低沉，类似圆唇发出的“乌”。
- **1.71 s → 2.56 s（从 `/u/` 滑向 `/e/`）**：$F_1$ 与 $F_2$ 同步上扬至 `530 / 1840 Hz`，同时整段音高 $f_0$ 始终在 `135 Hz` 上下自然起伏，模拟真实说话时的语调波动。

正是因为声波里同时打包了**音高起伏、元音共振峰包络与背景气息**，后续神经编解码器才既要大幅压低帧率，又要小心保住这些听感细节。

> **为什么两个入门脚本打印的 SNR 不一样？**
>
> 你可能注意到，仓库里的快速演示脚本 `codes/chapters/ch00/quickstart_demo.py`（即[导读图 0](00_overview.md)的数据源）输出的是 `3.35 → 9.43 dB`，而上面的 `first_omni_lab.py` 输出的是 `6.86 → 15.19 dB`。两者共享完全相同的四元音思路与 `1150 ms / 320 ms` 延迟口径，区别在于教学侧重不同：`quickstart_demo.py` 采用更轻量的 **`25 Hz / Q=4 / bits=2`**（每级 4 个码字、总码率 50～200 bps），并在 25 Hz 池化帧上算误差，用来清爽地画出图 0；本节脚本扩展为 **`50 Hz / Q=8 / bits=3`**（每级 8 个码字、总码率 0.15～1.20 kbps），并把重建结果统一还原到 100 Hz 梅尔谱上打分，方便你清楚观察 8 级帧内残差逼近的过程。

对照下方四行分工表，就能一眼读懂整段脚本的骨架：

| 代码段 | 干了什么 | 新手读懂要点 |
|---|---|---|
| 第 1 段（`f0 / f1..f3 / wav`） | 合成 16 kHz 四元音共振峰波形 | 27 个谐波被三条平滑移动的共振峰包络调制，加轻量呼吸声，追加 `--save-wav` 即可播放 |
| 第 2 段（`frames / fb / ref, x`） | 算 100 Hz 对数梅尔谱并池化为 50 Hz | 每 10 ms 取 25 ms 加 Hann 窗做 `rfft` 取功率，经 40 组三角梅尔带压维；留住 `ref` 作统一评分标尺 |
| 第 3 段（`cb / residual / recon`） | 逐级拟合 8 层残差码本并测 SNR | 每级只对上一级没拟合完的 `residual` 做 $k$-means，累加 `recon` 后复原至 100 Hz 算误差 |
| 第 4 段（`cascaded_ms / duplex_ms`） | 汇总级联与原生全双工首响预算 | 把 5 段串行等待与 4 段因果双流相加算出 `3.59×` 提速比；下游生成端若用无深度头的对角排程才会另加跨帧开销（第 6 章） |

对着屏幕上的七行输出，先收下贯穿全书的三条物理直觉：

1. **注意力计算与步进**。40960 点波形得到 254 帧梅尔谱，再汇成 127 帧 token。若其余参数相同，完整注意力矩阵的元素数降至 $(127/254)^2=1/4$，步进从 10 增至 20 ms。
2. **纯 RVQ 编码跨帧零延迟，且逐级提质边际收益递减**：从 $Q=1 \to 2$ 一口气涨了 `+2.13 dB`，从 $Q=2 \to 4$ 每级平均涨 `+1.62 dB`，到 $Q=4 \to 8$ 每级只剩 `+0.74 dB`，而同一时间帧内叠满 8 层残差并不会增加名义帧间隔（恒为 `20.0 ms`）。如何让第一级挑大梁抓语义、并在下游自回归生成时避免跨帧排程拖慢首音，正是[第 3 章](03_neural-codecs-tokenizers.md)与[第 6 章](06_multistream-omni-architectures.md)的焦点。
3. **半双工的延迟墙主要来自串行等待而非单次前向**：即便网络抖动同为 `80 ms`，级联管线单单一个静音等待（`300 ms`）就几乎追平了原生全双工整条链路的全部耗时（`320 ms`）。

### 动手改一行：四个亲自验证系统规律的小实验

回到刚保存的 `first_omni_lab.py`，每次只修改文件顶部参数区里的**一行数字**再重新运行，亲手见证四条支配语音与全模态大模型的硬规律：

#### 实验 A：只用 1 层码本（将 `q_max = 8` 改为 `q_max = 1`）

- **你会看到**：码率骤降 8 倍（`1.20` → `0.15 kbps`），名义帧间隔仍为 `20.0 ms`，但 100 Hz 梅尔 SNR 猛跌 `-8.33 dB`（`15.19` → `6.86 dB`）。
- **为什么会这样**：单层量化最省比特，却留不住音色细节与汉语四声起伏（详见[第 3 章 §3.2](03_neural-codecs-tokenizers.md#sec-3-2)）。

#### 实验 B：把帧率压到超低 12.5 Hz（将 `pool = 2` 改为 `pool = 8`）

- **你会看到**：总帧数从 `127` 锐减到 `31` 帧，$Q=8$ 码率降 4 倍（`1.20` → `0.30 kbps`），SNR 仅微降 `-2.13 dB`（`15.19` → `13.06 dB`），同时名义帧间隔扩大 4 倍（`20.0` → `80.0 ms`）。
- **解释**。输入步进为 80 ms，首组观测需 95 ms。下方延迟预算中的 `Codec 80 ms` 是另设的示例值。生成端如何按帧安排多层码本见[第 6 章 §6.1](06_multistream-omni-architectures.md#sec-6-1)。

#### 实验 C：每级少给 1 比特（将 `bits = 3` 改为 `bits = 2`）

- **你会看到**：码本容量从 $K=8$ 减半到 $K=4$，$Q=8$ 码率降三分之一（`1.20` → `0.80 kbps`），SNR 跌去 `-2.98 dB`（`15.19` → `12.21 dB`）；$Q=1$ 更从 `6.86` 跌到 `3.71 dB`。
- **为什么会这样**：每少 1 比特都会把可用代表点腰斩，首级语义聚类的颗粒感立刻变粗（详见[第 3 章 §3.1](03_neural-codecs-tokenizers.md#sec-3-1)）。

#### 实验 D：拉长保守静音等待（将 `vad_eot = 300.0` 改为 `vad_eot = 700.0`）

- **你会看到**：级联 TTFA 立刻加长 `+400 ms`（`1150` → `1550 ms`），原生全双工稳守 `320 ms`，两者速度差扩大到 `4.84×`。
- **为什么会这样**：为了防止用户在句中思考时被误打断，传统语音助手只能拉长静音等待，却把聊天拖成慢动作——这正是[第 9 章](09_full-duplex-dialogue.md#sec-9-2)引入语义端点预测的直接原因。

---

<a name="sec-3"></a>

## 3. 选定学习轨道与本地实验台自检

本书把前置数学分成三层：入门必需的**关卡 1A → 1B** 严格按顺序排在[第 0 章](00_math-foundations.md)（零前向跳读，4 段重证明折叠缓读），专用主干的**关卡 2a → 2b** 在第 3～6 章用时即推（映射索引见[第 0 章 §0.3.1](00_math-foundations.md#sec-0-3-1)），前沿专题所需的**关卡 3** 高阶证明独立收在[附录 C](23_appendix-advanced-math.md)，首遍放心跳过即可。

根据你的背景与时间预算，直接从下方全站统一的四条轨道（**Track A–D**）中选一条起步，详细分周计划与双背景跳读表见[全书导读第 3 节](00_overview.md#sec-3)：

| 学习轨道 | 预计投入 | 推荐起点与主干 | 完成后你能做到 |
|---|---|---|---|
| **Track A · 周末全景速览** | `6～8 小时` | 关卡 1A（约 45 分钟直觉首通）→ 第 1、9～10 章、§11.2、第 15 章 | 吃透六大范式、延迟成本与选型红线 |
| **Track B · 核心算法与 Voice Agent 主线** | `约 6 周` | 关卡 1A→2b 线性通关第 0～16 章 + §3.3.4 + §4.2.5 + §4.3 + HB-07 | 复现核心算法并上线实时 Voice Agent |
| **Track C · DSP / LLM 双背景直通** | `2～4 周` | 按[导读第 3 节](00_overview.md#sec-3)跳过已熟小节直攻盲区 | 快速补齐跨界声学或大模型短板 |
| **Track D · 前沿深研与毕业实战** | `10～14 周` | Track B + 附录 C 关卡 3 + 第 17～20 章 + 8 篇手册 | 推导前沿方法并开展多卡源码复现 |

阅读时建议养成三个省力习惯：先看插图与小数字手算例再顺推导；遇到陌生记号随手翻[附录 A（符号与词典）](21_appendix-symbols-math.md)；遇到延迟突增、爆音或量化掉质，直接翻[附录 B §22.3 六级排障树](22_appendix-guide.md#sec-22-3)。准备动手搭建真实亚 400 ms WebRTC Voice Agent 与全模态微调的读者，可直接进入 [HB-07 端到端毕业实战](../codes/chapters/ch00/research/07_capstone_voice_agent_and_omni_sft.md)。

### 音频试听安全与本地环境核验读法

> **试听安全提示**：打开全书 112 段 `.wav` 音频前请先调低音量，纯音、爆音与高频电流声的体感响度明显高于普通人声；双声道全双工（第 9 章）与双耳 3D 空间声场（第 18 章）建议佩戴耳机。

在仓库根目录运行下方四条命令，即可随时确认本地零 GPU 实验台健康；Windows PowerShell 中请将 `.venv/bin/python` 换为 `.\.venv\Scripts\python.exe`：

```bash
.venv/bin/python -m codes.chapters.ch00.first_omni_lab --save-wav
.venv/bin/python -m codes.chapters.ch00.quickstart_demo
.venv/bin/python -m codes.chapters.ch00.chapter00_exercises
.venv/bin/python -m unittest discover -s tests -v
```

首次运行后，只需核对四项标志性读数即可放心继续：

- **`first_omni_lab`** 默认输出 50 Hz、127 帧，首组需 35 ms。加 `--pool 8` 后变为 12.5 Hz、31 帧，首组需 95 ms。
- **`quickstart_demo`（图 0 数据源）**：输出 `40960` 点波形、25 Hz 帧 `shape=(63, 40)`、$Q=1\text{–}4$ 梅尔 SNR 从 `3.35 dB` 升至 `9.43 dB`，以及级联 `1150 ms` 对比全双工 `320 ms`（`3.59×`）。
- **`chapter00_exercises`（第 0 章 8 题）**：全部以退出码 `0` 结束，首题宽动态有效量化信噪比输出 `65.0184 / 137.2656 dB`，STFT 与 RoPE 误差均小于 $10^{-13}$。
- **`unittest`（跨章单元测试）**：结尾打印 `OK`，说明全部 36 个零 GPU 教学内核与跨章自检均运行正常。如需重建站点、插图或运行完整仓库检查脚本，详见[`scripts/README.md`](../scripts/README.md)。

全书 338 道练习、112 段音频与 6 个实验室的速查索引见 [HB-05 练习与音频手册](../codes/chapters/ch00/research/05_exercises_audio_and_labs.md)，全部 8 篇源码手册见 [HB-00 总索引](../codes/chapters/ch00/research/README.md)。

### 15 分钟通关自检：带走这四件事再翻第 0 章

- **听觉与量化动机已建立**：亲耳分辨过分块硬切爆音、普通话四声拉平、声码器 INT4 蜂鸣与级联冷场，并记住了 1 分钟语音的 `6,000×` 速率悬崖与 `0%` 字错率下的 `81.13%` 反讽意图损失。
- **零 GPU 环境已就绪**：`.venv` 虚拟环境跑通了 `chapter00_exercises` 与 `first_omni_lab.py`，且听过了自己合成的 `first_vowel.wav`。
- **四个系统旋钮已亲测**：亲手改过 `q_max`、`pool`、`bits` 与 `vad_eot`，见过码率、音质、帧率与响应延迟之间的硬权衡。
- **学习轨道已选定**：明确了接下来走 **Track A / B / C / D** 中的哪一条，首遍跳过[附录 C](23_appendix-advanced-math.md) 轻松启程。

现在就按选定轨道进入[第 0 章关卡 1A](00_math-foundations.md#sec-0-1) 或[第 1 章](01_problem-definition.md)吧！

---

> 📄 本篇信息：配图 1 张（图 165） ｜ 前篇：[全书导读](00_overview.md) ｜ 后篇：[第 0 章 声音信号、信息论与序列注意力按需基石](00_math-foundations.md)
