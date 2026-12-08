# 入门前哨：15 分钟零 GPU 上手与学习路线指南

🌐 **简体中文** ｜ [English](../chapters_en/00a_quickstart.md)

> 入门前哨 · 前篇：[全书导读](00_overview.md) ｜ 后篇：[第 0 章 数学、信号与深度学习预备](00_math-foundations.md) ｜ [附录 C 高阶数学工具箱](21_appendix-advanced-math.md)

---

刚读完[全书导读](00_overview.md)，准备翻开第 0 章数学预备前，先花 15 分钟亲耳听听音频语言模型的核心矛盾，并在普通笔记本 CPU 上跑通第一个端到端实验。初学者容易受挫，往往不是因为公式太难，而是在还没听见量化失真、也没体会过延迟墙之前，就先被跨学科记号劝退了。

本篇不堆砌定理推导，也不下载外部权重，只帮你办妥四件事：免安装听懂编解码失真与全双工延迟、5 分钟搭好纯 NumPy 环境、用一段独立脚本跑通波形到 RVQ 与响应延迟预算，并选定贴合时间预算的学习路线。

---

## 1. 零安装听觉体验与 5 分钟本地环境配置

打开命令行之前，先花 3 分钟体验仓库自带的免安装单文件浏览器实验室。它们全部在本地网页中用纯前端数学与 WebAudio 实时合成 16 kHz 音频，不需要安装 Python，也不申请麦克风权限（点击播放前请先调低耳机或音箱音量，所有实验室默认关闭自动播放）。

1. **Lab 1（Mel 与 RVQ 码率失真）**：[在线运行 Lab 1](https://nanless.github.io/omni-language-model-tutorial/assets/readme/lab/lab01_mel_rvq_codec.html)，或克隆后离线打开 [`lab01_mel_rvq_codec.html`](../assets/readme/lab/lab01_mel_rvq_codec.html)。依次将深度从 $Q=1$ 切到 $2, 4, 8$，听见金属量化噪声退去；再开启**“关键反例：普通话四声声调预设”**，感受极低码率抹平基频带来的声调混同。
2. **Lab 4（全双工打断与 V2V 延迟瀑布）**：[在线运行 Lab 4](https://nanless.github.io/omni-language-model-tutorial/assets/readme/lab/lab04_duplex_latency_bargein.html)，或离线打开 [`lab04_duplex_latency_bargein.html`](../assets/readme/lab/lab04_duplex_latency_bargein.html)。对比 1150 ms 级联与 320 ms 全双工的首响等待，点击**“立即打断”**观察状态回滚，再开启**“关键反例：咖啡馆噪声与回馈词”**。全部 6 个实验室见[总索引](../assets/readme/lab/README.md)。
3. **首页 4 组 A/B 失效对照展区**：访问[在线失效对照区](https://nanless.github.io/omni-language-model-tutorial/site/#course-cases)或离线打开 [`site/index.html#course-cases`](../site/index.html#course-cases)，组内锁定同一导出增益，直接听辨四类线上事故：
   - **Case 01（第 3 章）**：160 ms 因果块硬切爆音（咔哒比 `57.38×`）对比互补 Hann OLA 平滑拼接（`3.06×`，降 `18.7×`）。
   - **Case 02（第 9 章，建议戴耳机）**：左耳用户、右耳系统，对比 320 ms 回馈词 `DUAL` 续讲与 150 ms 真实打断收声。
   - **Case 03（第 12 章）**：声码器全 INT4 金属蜂鸣（尺度不变信失真比 SI-SDR `10.10 dB`）对比 INT8 + FP32 末层保护（`38.63 dB`）。
   - **Case 04（第 18 章）**：普通话 `/ma/` 四声基频保留对比极低码率压平为恒定 `192 Hz` 的词义丧失。

把仓库克隆到本地后，只需认清下面 5 个核心目录，就能顺畅定位正文、代码、实验室与插图：

| 仓库目录 | 里面放了什么 | 常用场景 |
|---|---|---|
| `chapters/` 与 `chapters_en/` | 25 篇中英双语正文（含 `Ch 10a`）、导读与附录 A/B/C | 日常阅读学习与查公式 |
| `codes/chapters/` | 35 个纯 NumPy 核、331 道练习、88 份报告、102 段 WAV、8 篇手册与 247 仓锁表 | 复算算例、跑练习、试听与查 GPU 配方 |
| `assets/readme/lab/` | 6 个免安装单文件双语浏览器实验室 | 零基础试听或课堂演示 |
| `figures/` 与 `figures_en/` | 2 × 143 张中英文高清编号 PNG 插图 | 放大查看曲线与架构细节 |
| `scripts/` 与 `tests/` | 文风审计、站点/PDF 构建与跨平台回归测试 | 核验环境健康或检查改动 |

接下来配置零 GPU 本地环境。根目录 `requirements.txt` 仅固定 `numpy`、`matplotlib`、`Markdown`、`pypdf`、`pillow` 与 `fonttools` 六个轻量包，通常半分钟内装完。在 **macOS / Linux** 仓库根目录先确认 `python3 --version` 不低于 `3.12`（低于则换用 `python3.13`），再执行：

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

最后一条命令会在半秒内运行第 0 章全部 16 道零 GPU 数学基础练习（`E00-01` ～ `E00-16`），以退出码 `0` 结束并打印各题确定性核对结果。首次配置若遇到报错，直接按下方四行速查表排查：

| 常见现象 | 常见原因 | 一步解决办法 |
|---|---|---|
| `python3: command not found` | 系统未安装 Python 3.12+，或 Windows 下命令名为 `py` / `python` | 运行 `python --version` 核对版本不低于 `3.12`，或改用明确解释器路径 |
| `No module named 'codes'` | 在 `chapters/` 或 `codes/` 子目录运行，或漏掉 `-m` 参数 | 用 `cd` 回到包含 `requirements.txt` 的仓库根目录并保留 `-m` |
| `pip install` 下载缓慢或超时 | 默认官方索引网络波动 | 临时追加国内镜像，例如 `-i https://pypi.tuna.tsinghua.edu.cn/simple` |
| 报找不到已安装的 `numpy` | 终端调用了系统全局 `python` 而非虚拟环境解释器 | 始终显式运行 `.venv/bin/python`（Windows 用 `.\.venv\Scripts\python.exe`） |

第 0 章自检通过后，就可以亲手跑通下方第一个端到端音频语言模型实验了。

---

## 2. 15 分钟第一个语音实验：波形、Log-Mel、RVQ 与全双工延迟

下面我们用一段不依赖任何仓库模块的纯 NumPy 脚本，从零搭起一条完整的“迷你语音离散化与交互延迟实验台”，一次走通全书最核心的四个物理环节：**声波采样 → 梅尔时频压缩 → 多级残差向量量化 → 端到端首响延迟对比**。

先看清信号流向与速率收敛图，让后面打印出来的每一个数字都能心算对上：

```text
  16 kHz 合成元音波形 (40,960 点, 2.56 s; f0 平滑起伏, /a/->/i/->/u/->/e/)
        |
        v  25 ms Hann 窗 (N_fft=400), 10 ms 帧移 (H=160), 40 维 HTK 梅尔滤波
  100 Hz 对数梅尔谱 (40 x 254 帧) -----> 作为 100 Hz 重建保真参考 ref
        |
        v  2x 时域均值池化 (pool=2 -> 20 ms token 步长)
   50 Hz 声学帧特征 (127 帧 x 40 维, 零均值中心化)
        |
        v  Q = 1, 2, 4, 8 级残差向量量化 (每级码本 K = 2^3 = 8)
  多级离散 token 流 ----> 实测码率 (kbps)、100 Hz 梅尔重建 SNR (dB) 与阶梯延迟 (ms)
        |
        v  端到端语音首响时间 (TTFA) 预算对比
  半双工级联 (1150 ms)  vs.  原生全双工双流 (320 ms, 快 3.59x)
```

在运行脚本之前，先用三步纸笔心算预判程序应该打印什么数字：

1. **奈奎斯特频率与帧率算术**：采样率 $f_s = 16000\ \mathrm{Hz}$ 时，能无混叠表示的最高频率为奈奎斯特频率 $f_{\mathrm{Nyq}} = f_s / 2 = 8000\ \mathrm{Hz}$。短时傅里叶变换（STFT）帧移 $H = 160$ 采样点对应时间间隔 $160 / 16000 = 10\ \mathrm{ms}$，即 $100\ \mathrm{Hz}$；再经 $2\times$ 池化后，token 帧率为 $f_r = 50\ \mathrm{Hz}$（脚本变量记为 `f_tok`，每帧 $20\ \mathrm{ms}$）。
2. **RVQ 码率、阶梯延迟与 PCM 基线**：每级码本含 $V_q = 2^b = 2^3 = 8$ 个码字（脚本打印为 `K=8`，需 $\log_2 V_q = 3\ \mathrm{bits}$），叠加 $Q$ 级残差码本后的理论比特率与纯阶梯延迟模式等待时间（每级偏移 $\Delta = 1$ 帧，共偏移 $Q-1$ 帧）分别为：

$$
R = f_r \cdot Q \cdot \log_2 V_q = 50 \times Q \times 3 = 150\,Q\ \mathrm{bps}, \qquad
L_{\mathrm{delay}} = \frac{Q - 1}{f_r}.
$$

代入 $Q \in \{1, 2, 4, 8\}$，码率应依次等于 **$0.15$、$0.30$、$0.60$、$1.20\ \mathrm{kbps}$**，阶梯延迟依次为 **$0.0$、$20.0$、$60.0$、$140.0\ \mathrm{ms}$**。对比 $16\ \mathrm{kHz}$、$16$-bit 原始 PCM（$256\ \mathrm{kbps}$，理论 SQNR 约 $98.09\ \mathrm{dB}$），$1.20\ \mathrm{kbps}$ 意味着超过 $200\times$ 压缩。

3. **级联管线与原生全双工首响延迟（TTFA，Time-to-First-Audio）预算**：传统半双工级联须串行等待静音端点（$300\ \mathrm{ms}$）、转写收尾（$200\ \mathrm{ms}$）、大模型首词（$350\ \mathrm{ms}$）、合成首包（$220\ \mathrm{ms}$）与网络缓冲（$80\ \mathrm{ms}$），合计 $1150\ \mathrm{ms}$；原生全双工按因果编解码帧（$80\ \mathrm{ms}$）、双流主干步进（$100\ \mathrm{ms}$）、因果声码（$60\ \mathrm{ms}$）与网络缓冲（$80\ \mathrm{ms}$）并行推进，合计 $320\ \mathrm{ms}$，理论提速比应为：

$$
\frac{L_{\mathrm{cascade}}}{L_{\mathrm{duplex}}} = \frac{300 + 200 + 350 + 220 + 80}{80 + 100 + 60 + 80} = \frac{1150}{320} \approx 3.59\times.
$$

将下面完整、自包含的纯 NumPy 代码保存为 `first_omni_lab.py`，在仓库根目录执行 `.venv/bin/python first_omni_lab.py`；Windows PowerShell 中执行 `.\.venv\Scripts\python.exe first_omni_lab.py`：

```python
import numpy as np

fs, dur, n_fft, hop, n_mels = 16000, 2.56, 400, 160, 40
pool, bits, q_max, vad_eot = 2, 3, 8, 300.0
rng = np.random.default_rng(2026)

# 1. Deterministic 16 kHz voiced vowel trajectory (/a/ -> /i/ -> /u/ -> /e/)
n = int(round(fs * dur))
t = np.arange(n, dtype=np.float64) / fs
f0 = 135.0 + 35.0 * np.sin(2 * np.pi * 0.75 * t) + 12.0 * np.cos(2 * np.pi * 1.9 * t)
phase = 2 * np.pi * np.cumsum(f0) / fs
f1, f2, f3 = [np.interp(t, [0, 0.85, 1.71, dur], v) for v in (
    [730, 270, 300, 530], [1090, 2290, 870, 1840], [2440, 3010, 2240, 2480])]
wav = sum((1 / (1 + ((h * f0 - f1) / 85) ** 2) + 1 / (1 + ((h * f0 - f2) / 115) ** 2)
           + 1 / (1 + ((h * f0 - f3) / 175) ** 2)) / (h ** 0.7) * np.sin(h * phase) for h in range(1, 28))
wav += 0.025 * np.std(wav) * rng.standard_normal(n)
wav = 0.7 * wav / (np.max(np.abs(wav)) + 1e-12)

# 2. 100 Hz Log-Mel spectrogram -> temporal pooling to f_tok = (fs / hop) / pool
win = 0.5 - 0.5 * np.cos(2 * np.pi * np.arange(n_fft) / n_fft)
n_frames = 1 + (n - n_fft) // hop
frames = np.lib.stride_tricks.sliding_window_view(wav, n_fft)[::hop][:n_frames] * win
power = np.abs(np.fft.rfft(frames, n=n_fft, axis=1).T) ** 2
mel_pts = np.linspace(0.0, 2595.0 * np.log10(1.0 + fs / 1400.0), n_mels + 2)
hz_pts, freqs = 700.0 * (10.0 ** (mel_pts / 2595.0) - 1.0), np.linspace(0.0, fs / 2.0, n_fft // 2 + 1)
fb = np.maximum(0.0, np.minimum(
    (freqs[None, :] - hz_pts[:-2, None]) / np.maximum(hz_pts[1:-1, None] - hz_pts[:-2, None], 1e-12),
    (hz_pts[2:, None] - freqs[None, :]) / np.maximum(hz_pts[2:, None] - hz_pts[1:-1, None], 1e-12)))
log_mel = np.log(np.maximum(fb @ power, 1e-10))
f_tok, t_tok = (fs / hop) / pool, n_frames // pool
ref = log_mel[:, : t_tok * pool]
ref -= ref.mean(axis=1, keepdims=True)
x = ref.reshape(n_mels, t_tok, pool).mean(axis=2).T

# 3. Deterministic multi-stage RVQ (Q = 1..q_max, codebook size K = 2**bits)
k_size, sig_pow = 1 << bits, float(np.mean(ref ** 2))
residual, recon = x.copy(), np.zeros_like(x)
print(f"Waveform: {n} samples ({dur:.2f} s @ {fs} Hz) | Token rate: {f_tok:.1f} Hz ({t_tok} frames, K={k_size})")
for q in range(1, q_max + 1):
    cb = residual[rng.choice(t_tok, size=k_size, replace=False)].copy()
    for _ in range(12):
        idx = np.argmin(np.sum((residual[:, None, :] - cb[None, :, :]) ** 2, axis=-1), axis=-1)
        for c in range(k_size):
            if np.any(idx == c): cb[c] = residual[idx == c].mean(axis=0)
    q_vec = cb[np.argmin(np.sum((residual[:, None, :] - cb[None, :, :]) ** 2, axis=-1), axis=-1)]
    recon += q_vec; residual -= q_vec
    if q in (1, 2, 4, 8) or q == q_max:
        snr = 10.0 * np.log10(sig_pow / max(float(np.mean((ref - np.repeat(recon.T, pool, axis=1)) ** 2)), 1e-12))
        print(f"  Q={q} | bitrate={f_tok * q * bits / 1000.0:5.2f} kbps | 100 Hz Mel SNR={snr:5.2f} dB | delay={(q - 1) * 1000 / f_tok:5.1f} ms")

# 4. Turn-taking TTFA latency budget: Cascaded vs Native Full-Duplex
cascaded_ms, duplex_ms = vad_eot + 200.0 + 350.0 + 220.0 + 80.0, 80.0 + 100.0 + 60.0 + 80.0
print(f"TTFA | Cascaded={cascaded_ms:.0f} ms | Full-Duplex={duplex_ms:.0f} ms | Speedup={cascaded_ms / duplex_ms:.2f}x")
```

在上述固定种子（`seed=2026`）与参数下，终端会打印以下逐位精确的实测输出：

```text
Waveform: 40960 samples (2.56 s @ 16000 Hz) | Token rate: 50.0 Hz (127 frames, K=8)
  Q=1 | bitrate= 0.15 kbps | 100 Hz Mel SNR= 6.86 dB | delay=  0.0 ms
  Q=2 | bitrate= 0.30 kbps | 100 Hz Mel SNR= 8.99 dB | delay= 20.0 ms
  Q=4 | bitrate= 0.60 kbps | 100 Hz Mel SNR=12.22 dB | delay= 60.0 ms
  Q=8 | bitrate= 1.20 kbps | 100 Hz Mel SNR=15.19 dB | delay=140.0 ms
TTFA | Cascaded=1150 ms | Full-Duplex=320 ms | Speedup=3.59x
```

> **参数口径对齐说明**：上方独立脚本 `first_omni_lab.py` 采用 `50 Hz / Q=8`（`pool=2, bits=3`），码率 `0.15–1.20 kbps`、SNR `6.86–15.19 dB`，专用于直观展示深层阶梯延迟并原样锁定以保 CI 回归确定性。仓库脚本 `codes/chapters/ch00/quickstart_demo.py`（图 0 数据源）则取 `25 Hz / Q=4`（`pool=4, bits=2`），码率 `50–200 bps`、SNR `3.35–9.43 dB`，两者共享同一段波形与 1150 ms / 320 ms 延迟口径。

如果你第一次见到 `sliding_window_view`、HTK 梅尔滤波器组或残差迭代量化，对照下面四行就能一眼看清整段代码的分工：

| 代码段 | 做的事情 | 新手读懂要点 |
|---|---|---|
| 第 1 段（`f0 / f1..f3 / wav`） | 合成 16 kHz 带音高起伏的四元音共振峰波形 | 27 个谐波经三条移动共振峰包络调制，并混入轻量呼吸底噪，模拟真实浊音谱结构 |
| 第 2 段（`frames / fb / ref, x`） | 计算 100 Hz 对数梅尔谱并池化为 50 Hz 声学帧 | 周期 Hann 窗加权后做 `rfft` 取功率谱，乘以 40 组三角梅尔滤波器；保留 `ref` 以便在统一 100 Hz 基准上测 SNR |
| 第 3 段（`cb / residual / recon`） | 逐级拟合残差码本并统计重建 SNR 与阶梯延迟 | 每级只对上一级剩下的 `residual` 做 $k$-means 聚类，累加 `recon` 后按 `np.repeat` 还原至 100 Hz 对比误差 |
| 第 4 段（`cascaded_ms / duplex_ms`） | 汇总半双工级联与原生全双工的 TTFA 预算 | 直观对比串行等待端点/转写/生成与因果双流步进的延迟差距 |

对着这六行输出，先收下全书最核心的三条物理直觉：

1. **三阶速率压缩是音频大模型的共同起点**：同一段 $2.56\ \mathrm{s}$ 语音，从 $40960$ 个 $16\ \mathrm{kHz}$ 采样点压缩到 $254$ 帧 $100\ \mathrm{Hz}$ 梅尔谱，再汇集为 $127$ 帧 $50\ \mathrm{Hz}$ token 序列。帧率每降一档，后续 Transformer 注意力的二次方计算量就降一到两个数量级，但时域边界也会变粗。
2. **RVQ 逐级提质，但边际增益递减且推高延迟**：从 $Q=1$ 增到 $Q=2$ 带来 `+2.13 dB` 的 SNR 提升，从 $Q=2$ 到 $Q=4$ 每级平均 `+1.62 dB`，而从 $Q=4$ 到 $Q=8$ 每级平均仅 `+0.74 dB`；同时全阶梯延迟从 `0.0 ms` 涨到 `140.0 ms`。如何让第一级承载核心语义、后级补足音色细节，是[第 3 章](03_neural-codecs-tokenizers.md)与[第 4 章](04_multistream-omni-architectures.md)的焦点。
3. **半双工的延迟墙主要来自串行等待而非单次前向**：哪怕网络缓冲同为 `80 ms`，级联管线仅静音端点检测（`300 ms`）一项就几乎赶上了原生全双工整条链路的耗时（`320 ms`）。

### 动手改一行：四个已验证的直觉实验

回到原脚本，每次只改动第 4 行参数中的**一个数值**并重新运行，把屏幕结果与下表逐项核对，亲手验证四条支配语音与全模态系统的核心规律：

| 随手改一行代码（每次从原脚本改一处） | 复跑实测结果 | 背后揭示的系统规律（对应章节） |
|---|---|---|
| 将 `q_max = 8` 改为 `q_max = 1` | 码率骤降 $8\times$（`1.20` → `0.15 kbps`），阶梯延迟归零（`0.0 ms`），但 100 Hz 梅尔 SNR 跌去 `-8.33 dB`（`15.19` → `6.86 dB`） | 单级量化极度省码率与零阶梯等待，但会丢失音色与基频细节（[第 3 章 §3.2](03_neural-codecs-tokenizers.md#sec-3-2)） |
| 将 `pool = 2` 改为 `pool = 8`（`50.0 Hz` → `12.5 Hz`） | 帧数减至 `31` 帧，$Q=8$ 码率降 $4\times$（`1.20` → `0.30 kbps`），100 Hz 梅尔 SNR 降 `-2.13 dB`（`15.19` → `13.06 dB`），全阶梯延迟增至 $4\times$（`140.0` → `560.0 ms`） | 超低帧率大幅减轻主干上下文压力，但 80 ms 帧长使纯阶梯延迟不可接受，迫使架构改用 $\Delta=1$ 或 Depth Transformer（[第 4 章 §4.1](04_multistream-omni-architectures.md#sec-4-1)） |
| 将 `bits = 3` 改为 `bits = 2`（$V_q = 8 \to 4$） | $Q=8$ 码率降三分之一（`1.20` → `0.80 kbps`），100 Hz 梅尔 SNR 跌 `-2.98 dB`（`15.19` → `12.21 dB`）；$Q=1$ 更是由 `6.86` 跌至 `3.71 dB` | 每级少 1 比特就会使码本容量减半，首级语义聚类粒度随之显著变粗（[第 0 章 §0.3](00_math-foundations.md#sec-0-3)、[第 3 章 §3.1](03_neural-codecs-tokenizers.md#sec-3-1)） |
| 将 `vad_eot = 300.0` 改为 `vad_eot = 700.0` | 级联 TTFA 增加 `+400 ms`（`1150` → `1550 ms`），全双工维持 `320 ms`，两者速度差拉大至 `4.84×` | 保守静音拖尾窗口可减少误截断，却会立刻把对话拉入明显迟滞区，催生语义端点预测（[第 9 章 §9.2](09_full-duplex-dialogue.md#sec-9-2)、[第 10 章 §10.2](10_voice-agent-engineering.md#sec-10-2)） |

---

## 3. 按时间预算选定学习路线与实验台自检速查

本书把前置数学分为两层：主线必需的**关卡 1A → 1B → 2a → 2b** 严格线性排在[第 0 章](00_math-foundations.md)，零前向跳跃；专题所需的**关卡 3** 高阶推导（RL、离散扩散、FOA 声学与海森量化）独立归档于[附录 C](21_appendix-advanced-math.md)，首遍跳过、按需回查。

| 学习路线 | 建议投入 | 精确阅读顺序 | 完成后收获 |
|---|---|---|---|
| **周末直觉与选型速通（Track A）** | 约 6～8 小时（1 个周末） | 本篇 → [第 0 章关卡 1A](00_math-foundations.md#sec-0-1) → [第 1 章](01_problem-definition.md) → [第 9～10 章](09_full-duplex-dialogue.md) → [第 10a 章 §10a.2](10a_data-engineering-and-multimodal-pretraining.md) → [第 13 章](13_evaluation-benchmarks-selection.md) | 吃透速率鸿沟、六大范式、全双工延迟预算、分钟成本与四条评测红线 |
| **核心算法与 Voice Agent 工程师主线（Track B）** | 约 6 周（核心主干） | [关卡 1A](00_math-foundations.md#sec-0-1) → [第 1 章](01_problem-definition.md) → [关卡 1B](00_math-foundations.md#sec-0-2) → [第 2 章](02_acoustic-frontends-ssl.md) → [关卡 2a](00_math-foundations.md#sec-0-3) → [第 3 章](03_neural-codecs-tokenizers.md) → [关卡 2b](00_math-foundations.md#sec-0-4) → [第 4～10、10a、11～13 章](04_multistream-omni-architectures.md) ＋ [第 18 章 §18.1](18_multilingual-clinical-bioacoustics.md#sec-18-1) ＋ [HB-07 实战](../codes/chapters/ch00/research/07_capstone_voice_agent_and_omni_sft.md) | 贯通编解码、多流主干、数据预训练、全双工打断、声调语码与量化部署 |
| **全书通读与前沿研究深潜（Track D）** | 长期精读与复现 | 核心主线 ＋ [附录 C 关卡 3](21_appendix-advanced-math.md) ＋ [第 14～18 章五大专题](14_spatial-array-enhancement-bridge.md) ＋ [8 篇 Layer-2 源码手册](../codes/chapters/ch00/research/README.md)与 [247 仓锁表](../codes/chapters/ch00/SOURCES.lock.json) | 覆盖麦克风阵列、连续与扩散 LM、水印、具身 AV、临床声调与多卡源码复现 |

完整 Track A～D 路线基准（含双背景跳读）见[全书导读](00_overview.md)第 3 节。阅读时建议先看配图与锚点手算再顺推导；查陌生符号翻[附录 A](19_appendix-symbols-math.md)，排查流式延迟、爆音或量化掉点翻[附录 B 六级排障表](20_appendix-guide.md#sec-20-3)。学完第三部分准备上线真实亚 400 ms WebRTC Voice Agent 与全模态 LoRA 的读者，可直接进入 [HB-07 端到端综合实战手册](../codes/chapters/ch00/research/07_capstone_voice_agent_and_omni_sft.md)。

### 音频试听安全与本地回归自检读法

> **适用范围与试听提示**：打开全书 102 段配套 `.wav` 文件前请先调低音量，纯音、爆音与高频蜂鸣体感更响。每组 A/B 合成音频在组内锁定统一导出增益，用于隔离单一物理机理；双声道全双工（Case 02）与双耳 FOA 声场（Lab 6 面板 B）建议佩戴耳机。

在仓库根目录复制以下命令可复跑入门基准、第 0 章练习、单元测试或跨平台 CI；Windows PowerShell 将 `.venv/bin/python` 换为 `.\.venv\Scripts\python.exe`：

```bash
.venv/bin/python -m codes.chapters.ch00.quickstart_demo
.venv/bin/python -m codes.chapters.ch00.chapter00_exercises
.venv/bin/python -m unittest discover -s tests -v
.venv/bin/python scripts/style_lint.py --strict
.venv/bin/python scripts/run_portable_ci.py
```

第一次运行上述自检脚本时，对照以下读数即可快速确认本地环境健康：

- **`quickstart_demo`（与图 0 同源）**：输出 `40960` 点元音波形、`shape=(40, 254)` 到 25 Hz 帧 `shape=(63, 40)`、$Q=1\text{–}4$（$V_q = 4$，50～200 bps）梅尔 SNR 从 `3.35 dB` 升至 `9.43 dB`，以及级联 `1150 ms` 对比全双工 `320 ms`（`3.59×`）。
- **`chapter00_exercises`（16 道零 GPU 练习）**：核对 `E00-01`（`49.9257 / 98.0905 dB`）、`E00-04` STFT 重建误差 `6.66e-16`、`E00-10` RoPE 误差 `4.44e-16`、`E00-13` CTC 概率 `0.8` 与 `E00-16` KV 显存 `147456` 字节。
- **`run_portable_ci.py`（全仓跨平台门禁）**：依次串联锚点、双语栏、中英严格文风检查、全书各章实验与音频清单 `--check`、单元测试及中英发布质量门禁；每步打印 `<<< [步骤名] OK`，全通过时以 `ALL PORTABLE CI GATES PASSED` 结束。

全书 25 篇主文档、331 道练习、102 段试听 WAV（另含 16 段规划真实锚点规格）与 6 个实验室索引见[练习、音频与实验室总手册](../codes/chapters/ch00/research/05_exercises_audio_and_labs.md)；全部 8 篇源码手册见 [HB-00 总索引](../codes/chapters/ch00/research/README.md)。环境已就绪，按选定路线进入[第 0 章关卡 1A](00_math-foundations.md#sec-0-1) 或[第 1 章](01_problem-definition.md)吧。

---

> 📄 本篇信息：配图 0 张 ｜ 前篇：[全书导读](00_overview.md) ｜ 后篇：[第 0 章 数学、信号与深度学习预备](00_math-foundations.md)
