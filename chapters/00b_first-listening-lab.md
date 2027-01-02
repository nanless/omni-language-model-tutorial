# 零 GPU 实验环境、首个声学原型与硬件显存直觉账

🌐 **简体中文** ｜ [English](../chapters_en/00b_first-listening-lab.md)

> **阅读节奏**：精读 20 分钟 · 环境实跑与 40 行原型 15 分钟 · 显存账手算与交互体验 10 分钟
>
> **本篇边界**：作为导引卷第 2 站，只使用普通 CPU 笔记本与纯 NumPy 完成环境配置、帧率压缩直觉实验与大语言模型推理显存核算，不引入任何微调参数适配、优化器状态或激活重算等训练期高阶概念；如果你已配好本地 Python 环境，可直接从第 2 节 40 行帧率压缩原型与第 3 节两款标杆模型显存手算账读起。

在[上一篇 `00a`](00a_acoustics-intuition.md)里，你已经能用耳朵分辨混叠怪音和窗长糊化，也掌握了规范的音频读写体检代码。很多读者紧接着就会冒出两个很现实的念头：第一，“能不能现在就在手头这台普通笔记本上跑通全套零 GPU 实验，亲手把每秒 `16,000` 个波形点压成大模型能吃下去的短序列？”第二，“等学到后面想本地运行开源 7B 或 8B 语音大模型时，究竟需要多大显存、一段 10 分钟录音又会额外吃掉多少空间？”

本篇不下载大型权重，也不堆砌复杂公式，只集中办好三件实事：先花 3 分钟建好轻量 `.venv` 并跑通 `omni_lab.py` 的三大核心命令；再运行一段 40 行纯 NumPy 帧率压缩原型，亲眼见证 `16 kHz` 波形压成 `50 Hz` 帧序列后长度直降 **`320×`**，并结合 4 段真实背景噪声与会议长语音录音联动 **Sim-01** 建立直观体感；最后统一锚定 **`Qwen2.5-7B`（28 层 / 4 组 KV 头）**与 **`Llama-3-8B`（32 层 / 8 组 KV 头）**两款经典开源主干，用清晰的二进制 GiB 纸笔算账拆解“模型权重显存 + KV 缓存随音频时长线性增长”。

---

<a name="sec-1"></a>

## 1. 三分钟建好 `.venv` 并跑通 `doctor`、`toy 01` 与 `workshop smoke`

把一段自然语音送进大语言模型并低延迟说出口，整体经过五个顺次衔接的环节：把声压采成离散数字 → 切成短帧降低时间密度 → 编码成低帧率序列 → 交给主干模型理解与续写 → 把输出特征反向还原为连续波形。

![声音怎样变成大模型的 Token 并说出口：00b 快速上手全景流水线](../figures/svg/svg_00a_wave_to_token.svg)

顺着上方流水线看，零 GPU 学习阶段完全不需要安装 PyTorch 或配置显卡驱动——本仓库核心运行依赖只有 `numpy>=1.26`（通过 `pip install -e .` 秒级安装）。先认识仓库里最常用的 5 个顶层目录：`chapters/` 存放中文主文（英文版在 `chapters_en/`）；`exercises/` 存放独立纯题解；`codes/` 存放纯 NumPy 核心模块、微玩具与源码手册；`assets/` 存放随仓真实音频与浏览器交互工具；`scripts/` 存放统一命令调度器 `omni_lab.py` 与本地 HTTP 206 预览服务。

在仓库根目录确认 Python 版本为 `3.10+`（推荐 `3.12+`）后，执行以下四行命令即可完成初始化、体检、微玩具体验与全套实战营冒烟验证（Windows PowerShell 将首行换为 `py -3.12 -m venv .venv`，后续 `.venv/bin/python` 换为 `.\.venv\Scripts\python.exe`）：

```bash
python3 -m venv .venv && .venv/bin/python -m pip install --upgrade pip && .venv/bin/python -m pip install -e .
.venv/bin/python scripts/omni_lab.py doctor
.venv/bin/python scripts/omni_lab.py toy 01
.venv/bin/python scripts/omni_lab.py workshop smoke
```

这三条 `omni_lab.py` 命令在普通 CPU 笔记本上均可秒级跑完，各自验收一个明确目标：

| 核心入门命令 | 检测目标与运行内容 | 正常通关标志 |
|---|---|---|
| `omni_lab.py doctor` | 体检 Python、NumPy、播放器、随仓真声母源与全套微玩具完整性 | 所有项打印 `[PASS]`，耗时通常不足 `0.5 s` |
| `omni_lab.py toy 01` | 以 `3.20 s` 中文真声母源生成混叠与 `4 ms / 32 ms / 128 ms` 窗长对照 | 终端打印实测信噪比，并写出 5 段 `-18 dBFS` 共享增益 `.wav` |
| `omni_lab.py workshop smoke` | 一次性跑通全书零 GPU 实战营的 28 项端到端冒烟测试 | 全部实战营测试返回通过，确认后续动手练习环境畅通 |

如果遇到报错，按下方四行速查表一步解决：

| 常见报错现象 | 常见根因 | 一步处理方式 |
|---|---|---|
| `python3: command not found` | 未安装 Python 3.10+ 或 Windows 命令名不同 | 核对 `python --version >= 3.10`，Windows 改用 `py -3.12` |
| `No module named 'codes'` | 不在仓库根目录运行，或漏写 `-m` | `cd` 回到含 `pyproject.toml` 的根目录并保留 `-m` |
| 提示找不到 `numpy` | 误调系统全局 Python 而非虚拟环境 | 显式使用 `.venv/bin/python`（Windows 用 `.\.venv\Scripts\python.exe`） |
| 浏览器音频进度条不能拖动 | 直接双击打开本地文件，缺少 HTTP 206 分段响应 | 运行 `.venv/bin/python scripts/serve_site.py` 后访问 `http://127.0.0.1:8877/site/index.html` |

---

<a name="sec-2"></a>

## 2. 首个 40 行纯 NumPy 帧率压缩原型与实盘真声联动

为什么语音不能直接按采样点送进大语言模型？因为 `16 kHz` 录音每秒就有 `16,000` 个数字，哪怕只说 3 秒钟就是 `48,000` 个点；而前端只需做两步极简操作——先按 `25 ms` 窗长（`400` 点）与 `10 ms` 帧移（`160` 点）切成 `100 Hz` 短时频谱帧，再把相邻 `2` 帧合并压成 **`50 Hz`**——序列长度就能瞬间缩短 **`320×`**（`16,000 点/秒 ÷ 50 帧/秒 = 320`）。

动手跑代码前，先记住**不补零有效帧数的直观数法**：长度为 $N$ 点的音频按窗长 $N_{\mathrm{win}}$、帧移 $H$ 切帧时，总帧数为：

$$
T_{100} = 1 + \left\lfloor \frac{N - N_{\mathrm{win}}}{H} \right\rfloor, \qquad
r_{\mathrm{comp}} = \frac{f_s}{f_r}. \tag{0b-1}
$$

其中 $N$ 为总采样点数，$N_{\mathrm{win}}$ 为单帧窗长采样点数，$H$ 为相邻帧起始偏移（帧移），$T_{100}$ 为切出的基础帧数，$f_s$ 为输入采样率，$f_r$ 为压缩后的输出帧率，$r_{\mathrm{comp}}$ 为标称序列长度压缩倍率。拿 `10` 格小尺子心算最清楚（$N=10$、窗宽 `4`、帧移 `2`）：第 1 帧占 `0..3` 四格，剩下 `6` 格还能向右平移 `6 / 2 = 3` 次，合计 `1 + 3 = 4` 帧。

把下面这段 **40 行纯 NumPy 脚本**直接存成脚本或粘贴进 `.venv/bin/python` 运行，亲眼看到 `3.20 s`、`16 kHz` 的 `51,200` 个波形点如何逐级压缩为 `100 Hz`、`50 Hz` 与 `12.5 Hz` 特征序列（音频文件规范读取与健康检查见[`00a §3`](00a_acoustics-intuition.md#sec-3)）：

```python
import numpy as np


def frame_rate_compression_demo(fs: int = 16000, dur_s: float = 3.20) -> None:
    """将 16 kHz 波形逐级压缩到 100 Hz / 50 Hz / 12.5 Hz，直观测算序列缩短倍率。"""
    n_samples = int(fs * dur_s)
    t = np.arange(n_samples, dtype=np.float32) / fs
    # 1. 构造含音高起伏与音节包络的类语音多谐波测试波（3.20 s = 51,200 点）
    f0 = 180.0 + 30.0 * np.sin(2.0 * np.pi * 0.8 * t)
    phase = 2.0 * np.pi * np.cumsum(f0) / fs
    env = 0.5 * (1.0 - np.cos(2.0 * np.pi * 1.25 * t))
    wave = (0.45 * np.sin(phase) + 0.20 * np.sin(2 * phase) + 0.08 * np.sin(3 * phase)) * env

    # 2. 按 25 ms 窗长 (400 点) 与 10 ms 帧移 (160 点) 切成 100 Hz 短时频谱帧
    win, hop = 400, 160
    n_100 = 1 + (n_samples - win) // hop
    idx = np.arange(win)[None, :] + np.arange(n_100)[:, None] * hop
    frames = wave[idx] * np.hanning(win)[None, :]
    spec_power = np.abs(np.fft.rfft(frames, axis=1)) ** 2
    feat_100 = np.log10(spec_power + 1e-12)  # 形状: (318, 201)

    # 3. 相邻 2 帧平均合并 -> 50 Hz (标称压缩 320x)；8 帧合并 -> 12.5 Hz (1,280x)
    n_50 = n_100 // 2
    feat_50 = feat_100[: n_50 * 2].reshape(n_50, 2, -1).mean(axis=1)
    n_125 = n_100 // 8
    feat_125 = feat_100[: n_125 * 8].reshape(n_125, 8, -1).mean(axis=1)

    print(f"原始波形 : {n_samples:6d} 点 ({fs} Hz, {dur_s:.2f} s)")
    print(f"100 Hz 帧: {n_100:6d} 帧 | 标称 160x (实测 {n_samples / n_100:.1f}x) | 形状 {feat_100.shape}")
    print(f" 50 Hz 帧: {n_50:6d} 帧 | 标称 320x (实测 {n_samples / n_50:.1f}x) | 形状 {feat_50.shape}")
    print(f"12.5 Hz 帧: {n_125:5d} 帧 | 标称 1280x (实测 {n_samples / n_125:.1f}x) | 形状 {feat_125.shape}")


if __name__ == "__main__":
    frame_rate_compression_demo()
```

实跑上述代码，终端会精确输出：原始 `51,200` 个采样点经 `100 Hz` 切帧缩成 **`318` 帧**（标称 `160×`），再经 `2×` 合并压成 `50 Hz` 的 **`159` 帧**（标称 **`320×`**、实测 `322.0×`），若进一步 `8×` 合并至 `12.5 Hz` 则仅剩 **`39` 帧**（标称 **`1,280×`**）。你也可以运行仓库内置的完整原型脚本对比不同帧率与首响延迟：

```bash
.venv/bin/python -m codes.chapters.ch00.first_omni_lab --save-wav
.venv/bin/python scripts/omni_lab.py run quickstart
```

![图165 15 分钟入门实验信号流：元音波形、频谱降帧、多级压缩与全双工首响对比](../figures/fig165_concept_quickstart_lab_pipeline.png)

### 实盘真声试听与 `Sim-01` 交互联动

理解帧率缩短之后，听听真实环境噪声与多句长录音会给序列长度带来什么变化。请先调低音量，依次点听下面 4 段随仓真实音频：

- **咖啡馆轻度噪声版（`+10 dB` 信噪比，`3.20 s`，`RMS = -17.94 dBFS`）**：[hero_cafe_mix_snr10db.wav](../assets/audio/v2/hero/hero_cafe_mix_snr10db.wav) —— 背景谈笑隐约可闻，主说话人依然清晰；按 `50 Hz` 计为 `160` 帧。
  <audio controls preload="none" src="../assets/audio/v2/hero/hero_cafe_mix_snr10db.wav"></audio>
- **咖啡馆强噪版（`+5 dB` 信噪比，`3.20 s`，`RMS = -17.16 dBFS`）**：[hero_cafe_mix_snr5db.wav](../assets/audio/v2/hero/hero_cafe_mix_snr5db.wav) —— 嘈杂环境下清辅音开始被淹没，说明前端降噪门控的必要性。
  <audio controls preload="none" src="../assets/audio/v2/hero/hero_cafe_mix_snr5db.wav"></audio>
- **中文多句连续真声（`15.0 s`，全书黄金锚点）**：[golden_zh_multi.ogg](../assets/audio/real_bench/part1/golden_bundle/golden_zh_multi.ogg) —— 仅 15 秒连续口语，按 `50 Hz` 就占 `750` 步，按 `12.5 Hz` 则仅占 `188` 步。
  <audio controls preload="none" src="../assets/audio/real_bench/part1/golden_bundle/golden_zh_multi.ogg"></audio>
- **英文会议真声片段（`2.90 s`，全书黄金锚点）**：[golden_en_meeting.ogg](../assets/audio/real_bench/part1/golden_bundle/golden_en_meeting.ogg) —— 真实会议室人声与短停顿，若扩展为 10 分钟或 60 分钟整场会议，下一节的显存账会立刻显现出帧率差距。
  <audio controls preload="none" src="../assets/audio/real_bench/part1/golden_bundle/golden_en_meeting.ogg"></audio>

顺手展开下方内嵌的 **Sim-01 采样与短时频谱微模拟器**，拖动采样率与窗长滑块，把刚算出的 `320×` 压缩与 [`00a`](00a_acoustics-intuition.md) 的混叠和时频分辨率直观连成一片：

<div class="sim-embed-card" data-sim-src="../assets/readme/lab/sim01_math_sampling_stft_rope.html?embed=1&tab=a" data-sim-title="采样混叠与短时频谱窗长交互微模拟器">
  <div class="sim-embed-bar">
    <div class="sim-embed-info">微模拟器：采样混叠与短时频谱窗长对比 · Sim-01<span class="sim-embed-sub">先拖动采样率观察高频折返，再切换窗长面板感受切帧步长与分辨率的权衡</span></div>
    <div class="sim-embed-actions">
      <button type="button" class="sim-activate-btn" aria-expanded="false">点击展开交互微模拟器</button>
      <a href="../assets/readme/lab/sim01_math_sampling_stft_rope.html?tab=a">新窗口打开</a>
    </div>
  </div>
  <div class="sim-embed-stage"></div>
</div>

---

<a name="sec-3"></a>

## 3. 硬件显存直觉账：`Qwen2.5-7B` 对比 `Llama-3-8B`

跑通零 GPU 原型后，新手最关心的现实问题是：“手头这台电脑能跑多大的开源语音大模型？租云端显卡该选 12 GB、24 GB 还是 80 GB？”算清这笔账不需要任何复杂术语，只需把推理显存拆成两块**透明可手算**的组成部分：**固定不变的模型权重显存**，以及**随音频时长线性增长的历史键值缓存（KV 缓存）**。

动手前先记住一个容易混淆的单位换算：显卡包装盒常标十进制 GB（如 `12 GB`、`24 GB`、`80 GB`），但驱动实际按二进制 GiB（$1\ \mathrm{GiB} = 2^{30}\ \mathrm{B} = 1{,}073{,}741{,}824\ \mathrm{B}$）分配显存。因此标称 `12 GB`、`24 GB`、`80 GB` 实际二进制可用空间分别约为 **`11.18 GiB`**、**`22.35 GiB`** 与 **`74.51～79.2 GiB`**（具体以 `nvidia-smi` 实测为准）。

### 第一笔账：模型权重显存（`BF16` 对比 `INT4`）

模型参数量记为 $P = P_B \times 10^9$（其中 $P_B$ 以十亿为单位，如 7B 取 $7$、8B 取 $8$）。`BF16` 半精度每个参数占 `2` 字节（`16 bit`），`INT4` 4 比特压缩每个参数占 `0.5` 字节（`4 bit`），折算为二进制 GiB 极为简洁：

$$
M_{\mathrm{wt,bf16}} = \frac{2\,P}{2^{30}} \approx 1.863\,P_B\ \mathrm{GiB}, \qquad
M_{\mathrm{wt,int4}} = \frac{0.5\,P}{2^{30}} \approx 0.466\,P_B\ \mathrm{GiB}. \tag{0b-2}
$$

其中 $P$ 为模型总参数量，$P_B = P / 10^9$，$M_{\mathrm{wt,bf16}}$ 与 $M_{\mathrm{wt,int4}}$ 分别为 `BF16` 与 `INT4` 纯权重占用的二进制 GiB 显存。立刻代入两款业界最常作为语音大模型底座的开源主干：

- **`Qwen2.5-7B`（标称 `7B`，`28` 层 / `4` 组 KV 头 / 单头 `128` 维）**：`BF16` 纯权重为 $7 \times 1.863 \approx \mathbf{13.04\ \mathrm{GiB}}$；压到 `INT4` 后仅需 **`3.26 GiB`**。
- **`Llama-3-8B`（标称 `8B`，`32` 层 / `8` 组 KV 头 / 单头 `128` 维）**：`BF16` 纯权重为 $8 \times 1.863 \approx \mathbf{14.90\ \mathrm{GiB}}$；压到 `INT4` 后仅需 **`3.73 GiB`**。

### 第二笔账：KV 缓存如何随音频时长线性增长？

大语言模型每读进一个音频步，都要在显存里为每一层存下一份“键（Key）”和一份“值（Value）”供后续步骤查询，称为 **KV 缓存**（下一篇 `00c` 会用 15 行代码验证它的作用）。设主干层数为 $L_{\mathrm{lyr}}$、每层分组查询注意力（GQA）键值头数为 $n_{\mathrm{kv}}$、单头维度为 $d_{\mathrm{head}}$、缓存精度按 `BF16` 取 `2` 字节，则**每增加 `1` 个时间步**的缓存字节数与**时长为 $D$ 秒、帧率为 $f_r$ 的音频**总缓存显存满足严格线性关系：

$$
m_{\mathrm{step}} = 2 \cdot L_{\mathrm{lyr}} \cdot n_{\mathrm{kv}} \cdot d_{\mathrm{head}} \cdot 2\ \mathrm{B}, \qquad
\mathrm{VRAM}_{\mathrm{KV}}(D) = \frac{m_{\mathrm{step}} \cdot (D \cdot f_r) \cdot B}{2^{30}}\ \mathrm{GiB}. \tag{0b-3}
$$

其中系数首个 `2` 代表 Key 和 Value 两份张量，末尾 `2` 代表每个数占 `2` 字节（`BF16`），$m_{\mathrm{step}}$ 为单路单步 KV 缓存字节数，$D$ 为音频时长（秒），$f_r$ 为音频送入主干的帧率（`Hz`），$B$ 为并发路数，$\mathrm{VRAM}_{\mathrm{KV}}(D)$ 为 KV 缓存占用的二进制 GiB 显存。

现在亲手算一算两款底座的**单步 KV 缓存**——你会瞬间明白为什么只看“7B 还是 8B”远远不够：

- **`Qwen2.5-7B`（`28` 层 / `4` 组 KV 头 / `128` 维）**：$m_{\mathrm{step}} = 2 \times 28 \times 4 \times 128 \times 2 = 57{,}344\ \mathrm{B}$，即每步 **`56.0 KiB`**。
- **`Llama-3-8B`（`32` 层 / `8` 组 KV 头 / `128` 维）**：$m_{\mathrm{step}} = 2 \times 32 \times 8 \times 128 \times 2 = 131{,}072\ \mathrm{B}$，即每步 **`128.0 KiB`**。

两款主干参数量只差 `1B`，但因为 `Llama-3-8B` 层数更深且 KV 头数多出一倍，每多一秒音频，它的 KV 缓存增长斜率恰好是 `Qwen2.5-7B` 的 **`128 / 56 ≈ 2.29×`**！再加上框架运行与显存碎片预留系数 $\eta_{\mathrm{oh}} = 1.20$，单卡单路推理总显存估算式为：

$$
M_{\mathrm{total}} = \eta_{\mathrm{oh}} \cdot \bigl(M_{\mathrm{wt}} + \mathrm{VRAM}_{\mathrm{KV}}(D)\bigr) \le M_{\mathrm{gpu}}. \tag{0b-4}
$$

其中 $M_{\mathrm{wt}}$ 为选定精度下的权重显存，$\eta_{\mathrm{oh}} = 1.20$ 为涵盖前端缓冲与显存碎片的 `20%` 安全余量，$M_{\mathrm{gpu}}$ 为显卡实测可用二进制显存上限。

![图4 长上下文推进下的 KV Cache 显存增长曲线](../figures/fig04_ch00_rope_kv_growth.png)

将 `1 分钟`、`10 分钟` 与 `60 分钟` 单路音频分别按 `50 Hz` 和 `12.5 Hz` 代入式 `(0b-2)`～`(0b-4)`，两款底座的精确显存账一目了然：

| 主干底座与单步 KV | 音频时长与输入帧率 | 总步数 $D \cdot f_r$ | KV 缓存占用 | `BF16` 总显存（含 `1.2×`） | `INT4` 总显存（含 `1.2×`） | 稳妥硬件档位 |
|---|---|---:|---:|---:|---:|---|
| **`Qwen2.5-7B`**（`56 KiB/步`） | `1 分钟 @ 50 Hz` | `3,000` | `0.16 GiB`（`164 MiB`） | `15.84 GiB` | `4.10 GiB` | `BF16` 用 24 GB 卡；`INT4` 用 12 GB 卡 / Mac |
| **`Qwen2.5-7B`**（`56 KiB/步`） | `10 分钟 @ 50 Hz` | `30,000` | `1.60 GiB` | `17.57 GiB` | `5.83 GiB` | `BF16` 稳跑 24 GB 卡；`INT4` 稳跑 12 GB 卡 |
| **`Qwen2.5-7B`**（`56 KiB/步`） | `60 分钟 @ 12.5 Hz` | `45,000` | `2.40 GiB` | `18.53 GiB` | `6.80 GiB` | 低帧率下 1 小时会议仍稳跑 24 GB 卡 |
| **`Llama-3-8B`**（`128 KiB/步`） | `1 分钟 @ 50 Hz` | `3,000` | `0.37 GiB`（`375 MiB`） | `18.32 GiB` | `4.91 GiB` | `BF16` 用 24 GB 卡；`INT4` 用 12 GB 卡 / Mac |
| **`Llama-3-8B`**（`128 KiB/步`） | `10 分钟 @ 50 Hz` | `30,000` | `3.66 GiB` | **`22.28 GiB`** | `8.86 GiB` | `BF16` 紧贴 24 GB 卡（`22.35 GiB`）警戒线！ |
| **`Llama-3-8B`**（`128 KiB/步`） | `10 分钟 @ 12.5 Hz` | `7,500` | `0.92 GiB` | `18.98 GiB` | `5.57 GiB` | 降帧 `4×` 后立刻腾出 `3.3 GiB` 安全余量 |
| **`Llama-3-8B`**（`128 KiB/步`） | `60 分钟 @ 12.5 Hz` | `45,000` | `5.49 GiB` | **`24.47 GiB`** | `11.06 GiB` | `BF16` 需 48/80 GB 卡；`INT4` 压线 12 GB 卡 |

看看表里加粗的那两行数字，你立刻就能体会音频帧率和模型头数在真实工程里的威力：同样是 `10 分钟` 会议、`BF16` 单路推理，`Qwen2.5-7B` 在 `50 Hz` 下只占 `17.57 GiB`；换到 `Llama-3-8B` 后总显存飙到 **`22.28 GiB`**，距离标称 `24 GB` 显卡的 `22.35 GiB` 实测天花板只差一步就会溢出崩溃！而把音频帧率压到 `12.5 Hz` 后，缓存立刻缩小 `4` 倍，整张卡瞬间从红灯回到绿灯。

### 五档常见硬件能力边界速查表

对照上方手算结果，你可以立刻给手头电脑或云端预算对号入座：

| 硬件档位（标称与二进制可用参考） | 零 GPU 教程脚本与实战营 | 开源语音与全模态模型推理能力 | 典型适用阶段 |
|---|---|---|---|
| **第 1 档 · 普通 CPU 笔记本**（`16 GiB` 内存，无独显） | 全部纯 NumPy 核、微玩具、实战营与浏览器工具秒级跑通 | 可离线跑轻量语音识别与小参数 `INT4` 原型，生成速度偏慢 | 完整学完导引卷及全书原理与零 GPU 动手站 |
| **第 2 档 · Apple Silicon Mac**（`16～64 GiB` 统一内存） | 全部零 GPU 实验流畅运行 | `16 GiB` 稳跑 `Qwen2.5-7B` / `Llama-3-8B` `INT4`（`4～9 GiB`）；`32～64 GiB` 可跑 `BF16` 单路 | 个人本地原型开发与离线语音助手演示 |
| **第 3 档 · `12 GB` 档消费独显**（约 `11.2 GiB` 可用） | 全部零 GPU 实验流畅运行 | 稳跑 `7B–8B INT4` 短音频与 10 分钟会议理解（`4.1～8.9 GiB`） | 入门实机推理、轻量单路语音演示 |
| **第 4 档 · `24 GB` 档主力单卡**（约 `22.4 GiB` 可用，如 RTX 4090 / L4） | 全部零 GPU 实验流畅运行 | 稳跑 `Qwen2.5-7B BF16` 长会议（`18.5 GiB`）与 `Llama-3-8B BF16 @ 12.5 Hz`（`19.0 GiB`） | 个人主力开发卡、中小团队原型验证与流式演示 |
| **第 5 档 · `80 GB` 档数据中心单卡**（约 `74.5～79.2 GiB` 可用，如 A800 / H100） | 全部零 GPU 实验流畅运行 | 稳跑 `32B BF16` 单路、长上下文高并发多路服务与大规模实测 | 科研压测、高并发生产服务上线（多卡训推见[卷三第 20～21 章](20_data-pipelines-scaling-omni-pretraining.md)） |

---

<a name="sec-4"></a>

## 4. 通关自检与下一步

离开本篇前，依次核对以下四项通关标志：

- 已建好 `.venv` 并跑通 `omni_lab.py doctor`、`omni_lab.py toy 01` 与 `omni_lab.py workshop smoke`，全部返回通过。
- 已亲手运行第 2 节的 40 行帧率压缩原型，验证 `16 kHz` 到 `50 Hz` 的 **`320×`** 序列缩短，并试听过 4 段咖啡馆噪声与会议真声。
- 已展开并体验 **Sim-01**，将采样率、窗长与帧率压缩联系起来。
- 能用式 `(0b-2)`～`(0b-4)` 自行手算出 `Qwen2.5-7B` 与 `Llama-3-8B` 在任意音频时长和帧率下的二进制 GiB 显存需求。

现在环境畅通、显存边界也一清二楚了。可还有一个最关键的“黑盒”没打开：压缩后的音频帧序列送进大语言模型之后，模型内部到底怎么把这些向量“算在一起”，为什么连 `0%` 错字的语音识别都会听错反讽，以及业界三条主流架构路线该怎么选？翻到导引卷收官篇[音频进入大语言模型的直觉、注意力最小台阶与核心度量 20 问](00c_roadmap-and-tracks.md)，一次打通最后一块拼图。

---

> 前篇：[声音物理、音频读写规范、语谱图判读与六类入门排坑](00a_acoustics-intuition.md) ｜ 下一篇：[音频进入大语言模型的直觉、注意力最小台阶与核心度量 20 问](00c_roadmap-and-tracks.md)
