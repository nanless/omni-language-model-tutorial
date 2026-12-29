# 快速上手：零 GPU 环境、首个音频原型与五档硬件显存账

🌐 **简体中文** ｜ [English](../chapters_en/00a_quickstart.md)

> **阅读节奏**：精读 20 分钟 · 试听 5 分钟 · 动手实验与显存验算 20 分钟
>
> **已有文本大模型经验者的快速通道**：如果你已熟悉 Python 虚拟环境与大语言模型推理显存核算，可直接运行第 1 节的 `omni_lab.py doctor` 与 `toy 01 / 02` 建立听觉体感，再核对第 2 节的 `first_omni_lab` 改参表与第 3 节的 4 条二进制 GiB 显存估算式，随后直接转入[声音读写与语谱图排障](00b_sound-io-and-spectrograms.md)或[第 1 章](01_problem-definition.md)。

初学者接触语音与全模态大语言模型时，最容易在第一步卡住：一方面还没亲耳听过“声波怎么在错误参数下坏掉”，另一方面常被硬件门槛劝退，不清楚手头这台普通笔记本到底能跑通哪一步、换独立显卡又需要多大显存。本篇不下载大型权重，也不展开复杂推导，只集中完成三件实事：先试听 3.20 秒咖啡馆订单母源并在 3 分钟内配好零 GPU 环境；再跑通全书第一个纯 NumPy 音频迷你原型并亲手改 4 个参数；最后对照 5 档常见硬件与 4 条二进制 GiB 显存估算式，给自己的机器画出一张准确的能力边界图。

---

<a name="sec-1"></a>

## 1. 先听见声音如何崩塌，再 3 分钟配好零 GPU 环境

把一段自然语音送进大语言模型并低延迟说出口，整体会经过五个顺次衔接的环节：把气压波采成数字序列 → 切成短帧提取能量分布 → 压成低帧率离散编号 → 交给多模态主干思考与续写 → 把输出编号反向还原成连续波形。

![声音怎样变成大模型的 Token 并说出口：00a 快速上手全景流水线](../figures/svg/svg_00a_wave_to_token.svg)

顺着上方流水线从左往右看，核心工程目标清晰直接：先通过声学前端与低帧率音频编码，把 `256 kbps` 原始声波压缩成 `12.5 Hz` 的短序列，再借助端到端全双工去掉文本中转等待，将含网络在内的端到端首响从 `1,150 ms` 压低到 `320 ms`。由于模型生成的离散编号本身只是整数序号，输出端必须交给**声码器（Vocoder）**或配套解码器，把这串序号重新变回连续气压波形，耳机才会响起清晰人声（原理展开见卷二第 12 章与卷三第 17 章）。

### 第一步：试听 3.20 秒咖啡馆 Hero Clip 与浏览器反例

全书贯穿一套统一的测试母源——**3.20 秒咖啡馆订单语音**（`16 kHz` 单声道 16 比特 PCM，同组 `-18 dBFS` 共享导出增益），原话为：*“请帮我取消四十二号订单，嘶——算了，还是送到三楼咖啡馆吧。”* 这一句话虽然很短，却把普通话四声、高频齿擦音“四/嘶”、数字序列以及句中犹豫改口装进了同一条录音里。

> **听觉对照**（点击播放前请先调低耳机或音箱音量）：
>
> - **干净参考母源（3.20 秒）**：[hero_zh_cafe_clean_3200ms.wav](../assets/audio/v2/hero/hero_zh_cafe_clean_3200ms.wav) —— 重点留意“四十二”“嘶——”等清脆高频辅音以及句中改口停顿。
> - **平行英文参考母源（3.20 秒）**：[hero_en_cafe_clean_3200ms.wav](../assets/audio/v2/hero/hero_en_cafe_clean_3200ms.wav) —— 对应英语句子 *"Please cancel order forty-two... wait, actually send it to the third-floor cafe."*，重点听辨 `/s/` 高频齿擦音与句中停顿。
> - **咖啡馆轻度噪声版（+10 dB 信噪比）**：[hero_cafe_mix_snr10db.wav](../assets/audio/v2/hero/hero_cafe_mix_snr10db.wav) —— 背景谈笑隐约可闻，但主说话人吐字依然清楚。
> - **咖啡馆强噪版（+5 dB 信噪比）**：[hero_cafe_mix_snr5db.wav](../assets/audio/v2/hero/hero_cafe_mix_snr5db.wav) —— 与公共领域餐厅人声底噪按线性比例混合，直观听辨嘈杂环境下清辅音如何被淹没。

紧接着，不必安装任何软件，直接展开下方内嵌的 **Lab 1 编解码微模拟器**。把多层压缩层数 $Q$ 从 `1` 依次拖到 `2, 4, 8`，听辨发闷的金属量化噪点如何逐层消退，再勾选“普通话四声反例”，亲耳感受极低码率如何把“妈、麻、马、骂”四个声调压成一条平板机器音。

<div class="sim-embed-card" data-sim-src="../assets/readme/lab/lab01_mel_rvq_codec.html?embed=1" data-sim-title="语音多层离散编解码实测模拟器">
  <div class="sim-embed-bar">
    <div class="sim-embed-info">微模拟器：语音多层离散编解码实测体验 · Lab 1<span class="sim-embed-sub">拖动码本层数 Q（1 → 8）并切换普通话四声反例，直接听辨低码率杂音退去与声调压平</span></div>
    <div class="sim-embed-actions">
      <button type="button" class="sim-activate-btn" aria-expanded="false">点击展开交互微模拟器</button>
      <a href="../assets/readme/lab/lab01_mel_rvq_codec.html">新窗口打开</a>
    </div>
  </div>
  <div class="sim-embed-stage"></div>
</div>

如果想继续听清延迟冷场和其他高频工程故障，可以顺手打开 [Lab 4（全双工打断与 1,150 ms vs 320 ms 延迟）](../assets/readme/lab/lab04_duplex_latency_bargein.html) 与首页 [4 组精选 A/B 失效对照](../site/index.html#course-play)（全部离线交互工具说明见[`assets/readme/lab/README.md`](../assets/readme/lab/README.md)）：

| 首页失效对照 | 重点听哪几秒 | 坏掉的声音像什么（对比修复后） | 对应原理章节 |
|---|---|---|---|
| **速听 1 · 分块硬切爆音** | 每隔 `0.16 s` 的拼接节拍 | 接缝处反复蹦出刺耳“哒、哒”咔哒声（改用 `16 ms` 重叠淡入淡出后突跳降 `27.2×`） | 卷二第 12 章 |
| **速听 2 · 附和对比真插话** | 戴耳机，左耳“嗯”与真抢话瞬间 | 好系统遇轻声附和继续讲完、遇真插话 `150 ms` 停嘴；坏系统被“嗯”反复打断 | 卷三第 18 章 |
| **速听 3 · 声码器粗量化** | 通听元音尾音与齿擦音 | 全 `INT4` 伴随持续高频金属电流蜂鸣（混合精度保护后回升 `+27.3 dB`） | 卷三第 21 章 |
| **速听 4 · 四声被压平** | 依次听四个 `/ma/` 音节 | 音高曲线被拉成水平直线，“妈、麻、马、骂”听感混成一个平板机器音 | 卷二第 12 章 |

> **两个常见工程词一句话白话注**：**重叠相加（OLA，Overlap-Add）**是在相邻两块音频的拼接缝处留出短暂重叠区，前块逐渐淡出、后块同步淡入，用来消除硬切产生的“哒哒”爆音；**4 比特整数量化（INT4）**是把原本占 16 比特小数的模型权重压成仅 16 档的粗整数，能省下近四分之三显存，但直接套在敏感的波形还原层上容易诱发高频电流杂音。

### 第二步：3 分钟建好 `.venv` 并跑通 `doctor` 与 `toy 01 / 02`

开始敲命令前，只需认识仓库里最常用的 5 个顶层目录：`chapters/` 存放中文主文档（英文对照在 `chapters_en/`）；`exercises/` 存放配套独立习题册；`codes/` 存放纯 NumPy 核心模块、`codes/toys/` 微玩具与 `HB-00`–`HB-07` 源码手册；`assets/` 存放随仓试听音频与浏览器交互工具；`scripts/` 存放统一入口 `omni_lab.py` 与本地预览服务。

只做零 GPU 学习、运行微玩具和纯 NumPy 练习时，核心依赖只有 `numpy>=1.26`（通过 `pip install -e .` 安装，全程不需要 PyTorch 或独立显卡）；如果后续准备自行重绘插图、构建静态课程站或导出 PDF，再追加安装 `requirements.txt` 中的轻量出版包。在仓库根目录确认 Python 版本为 `3.10+`（推荐 `3.12+`）后，执行以下命令即可完成初始化与体检（Windows PowerShell 将首行换为 `py -3.12 -m venv .venv`，后续 `.venv/bin/python` 换为 `.\.venv\Scripts\python.exe`）：

```bash
python3 -m venv .venv && .venv/bin/python -m pip install --upgrade pip && .venv/bin/python -m pip install -e .
# 如需构建静态站、重绘插图或导出 PDF，再补装轻量出版依赖：
# .venv/bin/python -m pip install -r requirements.txt
.venv/bin/python scripts/omni_lab.py doctor
.venv/bin/python scripts/omni_lab.py toy 01
.venv/bin/python scripts/omni_lab.py toy 02
```

这三条 `omni_lab.py` 命令均在普通 CPU 上秒级结束，并输出可直接听辨的实测读数：

| 运行命令 | 默认母源与检测目标 | 你会立刻看到并听见的实测现象 |
|---|---|---|
| `omni_lab.py doctor` | 10 秒体检 Python、NumPy、播放器、随仓母源、Audio Pack v2 与微玩具 | 全部项显示 `[PASS]`，确认 `hero_v2` 与全套微玩具就绪，耗时不足 `0.5 s` |
| `omni_lab.py toy 01` | 以 3.20 秒咖啡馆订单母源演示**欠采样混叠**与**切窗长短权衡** | 4 倍无抗混叠抽取信噪比跌至 **`-1.6 dB`**（高频折返怪音）；同等稀疏截断下 `32 ms` 甜点达 **`+12.5 dB`**，`4 ms` 短窗跌至 **`+7.0 dB`**（音色发糊），`128 ms` 长窗跌至 **`+10.2 dB`**（瞬态拖尾缝漏升至 `0.0164`）；`25 ms` 无截断重叠重建达 **`+101.6 dB`** |
| `omni_lab.py toy 02` | 以同一 3.20 秒母源演示**单层粗量化电音**与**硬切咔哒对比平滑衔接** | 单层编码仅 **`4.6 dB`**（强金属杂音），增至 4 层回升到 **`9.8 dB`**（人声清晰）；`160 ms` 独立分块硬切接缝平均跳变 **`0.1038`**（咔哒爆音），改用 `50%` 重叠平滑窗后跳变降至 **`0.0234`**（降跳 **`4.4×`**，SNR 升至 **`+9.7 dB`**） |

每次运行微玩具，脚本都会按同组 `-18 dBFS` 共享增益写出对照 `.wav` 文件，不单独拉高每段峰值，从而保证不同失真版本之间的响度对比真实公平。你也可以把导出目录指定到固定位置，甚至传入自己用手机录制的 3 秒单声道 WAV 亲自听听声音怎样崩塌：

```bash
.venv/bin/python scripts/omni_lab.py toy 01 --out /tmp/toy01
.venv/bin/python scripts/omni_lab.py toy 02 --out /tmp/toy02 --in your_voice.wav
```

---

<a name="sec-2"></a>

## 2. 首个零 GPU 音频原型：四元音波形、多级压缩与延迟预算

听完声音崩塌之后，花 10 分钟亲手跑通全书第一个端到端纯 NumPy 迷你原型。这条脚本把**四元音合成波形 → 100 Hz 听觉频谱 → 时间池化降帧 → 8 级残差压缩 → 首响延迟（TTFA）对比**串在同一段轻量代码里，帮助新手一次看清“采样、帧率、码率、失真与延迟”五个旋钮怎样互相牵制。

动手前先用一句人话对齐实验里的五个基础词：**PCM** 是未压缩的原始声压采样点；声带每秒振动次数决定听到的音高，称为**基频** $f_0$；口腔共鸣放大某些频段形成的能量带叫**共振峰**（$F_1, F_2, F_3$），它决定了耳朵听到的是 `/a/`、`/i/`、`/u/` 还是 `/e/`；把长音频按固定时长切成小段计算能量分布时，每段长度叫**窗长**，相邻两段起点的间隔叫**帧移**；**多级残差压缩**则是第 1 层先抓住声波大轮廓，后面每一层专门修补上一层剩下的细微误差。

![图165 15 分钟入门实验信号流：元音波形、频谱降帧、多级压缩与全双工首响对比](../figures/fig165_concept_quickstart_lab_pipeline.png)

图 165 展示了这段原型的完整信号流：`40,960` 点合成四元音波形（`2.56 s @ 16 kHz`）先切成 `254` 帧 `100 Hz` 对数频谱作为参考基准，再经过 `2×` 时间合并降为 `127` 帧 `50 Hz` 特征序列，随后逐层测试 `Q = 1..8` 级离散压缩的失真变化，并同步核对传统级联 `1,150 ms` 与原生全双工 `320 ms` 的首响差距。

### 动手前先心算两笔直观账

第一笔算**离散码率与帧步进周期**。对 `16 kHz` 录音，按 `25 ms` 窗长（`400` 点）与 `10 ms` 帧移（`160` 点）切成 `100 Hz` 频谱，经 `2×` 合并得到 `50 Hz` 的编码帧率（相邻帧步进周期 $L_{\mathrm{buf}} = 1 / 50 = 20\ \mathrm{ms}$）。如果每层码本提供 $V_q = 8$ 个候选编号（每个编号占 $\log_2 8 = 3\ \mathrm{bit}$），总码率为 $R = f_r \cdot Q \cdot \log_2 V_q = 50 \times Q \times 3 = 150\,Q\ \mathrm{bps}$。

将 $Q = 1, 2, 4, 8$ 依次代入，码率分别为 **`0.15`、`0.30`、`0.60`、`1.20 kbps`**，相对 `256 kbps` 原始 `16 kHz` 波形压缩超过 `200×`。套用到工业界常用的 `12.5 Hz` 流式音频编码器（8 层、每层 `2,048` 词表占 `11 bit`），总码率恰好是 `12.5 × 8 × 11 = 1,100 bps`（`1.1 kbps`），相对 `256 kbps` 压缩约 **`233×`**，相对 `24 kHz` 原始音频（`384 kbps`）更是压缩 **`349×`**。

顺带掌握**不补零有效帧数的直观数法**：长度为 $N$ 点的音频按窗长 $N_{\mathrm{win}}$、帧移 $H$ 切帧时，总帧数为 $1 + \lfloor (N - N_{\mathrm{win}}) / H \rfloor$。拿一把 10 格小尺子（$N=10$、窗宽 `4`、帧移 `2`）就能一眼看懂——第 1 帧先占掉 `0..3` 四格，剩下 `6` 格还能向右平移 `6 / 2 = 3` 次，合计 `4` 帧：

```text
采样点下标:  0  1  2  3  4  5  6  7  8  9
第 1 帧:   [0..3]
第 2 帧:         [2..5]
第 3 帧:               [4..7]
第 4 帧:                     [6..9]   -> 共 1 + (10 - 4) / 2 = 4 帧
```

把这把尺子套用到本原型的 `40,960` 点录音（`400` 窗长、`160` 帧移），正好得到 `254` 帧；做 `2×` 合并后是 `127` 帧，凑齐第 1 组需要 `400 + 160 = 560` 点（`35 ms`），而 `8×` 合并凑齐第 1 组需要 `400 + 7 × 160 = 1,520` 点（`95 ms`）。

第二笔算**传统级联与原生全双工的首响加速比**：传统半双工五段串行耗时为静音判停 `300 ms` + 语音转写 `200 ms` + 语言模型首词 `350 ms` + 合成首包 `220 ms` + 网络 `80 ms` = **`1,150 ms`**；原生全双工四段耗时为因果编码 `80 ms` + 双流主干 `100 ms` + 因果还原 `60 ms` + 网络 `80 ms` = **`320 ms`**，端到端首响提速比为 `1,150 / 320 ≈ 3.59×`。单看级联里那 `300 ms` 的静音干等，几乎就和全双工跑完全程的时间相当。

### 一行跑通原型、改 4 个参数并自检录音

在仓库根目录执行下面两条命令：第一条生成合成四元音文件 `first_vowel.wav` 并打印 `Q = 1, 2, 4, 8` 级压缩读数；第二条通过统一入口复现导读图 0 的 `25 Hz / Q = 1..4` 轻量对照：

```bash
.venv/bin/python -m codes.chapters.ch00.first_omni_lab --save-wav
.venv/bin/python scripts/omni_lab.py run quickstart
```

完整源码位于 [`codes/chapters/ch00/first_omni_lab.py`](../codes/chapters/ch00/first_omni_lab.py)，在仓库根目录也可直接运行以下 12 行 Python 代码复现全部读数：

```python
from pathlib import Path
from codes.chapters.ch00.first_omni_lab import run_first_omni_lab

res = run_first_omni_lab(
    fs=16000, dur=2.56, n_fft=400, hop=160, pool=2,
    bits=3, q_max=8, vad_eot=300.0,
    save_wav_path=Path("first_vowel.wav"), quiet=True,
)
print(f"Token rate: {res['token_rate_hz']:.1f} Hz ({res['token_frames']} frames, first group {res['first_group_ms']:.1f} ms)")
for st in res["stages"]:
    if st["q"] in (1, 2, 4, 8):
        print(f"Q={st['q']}: {st['bitrate_kbps']:.2f} kbps | Mel SNR={st['mel_snr_db']:.2f} dB")
print(f"TTFA speedup: {res['speedup_x']:.2f}x ({res['cascaded_ms']:.0f} ms vs {res['duplex_ms']:.0f} ms)")
```

默认参数运行后，终端会给出三条清晰规律：`50 Hz / 127` 帧（首组攒帧 `35.0 ms`）把全局自注意力矩阵压成原来的 `1/4`；压缩层数增加时信噪比逐级抬升但增速放缓——`Q=1` 得 `6.86 dB`、`Q=2` 涨到 `8.99 dB`（`+2.13 dB`）、`Q=4` 到 `12.22 dB`、`Q=8` 到 `15.19 dB`，而名义步进恒为 `20.0 ms`；首响提速比为 `3.59×`。调低音量播放 `first_vowel.wav`，能够听出 `/a/ → /i/ → /u/ → /e/` 四段平滑滑音。

接下来在 `.venv/bin/python -m codes.chapters.ch00.first_omni_lab` 后分别追加下方 4 个开关，亲眼观察四条核心工程权衡如何发生：

| 改参实验 | 追加开关 | 实测读数变化 | 背后的工程权衡与主讲章节 |
|---|---|---|---|
| **实验 A · 只留 1 层编码** | `--q-max 1` | 码率降 `8×`（`1.20 → 0.15 kbps`），SNR 跌 `-8.33 dB`（`15.19 → 6.86 dB`），步进仍 `20 ms` | 单层极省码率但保不住音色细节与四声起伏（卷二第 12 章） |
| **实验 B · 压到 12.5 Hz** | `--pool 8` | 帧数 `127 → 31`，码率降 `4×`（`0.30 kbps`），SNR 微降 `-2.13 dB`（`13.06 dB`），首组拉长至 `95 ms`、步进 `80 ms` | 低帧率大幅减轻序列负担，但拉长每帧攒齐等待（卷二第 12 章） |
| **实验 C · 每层少 1 比特** | `--bits 2` | 每层候选数减半（$V_q = 8 \to 4$），`Q=8` SNR 跌 `-2.98 dB`（`12.21 dB`），`Q=1` 跌至 `3.71 dB` | 刻度变粗导致离散阶梯感明显加重（卷二第 12 章） |
| **实验 D · 调长静音等待** | `--vad-eot 700` | 级联 TTFA 拉长至 `1,550 ms`，全双工稳守 `320 ms`，提速比扩至 `4.84×` | 延长静音判停虽能少误打断，却把对话拖进漫长冷场（卷三第 18 章） |

离开本节前，顺手用下面这 **10 行零外部依赖录音体检脚本**测一遍咖啡馆母源或你自己的 3 秒单声道 WAV，核对采样率、声道、响度（`dBFS`）和削波点数：

```python
import sys, wave, numpy as np
path = sys.argv[1] if len(sys.argv) > 1 else "assets/audio/v2/hero/hero_zh_cafe_clean_3200ms.wav"
with wave.open(path, "rb") as wf:
    sr, ch = wf.getframerate(), wf.getnchannels()
    x = np.frombuffer(wf.readframes(wf.getnframes()), dtype=np.int16).reshape(-1, ch) / 32768.0
mono = x.mean(axis=1)
rms_dbfs = 20.0 * np.log10(max(float(np.sqrt(np.mean(mono ** 2))), 1e-12))
peak, clips = float(np.max(np.abs(mono))), int(np.sum(np.abs(mono) >= 0.999))
print(f"SR={sr} Hz | ch={ch} | dur={len(mono)/sr:.2f} s | RMS={rms_dbfs:.2f} dBFS | peak={peak:.3f} | clips={clips}")
```

对随仓咖啡馆母源运行后会打印 `SR=16000 Hz | ch=1 | dur=3.20 s | RMS=-18.38 dBFS | peak=0.683 | clips=0`；若自录音频出现 `clips > 0`，降低麦克风增益让峰值保持在 `0.85` 以下再做后续实验。

---

<a name="sec-3"></a>

## 3. 五档硬件能力边界与四条二进制 GiB 显存估算式

跑通零 GPU 原型后，新手紧接着会问一个很现实的问题：“等我学到后面想亲手跑开源语音识别、语音合成或 7B 全模态模型时，手头这台电脑够不够用？如果去租云端显卡，究竟该选哪一档？”与其靠感觉猜显存，不如直接学会用二进制 GiB 口径（$1\ \mathrm{GiB} = 2^{30}\ \mathrm{B} = 1{,}073{,}741{,}824\ \mathrm{B}$）算清四笔账，再对照五档常见硬件对号入座。

硬件厂商在包装盒和云控制台上常标称十进制 GB（如 `12 GB`、`24 GB`、`80 GB`），但操作系统与显卡驱动实际按二进制 GiB 分配显存，标称 `12 GB`、`24 GB`、`80 GB` 在二进制口径下分别约为 `11.18 GiB`、`22.35 GiB`、`74.51 GiB`（部分数据中心卡标称 `80 GB HBM` 实际可用接近 `79.2 GiB`，具体以 `nvidia-smi` 实测为准）。所有显存预算统一折算为二进制 GiB，才能避免“账面刚好够、一加载就显存溢出”的尴尬。

### 四条二进制 GiB 显存估算式

设模型总参数量为 $P = P_B \times 10^9$（其中 $P_B$ 以“十亿参数 / B”为单位，例如 7B 模型取 $P_B = 7$）。以下四条式子依次给出 **`BF16` 推理快算**、**`INT4` 量化推理快算**、**轻量参数高效微调快算**以及**含 KV Cache、音频激活与系统余量的单卡精确推理总账**。

#### 第一条：`BF16` 推理权重与单路快算（`2.2 P_B` 口径）

$$
M_{\mathrm{wt,bf16}} = \frac{16\,P}{8 \times 2^{30}} \approx 1.86\,P_B\ \mathrm{GiB}, \qquad
M_{\mathrm{bf16}} \approx 2.2\,P_B\ \mathrm{GiB}. \tag{0a-1}
$$

其中 $P$ 为模型总参数量，$P_B = P / 10^9$ 为以十亿计的参数规模，$M_{\mathrm{wt,bf16}}$ 为 `BF16`（每参数 `16 bit` 即 `2` 字节）纯权重二进制显存占用，$M_{\mathrm{bf16}}$ 为加上约 `18%～20%` 音频前端与运行开销后的单路推理速算值。代入 7B 模型（$P_B = 7$）：纯 `BF16` 权重为 **`13.04 GiB`**（已经超过 `12 GB` 档显卡），按 `2.2 P_B` 速算约 **`15.4 GiB`**（下表计入长上下文 KV 与完整 1.2× 安全余量后精确为 **`16.00 GiB`**），需要 `24 GB` 档或更大显存。

#### 第二条：`INT4` 量化推理权重与单路快算（`0.7 P_B` 口径）

$$
M_{\mathrm{wt,int4}} = \frac{4\,P}{8 \times 2^{30}} \approx 0.47\,P_B\ \mathrm{GiB}, \qquad
M_{\mathrm{int4}} \approx 0.7\,P_B\ \mathrm{GiB}. \tag{0a-2}
$$

其中 $M_{\mathrm{wt,int4}}$ 为 4 比特整数量化（每参数 `4 bit`）纯权重占用，$M_{\mathrm{int4}}$ 为计入分组量化缩放因子、未量化的敏感音频头与运行余量后的单路速算值。代入 7B 模型：纯 `INT4` 权重骤降至 **`3.26 GiB`**，按 `0.7 P_B` 速算约 **`4.9 GiB`**（下表单路精确总账 **`4.27 GiB`**），轻松装进 `12 GB` 消费独显或 `16 GiB` 统一内存 Mac。

#### 第三条：轻量参数高效微调显存快算（`1.5～3.0 P_B` 口径）

$$
M_{\mathrm{ft}} \in [1.5,\, 3.0] \cdot P_B\ \mathrm{GiB}. \tag{0a-3}
$$

其中 $M_{\mathrm{ft}}$ 为冻结原主干、仅更新少量低秩适配层（`LoRA` / 轻量微调）时的单卡显存速算区间。采用量化底座加轻量适配微调时接近下界 **`1.5 P_B`**（7B 约 **`10.5 GiB`**，短片段可跑在 `12～24 GB` 显卡上）；采用 `BF16` 冻结底座加轻量适配层与激活重算时接近 **`2.5～3.0 P_B`**（7B 约 **`17.5～21.0 GiB`**，单张 `24 GB` 显卡稳跑）。若改为更新全部参数的全参微调，梯度与优化器状态会推高至 `16～18 GiB / B` 以上，7B 模型单卡需 `80 GB` 档配合显存优化或多卡切分（详见卷四第 25 章）。

#### 第四条：单卡推理总显存精确核算（含 KV Cache、音频激活与 1.2× 余量）

$$
\mathrm{VRAM}_{\mathrm{KV}} = \frac{2 \cdot L_{\mathrm{lyr}} \cdot n_{\mathrm{kv}} \cdot d_{\mathrm{head}} \cdot S \cdot B \cdot b_{\mathrm{kv}}}{8 \times 2^{30}}, \qquad
M_{\mathrm{total}} = \eta_{\mathrm{oh}} \cdot \bigl(M_{\mathrm{wt}} + \mathrm{VRAM}_{\mathrm{KV}} + M_{\mathrm{act}}\bigr) \le M_{\mathrm{gpu}}. \tag{0a-4}
$$

其中 $\mathrm{VRAM}_{\mathrm{KV}}$ 为自回归历史键值缓存（KV Cache，系数 `2` 对应 Key 和 Value），$L_{\mathrm{lyr}}$ 为主干层数，$n_{\mathrm{kv}}$ 为每层分组键值头数，$d_{\mathrm{head}}$ 为单头维度，$S$ 为上下文总步数，$B$ 为并发路数，$b_{\mathrm{kv}}$ 为缓存位宽（常见取 `16 bit`）；$M_{\mathrm{wt}}$ 为对应精度的模型权重，$M_{\mathrm{act}} \approx B \cdot T_{\mathrm{aud}} \cdot d_{\mathrm{model}} \cdot c_{\mathrm{act}} \cdot b_{\mathrm{act}} / (8 \times 2^{30})$ 为单次 `T_aud` 帧音频编码与前向激活临时缓冲（$d_{\mathrm{model}}$ 为隐藏维度、缓冲系数 $c_{\mathrm{act}}$ 常取 `16`），$\eta_{\mathrm{oh}}$ 为框架与显存碎片余量系数（推荐 `1.20`），$M_{\mathrm{gpu}}$ 为显卡实测可用二进制显存上限。

拿一组典型 7B 级语音大语言模型配置代入手算一遍：$P_B = 7$、$L_{\mathrm{lyr}} = 28$、$n_{\mathrm{kv}} = 4$、$d_{\mathrm{head}} = 128$、$d_{\mathrm{model}} = 3{,}584$、上下文 $S = 4{,}096$、单路 60 秒 `12.5 Hz` 音频 $T_{\mathrm{aud}} = 750$、缓存与激活按 `16 bit` 计且余量 $\eta_{\mathrm{oh}} = 1.20$。代入式 `(0a-1)`～`(0a-4)`，立刻得到五种典型推理形态的统一精确数字：

![图4 长上下文推进下的 KV Cache 显存增长曲线](../figures/fig04_ch00_rope_kv_growth.png)

| 模型规模与推理配置 | 权重 $M_{\mathrm{wt}}$ | KV Cache $\mathrm{VRAM}_{\mathrm{KV}}$ | 激活缓冲 $M_{\mathrm{act}}$ | 含 1.2× 余量总计 $M_{\mathrm{total}}$ | 最低稳妥硬件档位 |
|---|---:|---:|---:|---:|---|
| **1.5B INT4 单路推理**（$S=4{,}096$） | `0.70 GiB` | `0.11 GiB` | `0.03 GiB` | **`1.01 GiB`** | CPU 笔记本 / Apple Silicon Mac |
| **7B INT4 单路推理**（$S=4{,}096$） | `3.26 GiB` | `0.22 GiB` | `0.08 GiB` | **`4.27 GiB`** | Apple Silicon Mac / 12 GB 档独显 |
| **7B BF16 单路推理**（$S=4{,}096$） | `13.04 GiB` | `0.22 GiB` | `0.08 GiB` | **`16.00 GiB`** | 24 GB 档独显 / 24+ GiB Mac |
| **7B BF16 8 路并发**（$S=4{,}096$） | `13.04 GiB` | `1.75 GiB` | `0.64 GiB` | **`18.52 GiB`** | 24 GB 档独显 |
| **32B BF16 单路推理**（$S=8{,}192$） | `59.60 GiB` | `2.00 GiB` | `0.11 GiB` | **`74.06 GiB`** | 80 GB 档单卡（A800 / H100） |

从这张算账表可以直观看到一条选型铁律：当单路并发、上下文长度适中时，权重位宽决定生死（`7B` 从 `BF16` 压到 `INT4` 后，总显存从 **`16.00 GiB`** 骤降到 **`4.27 GiB`**）；一旦上线做高并发通话或超长会议音频，并发路数 $B$ 与上下文长度 $S$ 会共同推高 $\mathrm{VRAM}_{\mathrm{KV}}$，成为第二道显存瓶颈。

### 五档硬件能力边界总览表

把上面四条算式对应到现实里最常见的五档硬件，就能明确知道不同设备能顺畅做哪些事、不适合勉强硬跑哪些任务：

| 硬件档位（标称与二进制可用参考） | 零 GPU 教程实验 | 开源语音与全模态推理边界 | 模型微调与训练边界 | 典型适用阶段 |
|---|---|---|---|---|
| **第 1 档 · 普通 CPU 笔记本**（16 GiB 内存，无独显） | 全部 36 核、微玩具、浏览器工具秒级跑通 | 可离线跑轻量语音识别与小参数 `INT4` 原型，生成速度较慢 | 不适合神经网络微调 | 完整学完 Vol.0–Vol.3 原理与零 GPU 实战 |
| **第 2 档 · Apple Silicon Mac**（16～64 GiB 统一内存） | 全部零 GPU 实验流畅运行 | 16 GiB 稳跑 `1.5B–7B INT4`；32～64 GiB 可本地跑 `7B BF16`（`16.00 GiB`）或 `14B–32B INT4` 对话原型 | 仅适合极小规模实验，吞吐明显低于同内存数据中心 GPU | 个人本地全流程开发与离线语音助手演示 |
| **第 3 档 · 12 GB 档消费独显**（约 `11.2 GiB` 可用） | 全部零 GPU 实验流畅运行 | 轻松单路流式运行 `7B INT4` 音频理解与轻量级联语音助手（`4.27 GiB` 级别），剩余显存可配声码器 | 可跑小参数声学编码器或量化底座轻量微调，不适合 7B 全参训练 | 入门实操部署、轻量单路实时语音演示 |
| **第 4 档 · 24 GB 档单卡**（约 `22.4 GiB` 可用，如 RTX 4090 / L4） | 全部零 GPU 实验流畅运行 | 稳跑 `7B BF16` 单路（`16.00 GiB`）乃至 8 路并发（`18.52 GiB`），亦可运行开源全双工语音对话原型 | 胜任 `7B` 级轻量参数高效微调（`1.5～3.0 P_B`）与小批量压测 | 个人主力算法卡、中小团队原型验证 |
| **第 5 档 · 80 GB 档数据中心单卡**（约 `74.5～79.2 GiB` 可用，如 A800 / H100） | 全部零 GPU 实验流畅运行 | 稳跑 `32B BF16` 单路（`74.06 GiB`）或 `7B` 高并发生产推理服务，支持长音频批量吞吐 | 支持 `7B` 级全参数微调与中等规模音频对齐实验（超大规模预训练需多机多卡） | 科研主训、生产压测与商业级服务上线 |

> **选卡实用提醒**：如果只是跟着本教程打牢基础并做出可演示原型，不必一开始就购买或包月租用 80 GB 显卡。先用普通 CPU 笔记本跑通导引卷与零 GPU 实验，等真正进入真实权重微调或高并发压测，再按小时按需租用第 4 档或第 5 档云卡即可。

---

<a name="sec-4"></a>

## 4. 常见排查、实验台通关自检与下一步

若配置虚拟环境、运行脚本或浏览器试听时遇到异常，先对照下方排查表一步定位：

| 常见报错现象 | 常见根因 | 一步处理方式 |
|---|---|---|
| `python3: command not found` | 未安装 Python 3.10+ 或 Windows 命令名不同 | 核对 `python --version >= 3.10` 或在 Windows 改用 `py -3.12` |
| `No module named 'codes'` | 不在仓库根目录运行，或漏写 `-m` | `cd` 回到含 `pyproject.toml` 的根目录并保留 `-m` |
| 提示找不到已安装的 `numpy` | 调到了系统全局解释器而非虚拟环境 | 显式运行 `.venv/bin/python`（Windows 用 `.\.venv\Scripts\python.exe`） |
| 浏览器音频进度条无法拖动 | 直接打开本地文件而非 HTTP 206 服务 | 在仓库根目录启动 `.venv/bin/python scripts/serve_site.py` 后访问 `http://127.0.0.1:8877/site/index.html` |

离开快速上手前，依次执行下面 4 条验证命令，确认本地环境、微玩具与练习模块全部畅通（完整练习清单见 [`HB-05`](../codes/chapters/ch00/research/05_exercises_audio_and_labs.md#sec-2)）：

```bash
.venv/bin/python scripts/omni_lab.py doctor
.venv/bin/python scripts/omni_lab.py toy 01
.venv/bin/python scripts/omni_lab.py toy 02
.venv/bin/python -m codes.chapters.ch00.chapter00_exercises
```

核对以下四项通关标志，即可顺利进入下一篇：

- `omni_lab.py doctor` 所有检测项全部打印 `[PASS]`，且已试听 3.20 秒咖啡馆订单母源及其 `+10 dB / +5 dB` 混噪对照。
- `toy 01` 与 `toy 02` 顺利写出共享增益对照音频，耳朵已经能分辨高频混叠怪音、长窗拖尾、单层粗量化金属噪与分块硬切咔哒声。
- `first_omni_lab`、4 组改参实验与 10 行自检脚本全部跑通，并能用式 `(0a-1)`～`(0a-4)` 自行核算出你手头电脑或目标显卡的二进制 GiB 推理余量。
- `chapter00_exercises` 以退出码 `0` 正常结束，确认本地零 GPU 算力环境无误。

现在你的工具箱已经搭好，硬件边界也心里有数了。但很多初学者真正开始读入一段本地 `.wav` 或 `.ogg` 音频时，依然会立刻撞上一连串莫名其妙的工程事故：声音莫名变调像快进、波形爆音破响、双声道拼错形状导致模型沉默、或者打开一张彩色语谱图却完全看不出里面藏着什么问题。下一篇[声音物理、音频读写规范与语谱图排障](00b_sound-io-and-spectrograms.md)专门把这套“听得见、看得懂、查得快”的基本功一次讲透。

---

> 前篇：[导读：适用人群、前置知识说明与全书阅读路线](00_overview.md) ｜ 下一篇：[声音物理、音频读写规范、语谱图判读与六类故障排查](00b_sound-io-and-spectrograms.md)
