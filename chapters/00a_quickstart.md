# 入门前哨：15 分钟零 GPU 上手与学习路线指南

🌐 **简体中文** ｜ [English](../chapters_en/00a_quickstart.md)

在阅读大段数学推导或配置复杂 GPU 环境之前，建议先花 15 分钟亲耳听一听音频语言模型的核心矛盾，并在自己的普通笔记本 CPU 上跑通第一个端到端小实验。本篇全部步骤均不需要独立显卡，也不依赖外部大模型权重下载。

---

## 1. 第 0～3 分钟：免安装浏览器交互体验

无需安装 Python，直接在浏览器里打开以下两个离线单文件实验室（请先调低设备音量，再点击播放）：

1. **[Lab 1：Mel 频谱与 RVQ 比特率失真实验室](../assets/readme/lab/lab01_mel_rvq_codec.html)**。在页面中依次将残差码本深度从 $Q=1$ 切换到 $Q=2$、$Q=4$ 与 $Q=8$，观察重建信噪比上升并亲耳听见金属噪声逐渐消退。随后打开底部的**“关键反例：普通话四声声调预设”**，感受极低码率量化抹平基频音高后带来的声调畸变。
2. **[Lab 4：全双工打断与 V2V 延迟瀑布实验室](../assets/readme/lab/lab04_duplex_latency_bargein.html)**。对比 1150 ms 级联语音助手与 320 ms 原生全双工系统的等待时间，点击“立即打断”观察响应切换，再开启**“关键反例：咖啡馆噪声与回馈词”**，直观体会纯静音端点检测为何会误判用户的自然附和。

---

## 2. 第 3～8 分钟：配置零 GPU 本地虚拟环境

在包含 `requirements.txt` 的仓库根目录打开终端。先执行 `python3 --version` 确认版本不低于 3.12（若系统默认版本较低，请替换为已安装的 `python3.13`）。

**macOS / Linux 命令：**

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m codes.chapters.ch00.quickstart_demo
```

**Windows PowerShell 命令：**

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m codes.chapters.ch00.quickstart_demo
```

主环境 `requirements.txt` 仅包含 `numpy`、`matplotlib`、`Markdown`、`pypdf`、`pillow` 与 `fonttools` 六个轻量基础包，总安装耗时通常在半分钟以内。若首次配置遇到异常，可对照下表快速排查：

| 常见现象 | 可能原因 | 建议处理方式 |
|---|---|---|
| `python3: command not found` | 系统未安装 Python 3.12+ 或未加入 `PATH` | 改用明确解释器路径，或安装 Python 3.13 后重试 |
| `No module named 'codes'` | 未在仓库根目录执行，或未使用 `-m` 模块方式运行 | 切换到含 `requirements.txt` 的根目录并使用 `-m` 参数 |
| `pip install` 下载超时 | 默认官方源网络波动 | 临时附加 `-i https://pypi.tuna.tsinghua.edu.cn/simple` |
| 导入依赖报错但之前安装过 | 终端调用了系统全局 `python` 而非 `.venv` | 显式运行 `.venv/bin/python` 或 Windows 下的 `.\.venv\Scripts\python.exe` |

---

## 3. 第 8～15 分钟：运行并读懂你的第一个端到端实验

在查看终端输出之前，可以先用纸笔做两个简单预估，带着问题看结果会更有收获：

- **预估一（码率算术）**：如果一段音频被压缩到每秒 25 帧，每级码本只有 $K=4$ 个中心点（每个中心点需要 $\log_2 4 = 2$ 比特），那么叠加 $Q=4$ 级码本后，总码率应为 $25 \times 2 \times 4 = 200\ \mathrm{bps}$。
- **预估二（延迟占比）**：如果级联系统各环节延迟依次为 300、200、350、220 与 80 ms，而原生全双工系统为 80、100、60 与 80 ms，两者的总延迟比值应接近 $1150 / 320 \approx 3.59$ 倍。

运行 `.venv/bin/python -m codes.chapters.ch00.quickstart_demo` 后，终端会打印以下固定种子（`seed=2026`）的确定性结果：

```text
=== 15 分钟零 GPU 入门实验（seed=2026）===
1. 16 kHz 元音波形: 40960 采样点 (2.56 s)
2. 100 Hz Log-Mel 谱: shape=(40, 254) -> 4x 降采样 25 Hz 帧: shape=(63, 40)
3. 25 Hz 多级残差向量量化 (K=4, 每级 50 bps):
   Q=1: 码率 =  50.0 bps | 梅尔重建 SNR =  3.35 dB
   Q=2: 码率 = 100.0 bps | 梅尔重建 SNR =  6.32 dB
   Q=3: 码率 = 150.0 bps | 梅尔重建 SNR =  7.98 dB
   Q=4: 码率 = 200.0 bps | 梅尔重建 SNR =  9.43 dB
4. 语音到语音端到端延迟 (V2V) 对比:
   级联管线 (VAD+ASR+LLM+TTS+网络): 1150 ms
   原生全双工 (Codec+双流+因果声码+网络): 320 ms (3.59x 更快)
```

读懂这四行结果，你就握住了全书的第一把钥匙：第 1～2 行展示从 16,000 Hz 原始波形压缩至 100 Hz 梅尔谱再降采样到 25 Hz 帧的速率收敛；第 3 行展示残差向量量化（RVQ）逐级拟合残差时重建信噪比从 3.35 dB 提升到 9.43 dB，但每一级新增的增益从 +2.97 dB 逐步收窄至 +1.45 dB；第 4 行展示串行等待与双流因果推进在端到端响应速度上的根本差异。

接下来，可以再运行第 0 章的 16 道零 GPU 数学基础练习和自动化单元测试，确认整套本地实验台健康无误：

```bash
.venv/bin/python -m codes.chapters.ch00.chapter00_exercises
.venv/bin/python -m unittest discover -s tests -v
```

### 动手改一行：四个快速探索任务

如果还有几分钟，可以试着在临时副本里改动 `quickstart_demo.py` 中的一处参数，验证自己的直觉：

| 尝试改动 | 预期观察到的变化 | 对应深入章节 |
|---|---|---|
| 将 `k=4` 改为 `k=8`（每级 3 比特） | 每级码率升至 75 bps，相同级数下重建 SNR 显著提高，但词表更大 | 第 3 章 |
| 将 `hop_length=160` 改为 `320`（20 ms 帧移） | 梅尔谱时间帧数减半至 50 Hz，时间分辨率变粗 | 第 2 章 |
| 将级联延迟里的 `VAD_EOT` 从 300 改为 700 ms | 总延迟飙升至 1550 ms，体会端点检测为何常成最大瓶颈 | 第 9～10 章 |
| 将 `duration_s` 改为 10.0 s 估算 25 Hz 帧数 | 仅 10 秒音频就产生 250 帧，推算 1 小时音频的上下文压力 | 第 4、12 章 |

---

## 4. 下一步学习路线与一页速查

根据你当前的背景与目标，从下方任选一条主路径继续阅读：

- **路线 A（周末架构与决策速览，6～8 小时）**：读完本篇 → 第 0 章关卡 1A → 第 1 章（六大范式）→ 第 9～10 章（全双工体验、延迟预算与分钟成本）→ 第 13 章（评测红线与选型树）。
- **路线 B（核心算法与 Voice Agent 工程师，6 周主线）**：按序通关关卡 1A → 第 1 章 → 关卡 1B → 第 2 章 → 关卡 2a → 第 3 章 → 关卡 2b → 第 4～13 章（首遍可跳过进阶选读小节与附录 C）。
- **路线 C（前沿研究者与全书通读）**：在路线 B 基础上，按需查阅附录 C（关卡 3 数学工具箱），通读第 14～18 章五大扩展专题，并结合 [Layer-2 源码复现手册](../codes/chapters/ch00/research/README.md)动手跑通真实 GPU 配方。

如需快速核对全书符号约定与文档清单，请随时返回[全书导读与导航](00_overview.md)。
