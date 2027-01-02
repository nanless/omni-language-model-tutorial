# 核心模型 × 指标 × 一手来源权威基准表（Source Authority Ledger）

[English](#english)

> **权威契约与用途**：本文件确立全书 **44 篇主文档**、**8 篇实战手册（`HB-00`–`HB-07`）**、静态评测快照 [`reports/snapshots/2026-12.json`](../reports/snapshots/2026-12.json)、定量/概念制图脚本（`fig16`、`fig17`、`fig61`、`fig67`、`fig125`、`fig126`）与浏览器交互实验室（`Lab 6`）共同遵守的**单一事实源（Single Source of Truth，截止 `2026-12-25`）**。凡同一模型在不同论文或评测子集下存在多套数字，必须按本表区分**主表统一横评口径**与**原论文单独特例口径**，不得跨协议混排或跨模型嫁接。

## 一、神经音频编解码器与语音 Tokenizer 权威指标表（LibriSpeech `test-clean` 统一口径）

第 17 章（[`17_pluggable-speech-output-codecs.md`](../chapters/06_discrete-quantization-neural-codecs-part1.md) §17.3、图 16、图 17）、第 32 章（[`32_benchmarks-tracks-1-2-cases.md`](../chapters/51_benchmarks-tracks-1-2-asr-meeting-speaker.md) 图 67(d)）、`HB-01` §6.1 与 `HB-06` §2.3 都涉及 LibriSpeech `test-clean` 重建。相同划分下，不同报告仍可能采用不同配置和评测脚本。横向比较应固定论文、表号和协议。[Matrix 3 快照](../reports/snapshots/2026-12.json)保留原值。Mimi 8 层在图 16、17、67(d) 中采用 [SAC 表 1](https://aclanthology.org/2026.acl-long.138.pdf#page=6)，下表采用 [Llasa 复测](../reports/benchmark_sources.json#L3903-L3943)（SAC 与 FlowTokenizer 异口径对照见 [benchmark_followup.tsv](../reports/benchmark_followup.tsv#L126-L131)）。

| 模型与配置 | 因果性 / 帧率 / 码率 | `PESQ-WB / NB` ($\uparrow$) | `STOI` ($\uparrow$) | `UTMOS` ($\uparrow$) | `SIM` ($\uparrow$) | 一手权威来源与协议消歧说明 |
|---|---|---|---:|---:|---:|---|
| **X-Codec 2.0**（8D FSQ $4^8=65{,}536$） | 非流式 · `50.0 Hz` · `0.80 kbps`（16 kHz） | **`2.43`** / `3.04` | `0.92` | `4.13` | `0.82` | `Llasa`（`arXiv:2502.04128`）与 `Qwen3-TTS`（`arXiv:2601.15621` Tab. 4）LibriSpeech `test-clean`；HuBERT-L `WER = 2.47%`，权重受原版 Emilia `CC-BY-NC-4.0` 约束 `L05`；不采用四舍五入近似值 `2.44` |
| **XY-Tokenizer**（8-RVQ，$V=1{,}024$） | 非流式 · `12.5 Hz` · `1.00 kbps`（16 kHz） | **`2.41`** / `3.00` | `0.91` | `3.98` | `0.83` | 主表统一取 `Qwen3-TTS`（`arXiv:2601.15621` Tab. 4）LibriSpeech `test-clean` 横评值；原论文 `arXiv:2506.23325` Tab. 1 自测子集报 `PESQ-WB 2.49 / PESQ-NB 3.10 / STOI 0.92 / SIM 0.85`（近似值 `2.5` 源于此四舍五入），`MiMo-Audio`（`arXiv:2512.23808`）Seed-TTS EN/ZH 报 `PESQ-WB 2.14 / 2.24` |
| **MOSS-Audio-Tokenizer**（32-cb CAT） | 因果流式 · `12.5 Hz` · `4.00 kbps`（24 kHz） | **`3.69`** / `3.95` | `0.97` | — | `0.97` | `arXiv:2602.10934` Tab. 2 LibriSpeech `test-clean`；1.6B 纯因果 Transformer，Apache-2.0，精确值为 `3.69`（不采用估算值 `~3.75`） |
| **MOSS-Audio-Tokenizer**（16-cb CAT） | 因果流式 · `12.5 Hz` · `2.00 kbps`（24 kHz） | **`3.41`** / `3.78` | `0.96` | — | `0.95` | `arXiv:2602.10934` Tab. 2 LibriSpeech `test-clean` |
| **MOSS-Audio-Tokenizer**（8-cb CAT） | 因果流式 · `12.5 Hz` · `1.00 kbps`（24 kHz） | **`2.87`** / `3.38` | `0.94` | — | `0.88` | `arXiv:2602.10934` Tab. 2 LibriSpeech `test-clean` |
| **Qwen-TTS-Tokenizer-12Hz**（16-cb） | 因果流式 · `12.5 Hz` · `2.20 kbps`（24 kHz） | **`3.21`** / `3.68` | `0.96` | `4.16` | `0.95` | `Qwen3-TTS`（`arXiv:2601.15621` Tab. 4）LibriSpeech `test-clean` |
| **Mimi**（16-cb / 8-cb） | 因果流式 · `12.5 Hz` · `2.20 / 1.10 kbps` | 16 层 `2.88 / 3.42`，8 层 `2.25 / 2.80` | `0.94 / 0.91` | `3.87 / 3.56` | `0.87 / 0.73` | 16 层见 [Qwen3-TTS 表 4](https://arxiv.org/html/2601.15621v1)。8 层取 [Llasa 表 1](https://arxiv.org/html/2502.04128v1) 的 Mini 行，§3.1.2 引 Défossez 等人，HuBERT-Large 重建 WER 为 2.96%。[Moshi 表 3、4](https://arxiv.org/html/2410.00037v1) 另评 ViSQOL、MOSNet 和 MUSHRA。SAC 在 16 kHz 测试集上复测原生 24 kHz 的 Mimi。8 层为 100 token/s，PESQ-WB / NB 2.26 / 2.80、STOI 0.91、UTMOS 3.63、WavLM SIM 0.74、HuBERT WER 3.24%。[FlowTokenizer 表 8](https://aclanthology.org/2026.findings-acl.1622.pdf#page=13) 的 8 层 RVQ 对照与旧快照五项吻合，依次为 WER 6.91%、STOI 0.90、PESQ 2.26、SIM 0.70、UTMOS 3.50。该表未列 NB 或测试划分。该文 [LibriSpeech 表 2](https://aclanthology.org/2026.findings-acl.1622.pdf#page=7) 中不带 † 的 8 层行另报 WER 2.92%、PESQ-WB 2.27。 |
| **DualCodec**（6-cb，12.5 Hz） | 非流式 · `12.5 Hz` · `0.93 kbps`（24 kHz） | **`2.54`** / `3.11` | `0.92` | `4.11` | — | `arXiv:2505.13000` & `arXiv:2601.15621` Tab. 4 |
| **BigCodec**（单码本 80 Hz，159M） | 非流式 · `80.0 Hz` · `1.04 kbps`（16 kHz） | **`2.68`** / `3.27` | `0.93` | — | `0.84` | `arXiv:2409.05377` LibriSpeech `test-clean` |
| **NeuCodec / Distill-NeuCodec**（8D FSQ） | 非流式 · `50.0 Hz` · `0.80 kbps`（24 kHz） | **`2.04` / `2.12`**$^{\dagger}$ / — | `0.90` / `0.91` | — | — | $^{\dagger}$`arXiv:2509.09550` Tab. 2 在 **CMU-Arctic 子集**评测（Apache-2.0，仅训洁净 `Emilia-YODAS`），因测试集不同不得与 LibriSpeech 主表混排 |

Qwen 12 Hz 在本表为作者自报。若与 MOSS 进行同表比较，请用 [MOSS 表 2](https://arxiv.org/pdf/2602.10934#page=8) 的复测值 3.19，英文测试差 3.41 − 3.19 = 0.22。

## 二、Meta `T-Mimi` 神经声码器逐层异构量化权威表（`arXiv:2601.20094` Table 2 vs. Table 3）

第 22 章（[`22_streaming-serving-quant-rollback.md`](../chapters/41_streaming-serving-epd-cache-specdecode.md) §22.4、图 61、练习 `E22-08`）与 `Lab 6` 引用 [T-Mimi 论文第 4 页](https://arxiv.org/pdf/2601.20094v1#page=4)：表 2 比较 50k 步的量化方案；§4.2.2 末段给出完整训练后的全精度与混合精度 PESQ；表 3 列出时延和存储。量化效果应在同一训练阶段比较。

| `T-Mimi` 逐层 QAT 位宽配置（12 层因果 Transformer $T_{1\text{–}12}$ + 线性波形头 $L$） | 二进制体积 `MiB`（论文十进制 `MB`） | 训练阶段与来源表 | `PESQ-WB` ($\uparrow$) | `STOI` ($\uparrow$) | `SI-SDR`（dB，$\uparrow$） | 端侧实测延迟与工程判定 |
|---|---|---|---|---:|---:|---|
| **全精度基线（FP32）** | `155.6 MiB`（`163.2 MB`） | **完整训练（§4.2.2）** | **`3.21`** | — | — | 24 kHz 未量化音质天花板参考 |
| **混合精度最终选型（$T_{1\text{–}10}$ INT8 + $T_{11\text{–}12}$ FP32 + $L$ FP32）** | **`65.5 MiB`**（`68.7 MB`，`-58%`） | **完整训练（§4.2.2）** | **`3.16`** | — | — | **Samsung Galaxy S22 CPU（XNNPACK）单 `80 ms` 块仅 `4.4 ms`**，$\mathrm{RTF}_{\mathrm{hop}} = 0.055$，较卷积 Mimi `42.1 ms` 快 **`9.6×`**，`PESQ-WB` 仅损 `-0.05` |
| **混合精度同配置中间态（$T_{1\text{–}10}$ INT8 + $T_{11\text{–}12}$ FP32 + $L$ FP32）** | `65.5 MiB`（`68.7 MB`） | `50k` 步消融（Table 2） | **`2.99`** | `0.98` | `19.62` | 同为 `50k` 步下较全层 INT8（`2.74`）挽回 `+0.25 PESQ` |
| **$T_{1\text{–}9}$ INT8 + $T_{10\text{–}12}$ FP32 + $L$ FP32** | `74.6 MiB`（`78.2 MB`） | `50k` 步消融（Table 2） | **`3.04`** | `0.98` | `20.10` | 继续向输入侧释放 FP32 的边际收益递减 |
| **$T_{1\text{–}11}$ INT8 + $T_{12}$ FP32 + $L$ FP32** | `56.5 MiB`（`59.2 MB`） | `50k` 步消融（Table 2） | **`2.96`** | `0.98` | `19.87` | 释放末层 $T_{12}$ 贡献最大单步斜率（`+0.15 PESQ`、`+1.57 dB`） |
| **$T_{1\text{–}12}$ INT8 + $L$ FP32** | `48.0 MiB`（`50.3 MB`） | `50k` 步消融（Table 2） | **`2.81`** | `0.98` | `18.30` | 仅保护末级线性头 $L$ 挽回 `+0.07 PESQ` |
| **全层均匀 INT8（$T_{1\text{–}12}$ 8-bit + $L$ 8-bit）** | `38.9 MiB`（`40.8 MB`） | `50k` 步消融（Table 2） | **`2.74`** | `0.97` | `18.42` | 线性波形头量化引入明显高频粗糙感 |
| **全层均匀 INT4（$T_{1\text{–}12}$ 4-bit + $L$ 4-bit）** | `19.5 MiB`（`20.4 MB`） | `50k` 步消融（Table 2） | **`2.32`** | `0.96` | `15.82` | 同为 50k 步时，比混合精度低 0.67，比全 INT8 低 0.42 |

## 三、`vLLM-Omni`「426 s」归因与跨请求队头阻塞三套实验口径隔离表

第 22 章（[`22_streaming-serving-quant-rollback.md`](../chapters/41_streaming-serving-epd-cache-specdecode.md) §22.2、图 125a、练习 `E22-01` / `E22-05`〔底层兼容 `E14-01` / `E14-05`〕）及手册 `HB-04` §5.1 引用的以下三组流式推理数字，源自**三个彼此独立的实验机制与测试负载**，表述时必须严格分清因果归因：

| 口径编号 | 被测模型与硬件负载 | 对比基线（优化前） | 优化后实测值 | 真实物理归因机制 | 一手来源与防混用边界 |
|---|---|---|---|---|---|
| **S-1（单并发长输出非流式 vs. 异步流式分块）** | **`Qwen3-Omni`** · `1×A100` · 单并发 $C=1$ 长上下文压测（`2500 in / 900 out`） | `vLLM-Omni` **自身未开启流式分块交接的非流式基线**：**`426,078 ms`（`426.08 s`）**，`RTF = 2.08`（同负载 HuggingFace 离线基线为 `336.10 s`） | **`TTFA = 1,164 ms`（`1.164 s`，降幅 `-99.73%`）**，`RTF = 0.21`（$C=10$ 时 `RTF = 0.74`；对 HF 口径 `336.10 s → 934 ms`） | **单请求内流式微块交接（`OmniConnector`）+ 分阶段 CUDA Graph**：无需等 Thinker/Talker 把整段 900 步全部算完才吐第一包音频 | `vllm-project/vllm-omni` 官方性能基准文档；**不得**把单并发整句等待的 `426 s` 归因于 `400 ms` Prefill 阻塞 |
| **S-2（独立 TTS 模型首包加速）** | **`Qwen3-TTS`**（`arXiv:2601.15621`）· `1×H200` · 单并发 $C=1$ | HuggingFace Transformers 离线整句合成：**`15,513 ms`** | **`TTFA = 64 ms`**（首包提速 **`242.39×`**），端到端耗时 `941 ms`，`RTF = 0.16` | **异步声码分块流式输出 + 静态 CUDA Graph 消除 Python 启动开销** | `vllm-project/vllm-omni` 官方 TTS 基准；**不得**把 `Qwen3-TTS`（H200）的 `64 ms` 混贴为 `Qwen3-Omni`（A100）的解耦延迟 |
| **S-3（高并发合并部署跨请求队头阻塞消除）** | **多会话并发混合负载**（新长音频到达 + 在途实时播报会话） | 单卡合并部署：新请求 **`400 ms` 长音频 Prefill** 独占整卡，把在途会话的 **`80 ms` 实时声码帧**堵在队尾引发播放欠载断音 | **三池跨卡解耦**（`Thinker / Talker / Code2Wav`）或 **单卡 SM 空间切分**（`VoxServe 100/32 SM`）：Prefill 与 `80 ms` 声码帧物理隔离零抢占 | **跨请求计算资源隔离**：重算力 Prefill 不再抢占带宽/死线敏感的实时声码渲染队列 | 第 22 章 §22.2、图 125a 与 `VoxServe`（`arXiv:2602.00269`）；解决的是**多并发尾延迟抖动**而非单并发 `426 s` |

## 四、全仓消费文件同步核验清单

| 消费层 | 对应文件路径 | 对齐状态与锁定口径 |
|---|---|---|
| **静态评测快照** | `reports/snapshots/2026-12.json` | `X-Codec2` `pesq_wb = 2.43`；`XY-Tokenizer` `pesq_wb = 2.41, stoi = 0.91, utmos = 3.98, sim = 0.83`（备注原论文自测 `2.49`） |
| **中英主教材正文与图注** | `chapters/17_pluggable-speech-output-codecs.md`、`chapters/22_streaming-serving-quant-rollback.md`、`chapters/32_benchmarks-tracks-1-2-cases.md` 及 `chapters_en/` 同名文件 | `X-Codec 2.0 = 2.43`；`T-Mimi = 3.21 / 3.16 / 2.74 / 2.32`；图 125 图注严格拆开 `400 ms` 跨请求队头阻塞与单并发 `426,078 ms → 1,164 ms` |
| **双语实战手册** | `codes/chapters/ch00/research{,_en}/01_*.md`、`04_*.md`、`06_*.md` | `MOSS-32cb = 3.69`、`X-Codec 2.0 = 2.43`、`XY-Tokenizer = 2.41`（备注 `2.49`）、`vLLM-Omni` 三口径分离并回链本表 |
| **制图脚本与英文图翻译表** | `scripts/make_quant_part1.py`（`fig17`）、`scripts/make_quant_part2.py`（`fig61`、`fig67`）、`scripts/concept_part3.py`（`fig125`）、`scripts/figure_en_translations.json` | `fig17` 绘 `(0.80, 2.43)` 与 `(1.00, 2.41)`；`fig61c` 绘 `[3.21, 3.16, 2.74, 2.32]`；`fig125a` 顶部条使用 `"三池解耦后：Prefill 与 80 ms 声码帧零抢占！"` |
| **浏览器交互实验室** | `assets/readme/lab/lab06_quantization_vram_spatial.html` | 50k 步下，混合、全 INT8 与全 INT4 的 PESQ 分别为 2.99、2.74、2.32。FP16 仅估容量。 |

## English

- **Scope.** This ledger is the repository's single source of truth (cutoff `2026-12-25`) across all **44 chapters**, **8 handbooks (`HB-00`–`HB-07`)**, `reports/snapshots/2026-12.json`, figures (`fig16`, `fig17`, `fig61`, `fig67`, `fig125`, `fig126`), and `Lab 6`—primarily consumed by [`chapters_en/17_pluggable-speech-output-codecs.md`](../chapters_en/17_pluggable-speech-output-codecs.md) (§17.3), [`chapters_en/22_streaming-serving-quant-rollback.md`](../chapters_en/22_streaming-serving-quant-rollback.md) (§22.2, §22.4, `E22-01`/`E22-05`/`E22-08`), and [`chapters_en/32_benchmarks-tracks-1-2-cases.md`](../chapters_en/32_benchmarks-tracks-1-2-cases.md) (Fig. 67d). Keep uniform benchmarks separate from paper-specific subsets.
- **Mimi on LibriSpeech `test-clean`.** [Qwen3-TTS Table 4](https://arxiv.org/html/2601.15621v1) gives 16-codebook PESQ-WB 2.88. The eight-codebook Mini row in [Llasa Table 1](https://arxiv.org/html/2502.04128v1) gives WB/NB 2.25/2.80, STOI 0.91, UTMOS 3.56, SIM 0.73 and HuBERT-Large WER 2.96%. Figures 16, 17 and 67(d) use the [SAC Table 1 retest](https://aclanthology.org/2026.acl-long.138.pdf#page=6) of native 24 kHz Mimi on 16 kHz recordings. It gives WB/NB 2.26/2.80, STOI 0.91, UTMOS 3.63, WavLM SIM 0.74 and HuBERT WER 3.24%. The legacy snapshot (preserved in `alternate_retests[0]`) matches [FlowTokenizer Table 8](https://aclanthology.org/2026.findings-acl.1622.pdf#page=13), which omits the split and NB. Its [LibriSpeech Table 2](https://aclanthology.org/2026.findings-acl.1622.pdf#page=7) separately reports 2.92% WER and 2.27 WB in the unmarked eight-codebook Mimi row.
- **Other codec anchors.** [Moshi](https://arxiv.org/html/2410.00037v1) reports ViSQOL, MOSNet and MUSHRA. Other PESQ-WB anchors include X-Codec 2.0 (2.43), XY-Tokenizer (2.41), DualCodec 6-cb (2.54) and MOSS 32-cb (3.69). Compare Qwen-12Hz (3.19) with MOSS under the [MOSS retest](https://arxiv.org/pdf/2602.10934#page=8), keeping Qwen’s own 3.21 separate. NeuCodec (2.04/2.12) uses CMU-Arctic.
- **Meta `T-Mimi` quantization (`arXiv:2601.20094`):** Distinguish full-training scores in §4.2.2—FP32 `3.21` (`155.6 MiB`) and mixed $T_{1\text{–}10}$ INT8 + $T_{11\text{–}12}, L$ FP32 `3.16` (`65.5 MiB`, `4.4 ms` per `80 ms` chunk on Galaxy S22 CPU)—from `50k`-step Table 2 ablations (`2.99` mixed, `2.74` uniform INT8, `2.32` uniform INT4). Table 3 lists latency and storage. Lab 6 compares quality at 50k steps and uses FP16 for capacity estimates only.
- **`vLLM-Omni` serving regimes (three distinct mechanisms):** S-1 (`Qwen3-Omni`, `1×A100`, $C=1$, `2500 in / 900 out`) cuts non-streaming `426,078 ms` to streaming `TTFA = 1,164 ms` (`RTF = 0.21`) via chunk handoff and CUDA Graphs. S-2 (`Qwen3-TTS`, `1×H200`, $C=1$) drops offline `15,513 ms` to `TTFA = 64 ms`. S-3 (multi-session) uses three-pool disaggregation or `VoxServe` SM partitioning to isolate `400 ms` Prefill from `80 ms` vocoder deadlines—do not attribute S-1's `426 s` wait to S-3's `400 ms` head-of-line blocking.
