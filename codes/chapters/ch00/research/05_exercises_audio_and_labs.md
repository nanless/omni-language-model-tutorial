# 手册 05 · 零 GPU 实操总指南：14 套微玩具、338 道练习、Audio Pack v2、17 枚交互工具与 4 座实战营（HB-05）

🌐 **简体中文** ｜ [English](../research_en/05_exercises_audio_and_labs.md)

> **初学者四问导读卡**
>
> - **什么时候看这篇**：手头只有普通笔记本（无 GPU），想马上动手听出声学崩塌、验证正文公式、完成学生填空实验、跑通 4 座实战营或在浏览器交互实验时看这篇。
> - **看完能解决什么**：学会用统一命令 `scripts/omni_lab.py`（`doctor / toy / check / workshop / run / audio / labs`）一键调起 14 套单文件微玩具、338 道纯 NumPy 练习、Audio Pack v2（37 段）、18 套 112 段对照 WAV、17 枚离线交互工具（6 个综合实验室 + 11 枚分章微仿真器）与 `workshops/01..04/` 真实实战营。
> - **10 分钟最小跑通路径**：先执行 `.venv/bin/python scripts/omni_lab.py doctor` 完成 10 秒体检，再运行 `omni_lab.py toy 02` 亲耳听出 RVQ 金属电音，接着双击打开 [Lab 1](../../../../assets/readme/lab/lab01_mel_rvq_codec.html) 或运行 `omni_lab.py workshop smoke`。
> - **什么情况可以先跳过**：如果你正在跑云端多卡微调或生产 Serving，可先跳过 §6 的维护者契约与 CI 门禁，等需要查某道具体练习号、跑某套微玩具或试听某章反例时再回查。

> **手册定位（信息截止日期：2026-12-25）**。本手册是全书零 GPU 动手生态总入口：覆盖 **14 套单文件可听崩塌微玩具**（[`codes/toys/`](../../../toys/README.md)）、**338 道正文练习与 36 个纯 NumPy 内核**（23 套入口）、**Audio Pack v2（[`assets/audio/v2/`](../../../../assets/audio/v2/README.md)，37 段 16 kHz 资产）+ 既有 18 段真实母源 / 9 段 LibriVox 切片 / 18 套 112 段对照 WAV**、**17 枚离线交互浏览器工具（6 个综合实验室 + 11 枚分章微仿真器）**，以及 **4 座零 GPU 兼容实战营**（[`workshops/01..04/`](../../../../workshops/README.md)）。
>
> **证据徽章**：本页按 [`README.md`](README.md) 标注 **`[A-一手源码核验]`** 与 **`[C-隔离环境复现配方]`**；全部路径、命令、题号与音频清单均直接核验自本仓库当前代码树。

---

<a name="sec-1"></a>

## 1. 学习者起步：30 分钟实操路线与统一 CLI 速查卡（`[A-一手源码核验]`）

本教材在 Layer 1 严格执行“**零 GPU、零网络、纯 NumPy 确定性**”承诺：读者只需在任意 macOS、Linux 或 Windows 笔记本上安装根目录 [`requirements.txt`](../../../../requirements.txt) 锁定的基础包，即可离线跑通全部 **14 套微玩具**、**338 道练习**、**4 座实战营 `cpu-offline` 闭环**、盲听 **Audio Pack v2 + 112 段受控 WAV**，并在浏览器双击体验 **17 枚离线交互工具**。

<a name="sec-1-1"></a>

### 1.1 只有 30 分钟？初学者四步起步路线

1. **第 0～5 分钟（10 秒体检 + 首套微玩具）**：执行 `.venv/bin/python scripts/omni_lab.py doctor` 检查环境与母源音频，再跑 `.venv/bin/python scripts/omni_lab.py toy 02` 亲耳对比 RVQ `Q=1` 金属电音与 `Q=4` 清晰人声。
2. **第 5～15 分钟（免安装双实验室）**：浏览器双击打开 [Lab 1](../../../../assets/readme/lab/lab01_mel_rvq_codec.html) 拖动 `Q=1→8` 并勾选“普通话四声反例”；再打开 [Lab 4](../../../../assets/readme/lab/lab04_duplex_latency_bargein.html) 勾选“咖啡馆噪声回馈词”。
3. **第 15～25 分钟（学生填坑 + 单题 `--trace`）**：执行 `omni_lab.py toy 06 --student` 定位 `stubs.py` 填空题，补全后跑 `omni_lab.py check E06-02` 与 `omni_lab.py run E11-01 --trace`。
4. **第 25～30 分钟（端到端实战营冒烟）**：执行 `.venv/bin/python scripts/omni_lab.py workshop smoke` 在 5 秒内验通 `workshops/01..04/` 全套 20 项工程冒烟测试。

<a name="sec-1-2"></a>

### 1.2 统一零 GPU 运行器 CLI 速查卡（`omni-lab`）

日常学习与实操统一主推语义入口 **`.venv/bin/python scripts/omni_lab.py`**（执行 `pip install -e . --no-deps` 后可简写为 `omni-lab`）。它由 `scripts/book_manifest.json` 驱动，支持 8 个核心子命令：

```bash
# 0. 在仓库根目录创建并激活零 GPU 主环境
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# 1. 四大高阶实操子命令（环境体检 / 14 套微玩具 / 学生填空校验 / 4 座实战营）
.venv/bin/python scripts/omni_lab.py doctor                       # 10 秒核查 Python/NumPy、播放器、母源 WAV 与 14 套微玩具
.venv/bin/python scripts/omni_lab.py toy list                     # 列出 14 套可听崩塌微玩具（toy 02 / toy 02 --in my.wav / --student）
.venv/bin/python scripts/omni_lab.py check --progress             # 查看全书学生 TODO 填空进度（或 check E06-02 / check ch03）
.venv/bin/python scripts/omni_lab.py workshop list                # 列出 4 座实战营（workshop smoke / workshop run 01）

# 2. 章节练习、盲听导览与 17 枚交互工具路由
.venv/bin/python scripts/omni_lab.py list                         # 列出全书 26 篇与底层兼容包映射（labs 列出 17 枚浏览器工具）
.venv/bin/python scripts/omni_lab.py run E04-01 --trace           # 按现行题号运行单题并打印分步追踪（或 run ch04 --list）
.venv/bin/python scripts/omni_lab.py audio ch09 --lang zh         # 查看第 9 章全双工盲听导览（支持 --check / all）
```

| 子命令 / 标志 | 作用与参数写法 | 典型用法 |
| :--- | :--- | :--- |
| **`omni_lab.py doctor`** | 10 秒体检 Python、NumPy、系统音频播放器、真实母源 WAV 与 14 套微玩具就绪状态（支持 `--json`） | `omni_lab.py doctor` |
| **`omni_lab.py toy <target>`** | 运行 `codes/toys/` 14 套单文件微玩具：`list \| all \| 01..14`，支持 `--in WAV` 传入本人录音、`--out DIR`、`--student` | `omni_lab.py toy 02 --in voice.wav` |
| **`omni_lab.py check [<target>]`** | 校验 `codes/chapters/<pkg>/student/stubs.py` 填空实现；支持单题 `E??-??`、整章 `chXX`、`all` 与 `--progress` | `omni_lab.py check --progress` |
| **`omni_lab.py workshop [cmd]`** | 列出、冒烟测试或运行顶层 `workshops/01..04/` 真实实战营：`list \| smoke \| run <01..04>` | `omni_lab.py workshop smoke` |
| **`omni_lab.py run <target>`** | 按现行章号（`ch00..ch20`、`appendix_a..c`）、题号（`E??-??`）或排障卡（`C01..C08`）运行（支持 `--list`/`--tier`/`--trace`/`--json`/`--mode student`/`--param KEY=VAL`） | `omni_lab.py run E11-01 --trace` |
| **`omni_lab.py audio <chID>`** | 运行指定章节音频盲听导览或零写入校验（支持 `--lang zh\|en` / `--check` / `--list-only` / `all`） | `omni_lab.py audio ch09 --lang zh` |
| **`omni_lab.py list` / `labs`** | 列出全书 26 篇章节映射或全部 17 枚离线交互工具本地访问 URL | `omni_lab.py labs` |

<a name="sec-1-3"></a>

### 1.3 14 套 Karpathy 式“单文件 ≤ 120 行、可听出崩塌”微玩具（`codes/toys/`）

[`codes/toys/`](../../../toys/README.md) 收录 **14 套纯标准库 + NumPy、单文件 ≤ 120 行**的可听崩塌实验，即使单独复制到仓库外也能运行。同组输出 A/B WAV 严格共享 `-18 dBFS` 增益与 15 ms 淡入淡出，并支持 `--in <wav>` 传入你自己的录音，或传 `--student` 直连对应章节 `stubs.py` 学生填空题：

| 编号 | 单文件脚本（`codes/toys/`） | 关联章节 | 可听崩塌 A/B 对照机制 | `--student` 对应题目 |
| :-: | :--- | :---: | :--- | :---: |
| `01` | `toy01_aliasing_stft.py` | 第 0 章 | 混叠怪音 + STFT 4 ms vs 128 ms 测不准拖尾 | `E00-04` |
| `02` | `toy02_rvq_metal.py` | 第 3 章 | RVQ Q=1 金属电音 vs Q=4 清晰 + 160 ms 硬切喀哒声 | `E03-08` |
| `03` | `toy03_tonal_collapse.py` | 第 3 章 | 语义粗量化压平普通话四声 $f_0$ | `E03-03` |
| `04` | `toy04_ctc_collapse.py` | 第 4 章 | CTC 贪心塌缩 vs 前向 DP 边际和 + 静音复读幻觉 | `E04-02` |
| `05` | `toy05_cfg_overshoot.py` | 第 5/8 章 | OT-CFM CFG w=1 发闷 vs w=3 甜点 vs w=8 过冲削波 | `E08-05` |
| `06` | `toy06_delay_desync.py` | 第 6 章 | 多流 Delay Pattern 错位重影 vs 正确阶梯延迟 | `E06-02` |
| `07` | `toy07_duplex_collision.py` | 第 9 章 | 双声道全双工：回馈词误停 + 回声自打断 vs AEC 干净抢话 | `E09-06` |
| `08` | `toy08_data_collapse.py` | 第 11 章 | 8 代递归合成数据模型塌缩 vs 50% 真实人声稳定基线 | `E11-06` |
| `09` | `toy09_grpo_chanting.py` | 第 13 章 | GRPO 唯 WER 刷分机械念经 vs 韵律 + KL 护栏 | `E13-01` |
| `10` | `toy10_int4_vocoder_buzz.py` | 第 14 章 | 声码器末层 INT4 高频金属蜂鸣 vs 混合精度保擦音 | `E14-07` |
| `11` | `toy11_spatial_comb_se.py` | 第 18 章 | 过度降噪空洞失真 + 2 ms 双麦梳状滤波金属腔 | `E18-12` |
| `12` | `toy12_watermark_wash.py` | 第 16/19 章 | 扩频波形水印过 RVQ 洗白 vs 潜空间存活 + 120 ms 音画失步 | `E16-02` |
| `13` | `toy13_sarcasm_audio_blind.py` | 第 7 章 | 副语言反讽 vs Audio-Blind 纯文本失明（实时 $f_0$/停顿/气声反转） | `E07-01` |
| `14` | `toy14_eval_trap_norm_simr.py` | 第 15 章 | 评测三大陷阱：单边归一化幽灵 WER / 静音复读 >100% / `SIM-r` 染色反转 | `E15-01` |

> **独立系统设计大题（12 题）**：除下方 §2 的 338 道分章练习外，独立习题册另配 12 道跨章综合系统设计大题（不占 `E??-??` CLI 编号），聚焦架构权衡、全双工延迟预算与容量核算：[CAP-03](../../../../exercises/ex03_neural-codecs-tokenizers.md#cap-03)、[CAP-04](../../../../exercises/ex04_asr-translation-speaker.md#cap-04)、[CAP-05](../../../../exercises/ex05_tts-speech-generation.md#cap-05)、[CAP-06](../../../../exercises/ex06_multistream-omni-architectures.md#cap-06)、[CAP-07](../../../../exercises/ex07_audio-understanding-reasoning.md#cap-07)、[CAP-09](../../../../exercises/ex09_full-duplex-dialogue.md#cap-09)、[CAP-10](../../../../exercises/ex10_voice-agent-engineering.md#cap-10)、[CAP-11](../../../../exercises/ex11_data-engineering-and-multimodal-pretraining.md#cap-11)、[CAP-13](../../../../exercises/ex13_audio-reinforcement-learning.md#cap-13)、[CAP-14](../../../../exercises/ex14_streaming-serving-edge.md#cap-14)、[CAP-15](../../../../exercises/ex15_evaluation-benchmarks-selection.md#cap-15) 与 [CAP-19](../../../../exercises/ex19_embodied-av-avatars-gui-agents.md#cap-19)。

<a name="sec-1-4"></a>

### 1.4 顶层 4 座零 GPU 兼容真实实战营（`workshops/01..04/`）

[`workshops/`](../../../../workshops/README.md) 提供 4 座可导入、可单测、支持纯 CPU 离线闭环（`--mode cpu-offline`）的端到端工程代码库，总控文档见 **[HB-07](07_capstone_voice_agent_and_omni_sft.md#sec-1)**：

| 实战营目录 | 核心工程闭环 | 纯 CPU 验通入口 |
| :--- | :--- | :--- |
| [`workshops/01_voice_agent_duplex/`](../../../../workshops/README.md) | 亚 400 ms 全双工双处理器拓扑（上游 `BargeInFenceProcessor` + 下游 `AssistantTurnAssembler`）、回环 MCP 与双声道 ERLE 取证 | `omni_lab.py workshop run 01` |
| [`workshops/02_codec_eval_and_redlines/`](../../../../workshops/README.md) | 真实 WAV 四声 $f_0$ / 擦音 / SI-SDR 探针、锁定双语 MER 与文件驱动四红线 + 第五合规门禁 CI | `omni_lab.py workshop run 02` |
| [`workshops/03_omni_sft_data_and_lora/`](../../../../workshops/README.md) | PCM16 削波/MinHash LSH 清洗、0% vs 50% 文本回放 CPU 反向传播对照与 Talker 分片回拼 | `omni_lab.py workshop run 03` |
| [`workshops/04_streaming_edge_and_safety/`](../../../../workshops/README.md) | 帧移 `RTF_hop` / FP8 显存账本、RVQ 水印洗白、PartialSpoof/McAdams 隐私与车间语音急停净空 | `omni_lab.py workshop run 04` |

> **底层模块兼容直连与难度/认识论徽章**：调试单文件时仍可直接 `.venv/bin/python -m codes.chapters.<code_pkg>.*`（例如 `codes.chapters.ch00.quickstart_demo`）。`--list` 标明四档难度（`T1 热身` / `T2 推导` / `T3 实验` / `T4 系统`）与三层认识论（`精确算法` / `机理仿真` / `现象学模型`）。

---

<a name="sec-2"></a>

## 2. 全书 26 篇主文档 338 道零 GPU 练习与 36 个纯 NumPy 内核映射表（`[A-一手源码核验]`）

下表按**现行 26 章正文题号**计数，并同时标注底层兼容代码包路径（`scripts/book_manifest.json` 的 `code_pkg`；推荐直接用 `.venv/bin/python scripts/omni_lab.py run <正文题号>` 避免记忆目录偏移）。第 11 章有 8 道正文题，另有 4 个仅供命令行运行的扩展 `E11-09`～`E11-12`（位于兼容包 `ch09`）。附录 B（第 22 篇）已将正文 12 题（`--exercise E22-01..E22-12`）与 8 张值班排障卡（`--triage-card C01..C08`）独立分轨，均支持单独运行。

复现附录 B 正文回滚题 `E22-09` 时，运行 `.venv/bin/python scripts/omni_lab.py run E22-09`，或直连 `.venv/bin/python -m codes.chapters.appendix_b.verify_appendix_b --exercise E22-09`。对应值班排障卡则运行 `--triage-card C05` 或 `scripts/omni_lab.py run C05`。附录 C（第 23 篇）的 `E23-01`～`E23-06` 对应主键 `23.1`～`23.6`。在仓库根目录运行 `.venv/bin/python scripts/check_exercise_catalog.py` 核对双语映射。

全套套件共包含 **1 个基础练习脚本 + 19 个章级实验脚本 + 3 个附录验证器**（合计 **23 套**），底层共享 **36 个唯一实现的纯 NumPy 算法核**（跨章仅引用不重复复制，其中对应第 15～20 章的兼容包 `ch14`–`ch19` 6 个门面模块拆分为 20 个 `<= 570` 行聚焦子模块）。

<a name="sec-2-1"></a>

### 2.1 导读、数学预备与底层核心架构（第 0～3 章，共 56 题）

| 章节文件与主题 | 练习编号与题数 | 零 GPU 运行命令（`-m` 模块路径） | 底层纯 NumPy 算法核（`codes/chapters/...`） | 核心数值与机制验证要点 |
| :--- | :---: | :--- | :--- | :--- |
| [`00a_quickstart.md`](../../../../chapters/00a_quickstart.md)<br>15 分钟入门前哨 | 演示脚本 | `codes.chapters.ch00.quickstart_demo` | 复用 `ch00/core/math_foundations.py` | 4 步串联波形→Mel→RVQ→V2V 延迟直觉（全景见 [`fig165`](../../../../figures/fig165_concept_quickstart_lab_pipeline.png)） |
| [`00_math-foundations.md`](../../../../chapters/00_math-foundations.md)<br>第 0 章 · 数学与深度学习预备 | `E00-01`～`E00-08`<br>**8 题** | `codes.chapters.ch00.chapter00_exercises` | `ch00/core/math_foundations.py` | PCM SQNR, softmax, KL, STFT/WOLA, Log-Mel, DAC, Mimi, RoPE |
| [`01_problem-definition.md`](../../../../chapters/01_problem-definition.md)<br>第 1 章 · 问题定义与六大范式 | `E01-01`～`E01-12`<br>**12 题** | `codes.chapters.ch01.chapter01_experiments` | `ch01/core/rate_mismatch.py` | 采样率→token 速率阶梯、$O(T^2)$ 算力膨胀、六范式预算与语音税剖析 |
| [`02_acoustic-frontends-ssl.md`](../../../../chapters/02_acoustic-frontends-ssl.md)<br>第 2 章 · 听觉前端、SSL 与投影 | `E02-01`～`E02-16`<br>**16 题** | `codes.chapters.ch02.chapter02_experiments` | `ch02/core/stft_mel.py`<br>`ch02/core/receptive_field.py`<br>`ch02/core/ssl_kmeans_projector.py` | COLA 完美重建、HTK vs Slaney Mel、因果卷积感受野、k-means 离散单元与 5 类投影器 |
| [`03_neural-codecs-tokenizers.md`](../../../../chapters/03_neural-codecs-tokenizers.md)<br>第 3 章 · 神经编解码器与声码器 | `E03-01`～`E03-20`<br>**20 题** | `codes.chapters.ch03.chapter03_experiments` | `ch03/core/vq_rvq_fsq.py`<br>`ch03/core/vocoder_gan_flow.py`<br>`ch03/core/tonal_pitch_collapse.py` | STE 有限差分梯度、EMA 死码复活、RVQ 残差衰减、**`E03-09` FSQ 满利用率与 NeuCodec 8D `[4]*8`（800 bps @ 50 Hz，`2509.09550`）**、声调基频坍塌、棋盘格伪影与 OLA 消爆音 |

<a name="sec-2-2"></a>

### 2.2 核心任务体系（第 4～8 章，共 88 题）

| 章节文件与主题 | 练习编号与题数 | 零 GPU 运行命令（`-m` 模块路径） | 底层纯 NumPy 算法核（`codes/chapters/...`） | 核心数值与机制验证要点 |
| :--- | :---: | :--- | :--- | :--- |
| [`04_asr-translation-speaker.md`](../../../../chapters/04_asr-translation-speaker.md)<br>第 4 章 · ASR、同传与说话人 | `E04-01`～`E04-20`<br>**20 题** | `codes.chapters.ch05.chapter05_experiments` | `ch05/core/ctc_rnnt_beam.py`<br>`ch05/core/s2st_waitk_diarize.py`<br>`ch05/core/codeswitch_lal.py` | 对数域 CTC/RNN-T 前后向梯度、前缀束搜索反例、LCP 去闪烁稳定器、语码转换 LAL、Wait-$k$ LAAL 与 DER/cpWER |
| [`05_tts-speech-generation.md`](../../../../chapters/05_tts-speech-generation.md)<br>第 5 章 · 语音合成与对话发声 | `E05-01`～`E05-18`<br>**18 题** | `codes.chapters.ch06.chapter06_experiments` | `ch06/core/tts_align_prosody.py`<br>`ch06/core/tts_flow_g2p.py` | AR 重复/跳词熵警报、单调时长展开、块感知流匹配、前 TTS 清洗、G2P 与无切分 CTC-GOP |
| [`06_multistream-omni-architectures.md`](../../../../chapters/06_multistream-omni-architectures.md)<br>第 6 章 · 多流自回归与全模态主干 | `E06-01`～`E06-18`<br>**18 题** | `codes.chapters.ch04.chapter04_experiments` | `ch04/core/delay_pattern.py`<br>`ch04/core/rope_tmrope.py`<br>`ch04/core/attention_kv_cache.py` | 5 种多流调度打包/解包与因果锥核验、3D TMRoPE 40 ms 时钟、增量 GQA KV 缓存等价性 |
| [`07_audio-understanding-reasoning.md`](../../../../chapters/07_audio-understanding-reasoning.md)<br>第 7 章 · 理解、情感、推理与可解释性 | `E07-01`～`E07-16`<br>**16 题** | `codes.chapters.ch07.chapter07_experiments` | `ch07/core/clap_infonce_ser.py`<br>`ch07/core/interp_probing_patching.py` | 对称 InfoNCE 梯度、声学韵律 SER 分类、倒置扩展模拟、逐层探针、因果激活修补与稀疏自编码器 |
| [`08_music-sfx-av-generation.md`](../../../../chapters/08_music-sfx-av-generation.md)<br>第 8 章 · 音乐、音效、原生 AV 与分离 | `E08-01`～`E08-16`<br>**16 题** | `codes.chapters.ch08.chapter08_experiments` | `ch08/core/flow_matching_dit.py`<br>`ch08/core/av_sync_sam_audio.py` | OT-CFM 直线度 vs VP-SDE 曲率、双条件 CFG 过冲、音视频互相关偏置估计与 SAM Audio 双轨分离 |

<a name="sec-2-3"></a>

### 2.3 全双工智能体、数据预训练、微调偏好、在线强化学习、部署、评测与安全（第 9～16 章，共 110 题）

| 章节文件与主题 | 练习编号与题数 | 零 GPU 运行命令（`-m` 模块路径） | 底层纯 NumPy 算法核（`codes/chapters/...`） | 核心数值与机制验证要点 |
| :--- | :---: | :--- | :--- | :--- |
| [`09_full-duplex-dialogue.md`](../../../../chapters/09_full-duplex-dialogue.md)<br>第 9 章 · 全双工对话与自然打断 | `E09-01`～`E09-18`<br>**18 题** | `codes.chapters.ch11.chapter11_experiments` | `ch11/core/duplex_state_machine.py`<br>`ch11/core/vad_eot_hangover.py` | 五态机全双工轨迹、回馈词与真打断判别、VAD 拖尾 ROC 曲线、440 Hz Prefill 锚定防抢话 |
| [`10_voice-agent-engineering.md`](../../../../chapters/10_voice-agent-engineering.md)<br>第 10 章 · Voice Agent 工程与经济学 | `E10-01`～`E10-18`<br>**18 题** | `codes.chapters.ch12.chapter12_experiments` | `ch12/core/latency_simulator.py`<br>`ch12/core/turn_rollback_memory.py` | 蒙特卡洛 5 级 $p95/p99$ 尾延迟、打断毫秒截断防幻影上下文、代际围栏、$O(K^2)$ 缓存失效计费与盈亏平衡 |
| [`11_data-engineering-and-multimodal-pretraining.md`](../../../../chapters/11_data-engineering-and-multimodal-pretraining.md)<br>第 11 章 · 音频数据工程与全模态预训练 | **`E11-01`～`E11-08`**<br>**8 题**（含 3 工作例题） | `codes.chapters.ch09.chapter09_experiments` | `ch09/core/data_pretraining.py` | SALAD 缩放律与前向 KL、10 片段 Emilia `S1–S6` 清洗漏斗、4-gram MinHash LSH、六源四层许可防污、Synchformer 5 时延对齐、Gen 0→10 递归塌缩、四模态损失重加权与 ARIA/WebDataset 吞吐（支持全套统一 CLI） |
| [`12_multimodal-sft-and-preference.md`](../../../../chapters/12_multimodal-sft-and-preference.md)<br>第 12 章 · 多模态微调、防遗忘与离线偏好 | `E12-01`～`E12-10`<br>**10 题** | `codes.chapters.ch10.chapter10_experiments` | `ch10/core/data_curriculum_mixer.py`、`grpo_dpo_diffro_toy.py` | 温度混合课程、文本回放帕累托防遗忘、子模覆盖、掩码打包及 DPO / SimPO / KTO 闭式梯度对拍（兼容旧 `E10-01..10`） |
| [`13_audio-reinforcement-learning.md`](../../../../chapters/13_audio-reinforcement-learning.md)<br>第 13 章 · 在线音频强化学习与全双工对齐 | `E13-01`～`E13-08`<br>**8 题** | `codes.chapters.ch10.chapter10_experiments` | `ch10/core/grpo_dpo_diffro_toy.py` | GRPO 零方差坍塌、WER 奖励投机、GSPO 序列级路由稳态、DiffRO 直通温度、MGRD、三元混合奖励、DuplexPO 关键窗与 ZeRO-2/3 显存核算（兼容旧 `E10-11..18`） |
| [`14_streaming-serving-edge.md`](../../../../chapters/14_streaming-serving-edge.md)<br>第 14 章 · 流式推理、蒸馏与端侧 | `E14-01`～`E14-18`<br>**18 题** | `codes.chapters.ch13.chapter13_experiments` | `ch13/core/kv_cache_vram.py`<br>`ch13/core/hetero_quantization.py`<br>`ch13/core/consistency_pruning_toy.py` | 多流 KV 显存与 Roofline 带宽模型、按帧移归一化 RTF、三子系统异构量化 SQNR 与少步 MeanFlow/动态剪枝 |
| [`15_evaluation-benchmarks-selection.md`](../../../../chapters/15_evaluation-benchmarks-selection.md)<br>第 15 章 · 数据集、榜单与选型验收 | `E15-01`～`E15-16`<br>**16 题** | `codes.chapters.ch14.chapter14_experiments` | `ch14/core/wer_normalizer_traps.py` | 编辑距离与插入幻觉 >100% WER、归一化器 4 pp 幻影漂移、cpWER 最小置换、裁判偏置与硬约束选型 |
| [`16_safety-watermarking-privacy.md`](../../../../chapters/16_safety-watermarking-privacy.md)<br>第 16 章 · 安全、伪造定位、水印与合规 | `E16-01`～`E16-14`<br>**14 题** | `codes.chapters.ch17.chapter17_experiments` | `ch17/core/{adversarial_pgd, spoof_tdcf_hysteresis, latent_watermarks, privacy_fingerprint}.py` | 样本级/潜空间水印抗 RVQ 重编码、PartialSpoof 帧级定位、min-tDCF/EER、McAdams 匿名与 `SB 942 / AB 853` 合规审计 |

<a name="sec-2-4"></a>

### 2.4 前沿专题与附录（第 17～23 章，共 84 题）

| 章节文件与主题 | 练习编号与题数 | 零 GPU 运行命令（`-m` 模块路径） | 底层纯 NumPy 算法核（`codes/chapters/...`） | 核心数值与机制验证要点 |
| :--- | :---: | :--- | :--- | :--- |
| [`17_continuous-and-diffusion-audio-lm.md`](../../../../chapters/17_continuous-and-diffusion-audio-lm.md)<br>第 17 章 · 连续潜空间与离散扩散 LM | `E17-01`～`E17-14`<br>**14 题** | `codes.chapters.ch16.chapter16_experiments` | `ch16/core/discrete_diffusion_toy.py` | $\sigma$-VAE 防连续漂移、吸收掩码前向转移、连续时间 ELBO 权重、置信度并行解掩与 VRPO 反向方差缩减 |
| [`18_spatial-array-enhancement-bridge.md`](../../../../chapters/18_spatial-array-enhancement-bridge.md)<br>第 18 章 · 空间音频与阵列前端衔接 | `E18-01`～`E18-14`<br>**14 题** | `codes.chapters.ch15.chapter15_experiments` | `ch15/core/spatial_foa_bridge.py` | AmbiX FOA 主动声强 DOA 与扩散度、单声道 RVQ 空间坍缩、OPD 伪影观测叠加与助听器 <5 ms 梳状墙 |
| [`19_embodied-av-avatars-gui-agents.md`](../../../../chapters/19_embodied-av-avatars-gui-agents.md)<br>第 19 章 · 数字人、GUI 与 Audio-VLA | `E19-01`～`E19-12`<br>**12 题** | `codes.chapters.ch18.chapter18_experiments` | `ch18/core/{multiclock_sync, avatar_rendering, gui_and_audiovla}.py` | 24 kHz 音频主时钟 × 25–30 fps 动作 × 10 Hz 机器人同步、EBU R37 `[-60,+40] ms` / ITU-R BT.1359-1 口型窗与 VoiceGuard 停止时延。原型 20 次试验从口令结束至最后一次关节运动的中位数为 210 ms。E19-10 假设的 65 ms 仅计到开始制动 |
| [`20_clinical-neuro-and-scientific-acoustics.md`](../../../../chapters/20_clinical-neuro-and-scientific-acoustics.md)<br>第 20 章 · 临床、神经与生物工业声学 | `E20-01`～`E20-11`<br>**11 题** | `codes.chapters.ch19.chapter19_experiments` | `ch19/core/tonal_clinical_bio_toy.py` | 口吃误截、临床混杂因素偏移、80 ms ECoG 解码与轴承 BPFO 故障频谱 |
| [`21_appendix-symbols-math.md`](../../../../chapters/21_appendix-symbols-math.md)<br>附录 A（查阅型）· 全局符号与数值陷阱 | `E21-01`～`E21-15`<br>**15 张核对卡** | `codes.chapters.appendix_a.verify_appendix_a` | `appendix_a/core/numerical_traps.py` | 15 项跨仓真实数值陷阱复现：Softmax 溢出、Log-Mel 欠流、HTK/Slaney 混用、偶数 FSQ 预平移、`(B,Q,T)` 转置、帧移 RTF、CTC 空白折叠与归一化虚降 WER |
| [`22_appendix-guide.md`](../../../../chapters/22_appendix-guide.md)<br>附录 B（查阅型）· 排障树与值班诊断 | `E22-01`～`E22-12`<br>**12 张排障卡** | `codes.chapters.appendix_b.verify_appendix_b` | `appendix_b/core/cascade_triage.py` | 六级 Voice Agent 故障归因树（L1–L6 上游物理优先）、端到端系统验收打分与瓶颈根因定量定位 |
| [`23_appendix-advanced-math.md`](../../../../chapters/23_appendix-advanced-math.md)<br>附录 C（证明型）· 关卡 3 进阶数学工具箱 | `E23-01`～`E23-06`<br>**6 题** | `codes.chapters.appendix_c.verify_gate3` | `appendix_c/verify_gate3.py`（含缩放平方 `expm` 与 PSD 安全 Bures FAD） | DPO 配分函数消去、CTMC 反幂等半群、InfoNCE 下界与秩亏 PSD FAD、FOA $\mathrm{SO}(3)$ Wigner-D、Kingman G/G/1 与满 $2^B$ 电平 KKT 位宽分配 |

---

<a name="sec-3"></a>

## 3. 全书 18 套真实母源确定性对照音频（112 段 WAV）与 `--guide` 盲听导览（`[A-一手源码核验]`）

18 套清单共列出 112 段受控对照 WAV（正文第 1 章与第 15 章未设独立套件）。生成器统一采用**真实母源 + 确定性 DSP 机制变换**架构：其中 **108 段**以 `assets/audio/real_voice/downloaded/` 下 18 段真实录音与 CWRU 轴承振动信号为输入基底，经可复现的量化、重采样、多流错位、噪声混音、丢包或声场渲染输出受控 A/B 对照；另含 **4 段纯物理机制演示 WAV**（第 0 章 2 段 400–3600 Hz Nyquist 混叠扫频与第 20 章 2 段纯物理合成干咳/哮鸣呼吸音）。请以较低且固定的播放音量做对比，无法试听时参照信号说明。

下表列出全部 **18 套 / 112 段 WAV** 的**现行正文归属**、底层兼容目录、脚本路径与核心听觉对照；全部 **18/18** 套生成器均同时支持零写入 **`--check`** 只读校验与 **`--guide`** 三步盲听导览卡片（亦可通过 `.venv/bin/python scripts/omni_lab.py audio <现行章ID>` 自动路由）：

| 现行正文归属（兼容音频目录） | 音频数量 | 生成与校验脚本路径（均支持 `--check` 与 `--guide`） | 核心听觉对照机制与典型文件名 |
| :--- | :---: | :--- | :--- |
| **第 0 章**（`ch00/audio/`） | **4** | `ch00/examples/generate_ch00_audio.py`（`--check` / `--guide`） | 16 kHz 干净物理扫频 vs 4 kHz 混叠折返；真实中文女声（`zh_female_clean.wav`）16-bit vs 4-bit 均匀 PCM 量化噪声 |
| **第 2 章**（`ch02/audio/`） | **6** | `ch02/examples/generate_ch02_audio.py`（`--check` / `--guide`） | 真实中文女声干声基准（`zh_female_clean.wav`）、STFT COLA 精确重建、40-bin vs 8-bin Mel 逆重建、50 Hz vs 12.5 Hz 步幅压缩 |
| **第 3 章**（`ch03/audio/`） | **8** | `ch03/examples/generate_ch03_audio.py`（`--check` / `--guide`） | 真实英文女声参考（`en_female_clean.wav`）vs RVQ `Q=1/2/4`（50～200 bps，重建结合参考相位与不同强度相位扰动）、FSQ 3 级 vs 8 级网格、硬切块爆音 vs OLA 平滑拼接 |
| **第 6 章**（兼容目录 `ch04/audio/`） | **2** | `ch04/examples/generate_ch04_audio.py`（`--check` / `--guide`） | **真实双语者多流对齐对照**（`zh_female_clean.wav` + `zh_male_clean.wav`）：`ch04_multistream_aligned.wav`（`q=1` 与 `q=2..8` 0 ms 融合）vs `ch04_multistream_misaligned.wav`（`+80 ms` 即 1 Mimi 帧错位诱发双回声金属涂抹） |
| **第 4 章**（兼容目录 `ch05/audio/`） | **6** | `ch05/examples/generate_ch05_audio.py`（`--check` / `--guide`） | 真实男声（`en_male_clean.wav`）、叠加真实咖啡馆环境底噪（`env_cafe_babble_real.wav`）全段 5 dB SNR、静音幻觉诱发段、真实说话人 A/B 参考与双讲重叠混音 |
| **第 5 章**（兼容目录 `ch06/audio/`） | **6** | `ch06/examples/generate_ch06_audio.py`（`--check` / `--guide`） | 真实英语中性（`en_female_clean.wav`）/ 快语速高表现力（`en_expressive_fast.wav`）/ 低沉慢速（`en_calm_slow.wav`）韵律对照；CFG `w=1` 欠引导、`w=3` 均衡与 `w=8` 共振峰过冲失真 |
| **第 7 章**（`ch07/audio/`） | **6** | `ch07/examples/generate_ch07_audio.py`（`--check` / `--guide`） | 真实高唤醒激动/低唤醒平静/停顿犹豫英语副语言人声、真实警笛+人声与真实雨声+钢琴乐段复调声学场景（两段混音共用导出增益 0.55，不单独调平）、事件先后时序 `A→B` vs `B→A` |
| **第 8 章**（`ch08/audio/`） | **6** | `ch08/examples/generate_ch08_audio.py`（`--check` / `--guide`） | 真实巴赫钢琴和声目标轨（`music_harmonic_real.wav`）+ 真实非洲鼓打击乐残差轨（`music_percussion_real.wav`）→ 混合轨 → SAM Audio 分离目标轨；音画同步 vs 120 ms 失步 |
| **第 11 章**（兼容目录 `ch09/audio/`） | **4** | `ch09/examples/generate_ch09_audio.py`（`--check` / `--guide`） | **真实母源退化对照**（确定性 DSP 模拟，未执行多代模型重训）。`ch09_wild_noisy_bgm_clipped.wav`（真实中文女声叠真实咖啡馆底噪、钢琴与 60 Hz 嗡声并硬削波，语噪比 `-2.2 dB`、削波 `0.92%`、尾端 1.02 s 纯背景）vs `ch09_emilia_cleaned_speech.wav`（1.92 s 清洗参考）；`ch09_collapse_gen0_natural_prosody.wav`（真实英语人声，$f_0$ 标准差 44.15 Hz）vs `ch09_collapse_gen8_monotone.wav`（8 次低通、动态压缩与 STFT 涂抹，$f_0$ 标准差 0.79 Hz，方差降 99.97%） |
| **第 12–13 章**（兼容目录 `ch10/audio/`） | **4** | `ch10/examples/generate_ch10_audio.py`（`--check` / `--guide`） | **真实母源扰动对照**（受控 DSP 加工，不用于直接比较训练算法）。`ch10_wer_reward_hacking_robotic.wav`（真实中文女声拉伸平调 3.20 s + 240 ms 机械顿读，$f_0$ 标准差 16.90 Hz）vs `ch10_prosody_kl_guarded_natural.wav`（2.20 s 自然韵律，$f_0$ 标准差 54.69 Hz）；`ch10_grpo_collapse_high_temp_jitter.wav`（真实英语人声叠加 40 ms 帧级抖动与两处 64 ms 卡顿重复，帧间 $f_0$ 跳变均方根 105.04 Hz）vs `ch10_gspo_aligned_smooth_speech.wav`（99.89 Hz 平滑对照） |
| **第 9 章**（兼容目录 `ch11/audio/`） | **10** | `ch11/examples/generate_ch11_audio.py`（`--check` / `--guide`） | 真实中英文多说话人双声道对话：200 ms 平滑接话 vs 1200 ms 迟钝 VAD、迟疑误切 vs EOT 保持、回馈词续说 vs 误停、真打断退让、回声自打断循环 vs AEC 干净打断、440 Hz Prefill |
| **第 10 章**（兼容目录 `ch12/audio/`） | **6** | `ch12/examples/generate_ch12_audio.py`（`--check` / `--guide`） | 真实中文宽带 16 kHz 原声、5% 丢包零填充 vs 线性 PLC 补包、蓝牙 HFP CVSD 8 kHz、PSTN G.711 3.4 kHz 截断与 AEC 回声泄漏 |
| **第 14 章**（兼容目录 `ch13/audio/`） | **8** | `ch13/examples/generate_ch13_audio.py`（`--check` / `--guide`） | FP32 真实人声参考（`en_female_clean.wav` / `zh_female_clean.wav`）、混合精度（INT8+FP32 尾层）vs 全 INT4 声码器蜂鸣、编码器 W4A8 vs W4A4 擦音退化、16 步 ODE vs 2 步朴素 Euler 坍缩 vs 2 步 MeanFlow |
| **第 18 章**（兼容目录 `ch15/audio/`） | **8** | `ch15/examples/generate_ch15_audio.py`（`--check` / `--guide`） | 带噪混响真实中文女声输入（`zh_female_clean.wav` + `env_cafe_babble_real.wav`）、激进降噪音乐噪声、观测叠加平衡、干声参考、FOA 左右 $\pm 45^\circ$ 双耳渲染 vs 单声道空间坍缩、助听器 12 ms vs 2 ms 梳状滤波 |
| **第 17 章**（兼容目录 `ch16/audio/`） | **6** | `ch16/examples/generate_ch16_audio.py`（`--check` / `--guide`） | 真实英文男声参考短语（`en_male_clean.wav`）、低码率 12.5 Hz 粗量化塌缩、无 $\sigma$-VAE 连续自回归漂移 vs $\sigma$-VAE 稳定生成、离散扩散 2 步 vs 8 步并行解掩 |
| **第 16 章**（兼容目录 `ch17/audio/`） | **8** | `ch17/examples/generate_ch17_audio.py`（`--check` / `--guide`） | 真实女声参考（`en_female_clean.wav`）、真实男声局部拼接篡改（`PartialSpoof`）、高频对抗扰动、环境音提示注入、波形水印洁净 vs RVQ 重编码失效 vs 潜空间水印存活、McAdams 声纹匿名 |
| **第 19 章**（兼容目录 `ch18/audio/`） | **4** | `ch18/examples/generate_ch18_audio.py`（`--check` / `--guide`） | 真实中文男声口型同步锚点 vs 120 ms 滞后失步、CWRU 真实机械轴承碰撞/故障声学、车间噪声下 VoiceGuard 急停指令 |
| **第 20 章**（兼容目录 `ch19/audio/`；声调原理见第 3 章 §3.3.4） | **10** | `ch19/examples/generate_ch19_audio.py`（`--check` / `--guide`） | 真实普通话四声朗读（`zh_four_tones.wav`）清晰 vs 基频拉平声调坍塌、真实人声口吃卡顿与构音障碍、呼吸音、真实夜莺鸟鸣（`bio_birdsong_real.wav`）4–8 kHz 高频保留 vs 8 kHz 混叠、CWRU 真实健康轴承（`97.mat`）vs 外圈故障 BPFO 冲击（`135.mat`，包络主峰 107.75 Hz 吻合理论 BPFO 107.3 Hz） |

> **听觉安全与盲听提示**：试听前请先调低设备音量并关闭系统自动响度均衡；多声道或双耳样本（如第 9 章 `ch11`、第 18 章 `ch15`）建议佩戴耳机核对声像，同一实验组内所有文件均共享显式导出增益，确保响度变化忠实反映物理机制而非播放器自动增益。

<a name="sec-3-1"></a>

### 3.1 参数化改参试听工作台（码率、量化、噪声、丢包与混响/阵列）

全部 **18/18** 套生成器均支持 **`--guide --lang {zh,en}`** 双语导览输出（其中 `--lang en` 严格保证 **0 残留 CJK**）。此外，6 个核心章节生成器额外提供 **`--custom-*`** 参数化改参试听模式：在 `/tmp/omni_custom_audio/<ch>`（或自定义目录）导出同组共享 `export_gain` 的基线/改参 A/B 对比 16 kHz PCM16 WAV、含 `sha256` 与 `bytes` 的 `MANIFEST.json`（**不写入任何捏造的 `mos` 字段**）以及零外链离线 `index.html` 播放器（禁用 `autoplay` 并附 `.vol-warn` 音量提示），**绝不覆盖仓库内的 112 段规范 WAV**：

| 现行正文（兼容目录） | 生成器 `--custom-*` 标志 | 典型改参试听命令（导出至 `/tmp/omni_custom_audio/<ch>`） |
| :--- | :--- | :--- |
| **第 0 章**（`ch00`） | `--custom-sr`, `--custom-bits`, `--custom-out` | `.venv/bin/python -m codes.chapters.ch00.examples.generate_ch00_audio --custom-sr 4000 --custom-bits 4 --custom-out /tmp/omni_custom_audio/ch00` |
| **第 3 章**（`ch03`） | `--custom-q`, `--custom-fsq-levels`, `--custom-overlap-ms`, `--custom-out` | `.venv/bin/python -m codes.chapters.ch03.examples.generate_ch03_audio --custom-q 2 --custom-fsq-levels 4 --custom-overlap-ms 0 --custom-out /tmp/omni_custom_audio/ch03` |
| **第 4 章**（`ch05`） | `--custom-snr-db`, `--custom-sir-db`, `--custom-out` | `.venv/bin/python -m codes.chapters.ch05.examples.generate_ch05_audio --custom-snr-db 0 --custom-sir-db -3 --custom-out /tmp/omni_custom_audio/ch05` |
| **第 10 章**（`ch12`） | `--custom-loss-rate`, `--custom-burst-prob`, `--custom-out` | `.venv/bin/python -m codes.chapters.ch12.examples.generate_ch12_audio --custom-loss-rate 0.15 --custom-burst-prob 0.5 --custom-out /tmp/omni_custom_audio/ch12` |
| **第 14 章**（`ch13`） | `--custom-vocoder-bits`, `--custom-ode-steps`, `--custom-out` | `.venv/bin/python -m codes.chapters.ch13.examples.generate_ch13_audio --custom-vocoder-bits 4 --custom-ode-steps 2 --custom-out /tmp/omni_custom_audio/ch13` |
| **第 18 章**（`ch15`） | `--custom-rt60`, `--custom-oa-alpha`, `--custom-azimuth-deg`, `--custom-comb-ms`, `--custom-out` | `.venv/bin/python -m codes.chapters.ch15.examples.generate_ch15_audio --custom-rt60 0.6 --custom-oa-alpha 0.3 --custom-azimuth-deg -60 --custom-comb-ms 10 --custom-out /tmp/omni_custom_audio/ch15` |

若参数越界或 `--custom-out` 指向仓库规范 `audio/` 目录，脚本会以返回码 `2` 拒绝执行且不改动规范 `MANIFEST.json`。

---

<a name="sec-4"></a>

## 4. 随仓音频母源库与 Audio Pack v2（37 段现代场景资产 + 18 段真声母源 + 9 段切片）（`[A-一手源码核验]`）

> **音频清单边界**。本仓库并行托管三类独立核验的音频资产，互不覆盖（另见[听测记录规范](../../../../docs/audio-listening.md)与 [`THIRD_PARTY.md`](../THIRD_PARTY.md)）：
>
> 1. **Audio Pack v2（[`assets/audio/v2/`](../../../../assets/audio/v2/README.md)，[`MANIFEST_V2.json`](../../../../assets/audio/v2/MANIFEST_V2.json)，共索引 37 段 16 kHz PCM16 WAV）**：由 **23 段本目录新建 WAV** 叠加 **14 段只读复用真实公开母源**构成。新建部分包含严格 `3.200 s` 的 Hero Clip 5 段双轨组（`hero/`）与六大教学场景 18 段（`scenes/`：中英反讽对照、同句四情对照、双人全双工立体声分轨、密集擦音干声、车间语音急停、120 BPM 真实打击乐与 `0/+120 ms` 音画同步）。所有条目按 `real_public_archive`（14）、`real_derived_dsp`（4）与 `controlled_tts_demo`（19，如实标示合成来源、不冒充真人录音）三层溯源登记，满足 `-18.0 ± 1.5 dBFS` 共享导出增益与宽松许可白名单。离线校验执行 `.venv/bin/python scripts/build_audio_pack_v2.py --check` 与 `.venv/bin/python scripts/audit_audio_v2.py`。
> 2. **18 段真实音频母源库（`assets/audio/real_voice/downloaded/`，合计 2,324,312 字节 / 2.22 MiB）**：统一为 16 kHz 单声道 16-bit PCM WAV。其中 **10 段中英文真实人声**（[`speech_sources.json`](../../../../assets/audio/real_voice/downloaded/speech_sources.json)，1.24 MiB）包含 9 段 LibriVox Public Domain Mark 1.0 朗读与 1 段 Wikimedia Commons CC BY 3.0 普通话四声调；**8 段真实非人声母源**（[`scene_sources.json`](../../../../assets/audio/real_voice/downloaded/scene_sources.json)，0.98 MiB）涵盖 ESC-50 / Freesound CC0 雨声与警笛、Wikimedia Commons 餐厅底噪、巴赫钢琴、陶瓷非洲鼓、野生夜莺鸟鸣，以及 CWRU 轴承数据中心公开学术 48 kHz 驱动端健康与外圈故障振动 3:1 抗混叠降采 WAV。全部 18 段文件的完整来源、许可与 SHA-256 逐条登记在 [`THIRD_PARTY.md`](../THIRD_PARTY.md)。
> 3. **9 段独立真人朗读切片（`assets/audio/real_voice/`，合计 693,690 字节 / 0.66 MiB）**：[`MANIFEST.json`](../../../../assets/audio/real_voice/MANIFEST.json) 登记 9 段 LibriVox `sestinas_1808_librivox` 2.4 s 切片（Public Domain Mark 1.0），与 112 段章级对照 WAV、18 段母源及 Audio Pack v2 分开核验。

除上述已随仓核验的 18 段母源与 9 段切片外，后续若继续按第 15 章（`§15.1.2`）扩展 16 段真实短语音锚点（2～4 秒，覆盖干净朗读、普通话声调、中英混说、背景噪声、自然回馈词与轻微混响），合入前须同时满足六项准入契约（该计划清单不计入当前实有数量）：

1. **许可白名单**：音源仅限 **CC0 1.0**（如 Mozilla Common Voice 公域子集）或 **CC-BY-4.0**（如 LibriSpeech、FLEURS 及明确标注 CC-BY 的 AISHELL-3/VoxPopuli 摘录），不引入任何 **CC-BY-NC**（如 Emilia、WenetSpeech、Expresso）或受限机构协议语料（如 Fisher、Switchboard、IEMOCAP、CANDOR）。
2. **时长与体积上限**：裁切为 2～4 秒教学短片段，统一单声道 16 kHz / 24 kHz PCM16 编码，不存储完整长录音。
3. **保留原许可声明**：在 [`THIRD_PARTY.md`](../THIRD_PARTY.md) 中逐条保留原始许可文本与完整署名，不对第三方录音套用仓库自身的 MIT 或 CC BY-NC-SA 4.0 再许可。
4. **六字段溯源锁表**：在 `MANIFEST.json` 与 `THIRD_PARTY.md` 同步登记原始下载 URL、精确许可证标识、裁剪起止秒数（`start_s, end_s`）、WAV 文件 SHA-256、完整作者/语料署名与关联教学章节。
5. **共享增益与禁止二次修音**：真实锚点若与降噪/量化/编解码对照样本同组呈现，同样适用同组共享导出增益契约，不隐蔽施加响度最大化处理。
6. **只读完整性验证**：真实锚点一经锁入 `MANIFEST.json`，由质量门禁校验磁盘字节与登记哈希一致，防止无意覆盖或重编码失真。

---

<a name="sec-5"></a>

## 5. 17 枚免安装离线交互浏览器工具（6 个综合实验室 + 11 枚分章微仿真器）与校验指南（`[A-一手源码核验]` / `[C-隔离环境复现配方]`）

`assets/readme/lab/` 目录完整收录 **17 枚**零构建、零 CDN、可双击离线运行的双语交互浏览器工具（共用同目录下的 `lab_core.css` 与 `lab_core.js`）：**6 个综合浏览器实验室（`lab01`～`lab06`，见 §5.1）**——含 **1 个 WebAudio `AudioContext`、4 个 PCM16 WAV-Blob 与 1 个纯 Canvas 视觉实验室**（`lab02`）——以及 §5.3 所列的 **11 枚分章微仿真器（`sim01`、`sim02`、`sim04`、`sim09`、`sim12`、`sim13`、`sim14`、`sim16`、`sim17`、`sim18`、`sim19`）**。

全部 17 枚交互工具共享四项工程约束：高对比度浅/暗双主题无障碍配色、兼容 `file://` 的 `?lang=zh|en` 与页内双语实时切换、全部 6 枚含音频工具（Lab 1、3、4、5、6 与 Sim-16）禁用自动播放并锁定固定导出增益（附音量安全提示），以及至少一个一键触发的**“关键反例”**开关。在 6 个综合实验室中，**Lab 5** 划分为 **4 个聚焦标签页**逐一拆解音频强化学习四大算法，**Lab 6** 划分为 **`6A / 6B` 2 个聚焦标签页**分别承载第 14 章异构量化显存与第 18 章 FOA 空间声场，避免多算法同屏堆叠造成过载。

<a name="sec-5-1"></a>

### 5.1 六大浏览器实验室与“关键反例”全景对照表

| 编号与文件路径 | 难度与分页结构 | 关联章节 | 实装交互控件与可视化画布 | 一键“关键反例”开关（实测 / 规格） | 对应 Python 交叉验证核 |
| :--- | :---: | :---: | :--- | :--- | :--- |
| **Lab 1**<br>[`lab01_mel_rvq_codec.html`](../../../../assets/readme/lab/lab01_mel_rvq_codec.html) | `★ 入门必做`<br>单页交互 | `00a`、第 2、3、20 章 | `原始参考 (PCM) / Q=1 / Q=2 / Q=4 / Q=8` 切换 + `toneToggle` 普通话四声复选框；固定增益 `0.28` 本地 16 kHz WAV 试听；$f_0$/$F_1$ 量化轨迹画布与码率 / SNR 指标 | **普通话四声轮廓反例**：在 `Q=1 (75 bps)` 极低码率下，连续上升/全降基频被压成 2 档粗糙阶梯（`F0=26.9%`），听感声调明显拉平 | `ch02/core/stft_mel.py`<br>`ch03/core/vq_rvq_fsq.py`<br>`ch19/core/tonal_clinical_bio_toy.py` |
| **Lab 2**<br>[`lab02_delay_pattern_tmrope.html`](../../../../assets/readme/lab/lab02_delay_pattern_tmrope.html) | `★★ 架构进阶`<br>单页可视化 | 第 6 章 | `Flatten / Parallel / MusicGen Delay / Moshi RQ-Depth / Qwen2.5 TMRoPE (40ms) / Qwen3 TM-RoPE (80ms)` 六模式 + 时长预设（`30 s / 120 s / 600 s`）+ 单步/自动步进；$T \times Q$ 因果锥网格与 `40 ms / 80 ms` 时钟画布（纯视觉无音频） | **10 min Flatten 爆炸反例**：75 Hz × 8 码本展平至 600 s，序列暴涨至 360,000 步（175.8 GiB MHA KV Cache，相对 30 s 膨胀 20×，注意力 FLOPs 增 400×） | `ch04/core/delay_pattern.py`<br>`ch04/core/rope_tmrope.py` |
| **Lab 3**<br>[`lab03_flow_matching_ode.html`](../../../../assets/readme/lab/lab03_flow_matching_ode.html) | `★★ 架构进阶`<br>单页交互 | 第 5、8 章，少步蒸馏见第 14 章 | `OT-CFM / VP-SDE / 2-step MeanFlow` 三范式 + NFE 滑块（`1–32`）+ CFG 滑块（`1.0–8.0`）+ Oracle 参考音开关；2D 共振峰 $(F_1, F_2)$ 轨线与频谱双画布 + 固定增益 `0.24` 试听 | **双反例**：A. **CFG $w_{\mathrm{cfg}}=8.0$ 过冲**诱发刺耳金属削波（`clip=42.0%`）；B. **2 步朴素 Euler 弯曲扩散坍缩**（切至 2 步 MeanFlow 即时对照） | `ch08/core/flow_matching_dit.py`<br>`ch13/core/consistency_pruning_toy.py` |
| **Lab 4**<br>[`lab04_duplex_latency_bargein.html`](../../../../assets/readme/lab/lab04_duplex_latency_bargein.html) | `★ 入门必做`<br>单页交互 | `00a`、第 9、10 章 | `级联管线 (1150 ms)` vs `原生全双工 (320 ms)` 架构切换 + `发送提问 / 立即打断 / 重置` + `cafeToggle`；五态机面板、V2V 延迟瀑布（标示 200 ms 人类轮次间隔）与回滚事件日志 | **咖啡馆回馈词误打断反例**：用户在背景噪中说“嗯/对”，级联能量 VAD 触发 `false_barge_in` 误切 620 ms，原生全双工保持 `DUAL` 平滑续说 | `ch11/core/duplex_state_machine.py`<br>`ch11/core/vad_eot_hangover.py`<br>`ch12/core/latency_simulator.py` |
| **Lab 5**<br>[`lab05_grpo_diffro_alignment.html`](../../../../assets/readme/lab/lab05_grpo_diffro_alignment.html) | `★★★ 算法深潜`<br>**4 个聚焦标签页** | 第 13 章、附录 C | **Tab 1** WER 与模拟自然度、DuplexPO 窗口掩码 · **Tab 2** GRPO 零方差 · **Tab 3** GSPO 与 GRPO 路由稳定性 · **Tab 4** DiffRO 温度与直通方差 | A. 同分组优势归零。B. 代理 WER 降低，合成音调变平。掩码只隔离局部偏导，共享参数仍能影响窗外。模拟推理分与论文表 4 分开列出。 | `ch10/core/grpo_dpo_diffro_toy.py` |
| **Lab 6**<br>[`lab06_quantization_vram_spatial.html`](../../../../assets/readme/lab/lab06_quantization_vram_spatial.html) | `★★★ 部署深潜`<br>**2 个聚焦标签页（`6A / 6B`）** | 第 14、18 章、附录 C | 拆分为 **`6A / 6B` 双聚焦标签页**：**`6A`（第 14 章）** 7B / 30B-A3B 三子系统独立精度、H100 显存并发计算器与激活峰度 $\kappa$ 滑块；**`6B`（第 18 章）** 可拖拽 2D 方位角罗盘、AmbiX FOA 有功声强与双耳试听 | A. T-Mimi 表 2 的 50k 步 PESQ-WB 依次为混合精度 2.99、全 INT8 2.74、全 INT4 2.32。蜂鸣由网页合成。B. 单声道混缩时有功声强归零。 | `ch13/core/kv_cache_vram.py`<br>`ch13/core/hetero_quantization.py`<br>`ch15/core/spatial_foa_bridge.py` |

<a name="sec-5-2"></a>

### 5.2 自动化校验契约与 Node.js ↔ Python 数学内核交叉验证（`[A-一手源码核验]`）

全部 **6 个实验室（`lab01`～`lab06`）**均将纯数学与 DSP 逻辑完整隔离在 `<script id="lab-model">` 代码块中，分别导出确定性模型对象 **`Lab1`～`Lab6`**。零外部依赖验证脚本 [`assets/readme/lab/export-labs.mjs`](../../../../assets/readme/lab/export-labs.mjs) 在沙盒 `vm.Context` 与轻量级 DOM/Canvas/AudioContext 模拟环境中一次性完成三类验收：

1. **离线与听觉安全门禁**：校验 0 外链 CDN、0 自动播放或初始化期自动发声，且全部 5 个含音频实验室均展示音量安全提示并守住固定共享导出增益；
2. **数值与声学不变量**。脚本检查预设 SNR、Delay Pattern 步数、KV 缓存、CFG 削波估计、打断状态机、GRPO 同分组和 GSPO 方差。另核对模拟自然度、局部掩码偏导、T-Mimi 表 2 的 50k 步指标和 FOA 单声道混缩。
3. **双语零泄漏验收**：以 `?lang=en` 遍历全部模式与反例开关，断言标题、DOM、`aria-label` 与所有 Canvas `fillText/strokeText` 输出均为 **0 残留 CJK 字符**。

```bash
# 1. Node VM 契约核验（覆盖全部 17 枚工具的离线/切栏/?lang=en 零 CJK 校验 + 6 个综合实验室的确定性数值/WAV 不变量）
node assets/readme/lab/export-labs.mjs --check --verbose
# 2. 本机 Chrome/Chromium 无头 CDP 真浏览器集成核验（覆盖全部 17 枚工具的 390/1366 视口渲染与交互回放，零 npm 依赖）
node assets/readme/lab/check-labs-browser.mjs
```

两套脚本分工明确：`export-labs.mjs` 在沙盒 VM 中对**全部 17 枚交互工具**执行离线/零 CDN/17 工具切换器/`?lang=en` 零 CJK 校验，并对 **6 个综合实验室（`lab01`–`lab06`）**附加确定性数学核与 WAV 不变量校验；[`assets/readme/lab/check-labs-browser.mjs`](../../../../assets/readme/lab/check-labs-browser.mjs) 则在真实无头 Chrome/Chromium 中检验全部 17 枚工具的 Canvas/SVG 渲染、390/1366 零横向溢出、音频安全提示与真实交互回放。

如需针对单个纯数学核执行独立的 Node.js ↔ Python 跨语言逐项对拍，可直接抽取 `<script id="lab-model">` 中的 `Lab2` 并与 `ch04/core/delay_pattern.py` 中的 `generalized_delay_schedule` 实时比对：

```bash
# Node.js 抽取 Lab2 导出指标，并由 .venv/bin/python 与纯 NumPy 核断言精确一致
node --input-type=module -e '
import fs from "node:fs";
import vm from "node:vm";
const html = fs.readFileSync("assets/readme/lab/lab02_delay_pattern_tmrope.html", "utf8");
const m = html.match(/<script[^>]*id=["\x27]lab-model["\x27][^>]*>([\s\S]*?)<\/script>/);
if (!m) throw new Error("Missing <script id=lab-model>");
const ctx = vm.createContext({ Math, Float64Array, Int32Array, Uint8Array, ArrayBuffer, DataView });
vm.runInContext(`${m[1]}; globalThis.__MODEL = Lab2;`, ctx);
const res = {
  delay_30s: ctx.__MODEL.computeMetrics("delay", 30, false),
  tiny: ctx.__MODEL.delayGrid(2, 3),
  grid: ctx.__MODEL.delayGrid(375, 8),
  steps_375_8: ctx.__MODEL.delayScheduleSteps(375, 8),
};
console.log(JSON.stringify(res));
' | .venv/bin/python -c '
import json, sys
from codes.chapters.ch04.core.delay_pattern import generalized_delay_schedule, make_delay_offsets
js = json.load(sys.stdin)
grid = generalized_delay_schedule(375, make_delay_offsets(8, mode="delay"))
assert js["steps_375_8"] == js["delay_30s"]["steps"] == grid.shape[0] == 382
tiny = [[0,-1,-1], [1,0,-1], [-1,1,0], [-1,-1,1]]
assert js["tiny"] == tiny == generalized_delay_schedule(2, [0,1,2]).tolist()
assert js["grid"] == grid.tolist()
print("Node Lab2 <-> Python generalized_delay_schedule parity OK:", grid.shape)
'
```

<a name="sec-5-3"></a>

### 5.3 11 枚分章微仿真器（共 17 枚交互工具，`[A-一手源码核验]`）

除上述 6 枚综合浏览器实验室外，`assets/readme/lab/` 还内置 **11 枚分章微仿真器（共 17 枚交互工具）**。每枚微仿真器均以纯 HTML/Canvas/JavaScript 零外链离线运行，并支持 `?lang=en` 中英实时切换：

| 编号与文件路径 | 关联章节 | 核心真核互动机制与反例验证 |
| :--- | :---: | :--- |
| **Sim-01**<br>[`sim01_math_sampling_stft_rope.html`](../../../../assets/readme/lab/sim01_math_sampling_stft_rope.html) | 第 0 章 | 实 FFT 奈奎斯特混叠折叠、STFT 窗长时频权衡与二维复平面 RoPE 旋转 |
| **Sim-02**<br>[`sim02_frontend_mel_rf.html`](../../../../assets/readme/lab/sim02_frontend_mel_rf.html) | 第 2 章 | HTK 与 Slaney 梅尔滤波器组增益斜率对比及因果膨胀一维卷积感受野增长 |
| **Sim-04**<br>[`sim04_ctc_rnnt_lattice.html`](../../../../assets/readme/lab/sim04_ctc_rnnt_lattice.html) | 第 4 章 | CTC 空白符路径坍缩与二维 RNN-T / TDT 网格动态规划转移 |
| **Sim-09**<br>[`sim09_data_mix_replay.html`](../../../../assets/readme/lab/sim09_data_mix_replay.html) | 第 11–12 章 | 多域温度混合配比、文本回放抗遗忘常微分方程与长句 DPO 对比 SimPO 符号反转 |
| **Sim-12**<br>[`sim12_wer_cer_mer_diff.html`](../../../../assets/readme/lab/sim12_wer_cer_mer_diff.html) | 第 15 章 | 真实 Levenshtein 编辑距离逐词对比，拆解中英混说 WER/CER/MER 归一化陷阱 |
| **Sim-13**<br>[`sim13_watermark_privacy.html`](../../../../assets/readme/lab/sim13_watermark_privacy.html) | 第 16 章 | 三代音频水印编解码攻击 BER、McAdams 极点角扭曲与 `2026-12-25` 全球合规清单 |
| **Sim-14**<br>[`sim14_masked_diffusion_lm.html`](../../../../assets/readme/lab/sim14_masked_diffusion_lm.html) | 第 17 章 | 吸收态掩码并行解蔽、$1/\tau$ 期望考分拉平与 $\sigma$-VAE 双级香农带检核 |
| **Sim-16**<br>[`sim16_av_lipsync_estop.html`](../../../../assets/readme/lab/sim16_av_lipsync_estop.html) | 第 19 章 | ITU-R BT.1359 口型同步体感窗与具身机器人语音急停制动净空计算器 |
| **Sim-17**<br>[`sim17_audio_reasoning_sarcasm.html`](../../../../assets/readme/lab/sim17_audio_reasoning_sarcasm.html) | 第 7 章 | 副语言反讽声文融合边界、Audio-CoT 倒置扩展与 SARSteer 推理期干预仿真 |
| **Sim-18**<br>[`sim18_duplex_timeline_microscope.html`](../../../../assets/readme/lab/sim18_duplex_timeline_microscope.html) | 第 9 章 | 全双工 5 类架构时间轴显微镜：回馈词保流、真实抢话让权与回声自打断逐帧对照 |
| **Sim-19**<br>[`sim19_serving_rl_step_sandbox.html`](../../../../assets/readme/lab/sim19_serving_rl_step_sandbox.html) | 第 13–14 章 | 200 ms 推理延迟预算、三子系统离群值量化与 GRPO 复合裁判沙盒 |

---

<a name="sec-6"></a>

## 6. 维护者参考：`io_contracts.py` 安全契约与全仓 CI 校验（`[A-一手源码核验]`）

> **面向贡献者与审校人员**：普通学习者完成 §1～§5 即可覆盖全部学习与实验内容；仅在修改核心算法、重绘 169 张插图或新增 WAV 资产时，须按本节契约执行全量门禁。

<a name="sec-6-1"></a>

### 6.1 同组共享导出增益、真实母源加载与 `io_contracts.py` 五项铁律

第 0 章及兼容包 `ch02`～`ch06` 的音频生成器通过 [`real_audio_loader.py`](../real_audio_loader.py) 加载 `assets/audio/real_voice/downloaded/` 下的真实母源 WAV，并用 `merge_generator_inputs` 将所用母源路径与 SHA-256 同步写入各章 `MANIFEST.json` 的 `generator_inputs`；其余 12 套生成器以 Python 标准库 `wave` 与纯 NumPy 确定性读取同一母源目录，并由 [audio_inputs.py](../../audio_inputs.py) 追踪本地模块依赖。全部母源 WAV 自身的字节与 SHA-256 完整性由 [`speech_sources.json`](../../../../assets/audio/real_voice/downloaded/speech_sources.json)、[`scene_sources.json`](../../../../assets/audio/real_voice/downloaded/scene_sources.json) 与 [`THIRD_PARTY.md`](../THIRD_PARTY.md) 锁定，文件安全核验由 [io_contracts.py](../io_contracts.py) 提供。

1. **同组导出增益**。同组 WAV 共用导出倍数。第 7 章两条场景混音均按 0.55 导出。对有明显端点跳变的信号，生成器使用 20 ms 平方正弦淡入淡出。
2. **PCM16 编码**。第 0 章用 `np.rint(scaled * 32768.0)` 向偶舍入并限制到 `[-32768, 32767]`，其余 17 套以 32767 为倍数取整。各章均写入小端有符号 16 位 PCM，逐字节核对时要使用对应的倍数。
3. **安全听觉前端规范**：所有 HTML `<audio>` 标签禁用自动播放并默认附音量安全提示。
4. **`io_contracts.py` 六大文件与 JSON 前置契约**：`validate_parent_chain` 阻断父路径穿越与符号链接异常；`validate_asset_directory` 校验目录成员完整集合；`strict_json_loads` 拒绝重复键及 `NaN`/`Infinity`；`same_metadata` 递归校验类型与值；`validate_report_destination` 与 `write_json_report` 经同目录临时文件 `os.replace` 原子落盘。
5. **只读核验**。18 套生成器的 `--check` 都在内存中重算 WAV，核对清单和磁盘字节。各清单的 `generator_inputs` 记录输入文件 SHA-256。即使某处源码变动没有改变 WAV 字节，也需核查变更并更新对应清单。

<a name="sec-6-2"></a>

### 6.2 全仓非循环单元测试与便携 CI 门禁命令

单元测试遵循**非循环验证原则**：所有数值断言均来自纸笔闭式解析解（Nyquist 混叠频率、SQNR 理论值、CTC 6 路径穷举和）、中心有限差分梯度核对（STE、CTC、DPO、SimPO、GRPO、DiffRO 相对误差 `< 1e-6`）或物理守恒律（Parseval 能量守恒、CTMC 概率守恒与 $\mathrm{SO}(3)$ 等变性），不以被测函数自身的输出作为期望值。

```bash
# 1. 运行全书单元测试（覆盖第 0～20 章兼容包 ch00-ch19、三篇附录与对抗门禁）
.venv/bin/python -m unittest discover -s tests -v

# 2. 执行音频、99 份分图 JSON 报告（729 条数值路径 + 54 项领域预言机，覆盖 169 张双语插图）、17 枚离线交互工具、版面/证据审计与双语 CI 门禁
.venv/bin/python -m codes.chapters.ch00.examples.generate_ch00_audio --check
.venv/bin/python scripts/portable_figure_report_checks.py
node assets/readme/lab/export-labs.mjs --check
# 可选：无头 Chrome/Chromium CDP 浏览器烟测
node assets/readme/lab/check-labs-browser.mjs
.venv/bin/python scripts/language_bars.py --check
.venv/bin/python scripts/style_lint.py --strict
.venv/bin/python scripts/style_lint.py --strict --en
.venv/bin/python scripts/audit_figure_layout.py --lang both --fail-on-error
.venv/bin/python scripts/figure_evidence.py
.venv/bin/python scripts/quality_check.py
.venv/bin/python scripts/quality_check_en.py
.venv/bin/python scripts/run_portable_ci.py
```

---

## 延伸与关联导航

- 15 分钟入门流水线与零 GPU 实验路径总览：详见 [`00a_quickstart.md`](../../../../chapters/00a_quickstart.md) 与 [`fig165`](../../../../figures/fig165_concept_quickstart_lab_pipeline.png)。
- 从零 GPU 练习进阶到端到端生产实战（4 座实战营：营 1 全双工 Voice Agent + 异步 MCP、营 2 编解码听诊与四红线 CI、营 3 双语清洗/防遗忘 SFT 与 Talker 回拼、营 4 流式压测/端侧回退/水印与安全急停）：详见 [手册 07 · 端到端 Voice Agent 与 Omni 微调综合实战](07_capstone_voice_agent_and_omni_sft.md#sec-1)。
- 全书 26 篇主文档、8 篇手册、169 张双语插图与 99 份量化报告权威总清单：详见 [`scripts/book_manifest.json`](../../../../scripts/book_manifest.json) 与 [`COVERAGE.md`](../COVERAGE.md)；配套维护文档见 `docs/figure-evidence.md` 与 `docs/README.md`，工作区协作技能见 `.agents/skills/omni-audio-lab-authoring/SKILL.md`、`.agents/skills/omni-figure-pipeline/SKILL.md` 与 `.agents/skills/omni-exercises-and-kernels/SKILL.md`。
- 第三方组件与真实短语音锚点许可登记：详见 [`THIRD_PARTY.md`](../THIRD_PARTY.md)。
- 评测红线、初学者 Top-10 速查卡、定量榜单快照与四层许可审计：详见 [手册 06 · 语料、榜单、许可与勘误总账](06_benchmarks_errata_and_licenses.md#sec-0)。
