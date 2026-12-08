# 手册 05 · 331 道零 GPU 练习、音频套组与 6 个浏览器实验室指南（HB-05）

🌐 **简体中文** ｜ [English](../research_en/05_exercises_audio_and_labs.md)

> **手册定位**：本手册是全书 **25 篇双语主章节**（含新增核心章 [第 10a 章](../../../../chapters/10a_data-engineering-and-multimodal-pretraining.md)）与 **8 篇 Layer-2 工程手册**（`HB-00`～`HB-07`）对应 Layer-1 零 GPU 教学资产的总台账与验收指南，涵盖 **35 个纯 NumPy 核心模块**、**331 道稳定编号练习（`E00`～`E20`）**、**261+ 项单元测试**、**2 × 143 张双语插图与 88 份分图数值报告**、附录 C 关卡 3 验证器、**102 段确定性合成 WAV 与 `--check` 只读契约**、**16 段 CC0 / CC-BY-4.0 真实语音短锚点规范**，以及 **6 个免安装离线浏览器实验室**；完成零 GPU 实操后可直接衔接 [手册 07 · 端到端生产实战](07_capstone_voice_agent_and_omni_sft.md)。
>
> **证据徽章**：本页按 [`README.md`](README.md) 约定标注 **`[A-一手源码核验]`** 与 **`[C-隔离环境复现配方]`**；全部路径、练习编号与音频清单均直接核验自本仓库当前代码树。

---

## 1. 零 GPU 主环境与全量快速核验命令（`[A-一手源码核验]`）

本教材在 Layer 1 严格执行“**零 GPU、零网络、纯 NumPy 确定性**”承诺：读者只需在任意 macOS、Linux 或 Windows 笔记本上安装根目录 `requirements.txt` 锁定的 6 个基础包，即可离线复现全书 25 章与 8 篇手册对应的 331 道编号练习、261+ 项单元测试、143 张双语插图（88 份分图数值报告）、102 段确定性 WAV（15 套只读校验）及 6 个浏览器实验室。

```bash
# 在仓库根目录创建并激活零 GPU 主环境
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# 1. 运行 15 分钟入门前哨演示与第 0 章数学练习
.venv/bin/python -m codes.chapters.ch00.quickstart_demo
.venv/bin/python -m codes.chapters.ch00.chapter00_exercises

# 2. 运行全书 261+ 项单元测试（覆盖 ch00-ch18、三篇附录与对抗门禁）
.venv/bin/python -m unittest discover -s tests -v

# 3. 执行音频、88 份分图数值报告、6 个浏览器实验室、文风与双语质量门禁
.venv/bin/python -m codes.chapters.ch00.examples.generate_ch00_audio --check
.venv/bin/python scripts/portable_figure_report_checks.py
node assets/readme/lab/export-labs.mjs --check
.venv/bin/python scripts/style_lint.py --strict
.venv/bin/python scripts/quality_check.py
.venv/bin/python scripts/quality_check_en.py
.venv/bin/python scripts/run_portable_ci.py
```

单元测试遵循**非循环验证原则**：所有数值断言均来自纸笔闭式解析解（如 Nyquist 混叠频率、SQNR 理论值、CTC 6 路径穷举和）、中心有限差分梯度核对（STE、CTC、DPO、SimPO、GRPO、DiffRO 相对误差 `< 1e-6`）或物理守恒律（Parseval 能量守恒、CTMC 概率守恒与 $\mathrm{SO}(3)$ 等变性），不以被测函数自身的输出作为期望值。

---

## 2. 全书 25 章零 GPU 练习与 35 个纯 NumPy 内核唯一映射表（`[A-一手源码核验]`）

全书 25 篇双语章节除导读（`00_overview.md`）、入门前哨（`00a_quickstart.md`，对应 `quickstart_demo.py`）与新增核心章 `10a_data-engineering-and-multimodal-pretraining.md`（承接 `fig54`/`fig55`/`fig122`、3 道手算例题并桥接 `E11-01`～`E11-05`）外，第 0～18 章与附录 A、B 共编排 **331 道稳定编号练习（`E00-01`～`E20-12`）**，附录 C 配有独立关卡 3 数值验证器 `verify_gate3.py`，底层共享 **35 个唯一实现的纯 NumPy 算法核**（跨章仅引用，不重复复制）。

### 2.1 导读、数学预备与底层核心架构（第 0～4 章，共 80 题）

| 章节文件与主题 | 练习编号与题数 | 零 GPU 运行命令（`-m` 模块路径） | 底层纯 NumPy 算法核（`codes/chapters/...`） | 核心数值与机制验证要点 |
| :--- | :---: | :--- | :--- | :--- |
| `00a_quickstart.md`<br>15 分钟入门前哨 | 演示脚本 | `codes.chapters.ch00.quickstart_demo` | 复用 `ch00/core/math_foundations.py` | 4 步串联波形→Mel→RVQ→V2V 延迟直觉 |
| `00_math-foundations.md`<br>第 0 章 · 数学与深度学习预备 | `E00-01`～`E00-16`<br>**16 题** | `codes.chapters.ch00.chapter00_exercises` | `ch00/core/math_foundations.py` | 混叠折叠、PCM SQNR、稳健 Softmax、RoPE、CTC、1D OT-CFM；**`E00-12` 核验 NeuCodec 8D FSQ `[4]*8`（$4^8=65{,}536$）**与 S3 Tokenizer `[3]*8` |
| `01_problem-definition.md`<br>第 1 章 · 问题定义与六大范式 | `E01-01`～`E01-12`<br>**12 题** | `codes.chapters.ch01.chapter01_experiments` | `ch01/core/rate_mismatch.py` | 采样率→token 速率阶梯、$O(T^2)$ 算力膨胀、六范式预算与语音税剖析 |
| `02_acoustic-frontends-ssl.md`<br>第 2 章 · 听觉前端、SSL 与投影 | `E02-01`～`E02-16`<br>**16 题** | `codes.chapters.ch02.chapter02_experiments` | `ch02/core/stft_mel.py`<br>`ch02/core/receptive_field.py`<br>`ch02/core/ssl_kmeans_projector.py` | COLA 完美重建、HTK vs Slaney Mel、因果卷积感受野、k-means 离散单元与 5 类投影器 |
| `03_neural-codecs-tokenizers.md`<br>第 3 章 · 神经编解码器与声码器 | `E03-01`～`E03-18`<br>**18 题** | `codes.chapters.ch03.chapter03_experiments` | `ch03/core/vq_rvq_fsq.py`<br>`ch03/core/vocoder_gan_flow.py` | STE 有限差分梯度、EMA 死码复活、RVQ 残差衰减、**`E03-09` FSQ 满利用率与 NeuCodec 8D `[4]*8`（800 bps @ 50 Hz，`2509.09550`）**、棋盘格伪影与 OLA 消爆音 |
| `04_multistream-omni-architectures.md`<br>第 4 章 · 多流自回归与全模态主干 | `E04-01`～`E04-18`<br>**18 题** | `codes.chapters.ch04.chapter04_experiments` | `ch04/core/delay_pattern.py`<br>`ch04/core/rope_tmrope.py`<br>`ch04/core/attention_kv_cache.py` | 5 种多流调度打包/解包与因果锥核验、3D TMRoPE 40 ms 时钟、增量 GQA KV 缓存等价性 |

### 2.2 核心任务体系（第 5～8 章，共 68 题）

| 章节文件与主题 | 练习编号与题数 | 零 GPU 运行命令（`-m` 模块路径） | 底层纯 NumPy 算法核（`codes/chapters/...`） | 核心数值与机制验证要点 |
| :--- | :---: | :--- | :--- | :--- |
| `05_asr-translation-speaker.md`<br>第 5 章 · ASR、同传与说话人 | `E05-01`～`E05-18`<br>**18 题** | `codes.chapters.ch05.chapter05_experiments` | `ch05/core/ctc_rnnt_beam.py`<br>`ch05/core/s2st_waitk_diarize.py` | 对数域 CTC/RNN-T 前后向梯度、前缀束搜索反例、LCP 去闪烁稳定器、Wait-$k$ LAAL 与 DER/cpWER |
| `06_tts-speech-generation.md`<br>第 6 章 · 语音合成与对话发声 | `E06-01`～`E06-18`<br>**18 题** | `codes.chapters.ch06.chapter06_experiments` | `ch06/core/tts_align_prosody.py`<br>`ch06/core/tts_flow_g2p.py` | AR 重复/跳词熵警报、单调时长展开、块感知流匹配、前 TTS 清洗、G2P 与无切分 CTC-GOP |
| `07_audio-understanding-reasoning.md`<br>第 7 章 · 理解、情感、推理与可解释性 | `E07-01`～`E07-16`<br>**16 题** | `codes.chapters.ch07.chapter07_experiments` | `ch07/core/clap_infonce_ser.py`<br>`ch07/core/interp_probing_patching.py` | 对称 InfoNCE 梯度、声学韵律 SER 分类、倒置扩展模拟、逐层探针、因果激活修补与稀疏自编码器 |
| `08_music-sfx-av-generation.md`<br>第 8 章 · 音乐、音效、原生 AV 与分离 | `E08-01`～`E08-16`<br>**16 题** | `codes.chapters.ch08.chapter08_experiments` | `ch08/core/flow_matching_dit.py`<br>`ch08/core/av_sync_sam_audio.py` | OT-CFM 直线度 vs VP-SDE 曲率、双条件 CFG 过冲、音视频互相关偏置估计与 SAM Audio 双轨分离 |

### 2.3 实时对话、训练、部署与评测选型（第 9～13 章，共 88 题）

| 章节文件与主题 | 练习编号与题数 | 零 GPU 运行命令（`-m` 模块路径） | 底层纯 NumPy 算法核（`codes/chapters/...`） | 核心数值与机制验证要点 |
| :--- | :---: | :--- | :--- | :--- |
| `09_full-duplex-dialogue.md`<br>第 9 章 · 全双工对话与自然打断 | `E09-01`～`E09-18`<br>**18 题** | `codes.chapters.ch09.chapter09_experiments` | `ch09/core/duplex_state_machine.py`<br>`ch09/core/vad_eot_hangover.py` | 五态机全双工轨迹、回馈词与真打断判别、VAD 拖尾 ROC 曲线、440 Hz Prefill 锚定防抢话 |
| `10_voice-agent-engineering.md`<br>第 10 章 · Voice Agent 工程与经济学 | `E10-01`～`E10-18`<br>**18 题** | `codes.chapters.ch10.chapter10_experiments` | `ch10/core/latency_simulator.py`<br>`ch10/core/turn_rollback_memory.py` | 蒙特卡洛 5 级 $p95/p99$ 尾延迟、打断毫秒截断防幻影上下文、代际围栏、$O(K^2)$ 缓存失效计费与盈亏平衡 |
| `10a_data-engineering-and-multimodal-pretraining.md`<br>第 10a 章 · 音频数据工程与全模态预训练 | 3 道工作例题<br>（桥接 `E11-01`～`05`） | 复用 `codes.chapters.ch11.chapter11_experiments` | 复用 `ch11/core/data_curriculum_mixer.py` | 承接 `fig54`/`fig55`/`fig122`；MinHash 去重碰撞概率、六阶段清洗留存与四模态配比，衔接 [手册 07 工作坊 2](07_capstone_voice_agent_and_omni_sft.md) |
| `11_sft-preference-and-audio-rl.md`<br>第 11 章 · 多阶段对齐与音频 RL | `E11-01`～`E11-18`<br>**18 题** | `codes.chapters.ch11.chapter11_experiments` | `ch11/core/data_curriculum_mixer.py`<br>`ch11/core/grpo_dpo_diffro_toy.py` | 温度采样与文本回放遗忘曲线、DPO/SimPO 梯度、GRPO 零方差坍塌、GSPO 序列比率与 DiffRO Gumbel 梯度 |
| `12_streaming-serving-edge.md`<br>第 12 章 · 流式推理、蒸馏与端侧 | `E12-01`～`E12-18`<br>**18 题** | `codes.chapters.ch12.chapter12_experiments` | `ch12/core/kv_cache_vram.py`<br>`ch12/core/hetero_quantization.py`<br>`ch12/core/consistency_pruning_toy.py` | 多流 KV 显存与 Roofline 带宽模型、按帧移归一化 RTF、三子系统异构量化 SQNR 与少步 MeanFlow/动态剪枝 |
| `13_evaluation-benchmarks-selection.md`<br>第 13 章 · 数据集、榜单与选型验收 | `E13-01`～`E13-16`<br>**16 题** | `codes.chapters.ch13.chapter13_experiments` | `ch13/core/wer_normalizer_traps.py` | 编辑距离与插入幻觉 >100% WER、归一化器 4 pp 幻影漂移、cpWER 最小置换、裁判偏置与硬约束选型 |

### 2.4 前沿扩展专题与三大附录（第 14～21 章，共 95 题 + 关卡 3 验证器）

| 章节文件与主题 | 练习编号与题数 | 零 GPU 运行命令（`-m` 模块路径） | 底层纯 NumPy 算法核（`codes/chapters/...`） | 核心数值与机制验证要点 |
| :--- | :---: | :--- | :--- | :--- |
| `14_spatial-array-enhancement-bridge.md`<br>第 14 章 · 空间音频与阵列前端衔接 | `E14-01`～`E14-14`<br>**14 题** | `codes.chapters.ch14.chapter14_experiments` | `ch14/core/spatial_foa_bridge.py` | AmbiX FOA 主动声强 DOA 与扩散度、单声道 RVQ 空间坍缩、OPD 伪影观测叠加与助听器 <5 ms 梳状墙 |
| `15_continuous-and-diffusion-audio-lm.md`<br>第 15 章 · 连续潜空间与离散扩散 LM | `E15-01`～`E15-14`<br>**14 题** | `codes.chapters.ch15.chapter15_experiments` | `ch15/core/discrete_diffusion_toy.py` | $\sigma$-VAE 防连续漂移、吸收掩码前向转移、连续时间 ELBO 权重、置信度并行解掩与 VRPO 反向方差缩减 |
| `16_safety-watermarking-privacy.md`<br>第 16 章 · 安全、伪造定位、水印与合规 | `E16-01`～`E16-14`<br>**14 题** | `codes.chapters.ch16.chapter16_experiments` | `ch16/core/watermark_forgery_toy.py` | 样本级/潜空间水印嵌入与 RVQ 重编码洗水对比、局部拼接时间戳定位、DET/EER 与 McAdams 声纹匿名 |
| `17_embodied-av-avatars-gui-agents.md`<br>第 17 章 · 数字人、GUI 与 Audio-VLA | `E17-01`～`E17-12`<br>**12 题** | `codes.chapters.ch17.chapter17_experiments` | `ch17/core/multiclock_avatar_vla.py` | 25 Hz 音频 × 30 fps 口型 × 10 Hz 机器人动作多时钟同步、ITU-R BT.1359 口型窗与 VoiceGuard <100 ms 硬件急停 |
| `18_multilingual-clinical-bioacoustics.md`<br>第 18 章 · 声调、临床、神经与生物声学 | `E18-01`～`E18-14`<br>**14 题** | `codes.chapters.ch18.chapter18_experiments` | `ch18/core/tonal_clinical_bio_toy.py` | 普通话四声低码率 $f_0$ 坍塌、语码转换评估、口吃误截、临床混杂因素偏移、80 ms ECoG 解码与轴承 BPFO 故障频谱 |
| `19_appendix-symbols-math.md`<br>附录 A · 全局符号、轴序与数值陷阱 | `E19-01`～`E19-15`<br>**15 题** | `codes.chapters.appendix_a.verify_appendix_a` | `appendix_a/core/numerical_traps.py` | 15 项跨仓高频数值陷阱复现（Softmax 溢出、全掩码 NaN、轴序转置、非 PSD FAD 虚部漂移、CTC 空白 ID 错位等） |
| `20_appendix-guide.md`<br>附录 B · 学习路线、排障树与综合实战 | `E20-01`～`E20-12`<br>**12 题** | `codes.chapters.appendix_b.verify_appendix_b` | `appendix_b/core/cascade_triage.py` | 六级 Voice Agent 故障归因树、端到端系统验收打分与瓶颈根因定量定位 |
| `21_appendix-advanced-math.md`<br>附录 C · 关卡 3 进阶数学工具箱 | `§21.1`～`§21.6`<br>**6 组定理核验** | `codes.chapters.appendix_c.verify_gate3` | 自包含高精度数值验证器（含 Taylor 缩放平方 `expm`） | DPO 配分函数消去、CTMC 半群性质、InfoNCE 互信息下界、FOA $\mathrm{SO}(3)$ Wigner-D、Kingman G/G/1 与 KKT 异构位宽分配 |

---

## 3. 确定性合成音频套组、`io_contracts.py` 与 `--check` 契约（`[A-一手源码核验]`）

语音与全模态教材中的许多核心机制（混叠折叠、相位丢失、RVQ 金属失真、分块接缝爆音、INT4 声码器蜂鸣、FOA 空间坍缩、普通话声调丢失）仅看折线图很难建立感官直觉。本仓库通过确定性纯 NumPy 数学合成构建受控听觉对照实验，全部生成脚本均遵循统一的声学与文件系统契约。

### 3.1 同组共享导出增益与 `io_contracts.py` 前置安全契约（`[A-一手源码核验]`）

直接核验 `codes/chapters/ch00/examples/generate_ch00_audio.py` 与 `codes/chapters/ch00/io_contracts.py`，全仓音频资产严格执行五项铁律：

1. **同组共享显式导出增益（`shared_group_gain_no_per_file_peak_norm`）**：同一对照实验组内的所有 WAV 必须乘以相同的 `export_gain`，不执行逐文件峰值归一化，从而在盲听中忠实保留幅度衰减、量化底噪抬升与过冲削波的相对能量关系；编码前校验 `peak_linear <= 0.999` 防止意外削顶，并施加 20 ms 平方正弦淡入淡出消除首尾爆音。
2. **bit 级确定性 PCM16 编码**：使用双精度 `float64` 合成，经 `np.rint(scaled * 32768.0)`（向偶舍入、无抖动）裁剪至 `[-32768, 32767]` 后写入小端有符号 16-bit WAV，确保 macOS、Linux 与 Windows 生成逐字节一致的 SHA-256 摘要。
3. **安全听觉前端规范**：所有 HTML `<audio>` 标签关闭自动播放，并默认标注“请先调低设备音量，本组为受控教学合成信号”。
4. **`io_contracts.py` 六大文件与 JSON 前置契约**：
   - `validate_parent_chain(path)`：禁止词法父路径穿越（`..`）、拒绝符号链接与硬链接异常，保障生成物仅落盘于普通目录内的单链接普通文件；
   - `validate_asset_directory(directory, members, check=...)`：严格比对目标目录成员集合与预期列表，防止残留孤儿 WAV 或缺少成员；
   - `strict_json_loads(data)`：解析 UTF-8 JSON 时拒绝重复键及 `NaN`/`Infinity` 非有限浮点常量；
   - `same_metadata(actual, expected)`：递归校验类型与值严格相等；
   - `validate_report_destination(path, forbidden_roots=...)` 与 `write_json_report(...)`：先序列化并回读校验，再通过同目录临时文件 `os.replace` 原子发布。
5. **只读 `--check` 校验协议**：运行 `.venv/bin/python -m codes.chapters.chXX.examples.generate_chXX_audio --check` 时，脚本在内存中重新合成全部 WAV，依次比对生成器源文件 SHA-256、`MANIFEST.json` 元数据以及磁盘 WAV 逐字节内容，**全程零写入、零修改**，直接接入 CI 门禁。

### 3.2 全书 15 个确定性合成音频套组清单（当前已生成 102 段 WAV）（`[A-一手源码核验]`）

全书规划至多 120 段确定性合成 WAV，截至当前代码树已完成 **15 章共 102 段 WAV** 与对应 `MANIFEST.json` 的全量生成与只读校验；其余章节（第 1、4、10a、11、13 章、导读/前哨及三篇附录）偏重理论、数据调度或指标，不配独立合成音频：

| 章节目录 | 音频数量 | 生成与 `--check` 脚本路径 | 核心听觉对照机制与典型文件名 |
| :--- | :---: | :--- | :--- |
| `ch00/audio/` | **4** | `codes/chapters/ch00/examples/generate_ch00_audio.py` | 16 kHz 干净扫频 vs 4 kHz 混叠折返；16-bit vs 4-bit 均匀 PCM 量化噪声 |
| `ch02/audio/` | **6** | `codes/chapters/ch02/examples/generate_ch02_audio.py` | 干净元音、STFT COLA 完美重建、40-bin vs 8-bin Mel 逆重建、50 Hz vs 12.5 Hz 步幅压缩 |
| `ch03/audio/` | **8** | `codes/chapters/ch03/examples/generate_ch03_audio.py` | 参考音 vs RVQ `Q=1/2/4`（50～200 bps）渐进清晰、FSQ 3 级 vs 8 级网格、硬切块爆音 vs OLA 平滑拼接 |
| `ch05/audio/` | **6** | `codes/chapters/ch05/examples/generate_ch05_audio.py` | 干净语音、5 dB 低信噪比、静音幻觉诱发段、说话人 A/B 参考与双讲重叠混音 |
| `ch06/audio/` | **6** | `codes/chapters/ch06/examples/generate_ch06_audio.py` | 中性/高兴高基频/低沉慢速韵律对照；CFG `w=1` 欠引导、`w=3` 均衡与 `w=8` 共振峰过冲失真 |
| `ch07/audio/` | **6** | `codes/chapters/ch07/examples/generate_ch07_audio.py` | 兴奋/平静/迟疑副语言情绪、警报+人声与雨声+风铃声学场景、事件先后时序 `A→B` vs `B→A` |
| `ch08/audio/` | **6** | `codes/chapters/ch08/examples/generate_ch08_audio.py` | 和弦目标轨 + 打击乐残差轨 → 混合轨 → SAM Audio 分离目标轨；音画同步 vs 120 ms 音画失步 |
| `ch09/audio/` | **10** | `codes/chapters/ch09/examples/generate_ch09_audio.py` | 200 ms 平滑接话 vs 1200 ms 迟钝 VAD、迟疑误切 vs EOT 保持、回馈词续说 vs 误停、真打断退让、回声自打断循环 vs AEC 干净打断、PersonaPlex 440 Hz Prefill |
| `ch10/audio/` | **6** | `codes/chapters/ch10/examples/generate_ch10_audio.py` | 16 kHz 宽带原声、5% 丢包零填充 vs 线性 PLC 补包、蓝牙 HFP CVSD 8 kHz、PSTN G.711 3.4 kHz 截断与 AEC 回声泄漏 |
| `ch12/audio/` | **8** | `codes/chapters/ch12/examples/generate_ch12_audio.py` | FP32 参考音、混合精度（INT8+FP32 尾层）vs 全 INT4 声码器蜂鸣、编码器 W4A8 vs W4A4 擦音退化、16 步 ODE vs 2 步朴素 Euler 坍缩 vs 2 步 MeanFlow |
| `ch14/audio/` | **8** | `codes/chapters/ch14/examples/generate_ch14_audio.py` | 带噪混响输入、激进降噪音乐噪声、观测叠加平衡、生成式重建、FOA 左右 $\pm 45^\circ$ 双耳渲染 vs 单声道空间坍缩、助听器 12 ms vs 2 ms 梳状滤波 |
| `ch15/audio/` | **6** | `codes/chapters/ch15/examples/generate_ch15_audio.py` | 参考短语、低码率离散蜂鸣、无 $\sigma$-VAE 连续自回归漂移 vs $\sigma$-VAE 稳定生成、离散扩散 2 步 vs 8 步并行解掩 |
| `ch16/audio/` | **8** | `codes/chapters/ch16/examples/generate_ch16_audio.py` | 真实参考、局部拼接篡改、高频对抗扰动、环境音提示注入、波形水印洁净 vs RVQ 重编码被洗掉 vs 潜空间水印存活、McAdams 声纹匿名 |
| `ch17/audio/` | **4** | `codes/chapters/ch17/examples/generate_ch17_audio.py` | 数字人口型同步锚点 vs 120 ms 滞后失步、机器人接触滑动撞击声、车间噪声下 VoiceGuard 急停指令 |
| `ch18/audio/` | **10** | `codes/chapters/ch18/examples/generate_ch18_audio.py` | 普通话四声清晰 vs 低码率声调坍塌、口吃卡顿延长、构音障碍含糊、干咳与哮鸣呼吸音、鸟鸣调频啁啾与 8 kHz 混叠、健康轴承 vs 外圈故障 BPFO 冲击 |

---

## 4. 16 段 CC0 / CC-BY-4.0 真实短语音锚点治理规范（`[A-一手源码核验]`）

纯 NumPy 合成共振峰能够以零版权、零 GPU 成本精准孤立单一物理机制（如混叠或棋盘格噪声），但机械合成音质与自然人声存在明显差距。按照 [`THIRD_PARTY.md`](../THIRD_PARTY.md) 确立的双轨听觉架构，全书在保持合成套组主体的同时，规划引入 **16 段 SHA-256 锁定的真实短语音锚点（每段 2～4 秒）**，用于补齐自然口语听感参照（涵盖干净朗读、普通话声调、中英混说、背景噪声、自然回馈词与轻微混响等典型工况）。

每段真实音频锚点在合入仓库前，必须同时满足六项硬性准入与登记要求：

1. **许可白名单**：音源仅限 **CC0 1.0**（如 Mozilla Common Voice 公共领域子集）或 **CC-BY-4.0**（如 LibriSpeech、FLEURS 及明确标注 CC-BY 的 AISHELL-3/VoxPopuli 摘录），拒绝引入任何 **CC-BY-NC**（如 Emilia、WenetSpeech、Expresso）或需签署机构协议的付费/门控语料（如 Fisher、Switchboard、IEMOCAP、CANDOR）。
2. **时长与体积上限**：严格裁切为 2～4 秒教学短片段，统一单声道 16 kHz / 24 kHz PCM16 编码，不存储完整长录音，兼顾仓库体积与合理教学演示边界。
3. **保留原许可声明**：在 [`THIRD_PARTY.md`](../THIRD_PARTY.md) 中逐条保留原始许可文本与完整署名，不对第三方录音套用仓库自身的 MIT 或 CC BY-NC-SA 4.0 再许可。
4. **六字段溯源锁表**：每条锚点须在 `MANIFEST.json` 与 `THIRD_PARTY.md` 同步登记：`原始下载 URL`、`精确许可证标识`、`裁剪起止秒数（start_s, end_s）`、`WAV 文件 SHA-256`、`完整作者/语料署名` 与 `关联教学章节与对比目标`。
5. **共享增益与禁止二次修音**：真实锚点若与降噪/量化/编解码对照样本同组呈现，同样适用同组共享导出增益契约，不隐蔽施加响度最大化处理。
6. **只读完整性验证**：真实锚点一经锁入 `MANIFEST.json`，由质量门禁校验磁盘字节与登记哈希一致，防止无意覆盖或重编码失真。

---

## 5. 六个免安装离线浏览器互动实验室与校验指南（`[A-一手源码核验]` / `[C-隔离环境复现配方]`）

`assets/readme/lab/` 目录已完整发布 **6 个单文件、零构建、零 CDN、可双击离线运行的双语浏览器互动实验室**：含 **5 个音频/WebAudio 实验室**（`lab01`、`lab03`、`lab04`、`lab05`、`lab06`）与 **1 个纯视觉多流调度实验室**（`lab02`），全部通过 `node assets/readme/lab/export-labs.mjs --check --verbose` 验证。

六个实验室共享四项工程约束：暖色高对比度无障碍配色、兼容 `file://` 的 `?lang=zh|en` 实时双语切换、全部含音频实验禁用自动播放并锁定固定导出增益（附音量安全提示），以及至少一个一键触发的**“关键反例”**开关。

### 5.1 六大浏览器实验室与“关键反例”全景对照表

| 编号与文件路径 | 当前状态 | 关联章节 | 实装交互控件与可视化画布 | 强制“关键反例”开关（实测 / 规格） | 对应 Python 交叉验证核 |
| :--- | :---: | :---: | :--- | :--- | :--- |
| **Lab 1**<br>`assets/readme/lab/lab01_mel_rvq_codec.html` | 已发布 | `00a`、第 2、3、18 章 | `原始参考 (PCM) / Q=1 / Q=2 / Q=4 / Q=8` 切换按钮 + `toneToggle` 普通话四声复选框；固定增益 `0.28` 本地 16 kHz PCM16 WAV 试听；$f_0$/$F_1$ 量化轨迹画布与码率 / 谱重建 SNR / 基频保留指标 | **“切换为普通话四声声调轮廓”**：在 `Q=1 (75 bps)` 极低码率下，连续上升/全降基频被压成 2 档粗糙阶梯（`F0=26.9%`），听感上声调严重坍塌 | `ch02/core/stft_mel.py`<br>`ch03/core/vq_rvq_fsq.py`<br>`ch18/core/tonal_clinical_bio_toy.py` |
| **Lab 2**<br>`assets/readme/lab/lab02_delay_pattern_tmrope.html` | 已发布 | 第 4 章 | `Flatten / Parallel / MusicGen Delay / Moshi RQ-Depth / Qwen3 3D TMRoPE` 五模式 + 时长预设（`30 s / 120 s / 600 s`）+ 单步/自动步进/重置 + `ceToggle`；$T \times Q$ 因果锥网格与 40 ms 3D TMRoPE 时钟画布（**纯视觉调度，无音频**） | **“将 30 s 扩展至 10 min，并使用 75 Hz × 8 码本 Flatten 展平”**：序列暴涨至 360,000 步（175.8 GiB MHA KV Cache，相对 30 s 膨胀 20×，自注意力 FLOPs 暴涨 400×） | `ch04/core/delay_pattern.py`<br>`ch04/core/rope_tmrope.py` |
| **Lab 3**<br>`assets/readme/lab/lab03_flow_matching_ode.html` | 已发布 | 第 6、8、12 章 | `OT-CFM / VP-SDE / 2-step MeanFlow` 三范式 + NFE 滑块（`1–32`）与快捷档位（`1, 2, 4, 8, 16, 32`）+ CFG 滑块（`1.0–8.0`）+ Oracle 参考音开关 + 双反例复选框；2D 共振峰 $(F_1, F_2)$ 轨线与频谱双画布 + 固定增益 `0.24` 元音试听 | **双反例**：A. **拉满 CFG $w_{\mathrm{cfg}}=8.0$** 触发共振峰过冲与刺耳金属削波（`clip=42.0%`）；B. **2 步朴素 Euler 弯曲扩散坍缩**（切至 2 步 MeanFlow 即时对比） | `ch08/core/flow_matching_dit.py`<br>`ch12/core/consistency_pruning_toy.py` |
| **Lab 4**<br>`assets/readme/lab/lab04_duplex_latency_bargein.html` | 已发布 | `00a`、第 9、10 章 | `级联管线 (1150 ms)` vs `原生全双工 (320 ms)` 架构切换 + `发送一轮提问 / 立即打断 / 重置` 按钮 + `cafeToggle` 咖啡馆噪声回馈词复选框；五态机面板、分阶段 V2V 延迟瀑布（标示 200 ms 人类轮次间隔）、回滚事件日志与固定低增益 `0.06` WebAudio 首包提示音 | **“咖啡馆噪声 + 用户说‘嗯/对’回馈词（非真实打断）”**：级联能量 VAD 立刻触发 `false_barge_in` 误切并截断 620 ms，原生全双工进入 `DUAL` 平滑续说 | `ch09/core/duplex_state_machine.py`<br>`ch09/core/vad_eot_hangover.py`<br>`ch10/core/latency_simulator.py` |
| **Lab 5**<br>`assets/readme/lab/lab05_grpo_diffro_alignment.html` | 已发布 | 第 11 章、附录 C | GRPO / GSPO / DiffRO / DuplexPO 模式；组大小 $G$、Gumbel 温度 $T_g$、FCDR 权重与实时四画布及共振峰发声 | **双反例**：A. **全同奖励零方差坍塌**（$\sigma_R=0 \Rightarrow \hat{A}_j \equiv 0$）；B. **过度优化 WER reward hacking**（实听机械单调韵律） | `ch11/core/grpo_dpo_diffro_toy.py` |
| **Lab 6**<br>`assets/readme/lab/lab06_quantization_vram_spatial.html` | 已发布 | 第 12、14 章 | 7B/30B-A3B 预设；三子系统独立精度选择（LLM/编码器/声码器）与显存并发估算；FOA 2D 方位罗盘与双耳试听 | **双反例**：A. **声码器全 INT4 量化**（PESQ 跌至 2.32 并实听金属电流底噪）；B. **立体声下混单声道**（FOA 方位完全坍缩） | `ch12/core/kv_cache_vram.py`<br>`ch12/core/hetero_quantization.py`<br>`ch14/core/spatial_foa_bridge.py` |

### 5.2 自动化校验契约与 Node.js ↔ Python 数学内核交叉验证（`[A-一手源码核验]`）

全书全部 **6 个实验室（`lab01`～`lab06`）**均已将纯数学与 DSP 逻辑完整隔离在独立的 `<script id="lab-model">` 代码块中，分别导出确定性模型对象 **`Lab1`～`Lab6`**。仓库内置零外部依赖的 Node.js（v20/v22+）验证契约脚本 [`assets/readme/lab/export-labs.mjs`](../../../../assets/readme/lab/export-labs.mjs)，在沙盒 `vm.Context` 与轻量级 DOM/Canvas/AudioContext 模拟环境中一次性完成三类验收：

1. **离线与听觉安全门禁**：校验 0 外链 CDN、0 自动播放或初始化期自动发声，且全部 5 个含音频实验室均展示音量安全提示并守住固定共享导出增益；
2. **数值与声学不变量**：直接执行 `Lab1`～`Lab6` 核验 RVQ SNR 阶梯、Delay Pattern 与 10 min Flatten 步数/KV 显存、OT-CFM/CFG 削波率、1150 ms vs 320 ms 打断状态机、GRPO 零方差与 GSPO 方差压缩、T-Mimi PESQ 与 FOA 单声道坍缩；
3. **双语零泄漏验收**：以 `?lang=en` 遍历全部模式与反例开关，断言标题、DOM、`aria-label` 与所有 Canvas `fillText/strokeText` 输出均为 **0 残留 CJK 字符**。

```bash
# 规范一键全量核验 6 个实验室（含详细数值与 ?lang=en 零 CJK 报告）
node assets/readme/lab/export-labs.mjs --check --verbose
```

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
  steps_375_8: ctx.__MODEL.delayScheduleSteps(375, 8),
};
console.log(JSON.stringify(res));
' | .venv/bin/python -c '
import json, sys
from codes.chapters.ch04.core.delay_pattern import generalized_delay_schedule, make_delay_offsets
js = json.load(sys.stdin)
grid = generalized_delay_schedule(375, make_delay_offsets(8, mode="delay"))
assert js["steps_375_8"] == js["delay_30s"]["steps"] == grid.shape[0] == 382
print("Node Lab2 <-> Python generalized_delay_schedule parity OK:", grid.shape)
'
```

---

## 延伸与关联导航

- 从零 GPU 练习进阶到端到端生产实战（工作坊 1：亚 400 ms WebRTC + MCP 语音智能体；工作坊 2：双语 Omni LoRA 微调与量化部署）：详见 [手册 07 · 端到端 Voice Agent 与 Omni 微调综合实战](07_capstone_voice_agent_and_omni_sft.md)。
- 全书 25 章、8 篇手册、143 张双语插图与 88 份报告权威总清单：详见 [`scripts/book_manifest.json`](../../../../scripts/book_manifest.json) 与 [`COVERAGE.md`](../COVERAGE.md)。
- 第三方组件与真实短语音锚点许可登记：详见 [`THIRD_PARTY.md`](../THIRD_PARTY.md)。
- 评测红线、全量定量榜单快照与四层许可审计：详见 [手册 06 · 语料、榜单、许可与勘误总账](06_benchmarks_errata_and_licenses.md)。
