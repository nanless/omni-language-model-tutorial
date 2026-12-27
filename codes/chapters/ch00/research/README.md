# 源码剖析与 GPU 实战手册总索引（HB-00）

🌐 **简体中文** ｜ [English](../research_en/README.md)

> **初学者四问导读卡**
>
> - **什么时候看这篇**：读完正文导读或准备把教科书公式落到微玩具、真实开源仓库、实战营、GPU 环境或端侧设备时，先从这里查路由。
> - **看完能解决什么**：3 分钟按手头硬件定位最合适的起步手册，并理清正文 26 章、14 套微玩具、Audio Pack v2、4 座实战营与底层代码目录的对应关系。
> - **10 分钟最小跑通路径**：先在仓库根目录执行 `.venv/bin/python scripts/omni_lab.py doctor` 完成环境体检，再试跑 `omni_lab.py toy 02` 与 `omni_lab.py workshop smoke`；有 GPU 时再按 §4 建仓外隔离 `uv` 环境跳转目标手册。
> - **什么情况可以先跳过**：如果你已经知道要查哪篇专题手册（例如直接做编解码或微调排障），可跳过总览直奔 §3 表格里的对应链接。

本目录存放全书 **8 篇源码与 GPU 实战手册**，与全书 **26 篇主文档、169 张双语原理图与 99 份量化 JSON 报告（729 路径 / 54 预言机）、45 对章节教学 SVG 与 47 对系统架构框图 SVG、338 道可运行练习、14 套 Karpathy 式可听崩塌微玩具（[`codes/toys/`](../../../toys/README.md)）、4 座零 GPU 兼容端到端实战营（[`workshops/01..04/`](../../../../workshops/README.md)）、Audio Pack v2（[`assets/audio/v2/`](../../../../assets/audio/v2/README.md)，37 段 16 kHz 资产）+ 既有 18 段真实音频母源 / 9 段 LibriVox 切片 / 18 套 112 段 WAV、17 枚离线交互工具（6 个综合实验室 + 11 枚分章微仿真器）、268 个锁定上游仓库及 36 个纯 NumPy 内核**配套。全量模型谱系、同口径 SOTA 榜单与三轨成本统一托管于交互式 **[全景生态看板（ecosystem.html）](../../../../site/ecosystem.html#tab-sota)**（由 [`reports/snapshots/2026-12.json`](../../../../reports/snapshots/2026-12.json) 与 [`SOURCES.lock.json`](../SOURCES.lock.json) 单源渲染）。

> **信息截止日期：2026-12-25**。本目录核查截至 `2026-12-25` 发布的全双工 API 与开源模型，包括 `gemini-live-1/duplex-1`、`gpt-live-1.2`、`Meta Muse Realtime Voice`、`Voxtral 3.1`、`ZONOS3-Small`、`LongCat-AudioDiT2`、`Hy-SimulMT` 与 `Ming-3.0`。语音模型的接口状态、实验版本和实际测量日期分开标注。

> **统一语义命令行入口（`scripts/omni_lab.py` / `omni-lab`）与底层兼容代码目录速查**：为保持历史测试与脚本导入稳定，物理目录名沿用初始编号，日常学习与验证统一推荐使用语义命令 `.venv/bin/python scripts/omni_lab.py <doctor|toy|check|workshop|list|labs|run|audio>`，无需记忆底层包偏移：
>
> | 现行正文编号与主题 | 兼容代码/音频目录 (`code_pkg`) | 现行正文编号与主题 | 兼容代码/音频目录 (`code_pkg`) |
> | :--- | :---: | :--- | :---: |
> | `00a`、`Ch 00–03`（数学/定义/前端/Codec） | `ch00`～`ch03`（一致） | `Ch 12`（SFT 与离线偏好） / `Ch 13`（在线音频 RL） | **`ch10`**（双章共用） |
> | `Ch 04`（ASR/同传/说话人） | **`ch05`** | `Ch 14`（流式推理与端侧） | **`ch13`** |
> | `Ch 05`（TTS 语音生成） | **`ch06`** | `Ch 15`（评测与选型） | **`ch14`** |
> | `Ch 06`（多流全模态主干） | **`ch04`** | `Ch 16`（安全、水印与合规） | **`ch17`** |
> | `Ch 07–08`（音频理解 / 音乐音效 AV） | `ch07`～`ch08`（一致） | `Ch 17`（连续与离散扩散 LM） | **`ch16`** |
> | `Ch 09`（全双工对话） | **`ch11`** | `Ch 18`（空间音频与阵列桥接） | **`ch15`** |
> | `Ch 10`（Voice Agent 工程） | **`ch12`** | `Ch 19`（具身数字人与 GUI） | **`ch18`** |
> | `Ch 11`（数据工程与多模态预训练） | **`ch09`** | `Ch 20`（临床、神经与科学声学） / `App A–C` | **`ch19`** / `appendix_a..c` |

> **初学者阅读约定**：[`HB-01`](01_codecs_and_tokenizers.md#sec-1)～[`HB-04`](04_serving_edge_and_voice_agents.md#sec-1) 聚焦**“20 行最小可运行 Hello-World → 核心源码逐行解剖 → 关键参数红线表 → 隔离复现配方”**，全量模型谱系与同口径参考大表统一归口 [全景生态看板（ecosystem.html）](../../../../site/ecosystem.html#tab-sota) 与 [`HB-06`](06_benchmarks_errata_and_licenses.md#sec-0)。

---

## 1. 按硬件条件 3 分钟起步路由（初学者入口）

| 硬件档位 | 适用设备 | 首选起步路径 | 本档位可跑通的里程碑 |
| :--- | :--- | :--- | :--- |
| **Tier 0 · 0 GPU 普通笔记本** | 任意 macOS / Linux / Windows 笔记本（纯 CPU 或 Apple Silicon） | `omni-lab doctor` → `omni-lab toy 01..14` → [`HB-05`](05_exercises_audio_and_labs.md#sec-1) → [`workshops/01..04/`](../../../../workshops/README.md)（`--mode cpu-offline`）→ [`HB-01`](01_codecs_and_tokenizers.md#sec-1) CPU 检查 | 跑通 14 套可听崩塌微玩具、338 道练习、4 座实战营 20 项冒烟测试与 Audio Pack v2 盲听；在 CPU 上运行 Mimi 或 Pocket TTS |
| **Tier 1 · 单卡 16–24 GiB GPU** | RTX 4090 / A10G / L4 / T4 单卡工作站或云实例 | [`HB-02`](02_asr_tts_and_omni_models.md#sec-1) 旗舰推理 → [`HB-03`](03_training_sft_and_rl_recipes.md#sec-1) 单卡 LoRA SFT → [`HB-04`](04_serving_edge_and_voice_agents.md#sec-1) Serving 与异构量化 | 跑通 `Granite 5.0` / `CosyVoice 3` / `F5-TTS` / `MiDashengLM-7B`；完成 3 样本 10 分钟过拟合预检与单卡 LoRA；部署单卡 `vLLM` 与量化 |
| **Tier 2 · 多卡 4×/8× A100/H100** | 多卡训练节点或高显存推理集群（48–80 GiB/卡） | [`HB-03`](03_training_sft_and_rl_recipes.md#sec-2-5) GRPO/GSPO/DiffRO → [`HB-04`](04_serving_edge_and_voice_agents.md#sec-5) 解耦 `vLLM-Omni` | 复现 `Qwen3-Omni-30B-A3B` ZeRO-3 / Megatron MoE、`verl-omni` 分布式 RL，以及 Thinker/Talker 解耦 `vLLM-Omni` 与 `Gander` |
| **Tier 3 · 上线审计与端到端交付** | 准备进入生产灰度或商用发布的工程团队 | [`HB-06`](06_benchmarks_errata_and_licenses.md#sec-0) 许可与评测方法论 → [全景生态看板](../../../../site/ecosystem.html#tab-license) → [`HB-07`](07_capstone_voice_agent_and_omni_sft.md#sec-1) 4 营生产签收 | 完成四层开源许可红绿灯核验、规避 NC 数据传染与基准漂移，交付亚 400 ms WebRTC + MCP 语音智能体与双语微调闭环 |

---

## 2. 纯 NumPy 内核、微玩具与实战手册仓库桥梁

| 正文核心主题与章节 | 纯 NumPy 核 / 微玩具 | 上游仓库与实战营 | 入口手册 |
| :--- | :--- | :--- | :--- |
| 梅尔谱、因果感受野与神经编解码（第 2～3 章） | `ch02/ch03` 核；`toy01`–`toy03` | `kyutai-labs/moshi`、`neuphonic/neucodec`、`Qwen3-TTS`；`workshops/02` | [`HB-01`](01_codecs_and_tokenizers.md#sec-1) |
| 流式 ASR、流匹配 TTS 与音频理解（第 4～8 章） | `ch05/ch06/ch08` 核；`toy04`–`toy06`、`toy13` | `CosyVoice`、`F5-TTS`、`pocket-tts`、`Qwen3-Omni` | [`HB-02`](02_asr_tts_and_omni_models.md#sec-1) |
| 数据清洗、抗遗忘微调与音频 RL（第 11～13 章） | `ch09/ch10` 核；`toy08`–`toy09` | `ms-swift`、`verl-omni`、`Amphion`、`trl`；`workshops/03` | [`HB-03`](03_training_sft_and_rl_recipes.md#sec-1) |
| 全双工状态机、Serving 与安全（第 9–10、14、16 章） | `ch11/ch12/ch13/ch17` 核；`toy07`、`toy10`–`toy12`、`toy14` | `MiniCPM-V`、`llama.cpp-omni`、`vllm-omni`、`pipecat`；`workshops/01 & 04` | [`HB-04`](04_serving_edge_and_voice_agents.md#sec-1) |

---

## 3. 8 篇手册总览（26 篇主文档 + 8 篇手册 + 4 营实战架构）

| 编号 | 文件 | 对应主文档 | 主题与核心源码对象 | 状态 |
| :--- | :--- | :--- | :--- | :---: |
| **HB-00** | [`README.md`](README.md)（本页） | 全书总览 | 硬件分级路由、`omni-lab` 统一命令、47 张架构框图总索引、微玩具与实战营总导航 | 已发布 |
| **HB-01** | [`01_codecs_and_tokenizers.md`](01_codecs_and_tokenizers.md#sec-1) | 第 2～3 章 | `Mimi`、`S3 Tokenizer`、`X-Codec 2.0`、`Qwen3-TTS-12Hz`、`FocalCodec`、`MOSS-Audio-Tokenizer`、`NeuCodec` 源码与声码器对照 | 已发布 |
| **HB-02** | [`02_asr_tts_and_omni_models.md`](02_asr_tts_and_omni_models.md#sec-1) | 第 4～8 章 | 流式 ASR 源码解剖、`Pocket TTS`、`Granite 5.0 TurboCTC`、`CosyVoice 3`、`Qwen3-Omni`、`AF-Next`、`MiDashengLM`、`SAM Audio` | 已发布 |
| **HB-03** | [`03_training_sft_and_rl_recipes.md`](03_training_sft_and_rl_recipes.md#sec-1) | 第 11～13 章 | 3 样本过拟合预检、`ms-swift`（LoRA / ZeRO-3 死锁 / Megatron MoE / GRPO / GSPO）、`verl-omni`、`Emilia-Pipe`/`Lhotse` 与排障 | 已发布 |
| **HB-04** | [`04_serving_edge_and_voice_agents.md`](04_serving_edge_and_voice_agents.md#sec-1) | 第 9～10、14 章 | `MiniCPM-o 4.5`、`llama.cpp-omni`、`Gander`、`vLLM-Omni`、`SGLang-Omni`、`VoxServe`、异构量化与 `LiveKit`/`Pipecat`/MCP | 已发布 |
| **HB-05** | [`05_exercises_audio_and_labs.md`](05_exercises_audio_and_labs.md#sec-1) | 第 0～20 章与附录 A–C | `omni-lab doctor/toy/check/workshop`、14 套微玩具、338 题 + 12 道 `CAP` 设计大题、Audio Pack v2（37 段）+ 112 段 WAV、17 枚浏览器工具（6 综合 + 11 微仿真器）与 4 座实战营 | 已发布 |
| **HB-06** | [`06_benchmarks_errata_and_licenses.md`](06_benchmarks_errata_and_licenses.md#sec-0) | 第 15 章及全书 | 60 秒赛道选型与红绿灯、评测防漂移方法论、安全护栏与隐私匿名、`L01`–`L29` 四层许可审计总账，直连 `ecosystem.html` | 已发布 |
| **HB-07** | [`07_capstone_voice_agent_and_omni_sft.md`](07_capstone_voice_agent_and_omni_sft.md#sec-1) | 第 9～16 章与附录 B | 顶层 [`workshops/01..04/`](../../../../workshops/README.md) 4 座实战营总控手册：全双工 MCP、红线 CI、双语清洗 SFT 回拼与流式水印急停 | 已发布 |

---

## 4. 环境隔离约定与常见安装排障

仓库根目录的 `.venv` 面向 `Python >= 3.10`（推荐 `3.12+`），仅锁定零 GPU 轻量依赖，用于保障 14 套微玩具、338 道练习、4 座实战营 `--mode cpu-offline` 与离线构建的确定性。复现 PyTorch/CUDA、`vLLM-Omni`、`ms-swift`、`llama.cpp-omni` 或 `LiveKit`/`Pipecat` 时，请在仓库外创建独立 `uv` 环境，不要反向装进主 `.venv`：

```bash
# 在仓库外部创建隔离 GPU 复现环境（独立于根目录 .venv）
uv venv ~/venvs/omni-layer2 --python 3.11
source ~/venvs/omni-layer2/bin/activate
```

| 常见安装与运行障碍 | 触发原因 | 快速排查与修复方法 |
| :--- | :--- | :--- |
| **PyTorch 与系统 CUDA 驱动不匹配** | 默认 PyPI 轮子自带的 CUDA 运行时高于宿主显卡驱动 | 先执行 `nvidia-smi` 查看最高支持 CUDA 版本，再加 `--index-url https://download.pytorch.org/whl/cu124` |
| **Hugging Face 权重下载超时** | 跨国链路抖动或未启用持久化缓存 | 设置 `export HF_HOME=~/cache/hf` 与镜像 `export HF_ENDPOINT=https://hf-mirror.com` |
| **Apple Silicon 报 `MPS` 算子不支持** | 部分音频重采样、复数 FFT 或 1D 卷积未覆盖 Metal 后端 | 设置 `export PYTORCH_ENABLE_MPS_FALLBACK=1`，或改用原生 `mlx-audio` / `llama.cpp-omni` |
| **`transformers` 主版本跨模型冲突** | `Qwen2-Audio` 依赖 `4.48.*`，而 `Qwen3-ASR`/`Qwen3-Omni` 要求 `>=4.50` | 按模型家族拆分独立 `uv venv`（详见 [`HB-03`](03_training_sft_and_rl_recipes.md#sec-1-2) §1.2） |

---

## 5. 四级证据徽章、文献查证与维护者治理入口

- **`[A-一手源码核验]`**：对照锁定提交或本地权威源码逐行核对架构、类名与张量形状。
- **`[B-官方文档与论文]`**：核验自原始 arXiv 论文、官方技术报告或官方 API 文档。
- **`[C-隔离环境复现配方]`**：提供可直接运行的 CLI / YAML / Python 最小配方（需独立 GPU 或客户端环境）。
- **`[D-仅索引登记]`**：仅登记于 [`SOURCES.lock.json`](../SOURCES.lock.json)，尚未执行本地编译或权重拉取。

> **文献查证与维护者治理**：全书活跃题录登记 831 个 arXiv 编号（[`reports/reference_titles.json`](../../../../reports/reference_titles.json)、[`claim_readings.json`](../../../../reports/claim_readings.json)、[`paper_readings.tsv`](../../../../reports/paper_readings.tsv)），核查方法见 [`docs/evidence-review.md`](../../../../docs/evidence-review.md)。面向仓库维护者的 **21 条永久 CI 禁用 arXiv 编号黑名单、6 项退役缩写、18 组仓库迁移路径与引用勘误治理细则**归档于 **[`docs/maintainers/denylist-and-governance.md`](../../../../docs/maintainers/denylist-and-governance.md)**。

### 5.1 全书 47 张系统架构框图总索引表（`ARCH-01` ～ `ARCH-47`）

全书配备 **47 张原生双语系统架构框图 SVG**（正文 Vol.1/Vol.2 含 31 张 `ARCH-01..30` 与 `ARCH-47`，Vol.2 研究手册含 16 张 `ARCH-31..46`），统一采用五色角色与三类连线文法，支持纸质版、离线站点与 GitHub 一页速查：

| 编号 | 覆盖系统 | 归属章/手册精准链接 | 核心设计要点 |
| :-: | :--- | :--- | :--- |
| **ARCH-01** | `WavLM` / `BEST-RQ` / `BEATs` / `EAT` & `MERT` | [第 2 章 §2.3](../../../../chapters/02_acoustic-frontends-ssl.md#sec-2-3) | 四大自监督听觉编码器掩码预测、随机投影量化与音乐频谱预训练对照 |
| **ARCH-02** | `AuT` / `SALMONN` / `Voxtral` + 五类适配器 | [第 2 章 §2.4](../../../../chapters/02_acoustic-frontends-ssl.md#sec-2-4) | 端到端听觉前端经线性拼接、卷积、Q-Former 与交叉注意力压帧接入 LLM |
| **ARCH-03** | `EnCodec` / `DAC` / `S3` / `X-Codec 2.0` / `Voxtral Codec` | [第 3 章 §3.2](../../../../chapters/03_neural-codecs-tokenizers.md#sec-3-2) | 三代神经音频编解码从多级 RVQ 到 8D FSQ 单码本与语义声学混合量化演进 |
| **ARCH-04** | `Mimi` / `MOSS-Audio-Tokenizer` / `FocalCodec` | [第 3 章 §3.3](../../../../chapters/03_neural-codecs-tokenizers.md#sec-3-3) | Mimi 12.5 Hz 并行 Split-RVQ 解剖及无卷积因果 CAT、单流 BSQ 现役对照 |
| **ARCH-05** | `Whisper` / `Parakeet-TDT` / `Granite TurboCTC` / `Qwen3-ASR` | [第 4 章 §4.1](../../../../chapters/04_asr-translation-speaker.md#sec-4-1) | 四代 ASR 从 AED、跳步 Transducer、超高吞吐 CTC 到多语 LLM-ASR 全貌 |
| **ARCH-06** | `ReDimNet` / `Sortformer` / `PSE` / `AV-TSE` | [第 4 章 §4.4](../../../../chapters/04_asr-translation-speaker.md#sec-4-4) | 声纹注册提取、流式到达序说话人日志与视听目标说话人提取三合一闭环 |
| **ARCH-07** | `CosyVoice 2/3` / `Qwen3-TTS-12Hz` / `VALL-E` | [第 5 章 §5.1](../../../../chapters/05_tts-speech-generation.md#sec-5-1) | 自回归与混合流式 TTS 两代旗舰：25 Hz FSQ 流匹配对比 12.5 Hz 因果直解 |
| **ARCH-08** | `F5-TTS` / `MaskGCT` / `ZipVoice` / `Kokoro-82M` | [第 5 章 §5.2](../../../../chapters/05_tts-speech-generation.md#sec-5-2) | 非自回归 OT-CFM、双阶段掩码并行生成与端侧轻量极速发声三路线 |
| **ARCH-09** | `LLaMA-Omni 1/2` / `Mini-Omni 1/2` | [第 6 章 §6.1](../../../../chapters/06_multistream-omni-architectures.md#sec-6-1) | 早期并行解耦流式语音对话双星：文本先导驱动多码本并行发声 |
| **ARCH-10** | `GLM-4-Voice` / `Step-Audio 2` / `Kimi-Audio` / `MiMo-Audio` | [第 6 章 §6.2](../../../../chapters/06_multistream-omni-architectures.md#sec-6-2) | 四大统一主干在文本-语音交错、连续与离散双轨及双头输出间的拓扑权衡 |
| **ARCH-11** | `Qwen2.5-Omni` → `Qwen3-Omni` → `Qwen3.5-Omni` | [第 6 章 §6.3](../../../../chapters/06_multistream-omni-architectures.md#sec-6-3) | 三代 Thinker-Talker 演进：MoE 稀疏化、3D TMRoPE 时钟与 Gated DeltaNet |
| **ARCH-12** | `CLAP` / `SALMONN` / `Qwen2-Audio` / `AF3` / `Emotion2Vec` | [第 7 章 §7.1](../../../../chapters/07_audio-understanding-reasoning.md#sec-7-1) | 对比检索、通用长音频理解与副语言韵律情感四路感知拓扑对照 |
| **ARCH-13** | `Step-Audio-R1 / R1.5` / `AudioSAE` | [第 7 章 §7.4](../../../../chapters/07_audio-understanding-reasoning.md#sec-7-4) | 声学锚定 MGRD 反倒置 CoT、Rubric RLHF 与稀疏自编码器推理期干预 |
| **ARCH-14** | `MusicGen` / `Stable Audio` / `DiffRhythm` / `ACE-Step 1.5` | [第 8 章 §8.1](../../../../chapters/08_music-sfx-av-generation.md#sec-8-1) | 全曲音乐与宽带音效生成：延迟自回归、潜扩散、非自回归流与混合规划 DiT |
| **ARCH-15** | `dGSLM` / `OmniFlatten` / `LSLM` | [第 9 章 §9.3](../../../../chapters/09_full-duplex-dialogue.md#sec-9-3) | 全双工三大奠基原型：双塔交叉注意力、单序列交错展平与双通道融合 |
| **ARCH-16** | `Moshi` / `PersonaPlex-7B` | [第 9 章 §9.3](../../../../chapters/09_full-duplex-dialogue.md#sec-9-3) | 12.5 Hz 双流锁步主干 + 深度解码器闭环与 PersonaPlex 三刀角色控制增量 |
| **ARCH-17** | `MiniCPM-o 4.5 (9B)` 1 Hz TDM | [第 9 章 §9.3](../../../../chapters/09_full-duplex-dialogue.md#sec-9-3) | 1 秒主动视听时间分片单元、控制原语先出与异步 TTS 流水整机解剖 |
| **ARCH-18** | `Freeze-Omni` / `VITA-1.5` / `FlexDuo` | [第 9 章 §9.3](../../../../chapters/09_full-duplex-dialogue.md#sec-9-3) | 冻结主干挂状态边车、双实例热切监听与外置 Idle 过滤三联对照 |
| **ARCH-19** | `SyncLLM` / `SALMONN-omni` / `VoiceChat` / `DuplexSLA` | [第 9 章 §9.3](../../../../chapters/09_full-duplex-dialogue.md#sec-9-3) | 墙钟同步块抗抖、免码本连续流、双分辨率编码与三通道并行工具全双工 |
| **ARCH-20** | `AEC` → `VAD` → `EOT/VAP` → 五态 FSM | [第 9 章 §9.2](../../../../chapters/09_full-duplex-dialogue.md#sec-9-2) | 全双工前级声学感知与控制内化闭环：回声参考、滞回门限与回馈词判别 |
| **ARCH-21** | `LiveKit` / `Pipecat` / `TEN` Voice Agent 栈 | [第 10 章 §10.1](../../../../chapters/10_voice-agent-engineering.md#sec-10-1) | WebRTC 媒体传输、语义端点、持久化记忆与词级时间戳三元回滚闭环 |
| **ARCH-22** | `WebDataset` / `Lhotse` / `varlen` + 五阶段预训练 | [第 11 章 §11.3](../../../../chapters/11_data-engineering-and-multimodal-pretraining.md#sec-11-3) | 动态时长分桶与块对角无填充序列打包接力四模态渐进预训练 |
| **ARCH-23** | 多流 SFT 掩码 / `MoLoRA` / `DPO` vs `SimPO` vs `KTO` | [第 12 章 §12.1](../../../../chapters/12_multimodal-sft-and-preference.md#sec-12-1) | 文本回放与模块化 LoRA 抗遗忘栈及离线偏好时长偏置校正 |
| **ARCH-24** | `verl-omni` / `GRPO-GSPO` / `DiffRO` / `DuplexPO` | [第 13 章 §13.1](../../../../chapters/13_audio-reinforcement-learning.md#sec-13-1) | 异步 Rollout 在线 RL、直通可微声学奖励、流匹配 SDE 与全双工窗口对齐 |
| **ARCH-25** | `vLLM-Omni` / `SGLang-Omni` / `VoxServe` | [第 14 章 §14.2](../../../../chapters/14_streaming-serving-edge.md#sec-14-2) | 云端全模态 Serving 双范式：跨卡阶段三池隔离对比单卡 SM 空间切分 |
| **ARCH-26** | 深度伪造检测 / `TFL` 定位 / 三代抗 Codec 水印 | [第 16 章 §16.2](../../../../chapters/16_safety-watermarking-privacy.md#sec-16-2) | 毫秒级局部篡改定位与波形、潜空间、离散词表三代抗重编码水印闭环 |
| **ARCH-27** | `MELLE` / $\sigma$-VAE / `DIFFA-2` / 块扩散 LM | [第 17 章 §17.2](../../../../chapters/17_continuous-and-diffusion-audio-lm.md#sec-17-2) | 范式 F 双路线：免离散码本连续潜空间自回归与吸收态掩码并行离散扩散 |
| **ARCH-28** | 物理阵列 / `Spatial AuT` / 开放式助听器 | [第 18 章 §18.1](../../../../chapters/18_spatial-array-enhancement-bridge.md#sec-18-1) | 一阶全景声 FOA 保相桥接全模态 LLM 与 `≤ 5 ms` 助听器梳状延迟墙 |
| **ARCH-29** | `TaoAvatar` / `UITron-Speech` / `Audio-VLA` | [第 19 章 §19.2](../../../../chapters/19_embodied-av-avatars-gui-agents.md#sec-19-2) | 24 kHz 音频主时钟协同 30 fps 数字人、看屏 GUI 确认门与具身急停回路 |
| **ARCH-30** | 临床声学 / `SPARC` / 10 ms BCI / 工业轴承 | [第 20 章 §20.1](../../../../chapters/20_clinical-neuro-and-scientific-acoustics.md#sec-20-1) | 非典型语音去混杂、构音运动学反演、瞬时脑机解码与高频生物工业声学 |
| **ARCH-31** | `Mimi` / `NeuCodec` / `S3Tokenizer` 轴序契约 | [HB-01 §2.3](01_codecs_and_tokenizers.md#sec-2-3) | 跨仓 `(B,Q,T) ↔ (B,T,Q)` 规整门与方形歧义、补齐帧泄漏静默拦截 |
| **ARCH-32** | `BigVGAN v2` / `Vocos` / `HiFTNet` / `Code2Wav` | [HB-01 §3.1](01_codecs_and_tokenizers.md#sec-3-1) | 四大神经声码器源码对照：抗混叠周期激活、频域 iSTFT 与 97 ms 因果直出 |
| **ARCH-33** | `qwen3-asr` / `funasr` / `Qwen3-Omni` / `CosyVoice 3` | [HB-02 §2.3](02_asr_tts_and_omni_models.md#sec-2-3) | 四大核心开源仓函数级数据流：VAD-LCP 稳定器、三投影器与三处音频开关 |
| **ARCH-34** | `SeamlessStreaming` / `Hibiki` | [HB-02 §3.1](02_asr_tts_and_omni_models.md#sec-3-1) | 端到端同声传译双旗舰：EMMA 动态读写保音色对比双流独白先导直译 |
| **ARCH-35** | `Sesame CSM` / `Dia` / `IndexTTS 2` / `MegaTTS 3` / `Fish S2-Pro` | [HB-02 §4.3](02_asr_tts_and_omni_models.md#sec-4-3) | 对话式双人发声、非言语标签、时长情感解耦与稀疏流式发声四家族对照 |
| **ARCH-36** | `Gemma 3n/4` / `Phi-4-Multimodal` / `Voxtral` | [HB-02 §4.7](02_asr_tts_and_omni_models.md#sec-4-7) | MatFormer 弹性子网、冻结基座独立模态 LoRA 与低延迟端云一体主干 |
| **ARCH-37** | `MMAudio` / `ThinkSound` / `Meta SAM Audio` | [HB-02 §4.5](02_asr_tts_and_omni_models.md#sec-4-5) | 25 Hz 视频帧同步 V2A、剧本 CoT DiT 与 464 维双轨能量守恒提示分离 |
| **ARCH-38** | `ms-swift` / `verl-omni` / DeepSpeed ZeRO-2 vs ZeRO-3 | [HB-03 §2.4](03_training_sft_and_rl_recipes.md#sec-2-4) | 全模态冻结与三塔回拼、HybridFlow 异步 RL 及 `ENABLE_AUDIO_OUTPUT=0` 死锁根因 |
| **ARCH-39** | `gpt-realtime / gpt-live-1.2` / `gemini-live-1 & duplex-1` | [HB-04 §1.4](04_serving_edge_and_voice_agents.md#sec-1-4) | 闭源实时全模态 API 黑盒事件契约与白盒自托管开源栈控制权边界对照 |
| **ARCH-40** | `MiniCPM-o 4.5` Gateway / Worker / Backend | [HB-04 §2.3](04_serving_edge_and_voice_agents.md#sec-2-3) | 无状态接入路由、LRU 会话亲和、1 Hz TDM 热切与 Python/C++ 双后端拓扑 |
| **ARCH-41** | `llama.cpp-omni` 五路 GGUF + ANE + 三线程队列 | [HB-04 §3.2](04_serving_edge_and_voice_agents.md#sec-3-2) | 16 GiB 零 Python 端侧部署、无锁环形队列与 4000/3500 双水位 RoPE 左移 |
| **ARCH-42** | `Gander` 双脑协同 + `TaskLedger` + Stdio MCP | [HB-04 §4.2](04_serving_edge_and_voice_agents.md#sec-4-2) | 1 Hz 口语小脑并发后台大脑、`event_gen == active.gen_id` 围栏与拉取式 MCP |
| **ARCH-43** | 八要素防污染评测流水线 + 268 仓四层许可门禁 | [HB-06 §1.1](06_benchmarks_errata_and_licenses.md#sec-1-1) | 锁定归一化、五维统计显著校验与 `L01–L29` 四层开源许可 Fail-Closed 拦截 |
| **ARCH-44** | `Workshop 1–4` 零 GPU 工程实战营串联拓扑 | [HB-07 §1.1](07_capstone_voice_agent_and_omni_sft.md#sec-1-1) | 共享真实 WAV 总线驱动全双工、四红线 CI、防遗忘回拼与水印急停闭环 |
| **ARCH-45** | `QuaRot`/`KIVI`/`SPAR-K`/`IntMeanFlow` + 三大端侧栈 | [HB-04 §5.2](04_serving_edge_and_voice_agents.md#sec-5-2) | 异构量化与少步蒸馏衔接 `ExecuTorch`/`mlx-audio`/`LiteRT` 与 OLA 无爆音拼接 |
| **ARCH-46** | `CADV`/`AudioGuard`/`SARSteer` + `McAdams`/`VoicePrivacy` | [HB-06 §3.4](06_benchmarks_errata_and_licenses.md#sec-3-4) | 实时四级音频安全纵深护栏与 LPC 极点弯曲对比神经三路解耦声纹匿名 |
| **ARCH-47** | 神经语音增强与多说话人分离四路线 | [第 18 章 §18.2](../../../../chapters/18_spatial-array-enhancement-bridge.md#sec-18-2) | 判别掩蔽、生成流匹配、目标说话人提取与观测叠加抑制伪影四路线对照 |
