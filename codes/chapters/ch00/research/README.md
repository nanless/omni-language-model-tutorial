# Layer-2 源码剖析与 GPU 复现研究手册总索引（HB-00）

🌐 **简体中文** ｜ [English](../research_en/README.md)

> **初学者四问导读卡**
>
> - **什么时候看这篇**：读完正文导读或准备把教科书公式落到真实开源仓库、GPU 环境或端侧设备时，先从这里查路由。
> - **看完能解决什么**：3 分钟按手头硬件定位最合适的起步手册，并理清正文 26 章与底层代码目录、四级证据徽章的对应关系。
> - **10 分钟最小跑通路径**：先对照 §1 硬件档位选定 `Tier 0`～`Tier 3`，再按 §4 建一个仓外隔离 `uv` 虚拟环境，直接跳转目标手册跑第 1 节 Hello-World。
> - **什么情况可以先跳过**：如果你已经知道要查哪篇专题手册（例如直接做音频编解码或微调排障），可跳过总览直奔 §3 表格里的对应链接。

本目录存放全书 **8 篇 Layer-2 源码与工程复现手册**，与全书 **26 篇主文档、169 张双语原理图与 99 份量化 JSON 报告（729 路径 / 54 预言机）、39 对章节教学 SVG、338 道可运行练习、840 项单元测试（80 个模块）、18 段真实音频母源 + 9 段独立 LibriVox 切片 + 18 套 112 段 WAV、14 枚离线交互工具（6 个综合实验室 + 8 枚章节微模拟器）、268 个锁定上游仓库（259 GitHub + 9 Hugging Face；201 默认可拉取 / 67 显式隔离）及 36 个纯 NumPy 内核**配套。Layer-1 主文档聚焦恒久原理与零 GPU 确定性实验，Layer-2 手册则承接上游开源仓库源码剖析、GPU 训练与推理配方、四层许可审计（`L01`–`L29`，29 条）及端到端交付。

> **信息截止日期：2026-12-25**。本目录核查截至 `2026-12-25` 发布的全双工 API 与开源模型，包括 `gemini-live-1/duplex-1`、`gpt-live-1.2`、`Meta Muse Realtime Voice`、`Voxtral 3.1`、`ZONOS3-Small`、`LongCat-AudioDiT2`、`Hy-SimulMT` 与 `Ming-3.0`。语音模型的接口状态、实验版本和实际测量日期分开标注。引用榜单或估算成本前，请核对对应的数据划分与输入条件。

> **正文 26 章 ↔ 底层兼容代码目录 `chXX` 速查映射表**：为保持 7,000+ 处历史测试与脚本导入稳定，物理目录名沿用初始编号，现行 26 章正文与底层兼容目录（`scripts/book_manifest.json` 的 `code_pkg`）对照如下。也可直接使用统一语义入口 `.venv/bin/python scripts/omni_lab.py run <chID|exerciseID>` 自动路由，例如 `.venv/bin/python scripts/omni_lab.py run E06-01` 或 `.venv/bin/python scripts/omni_lab.py run ch06 --exercise E06-01`：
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

> **初学者阅读约定**：[`HB-01`](01_codecs_and_tokenizers.md)～[`HB-04`](04_serving_edge_and_voice_agents.md) 统一采用**由点及面四步结构**：先给 **20 行最小可运行 Hello-World**，再做**核心上游源码逐行解剖**，紧接着给出**关键参数红线表**（参数作用与设错后果），最后把全景模型选型与许可查表后置作参考字典，避免初学者开篇陷入表格墙。

---

## 1. 按硬件条件 3 分钟起步路由（初学者入口）

不必等凑齐多卡集群才开始动手。请先对照手头硬件落位到对应档位，再按推荐顺序打开手册：

| 硬件档位 | 适用设备 | 首选起步路径 | 本档位可跑通的里程碑 |
| :--- | :--- | :--- | :--- |
| **Tier 0 · 0 GPU 普通笔记本** | 任意 macOS / Linux / Windows 笔记本（纯 CPU 或 Apple Silicon） | [`HB-05`](05_exercises_audio_and_labs.md) → [`HB-07`](07_capstone_voice_agent_and_omni_sft.md) 零费用干跑 → [`HB-01`](01_codecs_and_tokenizers.md) CPU 检查 | 跑通全部 36 个纯 NumPy 内核与 338 道练习；用仓库自带 WAV 在 CPU 上运行 Mimi 编解码、Pocket TTS 或 `sherpa-onnx` 流式 ASR |
| **Tier 1 · 单卡 16–24 GiB GPU** | RTX 4090 / A10G / L4 / T4 单卡工作站或云实例 | [`HB-02`](02_asr_tts_and_omni_models.md) 旗舰推理 → [`HB-03`](03_training_sft_and_rl_recipes.md) 单卡 LoRA SFT → [`HB-04`](04_serving_edge_and_voice_agents.md) Serving 与异构量化 | 跑通 `Granite 5.0` / `CosyVoice 3` / `F5-TTS` / `MiDashengLM-7B`；完成 `Qwen3-ASR` 或 `Qwen2.5-Omni` 10 分钟过拟合预检与单卡 LoRA；部署单卡 `vLLM` 与 `optimum-quanto` 量化 |
| **Tier 2 · 多卡 4×/8× A100/H100** | 多卡训练节点或高显存推理集群（48–80 GiB/卡） | [`HB-03`](03_training_sft_and_rl_recipes.md) GRPO/GSPO/DiffRO → [`HB-04`](04_serving_edge_and_voice_agents.md) 解耦 `vLLM-Omni` | 复现 `Qwen3-Omni-30B-A3B` ZeRO-3 / Megatron MoE、`verl-omni` 分布式 RL，以及 Thinker/Talker 阶段解耦 `vLLM-Omni` 与 `Gander` 三卡隔离服务 |
| **Tier 3 · 上线审计与端到端交付** | 准备进入生产灰度或商用发布的工程团队 | [`HB-06`](06_benchmarks_errata_and_licenses.md) 许可与榜单审计 → [`HB-07`](07_capstone_voice_agent_and_omni_sft.md) WebRTC Voice Agent 综合实战 | 完成四层开源许可红绿灯核验、规避 NC 数据传染与基准口径漂移，交付亚 400 ms WebRTC + MCP 语音智能体与双语微调验收闭环 |

---

## 2. Layer-1 纯 NumPy 内核与 Layer-2 真实仓库桥梁

读完教科书公式并跑通纯 NumPy 实验后，可按此表直接跳转到对应的上游开源源码与 GPU 复现手册：

| 正文核心主题与章节 | Layer-1 纯 NumPy 内核 | Layer-2 对应上游真实仓库 | 入口手册 |
| :--- | :--- | :--- | :--- |
| 梅尔谱、因果感受野与神经编解码（第 2～3 章） | `ch02/core/stft_mel.py`、`ch03/core/vq_rvq_fsq.py`、`ch03/core/vocoder_gan_flow.py` | `kyutai-labs/moshi`（Mimi Split-RVQ）、`neuphonic/neucodec`（8D FSQ）、`QwenLM/Qwen3-TTS` | [`HB-01`](01_codecs_and_tokenizers.md) |
| 流式 ASR、流匹配 TTS 与音频理解推理（第 4～8 章） | `ch05/core/ctc_rnnt_beam.py`、`ch06/core/tts_flow_g2p.py`、`ch08/core/flow_matching_dit.py` | `FunAudioLLM/CosyVoice`、`SWivid/F5-TTS`、`kyutai-labs/pocket-tts`、`QwenLM/Qwen3-Omni` | [`HB-02`](02_asr_tts_and_omni_models.md) |
| 数据清洗去重、抗遗忘微调与音频 RL（第 11～13 章） | `ch09/core/data_pretraining.py`、`ch10/core/data_curriculum_mixer.py`、`ch10/core/grpo_dpo_diffro_toy.py` | `modelscope/ms-swift`、`verl-project/verl-omni`、`open-mmlab/Amphion`、`huggingface/trl` | [`HB-03`](03_training_sft_and_rl_recipes.md) |
| 全双工状态机、Serving 与异构量化（第 9～10、14 章） | `ch11/core/duplex_state_machine.py`、`ch12/core/turn_rollback_memory.py`、`ch13/core/hetero_quantization.py` | `OpenBMB/MiniCPM-V`、`OpenBMB/llama.cpp-omni`、`vllm-project/vllm-omni`、`pipecat-ai/pipecat` | [`HB-04`](04_serving_edge_and_voice_agents.md) |

---

## 3. 8 篇手册总览（26 篇主文档 + 8 篇手册架构）

| 编号 | 文件 | 对应主文档 | 主题与核心源码对象 | 状态 |
| :--- | :--- | :--- | :--- | :---: |
| **HB-00** | [`README.md`](README.md)（本页） | 全书总览 | 硬件分级起步路由、Layer-1/Layer-2 源码桥梁、环境隔离约定与核验门禁 | 已发布 |
| **HB-01** | [`01_codecs_and_tokenizers.md`](01_codecs_and_tokenizers.md) | 第 2～3 章 | `Mimi`、`S3 Tokenizer`、`X-Codec 2.0`、`Qwen3-TTS-12Hz`、`FocalCodec`、`MOSS-Audio-Tokenizer`、`NeuCodec` 与 SSL 谱系 | 已发布 |
| **HB-02** | [`02_asr_tts_and_omni_models.md`](02_asr_tts_and_omni_models.md) | 第 4～8 章 | 流式 ASR 源码解剖、`Pocket TTS`、`Granite 5.0 TurboCTC`、`CosyVoice 3`、`Qwen3/3.5/3.8-Omni`、`AF-Next`、`MiDashengLM`、`SAM Audio` | 已发布 |
| **HB-03** | [`03_training_sft_and_rl_recipes.md`](03_training_sft_and_rl_recipes.md) | 第 11～13 章 | 10 分钟过拟合预检、`ms-swift`（LoRA / ZeRO-3 死锁剖析 / Megatron MoE / GRPO / GSPO）、`verl-omni`、`Emilia-Pipe`/`Lhotse`、`TRL`、`OpenRLHF` | 已发布 |
| **HB-04** | [`04_serving_edge_and_voice_agents.md`](04_serving_edge_and_voice_agents.md) | 第 9～10、14 章 | `MiniCPM-o 4.5`、`llama.cpp-omni`、`Gander`、`vLLM-Omni`、`SGLang-Omni`、`VoxServe`、异构量化、端侧运行时与 `LiveKit`/`Pipecat`/MCP | 已发布 |
| **HB-05** | [`05_exercises_audio_and_labs.md`](05_exercises_audio_and_labs.md) | 第 0～20 章与附录 A–C | 338 道零 GPU 练习（含 `omni-lab` 语义 CLI 与 `--mode student` 填空工作台）、840 项单元测试（80 个模块）、36 个纯 NumPy 内核、18 段真实音频母源 + 9 段独立 LibriVox 切片 + 18 套 112 段 WAV（`--guide --lang {zh,en}` / `--custom-*`）、169 张双语图、39 对章节教学 SVG、99 份 JSON 报告（729 路径 / 54 预言机）及 14 枚离线交互工具（6 个综合实验室 + 8 枚章节微模拟器） | 已发布 |
| **HB-06** | [`06_benchmarks_errata_and_licenses.md`](06_benchmarks_errata_and_licenses.md) | 第 15 章及全书 | 单行化旗舰语料与基准全表、`2026-12-25` 七大定量矩阵与价格快照、268 个锁定仓库四层许可审计（`L01`–`L29`，29 条）与勘误总账 | 已发布 |
| **HB-07** | [`07_capstone_voice_agent_and_omni_sft.md`](07_capstone_voice_agent_and_omni_sft.md) | 第 9～16 章与附录 B | 四阶段入门实战路线图（`Stage A–D`）与六维验收量规；端到端 WebRTC Voice Agent（Pipecat/LiveKit + MCP + 幻影回滚）与全模态 LoRA 微调部署综合实战 | 已发布 |

---

## 4. 环境隔离约定与常见安装排障

仓库根目录的 `.venv` 面向 `Python >= 3.12`，仅锁定 6 个零 GPU 轻量包，用于保障纯 NumPy 练习与离线构建的跨平台确定性。复现 PyTorch/CUDA、`vLLM-Omni`、`ms-swift`、`llama.cpp-omni` 或 `LiveKit`/`Pipecat` 时，请使用 `uv` 或 `python3 -m venv` 在仓库外创建独立环境，不要反向安装进主 `.venv`。

```bash
# 示例：使用 uv 在仓库外部创建隔离 GPU 复现环境
# 此处的 --python 3.11 仅针对仓外 GPU 生态，独立于根目录 .venv（要求 Python >= 3.12）
uv venv ~/venvs/omni-layer2 --python 3.11
source ~/venvs/omni-layer2/bin/activate
```

| 常见安装与运行障碍 | 触发原因 | 快速排查与修复方法 |
| :--- | :--- | :--- |
| **PyTorch 与系统 CUDA 驱动不匹配** | 默认 PyPI 轮子自带的 CUDA 运行时高于宿主显卡驱动，触发 `CUDA driver version is insufficient` | 先执行 `nvidia-smi` 查看最高支持 CUDA 版本，再加 `--index-url https://download.pytorch.org/whl/cu124` 指定对应 wheel |
| **Hugging Face 权重下载超时或断连** | 跨国链路抖动或未启用持久化缓存，重复拉取大权重 | 设置 `export HF_HOME=~/cache/hf` 固定缓存目录；网络受限时配置镜像 `export HF_ENDPOINT=https://hf-mirror.com` |
| **Apple Silicon 运行报 `MPS` 算子不支持** | 部分音频重采样、复数 FFT 或 1D 卷积算子尚未覆盖 Metal 后端 | 启动脚本前设置 `export PYTORCH_ENABLE_MPS_FALLBACK=1` 自动回退至 CPU，或直接切用原生 `mlx-audio` / `llama.cpp-omni` |
| **`transformers` 主版本跨模型冲突** | `Qwen2-Audio` 依赖 `4.48.*`，而 `Qwen3-ASR`/`Qwen3-Omni` 要求 `>=4.50` | 严格按模型家族拆分虚拟环境（详见 [`HB-03`](03_training_sft_and_rl_recipes.md) §1.2），避免混装在同一 venv |

---

## 5. 四级证据徽章与文献防幻觉门禁（参考规范）

本目录各手册均使用统一四级证据徽章标明核验深度：

- **`[A-一手源码核验]`**：已对照锁定提交或本地权威源码文件逐行核对架构、类名与张量形状。
- **`[B-官方文档与论文]`**：核验自原始 arXiv 论文、官方技术报告或官方 API 文档。
- **`[C-隔离环境复现配方]`**：提供可直接运行的 CLI / YAML / Python 最小配方（需独立 GPU 或客户端环境）。
- **`[D-仅索引登记]`**：仅登记于 [`SOURCES.lock.json`](../SOURCES.lock.json)，尚未执行本地编译或权重拉取。

> **怎样查证？** [题录](../../../../reports/reference_titles.json)登记 831 个活跃 arXiv 编号。其中 29 篇有[命题记录](../../../../reports/claim_readings.json)，其余 802 篇各选一处[双语段落核读](../../../../reports/paper_readings.tsv)。[查证指南](../../../../docs/evidence-review.md)解释结论与限制。[HB-06](06_benchmarks_errata_and_licenses.md)另列基准、许可与勘误。

- **维护者与贡献者入口**：配套审校与导航文档总索引见 [`docs/README.md`](https://github.com/nanless/omni-language-model-tutorial/blob/main/docs/README.md)（GitHub 源仓库入口）；仓库标准化协作工作流位于 [`.agents/skills/`](https://github.com/nanless/omni-language-model-tutorial/tree/main/.agents/skills)（GitHub 源仓库入口），涵盖 6 套工作区技能：`omni-figure-pipeline`、`omni-chapter-evidence-sync`、`omni-release-and-ci`、`omni-audio-lab-authoring`、`omni-exercises-and-kernels` 与 `omni-upstream-and-benchmarks`。
