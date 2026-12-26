# Layer-2 源码剖析与 GPU 复现研究手册总索引（HB-00）

🌐 **简体中文** ｜ [English](../research_en/README.md)

> **初学者四问导读卡**
>
> - **什么时候看这篇**：读完正文导读或准备把教科书公式落到微玩具、真实开源仓库、实战营、GPU 环境或端侧设备时，先从这里查路由。
> - **看完能解决什么**：3 分钟按手头硬件定位最合适的起步手册，并理清正文 26 章、12 套微玩具、Audio Pack v2、4 座实战营与底层代码目录的对应关系。
> - **10 分钟最小跑通路径**：先在仓库根目录执行 `.venv/bin/python scripts/omni_lab.py doctor` 完成环境体检，再试跑 `omni_lab.py toy 02` 与 `omni_lab.py workshop smoke`；有 GPU 时再按 §4 建仓外隔离 `uv` 环境跳转目标手册。
> - **什么情况可以先跳过**：如果你已经知道要查哪篇专题手册（例如直接做编解码或微调排障），可跳过总览直奔 §3 表格里的对应链接。

本目录存放全书 **8 篇 Layer-2 源码与工程复现手册**，与全书 **26 篇主文档、169 张双语原理图与 99 份量化 JSON 报告（729 路径 / 54 预言机）、39 对章节教学 SVG、338 道可运行练习、12 套 Karpathy 式可听崩塌微玩具（[`codes/toys/`](../../../toys/README.md)）、4 座零 GPU 兼容端到端实战营（[`workshops/01..04/`](../../../../workshops/README.md)）、Audio Pack v2（[`assets/audio/v2/`](../../../../assets/audio/v2/README.md)，37 段 16 kHz 资产）+ 既有 18 段真实音频母源 / 9 段 LibriVox 切片 / 18 套 112 段 WAV、14 枚离线交互工具、268 个锁定上游仓库及 36 个纯 NumPy 内核**配套。全量模型谱系、同口径 SOTA 榜单与三轨成本统一托管于交互式 **[全景生态看板（ecosystem.html）](../../../../site/ecosystem.html)**（由 [`reports/snapshots/2026-12.json`](../../../../reports/snapshots/2026-12.json) 与 [`SOURCES.lock.json`](../SOURCES.lock.json) 单源渲染）。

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

> **初学者阅读约定**：[`HB-01`](01_codecs_and_tokenizers.md)～[`HB-04`](04_serving_edge_and_voice_agents.md) 聚焦**“20 行最小可运行 Hello-World → 核心源码逐行解剖 → 关键参数红线表 → 隔离复现配方”**，原后置重复参考大表已统一收敛至 [全景生态看板（ecosystem.html）](../../../../site/ecosystem.html) 与 [`HB-06`](06_benchmarks_errata_and_licenses.md)。

---

## 1. 按硬件条件 3 分钟起步路由（初学者入口）

| 硬件档位 | 适用设备 | 首选起步路径 | 本档位可跑通的里程碑 |
| :--- | :--- | :--- | :--- |
| **Tier 0 · 0 GPU 普通笔记本** | 任意 macOS / Linux / Windows 笔记本（纯 CPU 或 Apple Silicon） | `omni-lab doctor` → `omni-lab toy 01..12` → [`HB-05`](05_exercises_audio_and_labs.md) → [`workshops/01..04/`](../../../../workshops/README.md)（`--mode cpu-offline`）→ [`HB-01`](01_codecs_and_tokenizers.md) CPU 检查 | 跑通 12 套可听崩塌微玩具、338 道练习、4 座实战营 17 项冒烟测试与 Audio Pack v2 盲听；在 CPU 上运行 Mimi 或 Pocket TTS |
| **Tier 1 · 单卡 16–24 GiB GPU** | RTX 4090 / A10G / L4 / T4 单卡工作站或云实例 | [`HB-02`](02_asr_tts_and_omni_models.md) 旗舰推理 → [`HB-03`](03_training_sft_and_rl_recipes.md) 单卡 LoRA SFT → [`HB-04`](04_serving_edge_and_voice_agents.md) Serving 与异构量化 | 跑通 `Granite 5.0` / `CosyVoice 3` / `F5-TTS` / `MiDashengLM-7B`；完成 3 样本 10 分钟过拟合预检与单卡 LoRA；部署单卡 `vLLM` 与量化 |
| **Tier 2 · 多卡 4×/8× A100/H100** | 多卡训练节点或高显存推理集群（48–80 GiB/卡） | [`HB-03`](03_training_sft_and_rl_recipes.md) GRPO/GSPO/DiffRO → [`HB-04`](04_serving_edge_and_voice_agents.md) 解耦 `vLLM-Omni` | 复现 `Qwen3-Omni-30B-A3B` ZeRO-3 / Megatron MoE、`verl-omni` 分布式 RL，以及 Thinker/Talker 解耦 `vLLM-Omni` 与 `Gander` |
| **Tier 3 · 上线审计与端到端交付** | 准备进入生产灰度或商用发布的工程团队 | [`HB-06`](06_benchmarks_errata_and_licenses.md) 许可与评测方法论 → [全景生态看板](../../../../site/ecosystem.html) → [`HB-07`](07_capstone_voice_agent_and_omni_sft.md) 4 营生产签收 | 完成四层开源许可红绿灯核验、规避 NC 数据传染与基准漂移，交付亚 400 ms WebRTC + MCP 语音智能体与双语微调闭环 |

---

## 2. Layer-1 纯 NumPy 内核、微玩具与 Layer-2 真实仓库桥梁

| 正文核心主题与章节 | Layer-1 纯 NumPy 核 / 微玩具 | Layer-2 上游仓库与实战营 | 入口手册 |
| :--- | :--- | :--- | :--- |
| 梅尔谱、因果感受野与神经编解码（第 2～3 章） | `ch02/ch03` 核；`toy01`–`toy03` | `kyutai-labs/moshi`、`neuphonic/neucodec`、`Qwen3-TTS`；`workshops/02` | [`HB-01`](01_codecs_and_tokenizers.md) |
| 流式 ASR、流匹配 TTS 与音频理解（第 4～8 章） | `ch05/ch06/ch08` 核；`toy04`–`toy06` | `CosyVoice`、`F5-TTS`、`pocket-tts`、`Qwen3-Omni` | [`HB-02`](02_asr_tts_and_omni_models.md) |
| 数据清洗、抗遗忘微调与音频 RL（第 11～13 章） | `ch09/ch10` 核；`toy08`–`toy09` | `ms-swift`、`verl-omni`、`Amphion`、`trl`；`workshops/03` | [`HB-03`](03_training_sft_and_rl_recipes.md) |
| 全双工状态机、Serving 与安全（第 9–10、14、16 章） | `ch11/ch12/ch13/ch17` 核；`toy07`、`toy10`–`toy12` | `MiniCPM-V`、`llama.cpp-omni`、`vllm-omni`、`pipecat`；`workshops/01 & 04` | [`HB-04`](04_serving_edge_and_voice_agents.md) |

---

## 3. 8 篇手册总览（26 篇主文档 + 8 篇手册 + 4 营实战架构）

| 编号 | 文件 | 对应主文档 | 主题与核心源码对象 | 状态 |
| :--- | :--- | :--- | :--- | :---: |
| **HB-00** | [`README.md`](README.md)（本页） | 全书总览 | 硬件分级路由、`omni-lab` 统一命令、微玩具与实战营总导航、环境隔离与治理入口 | 已发布 |
| **HB-01** | [`01_codecs_and_tokenizers.md`](01_codecs_and_tokenizers.md) | 第 2～3 章 | `Mimi`、`S3 Tokenizer`、`X-Codec 2.0`、`Qwen3-TTS-12Hz`、`FocalCodec`、`MOSS-Audio-Tokenizer`、`NeuCodec` 源码与配方 | 已发布 |
| **HB-02** | [`02_asr_tts_and_omni_models.md`](02_asr_tts_and_omni_models.md) | 第 4～8 章 | 流式 ASR 源码解剖、`Pocket TTS`、`Granite 5.0 TurboCTC`、`CosyVoice 3`、`Qwen3-Omni`、`AF-Next`、`MiDashengLM`、`SAM Audio` | 已发布 |
| **HB-03** | [`03_training_sft_and_rl_recipes.md`](03_training_sft_and_rl_recipes.md) | 第 11～13 章 | 3 样本过拟合预检、`ms-swift`（LoRA / ZeRO-3 死锁 / Megatron MoE / GRPO / GSPO）、`verl-omni`、`Emilia-Pipe`/`Lhotse` 与排障 | 已发布 |
| **HB-04** | [`04_serving_edge_and_voice_agents.md`](04_serving_edge_and_voice_agents.md) | 第 9～10、14 章 | `MiniCPM-o 4.5`、`llama.cpp-omni`、`Gander`、`vLLM-Omni`、`SGLang-Omni`、`VoxServe`、异构量化与 `LiveKit`/`Pipecat`/MCP | 已发布 |
| **HB-05** | [`05_exercises_audio_and_labs.md`](05_exercises_audio_and_labs.md) | 第 0～20 章与附录 A–C | `omni-lab doctor/toy/check/workshop`、12 套可听崩塌微玩具、338 题与 36 核、Audio Pack v2（37 段）+ 112 段 WAV、14 枚浏览器工具与 4 座实战营 | 已发布 |
| **HB-06** | [`06_benchmarks_errata_and_licenses.md`](06_benchmarks_errata_and_licenses.md) | 第 15 章及全书 | 60 秒赛道选型与红绿灯、评测防漂移方法论、`L01`–`L29` 四层许可审计总账，直连 `ecosystem.html` 与维护者治理文档 | 已发布 |
| **HB-07** | [`07_capstone_voice_agent_and_omni_sft.md`](07_capstone_voice_agent_and_omni_sft.md) | 第 9～16 章与附录 B | 顶层 [`workshops/01..04/`](../../../../workshops/README.md) 4 座实战营总控手册：全双工 MCP、红线 CI、双语清洗 SFT 回拼与流式水印急停 | 已发布 |

---

## 4. 环境隔离约定与常见安装排障

仓库根目录的 `.venv` 面向 `Python >= 3.12`，仅锁定零 GPU 轻量依赖，用于保障 12 套微玩具、338 道练习、4 座实战营 `--mode cpu-offline` 与离线构建的确定性。复现 PyTorch/CUDA、`vLLM-Omni`、`ms-swift`、`llama.cpp-omni` 或 `LiveKit`/`Pipecat` 时，请在仓库外创建独立 `uv` 环境，不要反向装进主 `.venv`：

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
| **`transformers` 主版本跨模型冲突** | `Qwen2-Audio` 依赖 `4.48.*`，而 `Qwen3-ASR`/`Qwen3-Omni` 要求 `>=4.50` | 按模型家族拆分独立 `uv venv`（详见 [`HB-03`](03_training_sft_and_rl_recipes.md) §1.2） |

---

## 5. 四级证据徽章、文献查证与维护者治理入口

- **`[A-一手源码核验]`**：对照锁定提交或本地权威源码逐行核对架构、类名与张量形状。
- **`[B-官方文档与论文]`**：核验自原始 arXiv 论文、官方技术报告或官方 API 文档。
- **`[C-隔离环境复现配方]`**：提供可直接运行的 CLI / YAML / Python 最小配方（需独立 GPU 或客户端环境）。
- **`[D-仅索引登记]`**：仅登记于 [`SOURCES.lock.json`](../SOURCES.lock.json)，尚未执行本地编译或权重拉取。

> **文献查证与维护者治理**：全书活跃题录登记 831 个 arXiv 编号（[`reports/reference_titles.json`](../../../../reports/reference_titles.json)、[`claim_readings.json`](../../../../reports/claim_readings.json)、[`paper_readings.tsv`](../../../../reports/paper_readings.tsv)），核查方法见 [`docs/evidence-review.md`](../../../../docs/evidence-review.md)。面向仓库维护者的 **21 条永久 CI 禁用 arXiv 编号黑名单、6 项退役缩写、18 组仓库迁移路径与引用勘误治理细则**已独立归档于 **[`docs/maintainers/denylist-and-governance.md`](../../../../docs/maintainers/denylist-and-governance.md)**。
