# 实战营 3：双语音频清洗、防遗忘 SFT 与 Talker 回拼

🌐 **简体中文** ｜ [English](README_EN.md)

本目录覆盖全模态语音模型微调前后的完整工程闭环：从真实 WAV 目录清洗、去重、防评测泄露与四层许可审查，到纯 CPU 微型梯度实验复现文本遗忘与回放保分，再到 `ms-swift` 两阶段训练配置与 `ENABLE_AUDIO_OUTPUT=0` 场景下的 Talker/Token2Wav 分片回拼校验。

## 本营目标

- 在随仓真实语音目录上执行 PCM16 削波检测、帧能量 SNR 过滤、16×8 BLAKE2b-64 MinHash LSH 声学去重、评测集泄露拦截与四层许可台账校验。
- 用纯 NumPy 共享骨干与音频投影器完成真实反向传播实验（约 0.1 秒），定量对照 0% 文本回放灾难性遗忘与 50% 文本回放（`rho_txt = 0.50`）保分效果。
- 跑通 `ms-swift` 产物路径自动解析（`v0-*/checkpoint-N` 到 `checkpoint-best`），并在合并 Thinker LoRA 后将基座 `talker.*` 与 `token2wav.*` 分片回拼校验，避免上线缺塔。

## 模块数据流

```text
  随仓真实 WAV 目录 + 许可台账 ──▶ [curate_audio_pipeline.py] ──▶ curated_bilingual.jsonl (清洗/LSH 去重/防泄露)
                                                                           │
  ┌────────────────────────── 纯 CPU 离线原理复现 ─────────────────────────┤
  ▼                                                                        ▼ (GPU 两阶段配方)
  [tiny_projector_replay.py]                              [configs/stage1_aligner.yaml] -> [stage2_bilingual_lora.yaml]
  (rho_txt=0.0 遗忘 vs rho_txt=0.50 保分)                                  │ (ENABLE_AUDIO_OUTPUT=0)
                                                                           ▼
                                                          [resolve_and_stitch.py] (解析 checkpoint + 回拼 Talker/Token2Wav)
```

## 文件清单与职责

| 文件 | 职责说明 |
| :--- | :--- |
| [`__init__.py`](__init__.py) | 实战营 3 包初始化入口 |
| [`configs/stage1_aligner.yaml`](configs/stage1_aligner.yaml) | `ms-swift` Stage 1 音频投影器预热配置（冻结 LLM 与视觉塔） |
| [`configs/stage2_bilingual_lora.yaml`](configs/stage2_bilingual_lora.yaml) | `ms-swift` Stage 2 双语联合 LoRA 配置（衔接 Stage 1 `checkpoint-best` 与 50% 文本回放） |
| [`src/__init__.py`](src/__init__.py) | 源码子包初始化入口 |
| [`src/curate_audio_pipeline.py`](src/curate_audio_pipeline.py) | 真实 WAV 削波/SNR 质检、16×8 MinHash LSH 声学去重、防评测泄露与四层许可审核 |
| [`src/tiny_projector_replay.py`](src/tiny_projector_replay.py) | 纯 NumPy CPU 梯度实验，对照 `rho_txt = 0.0` 与 `rho_txt = 0.50` 的文本留存与音频适配 |
| [`src/resolve_and_stitch.py`](src/resolve_and_stitch.py) | `v0-*/checkpoint-N` 自动解析、基座 `talker.*` / `token2wav.*` 分片回拼与 SHA-256 校验 |
| [`src/run_sft_workflow.py`](src/run_sft_workflow.py) | 命令行入口，支持 `--mode cpu-offline` 离线全流程与 `gpu-ms-swift` 训练命令生成 |
| [`tests/__init__.py`](tests/__init__.py) | 测试子包初始化入口 |
| [`tests/test_ws03_smoke.py`](tests/test_ws03_smoke.py) | 5 项冒烟测试，覆盖数据清洗四类拦截、遗忘与回放复现、checkpoint 解析与回拼、Windows 指针回退及 CLI |

## 快速运行与单测验收

在仓库根目录执行（仅需仓库 `.venv`，耗时约 1 秒）：

```bash
# 1. 零 GPU 离线运行清洗、防遗忘梯度对照与 Talker 分片回拼自检（退出码 0）
.venv/bin/python workshops/03_omni_sft_data_and_lora/src/run_sft_workflow.py --mode cpu-offline

# 2. 运行本营全部 5 项单元测试
.venv/bin/python -m unittest discover -s workshops/03_omni_sft_data_and_lora/tests -v
```

离线自检会自动核验四类清洗负样本拦截、对比 `rho_txt = 0.0` 与 `rho_txt = 0.50` 的纯文本留存差异，并演练未回拼目录阻断与 Talker/Token2Wav 三塔回拼校验。

拥有单卡 24 GiB 或多卡 GPU 环境时，可运行 `--mode gpu-ms-swift` 检查依赖并打印完整两阶段训练与回拼命令：

```bash
.venv/bin/python workshops/03_omni_sft_data_and_lora/src/run_sft_workflow.py --mode gpu-ms-swift
```

## 配套阅读与延伸链接

- 实战营总览：[`workshops/README.md`](../README.md)
- 手册 07 营 3 详解：[HB-07 · 营 3：双语音频清洗、防遗忘微型 SFT 与 Talker 回拼](../../codes/chapters/ch00/research/07_capstone_voice_agent_and_omni_sft.md#ws-03)
- 关联工程手册：[HB-03 · 训练、微调与强化学习配方](../../codes/chapters/ch00/research/03_training_sft_and_rl_recipes.md)
- 对应正文章节：[第 23 章 · 双轨音频数据清洗流水线与全模态预训练](../../chapters/23_data-pipelines-omni-pretraining.md)、[第 24 章 · 多模态监督微调（SFT）、防遗忘与离线偏好优化](../../chapters/24_multimodal-sft-offline-preference.md)、[第 25 章 · 音频在线强化学习（上）：策略梯度直觉、KL 估计器与六大 RLVR 优化器](../../chapters/25_audio-online-rl-optimizers.md)、[第 26 章 · 音频在线强化学习（下）：Thinker 四大战场、反事实防作弊与可微奖励边界](../../chapters/26_audio-online-rl-domains.md)
