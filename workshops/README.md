# 全模态与语音语言模型实战营（`workshops/`）

🌐 **简体中文** ｜ [English](README_EN.md)

本目录是 [手册 07（HB-07）](../codes/chapters/ch00/research/07_capstone_voice_agent_and_omni_sft.md) 配套的 **5 座零 GPU、真实可导入、可单测、可命令行复跑** 工程实战营代码库。所有 `cpu-offline` 路径仅依赖仓库根 `.venv`（Python 标准库 + NumPy），直接读取随仓真实 WAV 音频，无需 GPU 或付费 API Key，并与 [`codes/omni_mini/`](../codes/omni_mini/) 六站式有状态流水线衔接。

## 目录结构与五营职责

| 实战营 | 目录 | 核心模块 | 对应正文与手册 |
| :--- | :--- | :--- | :--- |
| **营 1 · 全双工 Voice Agent + 异步 MCP** | [`01_voice_agent_duplex/`](01_voice_agent_duplex/) | `rollback.py`（词级时间戳 + 事件 ID 去重）、`mcp_server_fixture.py`（回环查单夹具）、`duplex_pipeline.py`（上游 `BargeInFenceProcessor` + 下游 `AssistantTurnAssembler` 双处理器拓扑）、`stereo_forensics.py`（真实 WAV 单时钟取证 + `300～400 ms` 灰区落盘 + `ERLE < 20 dB` 拦截） | `Ch 18–21`、`HB-04`、`HB-07` |
| **营 2 · 编解码听诊、双语 MER 与四红线 CI** | [`02_codec_eval_and_redlines/`](02_codec_eval_and_redlines/) | `mer_normalizer.py`（双边锁定归一化 + 中英 MER/CER/WER 逐词 diff）、`acoustic_probes.py`（真实 WAV 四声 $f_0$ cents、`4～8 kHz` 擦音能量、SI-SDR）、`diarization_and_ar01.py`（`AR-01` 反事实听觉失明门禁、匈牙利 `cpWER` 与 `DER` 精确分解）、`redlines_ci.py`（从实测 JSON 校验四红线与第五合规门禁） | `Ch 06–08 / Ch 17 / Ch 31`、`HB-01`、`HB-06` |
| **营 3 · 双语清洗、防遗忘 SFT 与 Talker 回拼** | [`03_omni_sft_data_and_lora/`](03_omni_sft_data_and_lora/) | `configs/stage1_aligner.yaml` & `stage2_bilingual_lora.yaml`、`curate_audio_pipeline.py`（PCM16 削波、SNR、`16×8` MinHash LSH 与四层许可）、`tiny_projector_replay.py`（纯 NumPy CPU 复现 `0%` 遗忘 vs `50%` 回放保分）、`resolve_and_stitch.py`（解析 `v0-*/checkpoint-N` 并回拼 Talker + Token2Wav 分片） | `Ch 23–26`、`HB-03`、`HB-07` |
| **营 4 · 流式压测、端侧回退、水印与安全急停** | [`04_streaming_edge_and_safety/`](04_streaming_edge_and_safety/) | `streaming_rtf_bench.py`（帧移 `RTF_hop` / TTFA 与 KV/FP8 显存账本）、`watermark_stress.py`（扩频 vs 潜空间水印 + 4-stage RVQ 洗白）、`spoof_and_privacy.py`（PartialSpoof 拼接定位 + McAdams 匿名化）、`av_estop_guard.py`（ITU-R BT.1359 口型同步 + 车间语音急停刹车净空） | `Ch 22 / Ch 27–28 / Ch 37`、`HB-04`、`HB-07` |
| **营 5 · Thinker 打包隔离、六大 RLVR 优化器与安全红队** | [`05_thinker_rl_and_safety/`](05_thinker_rl_and_safety/) | `packing_and_masking.py`（`cu_seqlens` 块对角因果打包 + `labels = -100` 梯度与注意力分离）、`rlvr_and_duplexpo.py`（GRPO / Dr.GRPO / DAPO / GSPO / CISPO / SAPO、KL $k_3$ 有限差分、MGRD 反事实去盲与 DuplexPO 关键时间窗）、`sarsteer_and_redteam.py`（SARSteer SVD 零空间正交安全转向 + `AR-01`～`AR-08` fail-closed 门禁）、`run_thinker_rl_safety.py`（串联真实反讽语音与 `omni_mini` S04～S06 账本） | `Ch 16 / Ch 23–27`、`HB-03`、`HB-07`、[`codes/omni_mini/`](../codes/omni_mini/) |

## 真实音频资产解析

公共入口 [`conftest.py`](conftest.py) 优先读取随仓 Audio Pack v2（[`assets/audio/v2/`](../assets/audio/v2/README.md)），同时支持回退至随仓 18 段真实 WAV 母源 [`assets/audio/real_voice/downloaded/`](../assets/audio/real_voice/downloaded/)。5 座实战营共配备 **28 项冒烟测试（`6+5+5+6+6`）**，同时兼容 `pytest` 与标准库 `unittest`。

## 一键验通与逐营运行

在仓库根目录执行（总耗时 `< 5 s`）：

```bash
# 通过统一 CLI 运行全部 5 营 28 项冒烟测试（6+5+5+6+6；也可直接运行 unittest 或 pytest workshops/）
.venv/bin/python scripts/omni_lab.py workshop smoke
.venv/bin/python -m unittest discover -s workshops -v

# 查看五营与 codes/omni_mini/ 六站式接力路线，或一键实跑六站有状态流水线
.venv/bin/python scripts/omni_lab.py workshop journey
.venv/bin/python scripts/omni_lab.py workshop journey --run

# 逐营运行 --mode cpu-offline 命令行全流程自检
.venv/bin/python workshops/01_voice_agent_duplex/src/run_agent.py --mode cpu-offline
.venv/bin/python workshops/02_codec_eval_and_redlines/src/run_eval_suite.py --mode cpu-offline
.venv/bin/python workshops/03_omni_sft_data_and_lora/src/run_sft_workflow.py --mode cpu-offline
.venv/bin/python workshops/04_streaming_edge_and_safety/src/run_edge_gate.py --mode cpu-offline
.venv/bin/python workshops/05_thinker_rl_and_safety/src/run_thinker_rl_safety.py --mode cpu-offline
```
