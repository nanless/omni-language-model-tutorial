# 手册 07 · 端到端全双工 Voice Agent、全模态微调与 Thinker RL 安全实战（HB-07）

🌐 **简体中文** ｜ [English](../research_en/07_capstone_voice_agent_and_omni_sft.md)

> **初学者四问导读卡**
>
> - **什么时候看这篇**：已掌握全书基础原理，准备把语音编解码、全双工交互、双语微调、Thinker RL/安全红队、流式部署与实时麦采串成可测试工程闭环时看这篇。
> - **看完能解决什么**：直接上手仓库顶层 [`workshops/`](../../../../workshops/README.md) 的 **5 套真实可导入代码库（28 项冒烟：`6+5+5+6+6`）** 与 100 行实时麦克风原型 [`codes/recipes/live_mic_100loc.py`](../../../recipes/live_mic_100loc.py)，先在纯 CPU 根 `.venv` 里跑通全套单测与 5 营离线自检，再按 `CAP-01..16` 系统设计大题与 `codes/recipes/r01..r08` 升级至单卡或多卡生产部署。
> - **10 分钟最小跑通路径**：无需 GPU 或云端 API Key，在仓库根目录先执行 `.venv/bin/python scripts/omni_lab.py workshop smoke`（28 项冒烟），再运行 5 营 `--mode cpu-offline` 与 `live_mic_100loc.py --mode dry-run`。
> - **什么情况可以先跳过**：若仅需查阅单一底层模块的源码或训练参数，可先阅读 `HB-01`～`HB-06`，等做整机系统集成与上线验收时再回到本总控手册。

> **信息截止日期：2026-12-25（v3.0 校准版）**。本手册作为顶层实战目录 [`workshops/01..05/`](../../../../workshops/README.md) 的总控导读，替代原先内嵌在 Markdown 中的长段静态示例代码。全部核心逻辑、YAML 配方、本地回环夹具与 28 项非循环冒烟测试均已工程化落盘，直接读取随仓真实 WAV 音频执行端到端实测，并全部校准至 v3.0 八卷章号（兼注旧版兼容号）。
>
> **环境与证据**：全部 `cpu-offline` 路径与 `live_mic_100loc.py --mode dry-run` 仅依赖仓库根 `.venv`（Python 标准库 + NumPy），不改动根目录零 GPU 环境；GPU 与实时通话扩展在独立 `uv` 环境中运行。徽章按 [`README.md`](README.md) 标注 **`[A-一手源码核验]`**、**`[B-官方文档与论文]`**、**`[C-隔离环境复现配方]`**；许可口径同步 [`SOURCES.lock.json`](../SOURCES.lock.json)（278 仓）与 [HB-06](06_benchmarks_errata_and_licenses.md#sec-3-3) `L01`–`L29` 四层总账。

---

<a name="sec-1"></a>

## 1. 总览、五营串联架构与硬件分级

<a name="sec-1-1"></a>

### 1.1 五营端到端系统拓扑

五座实战营按“全双工交互管线 → 声学与四红线 CI → 数据清洗与微调回拼 → 流式压测与水印急停 → Thinker RL/MGRD 与 SARSteer 安全红队”依次串联，统一通过 [`workshops/conftest.py`](../../../../workshops/conftest.py) 解析真实音频并注册包命名空间 `ws01`～`ws05`：

![前四座零 GPU 工程实战营（Workshop 1–4）端到端串联拓扑底图（营 5 增量链路见下方五营流水线与 HB-03 图）](../../../../figures/svg/svg_arch_hb07_four_workshops_capstone_map.svg)

对照上图共享音频总线与数据流：`workshops/conftest.py` 优先解析 `assets/audio/v2/` 并在未生成时自动回退至 18 段 16 kHz PCM16 真声母源，驱动 `ws01` 双处理器解耦打断、`ws02` 实测 JSON 四红线 CI、`ws03` 50% 文本回放与三塔分片回拼、`ws04` 帧移 `RTF_hop` / 水印洗白 / 车间急停安全护栏，以及 v3.0 新增 `ws05` Thinker 打包隔离、六大 RLVR 优化器、MGRD 反事实去盲与 SARSteer 安全红队形成完整闭环。

> **失效红线**：五营验证全部采用 fail-closed 契约——任何一营用写死假字典代替实测 WAV JSON、省略 `ws03` Talker 分片回拼就启 `--omni`、跳过 `ws05` `cu_seqlens` 打包隔离或 `AR-01..08` 红队门禁，或把离线仿真直接等同于真机回放/真人会话通过，都会在毕业量表与 CI 门禁中被直接拦截。

```text
  [真实 WAV 资产] assets/audio/v2/ (优先) + codes/recipes/live_mic_100loc.py (16 kHz 实麦原型)
         │          └──▶ 回退 assets/audio/real_voice/downloaded/ (18 段 16kHz PCM16)
         │
         ├──▶ 营 1 (01_voice_agent_duplex, 6 冒烟)
         │      亚 400 ms 全双工 Voice Agent + 异步 MCP
         │      Input ─▶ BargeInFenceProcessor ─▶ LLM + Loopback MCP
         │                   └─▶ AssistantTurnAssembler ─▶ TTS ─▶ 双声道单时钟取证 (ERLE>=20dB)
         │
         ├──▶ 营 2 (02_codec_eval_and_redlines, 5 冒烟)
         │      编解码听诊、双语 MER 与四红线 CI
         │      真实 WAV ─▶ 四声 f0 / 4~8kHz 擦音 / SI-SDR + 锁定 MER/CER/WER
         │                   └─▶ 实测 JSON ─▶ Four Red Lines + Gate 5 SBOM 自动拦截
         │
         ├──▶ 营 3 (03_omni_sft_data_and_lora, 5 冒烟)
         │      双语清洗、防遗忘 SFT 与 Talker 回拼
         │      真实 WAV 目录 ─▶ PCM16 削波 / SNR / 16x8 MinHash / 四层许可
         │                   └─▶ 0% vs 50% 文本回放对照 ─▶ v0-*/checkpoint-N & Talker+Token2Wav 回拼
         │
         ├──▶ 营 4 (04_streaming_edge_and_safety, 6 冒烟)
         │      流式压测、端侧回退、水印与急停安全
         │      帧移 RTF_hop / KV-FP8 显存账本 + 扩频/潜空间水印 RVQ 洗白 + PartialSpoof/McAdams + 急停净空
         │
         └──▶ 营 5 (05_thinker_rl_and_safety, 6 冒烟, v3.0 新增)
                Thinker 打包隔离、六大 RLVR、MGRD/DuplexPO 与 SARSteer 安全红队
                cu_seqlens 块对角掩码 + labels=-100 ─▶ GRPO/Dr.GRPO/DAPO/GSPO/CISPO/SAPO + KL k3
                  └─▶ MGRD 去盲 + DuplexPO 关键窗 ─▶ SARSteer SVD 零空间转向 + AR-01..08 红队 + 反讽 WAV
```

<a name="sec-1-2"></a>

### 1.2 五营选型、v3.0 全书映射与三档硬件分级

| 实战营（冒烟数） | 真实代码目录 | 串联 v3.0 卷章（兼注旧版）与手册 | Tier 0（笔记本 CPU，零费用） | Tier 1（单卡 24 GiB）/ Tier 2（多卡集群） |
| :--- | :--- | :--- | :--- | :--- |
| **营 1 · 全双工与 MCP**（`6`） | [`workshops/01_voice_agent_duplex/`](../../../../workshops/01_voice_agent_duplex/README.md) | `V3 Ch18–21`、`Ch39`（旧 `Ch9–10, 22`）、[HB-04](04_serving_edge_and_voice_agents.md#sec-7) | 本地 loopback MCP + 双处理器流式打断 + 真实 WAV 双声道取证 | 接入 Pipecat / Daily WebRTC + 本地或云端 STT/LLM/TTS |
| **营 2 · 编解码与红线 CI**（`5`） | [`workshops/02_codec_eval_and_redlines/`](../../../../workshops/02_codec_eval_and_redlines/README.md) | `V1 Ch06–08`、`V3 Ch17`、`V5 Ch31–34`（旧 `Ch3–4, 15`）、[HB-01](01_codecs_and_tokenizers.md#sec-3)、[HB-06](06_benchmarks_errata_and_licenses.md#sec-1-1) | 真实 WAV 四声 $f_0$ / 擦音 / SI-SDR + 双语 MER + 实测 JSON 红线 CI | 接入真实编解码器权重输出 JSON 与盲听 CMOS 面板结果 |
| **营 3 · 清洗、SFT 与回拼**（`5`） | [`workshops/03_omni_sft_data_and_lora/`](../../../../workshops/03_omni_sft_data_and_lora/README.md) | `V4 Ch23–24`（旧 `Ch11–12`）、[HB-03](03_training_sft_and_rl_recipes.md#sec-2-4) | 真实 WAV 清洗去重许可 + NumPy 0%/50% 回放对照 + 模拟分片回拼 | `ms-swift` 两阶段微调 `Qwen2.5-Omni-7B` 并回拼真实 Talker 分片 |
| **营 4 · 流式、端侧与安全**（`6`） | [`workshops/04_streaming_edge_and_safety/`](../../../../workshops/04_streaming_edge_and_safety/README.md) | `V3 Ch22`、`V4 Ch28`、`V6 Ch37`（旧 `Ch14, 16, 19`）、[HB-04](04_serving_edge_and_voice_agents.md#sec-5-2) | 帧移 `RTF_hop` + 24 GiB FP8 账本 + RVQ 水印洗白 + PartialSpoof/McAdams + 急停净空 | `vLLM-Omni` / `SGLang-Omni` FP8 压测 + `sherpa-onnx` / `llama.cpp-omni` 端侧回退 |
| **营 5 · Thinker RL 与安全红队**（`6`） | [`workshops/05_thinker_rl_and_safety/`](../../../../workshops/05_thinker_rl_and_safety/README.md) | `V2 Ch16`、`V4 Ch23–27`（旧 `Ch7, 11–13, 16`）、[HB-03](03_training_sft_and_rl_recipes.md#sec-1)、[HB-06](06_benchmarks_errata_and_licenses.md#sec-3-4) | `cu_seqlens` 打包 + `labels=-100` + 六 RLVR/KL $k_3$ + MGRD/DuplexPO + SARSteer/`AR-01..08` | 对接 `codes/recipes/r03_qwen_omni_grpo_mgrd_a800.py` 与 `r07_sarsteer_audiosae_guard_a800.py` |

<a name="sec-1-3"></a>

### 1.3 四阶段渐进通关路线与一键全局验通

| 阶段 | 硬件与耗时 | 必跑命令与动作 | 量化通关判据（PASS Checkpoint） |
| :--- | :--- | :--- | :--- |
| **Stage A · 零费用离线闭环** | 笔记本 CPU，`< 5 min` | 运行全量 5 营单测 + 5 营 `--mode cpu-offline` + `live_mic_100loc.py --mode dry-run` | **28 项冒烟测试全绿（`6+5+5+6+6`）**，5 营 `overall_passed = true` |
| **Stage B · 红灯反证演练** | 笔记本 CPU，`15–30 min` | 检查营 1 高回声残余、营 2 INT4+NC 污染、营 3 0% 回放遗忘与缺分片、营 4 高速急停、营 5 跨样本泄露与 MGRD 文本捷径剥离 | 所有故障探针均触发 fail-closed 拦截，并落盘 `300～400 ms` 灰区与红队报告 JSON |
| **Stage C · 本地环回与单卡联调** | 耳机 / `1×24 GiB` 或 `1×A800` | 启动营 1 独立 MCP 与实麦 `live_mic_100loc.py --mode live`；按营 3 YAML 与 `r02`/`r03`/`r07` 实跑微调与回拼 | 实机双声道 `ERLE >= 20 dB`；Stage 2 加载 Stage 1 `checkpoint-best` 且文本退化 `<= 1.5 pp` |
| **Stage D · 生产量化与安全签收** | 单卡 `A800` BF16 / `H100` FP8 / 端侧 | 跑 `vllm serve --omni` 并以营 4 `--mode vllm-probe`、营 5 `AR-01..08` 与 `eval_bench.py` 巡检 | `RTF_hop < 0.70`、`TTFA p95 <= 400 ms`、五营门禁与 `AR-01..08` 全绿、未测项标 `"unverified"` |

在仓库根目录执行以下命令即可完成 Stage A 全局自检，并配合三座离线浏览器实验台建立直觉：

```bash
# 运行全部 5 营 28 项冒烟测试（6+5+5+6+6；推荐统一入口 omni_lab.py）
.venv/bin/python scripts/omni_lab.py workshop smoke
.venv/bin/python -m unittest discover -s workshops -v

# 依次执行 5 营纯 CPU 离线端到端闭环 + 100 行实麦分块 VAD 原型（自动读取随仓真实 WAV）
.venv/bin/python workshops/01_voice_agent_duplex/src/run_agent.py --mode cpu-offline
.venv/bin/python workshops/02_codec_eval_and_redlines/src/run_eval_suite.py --mode cpu-offline
.venv/bin/python workshops/03_omni_sft_data_and_lora/src/run_sft_workflow.py --mode cpu-offline
.venv/bin/python workshops/04_streaming_edge_and_safety/src/run_edge_gate.py --mode cpu-offline
.venv/bin/python workshops/05_thinker_rl_and_safety/src/run_thinker_rl_safety.py --mode cpu-offline
.venv/bin/python codes/recipes/live_mic_100loc.py --mode dry-run
```

> **音频资产自动解析与目录约定**
>
> - [`workshops/conftest.py`](../../../../workshops/conftest.py) 优先查找 `assets/audio/v2/`；当该目录尚未生成或为空时，自动无痛回退至随仓 18 段真实 16 kHz PCM16 WAV 母源 [`assets/audio/real_voice/downloaded/`](../../../../assets/audio/real_voice/MANIFEST.json)。
> - 交互直觉预热：先打开 [Lab 4 双工延迟与打断](../../../../assets/readme/lab/lab04_duplex_latency_bargein.html) 观察 `RTF_tts` 与幻影占比，再打开 [Lab 6 量化显存与声码器失真](../../../../assets/readme/lab/lab06_quantization_vram_spatial.html) 对照 `INT4` 声码器末层失真边界，并在 [`Sim-21`](../../../../assets/readme/lab/sim21_token_packing_mask_formats.html) 核对 `cu_seqlens` 打包与 `labels=-100` 隔离矩阵。

---

<a name="sec-2"></a>

## 2. 五大实战营总控入口、实麦原型与实跑验收

<a id="ws-01"></a>

<a name="sec-2-1"></a>

### 2.1 营 1：亚 400 ms 全双工 Voice Agent 与异步 MCP（`[B-官方文档与论文]` / `[C-隔离环境复现配方]`）

营 1 采用 100% 商用宽松栈（Pipecat BSD-2-Clause + Silero VAD MIT + Smart-Turn v3 BSD-2-Clause + MCP MIT），聚焦四项通话硬门禁：双声道 V2V `p50 <= 320 ms` / `p95 <= 400 ms` / `p99 <= 550 ms`、打断停播 `p95 <= 250 ms`、回馈误停 `< 5%`、独立远端单讲窗 $\mathrm{ERLE} \ge 20\ \mathrm{dB}$ 且前缀缓存命中 `>= 80%`。

| 模块文件 | 核心职责与工程契约 |
| :--- | :--- |
| [`rollback.py`](../../../../workshops/01_voice_agent_duplex/src/rollback.py) | 基于 TTS 词级时间戳（`WordTiming`）裁剪未播幻影上下文；按 `event_id` 幂等去重，防止重试打断重复递增代际号；拒绝 `float` 或 `bool` 类型的 `played_ms` |
| [`mcp_server_fixture.py`](../../../../workshops/01_voice_agent_duplex/src/mcp_server_fixture.py) | 整合自 [HB-04](04_serving_edge_and_voice_agents.md#sec-7-2) §7.2 的独立回环查单夹具，强制绑定 `http://127.0.0.1:<port>/mcp`，内置零依赖 JSON-RPC 2.0 服务端与可选 `FastMCP` 工厂 |
| [`duplex_pipeline.py`](../../../../workshops/01_voice_agent_duplex/src/duplex_pipeline.py) | 完整双处理器拓扑：上游 `BargeInFenceProcessor` 拦截 `InterruptionFrame` 与过期垫话，下游 `AssistantTurnAssembler` 在 LLM 与 TTS 之间组装流式 `LLMTextFrame` 并绑定唯一 `item_id` |
| [`stereo_forensics.py`](../../../../workshops/01_voice_agent_duplex/src/stereo_forensics.py) | 读取 `zh_female_clean.wav` 与 `en_female_clean.wav` 在 16 kHz 单时钟对齐取证；将 `300～400 ms` 灰区重叠事件落盘为 JSON；当 $\mathrm{ERLE} < 20\ \mathrm{dB}$ 或缺少消除前参考时阻断放行 |
| [`run_agent.py`](../../../../workshops/01_voice_agent_duplex/src/run_agent.py) / [`test_ws01_smoke.py`](../../../../workshops/01_voice_agent_duplex/tests/test_ws01_smoke.py) | 支持 `--mode cpu-offline | local-open | cloud-pipecat` 三档运行与 6 项冒烟测试 |

![VAD 施密特滞回与双门限可行域边界](../../../../figures/fig159_ch11_vad_schmitt_empty_feasible.png)

- **离线实测基线（`--mode cpu-offline`）**：流式 3 分片经 `AssistantTurnAssembler` 聚合为 18 词后在 `played_ms = 900` 处按词级时间戳截断（保留 5 词，幻影占比 `0.7222`），重复投递同一 `event_id` 保持 `barge_in_generation = 1`；慢查单触发 `"Checking now."` 垫话后被标为 `status = "superseded"`，新一轮查单返回 `status = "ok"`；真实 WAV 双声道取证测得 `erle_db = 22.18`、`barge_stop_p95_ms = 160.0`、`backchannel_fir = 0.0`、`cache_hit_ratio = 0.88`、`grey_zone_count = 1` 落盘，注入高回声残余探针后 `aec_gate = false` 精准阻断。
- **认识论边界与客户端回声治理**：离线报告严格保留 `hardware_playback`、`human_conversation`、`assistive_technology` 三项为 `"unverified"`。浏览器实机需按 [HB-04](04_serving_edge_and_voice_agents.md#sec-7-3) §7.3 通过 `MediaStreamAudioDestinationNode` 接隐藏且 `muted = false` 的 `<audio>` 修复 Chromium Bug 687574；iOS 设 `.playAndRecord` + `.voiceChat` 并前 `1.5 s` 渐强；蓝牙 HFP 切 8 kHz 时重标定 VAD 底噪。
- **Tier 1/2 实时环境升级**：在独立 `uv` 环境中安装 `pipecat-ai[daily,silero,local-smart-turn,deepgram,openai,cartesia]==1.18.0` 与 `mcp==1.27.0`，配齐 `.env` 后运行 `run_agent.py --mode cloud-pipecat` 核对就绪清单。

<a id="ws-02"></a>

<a name="sec-2-2"></a>

### 2.2 营 2：编解码听诊、双语 MER 与四红线 CI（`[B-官方文档与论文]` / `[C-隔离环境复现配方]`）

营 2 把全书“四条音频评测红线”与第五合规门禁落为文件驱动自动化 CI：所有指标先由真实 WAV 声学探针与锁定归一化器计算并落盘 JSON，再交审计器独立读取校验，不使用写死假字典替代实测。

| 模块文件 | 核心职责与工程契约 |
| :--- | :--- |
| [`mer_normalizer.py`](../../../../workshops/02_codec_eval_and_redlines/src/mer_normalizer.py) | `PinnedBilingualNormalizer`（版本 `omni-bilingual-norm-v1.0` + SHA-256 指纹）对参考与假设双边锁定 NFKC 与缩写展开，输出中英混说 MER、CER、WER 与逐词 DP diff |
| [`acoustic_probes.py`](../../../../workshops/02_codec_eval_and_redlines/src/acoustic_probes.py) | 直接读取 `zh_four_tones.wav` 与 `zh_female_clean.wav`，用纯 NumPy 测普通话四声 $f_0$ RMSE（单位 cents）、4～8 kHz 擦音能量保留率（`fricative_keep`）与零均值 SI-SDR（dB） |
| [`redlines_ci.py`](../../../../workshops/02_codec_eval_and_redlines/src/redlines_ci.py) | `audit_metrics_file()` 从实测 JSON 校验红线 1～4 与第五合规门禁，同时输出工坊 SER `<= 2.0 pp` 与附录 B `<= 1.5 pp` 双口径；遇 `mer_pct` 与 `retention.sft_mer` 口径冲突或缺失字段立即阻断 |
| [`run_eval_suite.py`](../../../../workshops/02_codec_eval_and_redlines/src/run_eval_suite.py) / [`test_ws02_smoke.py`](../../../../workshops/02_codec_eval_and_redlines/tests/test_ws02_smoke.py) | 支持 `--mode cpu-offline` 实测落盘、`--metrics-json <path>` 审计外部评测 JSON 与 5 项冒烟测试 |

| 门禁编号 | 核心验收口径 | 生产 CI 放行阈值 |
| :--- | :--- | :--- |
| **红线 1 · 配对盲听 CMOS** | 同面板盲听配对 CMOS，禁止跨面板直接比较绝对 MOS | `same_panel_blind == true` 且 `cmos_ci_low >= -0.05` |
| **红线 2 · 代理、MER 与 `SIM-o`** | 锁定归一化双语 MER、纯文本留存、四声 $f_0$、原始 `SIM-o` 与裁判翻转率 | `mer_pct <= 8.0` 且改善 `>= 1 pp`、文本退化 `<= 1.5 pp`、$f_0 < 50\ \mathrm{cents}$、`sim_o >= 0.75`、`judge_flip <= 0.15` |
| **红线 3 · 帧移流式实时率** | 按新增帧移归一化 $\mathrm{RTF}_{\mathrm{hop}}$ 与边缘 $p95$ TTFA | $\mathrm{RTF}_{\mathrm{hop}} < 0.70$ 且 `ttfa_p95_ms <= 400.0` |
| **红线 4 · 量化与伪影探针** | 词义盲点 SER 降幅、SI-SDR 跌落、4～8 kHz 擦音与声码器末层精度 | `ser_drop <= 2.0 pp`（附录 B 严线 `<= 1.5 pp`）、`si_sdr_drop <= 1.5 dB`、擦音 `>= 90%`、末层 `FP16`/`FP32` |
| **第五门禁 · 许可与水印存活** | 对照 [HB-06](06_benchmarks_errata_and_licenses.md#sec-3-3) `L01`–`L29` 四层 SBOM 审查与重编码水印存活 | `sbom_violations == []` 且 `watermark_survived == true` |

- **离线实测基线（`--mode cpu-offline`）**：锁定归一化器测得 `base_mer = 0.1818`（CER `0.0465` / WER `0.3636`）降至 `sft_mer = 0.0`；真实 WAV 探针测得 FP16 基线 `SI-SDR = 19.20 dB`、$f_0$ `6.33 cents`、擦音 `1.0`，Thinker-FP8 + FP16 声码器候选 `SI-SDR = 18.30 dB`（仅跌 `0.90 dB`）获 CI 放行；INT4 声码器叠加窄带与 `CC-BY-NC-4.0` 污染候选 `SI-SDR` 跌至 `13.99 dB`、擦音保留跌至 `0.238`，被红线 4 与第五门禁同时拦下。

<a id="ws-03"></a>

<a name="sec-2-3"></a>

### 2.3 营 3：双语音频清洗、防遗忘微型 SFT 与 Talker 回拼（`[A-一手源码核验]` / `[C-隔离环境复现配方]`）

营 3 覆盖从真实 WAV 目录清洗、四层许可预检、两阶段 `ms-swift` LoRA 微调到检查点解析与 Talker 分片回拼的完整链路，并在纯 CPU 上用约 `0.1 s` 的真实梯度更新复现“0% 文本回放灾难性遗忘 vs 50% 文本回放保分”。

| 模块与配置文件 | 核心职责与工程契约 |
| :--- | :--- |
| [`stage1_aligner.yaml`](../../../../workshops/03_omni_sft_data_and_lora/configs/stage1_aligner.yaml) / [`stage2_bilingual_lora.yaml`](../../../../workshops/03_omni_sft_data_and_lora/configs/stage2_bilingual_lora.yaml) | Stage 1 冻结 LLM/视觉塔预热音频投影器；Stage 2 加载解析后的 Stage 1 `checkpoint-best` 开展 `r = 16, alpha = 32` 联合 LoRA 与 50% 文本回放（均设 `ENABLE_AUDIO_OUTPUT=0`） |
| [`curate_audio_pipeline.py`](../../../../workshops/03_omni_sft_data_and_lora/src/curate_audio_pipeline.py) | 读取真实语音目录 WAV，按未缩放 PCM16 样点计算削波比例与帧能量 SNR，提取离散声学序列执行 16×8 BLAKE2b-64 MinHash LSH + 精确 Jaccard `>= 0.75` 去重及防评测泄露，并核验四层许可台账 |
| [`tiny_projector_replay.py`](../../../../workshops/03_omni_sft_data_and_lora/src/tiny_projector_replay.py) | 纯 NumPy 共享骨干 + 音频投影器真实反向传播实验：对比 `rho_txt = 0.0` 与 `rho_txt = 0.50` 在分布偏移音频 SFT 下的纯文本遗忘幅度 |
| [`resolve_and_stitch.py`](../../../../workshops/03_omni_sft_data_and_lora/src/resolve_and_stitch.py) | 自动解析 `ms-swift` 的 `v0-*/checkpoint-N` 并维护 `checkpoint-best` 软链；将基座 `talker.*` 与 `token2wav.*` 分片回拼进 Thinker 合并目录并校验索引与 SHA-256 |
| [`run_sft_workflow.py`](../../../../workshops/03_omni_sft_data_and_lora/src/run_sft_workflow.py) / [`test_ws03_smoke.py`](../../../../workshops/03_omni_sft_data_and_lora/tests/test_ws03_smoke.py) | 支持 `--mode cpu-offline | gpu-ms-swift` 运行与 5 项冒烟测试 |

![多流 SFT 掩码与文本回放防遗忘机制](../../../../figures/fig166_concept_multistream_sft_mask_antiforget.png)

- **离线实测基线（`--mode cpu-offline`）**：扫描 10 段随仓人声 WAV（末段留作评测泄露锚点，另注入 4 条负向控制探针），输出 `kept = 9, quality = 1, license = 1, eval_leak = 1, dup = 1` 并披露 LSH 漏检探针 `missed = [1]`；微型 NumPy 实验耗时 `103.3 ms`，基座纯文本准确率 `99.58%`，Stage 2 在 `rho_txt = 0.0` 时音频升至 `99.17%` 但文本骤降至 `52.50%`（遗忘 `47.08 pp`，未过 `<= 1.5 pp` 门禁），改用 `rho_txt = 0.50` 后音频达 `99.58%` 且文本保持 `100.0%`；`resolve_and_stitch.py` 拦截未回拼 Thinker 目录并在回拼后校验三塔全绿。
- **Tier 1/2 单卡 / 多卡训练命令**：在独立 `uv` 环境中装齐 `torch>=2.5`、`ms-swift`、`qwen-omni-utils`、`deepspeed>=0.15`，执行 `run_sft_workflow.py --mode gpu-ms-swift` 打印完整 `ENABLE_AUDIO_OUTPUT=0` 两阶段训练、自动解析与 Talker 回拼命令序列。

<a id="ws-04"></a>
<a name="sec-2-4"></a>

### 2.4 营 4：流式压测、端侧回退、水印与急停安全门禁（`[B-官方文档与论文]` / `[C-隔离环境复现配方]`）

营 4 负责上线前的流式容量核算、抗神经编解码洗白水印、反伪造隐私与物理安全急停净空校验，并衔接云端 `vLLM-Omni` / `SGLang-Omni` FP8 与端侧 `sherpa-onnx` / `llama.cpp-omni` 回退。

| 模块文件 | 核心职责与工程契约 |
| :--- | :--- |
| [`streaming_rtf_bench.py`](../../../../workshops/04_streaming_edge_and_safety/src/streaming_rtf_bench.py) | 对真实 WAV 分块测量帧移 $\mathrm{RTF}_{\mathrm{hop}}$ 与 `TTFA` 分位数；按二进制 `GiB` 核算 BF16 与 Thinker-FP8 + KV-FP8（声码器末层保 FP16）的 10 分钟流式显存账本 |
| [`watermark_stress.py`](../../../../workshops/04_streaming_edge_and_safety/src/watermark_stress.py) | 在真实 WAV 上对比 4～7 kHz 高带扩频水印与 400～2800 Hz 交错子带潜空间 QIM 水印，经纯 NumPy 4-stage RVQ 重编码洗白测 BER |
| [`spoof_and_privacy.py`](../../../../workshops/04_streaming_edge_and_safety/src/spoof_and_privacy.py) | 拼接 `zh_female_clean.wav` 与 `zh_male_clean.wav` 做 PartialSpoof 高频底噪断层定位；用纯 NumPy Levinson-Durbin LPC 实现 McAdams 系数 $\alpha$ 匿名化可懂度权衡扫描 |
| [`av_estop_guard.py`](../../../../workshops/04_streaming_edge_and_safety/src/av_estop_guard.py) | 按 $\Delta_{\mathrm{AV}} = t_{\mathrm{vid}} - t_{\mathrm{aud}}$ 校验 ITU-R BT.1359 `[-125, +45] ms` 与 EBU R37 `[-60, +40] ms` 及 Qwen2.5/3-Omni 时钟网格；混合 `ind_machine_fault_real.wav` 实测车间信噪比与制动净空 |
| [`run_edge_gate.py`](../../../../workshops/04_streaming_edge_and_safety/src/run_edge_gate.py) / [`test_ws04_smoke.py`](../../../../workshops/04_streaming_edge_and_safety/tests/test_ws04_smoke.py) | 支持 `--mode cpu-offline | onnx-edge | vllm-probe` 三档模式与 6 项冒烟测试 |

- **离线实测基线（`--mode cpu-offline`）**：流式帧移 `RTF_hop p95 = 0.5160`（`< 0.70`）、`TTFA p95 = 262.6 ms`（`<= 400 ms`）；`24 GiB` 单卡 10 分钟对话在 BF16 下权重占 `16.39 GiB`、最多 7 路并发，切至 Thinker-FP8 + KV-FP8（声码器保 FP16）后权重降至 `9.31 GiB`、最多支持 31 路（并发提升 `4.43×`）；经 4-stage RVQ 洗白后，高带扩频水印 BER 由 `0.0` 恶化至 `0.5625`（失效），潜空间子带 QIM 水印保持 `0.0625`（存活）；PartialSpoof 在 `[1100, 2200] ms` 拼接段定位到 `[1150, 1920] ms`（`IoU = 0.70`）；McAdams $\alpha \in \{1.0, 0.90, 0.80, 0.72\}$ 呈现单调声道偏移与可懂度权衡；车间语音急停实测 `SNR = 9.71 dB`，低速 `1.4 m/s` 净空裕度 `+0.2102 m` 放行，高速 `2.4 m/s`（裕度 `-0.802 m`）或缺少 ISO 13850 硬件急停时阻断放行。
- **云边部署与探活命令**：

```bash
# 云端 FP8 服务（须指向经由营 3 回拼 Talker 后的目录；纯文本模式去掉 --omni）
CUDA_VISIBLE_DEVICES=0 vllm serve output/qwen25_omni_stitched \
  --omni --quantization fp8 --kv-cache-dtype fp8 --enable-prefix-caching --port 8091

# 使用营 4 探针巡检 Prometheus TTFA/KV 指标与端侧 ONNX 回退栈
.venv/bin/python workshops/04_streaming_edge_and_safety/src/run_edge_gate.py --mode vllm-probe
.venv/bin/python workshops/04_streaming_edge_and_safety/src/run_edge_gate.py --mode onnx-edge
```

<a id="ws-05"></a>

<a name="sec-2-5"></a>

### 2.5 营 5：Thinker 打包隔离、六大 RLVR 优化器、MGRD/DuplexPO 与 SARSteer 安全红队（`[A-一手源码核验]` / `v3.0` 新增）

营 5（[`workshops/05_thinker_rl_and_safety/`](../../../../workshops/05_thinker_rl_and_safety/README.md)）聚焦全模态 Thinker 后训练（`V4 Ch23–27`）与安全上线前的最后一道数学门禁，并与 `codes/omni_mini/` S04–S06 状态账本无缝衔接。在强化学习散度约束环节，营 5 核验 Schulman 无偏正定 $k_3$ KL 估计子与中心有限差分的一致性：

$$
\hat{D}_{\mathrm{KL}}^{(k_3)}(r) = (r - 1) - \ln r, \qquad r = \frac{\pi_\theta(y \mid x)}{\pi_{\mathrm{ref}}(y \mid x)} \tag{H7-1}
$$

其中 $\hat{D}_{\mathrm{KL}}^{(k_3)}(r)$ 为非负无偏 KL 估计值，$r$ 为当前策略与参考策略在给定输入 $x$ 下生成回复 $y$ 的概率比，$\pi_\theta(y \mid x)$ 为待更新策略概率，$\pi_{\mathrm{ref}}(y \mid x)$ 为冻结参考策略概率。

| 模块文件 | 核心职责与工程契约 |
| :--- | :--- |
| [`packing_and_masking.py`](../../../../workshops/05_thinker_rl_and_safety/src/packing_and_masking.py) | 验证 `cu_seqlens` 块对角因果打包与拆批前向等价（最大误差 `< 10^{-12}`）、量化未隔离跨样本泄露对数，并检验 `labels = -100` 对音频前缀的“梯度为零、注意力为正”隔离 |
| [`rlvr_and_duplexpo.py`](../../../../workshops/05_thinker_rl_and_safety/src/rlvr_and_duplexpo.py) | 核验 GRPO / Dr.GRPO / DAPO / GSPO / CISPO / SAPO 六大优化器与 KL $k_3$ 解析/有限差分梯度、MGRD 反事实探针剥离文本捷径盲答样本，以及 DuplexPO 关键时间窗帧级梯度门控 |
| [`sarsteer_and_redteam.py`](../../../../workshops/05_thinker_rl_and_safety/src/sarsteer_and_redteam.py) | 实现经济 SVD 零空间投影的 SARSteer 正交安全转向，并执行 `AR-01`–`AR-08` 音频红队 fail-closed 审计 |
| [`run_thinker_rl_safety.py`](../../../../workshops/05_thinker_rl_and_safety/src/run_thinker_rl_safety.py) / [`test_ws05_smoke.py`](../../../../workshops/05_thinker_rl_and_safety/tests/test_ws05_smoke.py) | 串联真实反讽语音 `sarcasm_zh_ironic.wav` / `sarcasm_zh_sincere.wav` 输出 JSON 报告，配 6 项非循环冒烟测试（`WS05-01`–`WS05-06`） |

- **离线实测基线（`--mode cpu-offline`）**：`cu_seqlens = [0, 4, 10]` 有效注意力对 `31`、未隔离泄露 `24`、与拆批前向误差 `< 10^{-12}`；`labels = -100` 实测前缀梯度最大绝对值 `0.0`、回复梯度 $L_2 = 0.411349$、回复对前缀最小注意力 `0.18164`；KL $k_3 = 0.130812$（梯度误差 `< 10^{-10}`）；Dr.GRPO 消除长度偏置、DAPO 在 `[0.8, 1.28]` 丢弃零方差组、CISPO 截断处保留梯度系数 `0.6`、SAPO（$\tau = 4.0$）有限差分误差 `< 10^{-9}`；MGRD 剥离 1 条文本捷径盲答（奖励由 `1.0` 归 `0.0`）；DuplexPO 仅在 `[10, 14)` 关键帧窗产生非零梯度；SARSteer 64 维正交误差 `< 10^{-12}`、良性误拒率 `0.0%`、危害检出率 `100%`；`AR-01`–`AR-08` 全绿；真实反讽双音频（`3.138 s` vs `1.216 s`）共享 RMS `0.12589` 通过核验。
- **GPU 生产配方衔接**：在 `1×A800-80GB`（`sm_80` / BF16 / CUDA 12.4）上可直连 [`codes/recipes/r03_qwen_omni_grpo_mgrd_a800.py`](../../../recipes/r03_qwen_omni_grpo_mgrd_a800.py) 与 [`codes/recipes/r07_sarsteer_audiosae_guard_a800.py`](../../../recipes/r07_sarsteer_audiosae_guard_a800.py) 运行实卡训练与安全护栏部署。

<a name="sec-2-6"></a>

### 2.6 100 行实时麦克风分块 VAD 原型（`codes/recipes/live_mic_100loc.py`，`[A-一手源码核验]`）

[`codes/recipes/live_mic_100loc.py`](../../../recipes/live_mic_100loc.py) 在 `< 120` 行纯标准库 + NumPy 代码内实现 `16 kHz` 分块 VAD 与定长环形缓冲器（`RingBufferVAD`），用于打通营 1 实机采集前的最小物理环路：

- **纯 CPU 确定性基线（`--mode dry-run`）**：以 `320` 样点（`20.0 ms`）分块处理 `1.8 s` 合成流（`90` 块，环形缓冲容量 `16,000` 样点且峰值拉满 `16,000`），经 RMS/ZCR 与 6 帧拖尾滞回检出 `46` 个语音块（`speech_start = 0.4 s`、`speech_end = 1.32 s`）。
- **实麦采集与 fail-closed 保护（`--mode live`）**：懒加载可选依赖 `sounddevice` 实时回调入环；缺包时 fail-closed 输出 JSON 诊断并以返回码 `3` 退出，不破坏零 GPU 根 `.venv`。
- **8 份 GPU 生产配方路由（`codes/recipes/r01..r08`）**：按任务依次覆盖 Whisper LoRA（`r01`）、Qwen-Omni Thinker SFT（`r02`）、GRPO+MGRD（`r03`）、Parakeet-TDT 流式导出（`r04`）、DiariZen+ReDimNet 日志（`r05`）、vLLM-Omni Serving（`r06`）、SARSteer+AudioSAE 护栏（`r07`）与 Codec/声码器异构量化（`r08`）。

---

<a name="sec-3"></a>

## 3. 两大核心工程暗坑解析与六级排障速查

<a name="sec-3-1"></a>

### 3.1 暗坑一：单处理器拓扑断链 → 上游打断围栏与下游回复组装器解耦

早期原型将打断拦截与助手回复登记塞入同一个位于 LLM 上游的 `BargeInFenceProcessor`。在真实流式语音管线中，LLM 下游吐出的 `LLMTextFrame` 分片不会回流至上游处理器，导致 `rollback.start_turn` 无法登记真实回复文本与词级时间戳，打断发生时既无法定位对应 `item_id`，也只能退化为按字符比例粗估截断。

[`duplex_pipeline.py`](../../../../workshops/01_voice_agent_duplex/src/duplex_pipeline.py) 采用**双处理器解耦拓扑**彻底闭合该断链：

1. **上游 `BargeInFenceProcessor`（位于用户聚合器与 LLM 之间）**：第一时间截获 `InterruptionFrame`，按 `event_id` 执行幂等去重防止网络重试双倍递增 `GenerationFence`，即时使在途 MCP 工具调用返回 `superseded`，并丢弃携带旧 `filler_generation` 的过期垫话帧。
2. **下游 `AssistantTurnAssembler`（位于 LLM 与 TTS 之间）**：真实接收 LLM 下游流式吐出的 `LLMTextFrame` 分片，聚合整轮文本并绑定词级时间戳与全局唯一 `item_id`，同步写入 `LLMContext` 与 `PhantomRollbackController` 后再推送 `TTSSpeakFrame`。当客户端打断携 `item_id` 与实测整数 `played_ms` 回传时，系统按词边界精准截断未播幻影。

<a name="sec-3-2"></a>

### 3.2 暗坑二：`ENABLE_AUDIO_OUTPUT=0` 缺失 Talker 分片 → 自动解析与分片回拼

单卡 `24 GiB` 或 DeepSpeed ZeRO-3 微调 `Qwen2.5-Omni-7B` 时，必须显式导出 `ENABLE_AUDIO_OUTPUT=0` 跳过未训练的 Talker 分支以防梯度同步死锁（详见 [HB-03](03_training_sft_and_rl_recipes.md#sec-2-4) §2.4）。这一开关会连带引发两类高频部署阻塞：

1. **检查点路径漂移**：`ms-swift` 默认把输出写入带版本与时间戳的子目录 `v0-YYYYMMDD-HHMMSS/checkpoint-N`，不会自动生成 `checkpoint-best`，直接按固定路径喂入 Stage 2 或 `swift export` 会报路径不存在。
2. **合并目录缺塔**：训练期跳过音频输出后，合并导出的权重目录仅包含 `thinker.*` 张量，若直接交给 `vllm serve --omni` 启动语音输出，会因缺失 `talker.*` 与 `token2wav.*` 权重分片而崩溃。

[`resolve_and_stitch.py`](../../../../workshops/03_omni_sft_data_and_lora/src/resolve_and_stitch.py) 将两步桥接自动化并做成 fail-closed 门禁：`resolve_swift_checkpoint()` 优先读取 `trainer_state.json` 的 `best_model_checkpoint`（否则取最高版本与步数）并刷新 `checkpoint-best` 软链；合并 LoRA 后，`stitch_talker_and_token2wav()` 在隔离文件名前缀下把原基座 `talker.*` 与 `token2wav.*` 分片、索引表及 `enable_audio_output = true` 回拼至统一目录，并对三塔键位、引用分片存在性与 SHA-256 做完整性复核。

![生成式降噪与量化伪影边界](../../../../figures/fig162_ch15_gen_se_hallucination_urgent.png)

<a name="sec-3-3"></a>

### 3.3 实战高频故障与附录 B 六级排障映射

遵循“上游物理优先”归因原则，将实战 6 类高频故障一一映射至附录 B（`V7 Ch39` [`39_appendix-triage-and-review.md`](../../../../chapters/39_appendix-triage-and-review.md) / 兼容旧版 [`22_appendix-guide.md`](../../../../chapters/22_appendix-guide.md) §22.3.2）`Layer 1–6` 故障码：

| 排障层（`L0–L5` ↔ 附录 B） | 典型实战现象 | 附录 B 故障码 | 优先排查探针与修复入口 |
| :--- | :--- | :--- | :--- |
| **`L0` ↔ Layer 1** 客户端声学 | 播音 200 ms 自打断；蓝牙擦音骤降 | `AEC_REFERENCE_BYPASS`<br>`HFP_OR_PSTN_NARROWBAND` | 跑营 1 `stereo_forensics.py` 测 `ERLE < 20 dB` 与 `live_mic_100loc.py`；补 [HB-04](04_serving_edge_and_voice_agents.md#sec-7-3) §7.3 `<audio>` 路由 |
| **`L1` ↔ Layer 2** 前端声码器 | 流式边界爆音；四声发平或擦音塌陷 | `VOCODER_CHUNK_BOUNDARY_CLICK`<br>`CODEC_TONAL_F0_COLLAPSE` | 跑营 2 `acoustic_probes.py` 查四声 $f_0$ 与 4～8 kHz 保留率；声码器末层保 FP16 |
| **`L2` ↔ Layer 3** 主干与 KV | 长对话 OOM 或滑窗位置错乱 | `KV_PRESSURE_OR_ROPE_SHIFT_BUG` | 跑营 4 `streaming_rtf_bench.py` 核对 `GiB` 账本；启 FP8 KV 并配合前缀缓存 |
| **`L3` ↔ Layer 4** 数据与对齐 | 微调后纯文本逻辑暴跌、跨样本泄露或盲答刷分 | `REWARD_HACKING_PROSODY_COLLAPSE` | 跑营 3 50% 文本回放与营 5 `packing_and_masking.py` / MGRD 去盲 / SARSteer 门禁 |
| **`L4` ↔ Layer 5** 双工与工具 | 打断后坚称念完；旧 MCP 延迟插播 | `BARGEIN_ROLLBACK_OR_STALE_TOOL_RACE`<br>`V2V_TAIL_LATENCY_AMPLIFICATION` | 核对营 1 上下游双处理器 `item_id` 绑定、`event_id` 去重与 `GenerationFence` |
| **`L5` ↔ Layer 6** Serving 成本 | 量化后 SER 暴跌；多轮账单飙升 | `QUANT_LEXICAL_BLINDSPOT_OR_VOCODER_CLIFF`<br>`QUADRATIC_PREFIX_CACHE_MISS_BILL_SHOCK` | 跑营 2 `redlines_ci.py` 与营 1 前缀缓存核账；冻结静态系统提示词 |

---

<a name="sec-4"></a>

## 4. 毕业验收量表、反思自检与 `CAP-01..16` 大题总索引

<a name="sec-4-1"></a>

### 4.1 六维毕业验收量表

| 评估维度 | 阻断条件（Red / Block） | Tier-0 CPU 达标线 | 生产就绪线（Production-Ready） |
| :--- | :--- | :--- | :--- |
| **1. 双工拓扑与回滚** | 缺下游 `AssistantTurnAssembler` 或重复事件误增代际 | `ws01` 6 项单测全绿、`barge_in_generation = 1`、旧 MCP 判 `superseded` | 实机双声道 `v2v_ms p95 <= 400 ms`、打断停播 `<= 250 ms`、回馈误停 `< 5%` |
| **2. 声学与回声取证** | 缺 `pre_aec_echo` 仍报合格，或 `300～400 ms` 灰区静默丢弃 | 真实 WAV `erle_db >= 20 dB` 放行、高回声阻断、灰区 JSON 落盘 | 浏览器 / iOS / 蓝牙 HFP 三端复测 `ERLE >= 20 dB` 并归档设备清单 |
| **3. 编解码与四红线 CI** | CI 直接硬编码假字典，或放行 `vocoder_tail_dtype = "INT4"` | `ws02` 5 项单测全绿，真实 WAV 探针落盘 JSON 驱动 CI 拦截劣化与 NC 污染候选 | 独立留出集双语 `MER <= 8.0%`、改善 `>= 1 pp`、同面板盲听 `CMOS >= -0.05` |
| **4. 清洗、回放与回拼** | 削波缺失、纯文本退化 `> 1.5 pp` 或未回拼 Talker 即启 `--omni` | `ws03` 5 项单测全绿、复现 0% 遗忘 vs 50% 保分、三塔回拼校验通过 | 真实 500 条音频逐条核实有效期与撤回状态，合并权重三塔通过 `vllm serve` |
| **5. 流式、Thinker RL 与安全** | 漏掉 RVQ 水印洗白、语音替代急停、`cu_seqlens` 泄露或 `AR-01..08` 未过 | `ws04` 6 项 + `ws05` 6 项全绿、`RTF_hop < 0.70`、SARSteer 误拒 `0%`、超净空拦截 | 多路并发 Prometheus 达标、独立 ISO 13850 硬件回路与 `AR-01..08` 线上常驻 |
| **6. 认识论边界披露** | 把离线仿真宣称为实机硬件或真人对话已通过 | 报告明确将 `hardware_playback` 等三项标为 `"unverified"` | 合成、硬件回放、真人会话与辅助技术四类记录分离归档并注明保留期限 |

<a name="sec-4-2"></a>

### 4.2 毕业复盘五问

完成 5 营实跑后，结合各营 JSON 输出书面回答以下五个问题（每题 2～3 句）：

1. **双处理器与词级时间戳（回锚 `V3 Ch21` / 旧 `Ch10`）**：为何单靠 LLM 上游处理器无法捕获真实流式回复，以及在中英混说语速波动时，词级时间戳相比按字符比例截断解决了什么漂移？
2. **近似 LSH 漏检与四层许可（回锚 `V4 Ch23` / 旧 `Ch11`）**：营 3 `recall_probe` 中精确 Jaccard 同为 `6/8` 的探针为何仍会出现 `missed = [1]`，在生产防污染流水线中应如何配合精确复核？
3. **文本回放与 Talker 回拼（回锚 `V4 Ch24` / `HB-03`）**：营 3 微型实验中 0% 与 50% 文本回放为何呈现截然不同的纯文本留存曲线，以及启用 `ENABLE_AUDIO_OUTPUT=0` 后发布全双工语音模型必须补齐哪一步？
4. **物理安全与评测红线（回锚 `V4 Ch28`、`V5 Ch31` / 旧 `Ch15–16`）**：为何高带扩频水印在 4-stage RVQ 重编码后崩溃而潜空间子带水印存活，以及车间语音急停为何只能作为 ISO 13850 硬件急停的辅助通道？
5. **打包隔离与反盲正交护栏（回锚 `V2 Ch16`、`V4 Ch25–27`）**：为何 `labels = -100` 必须做到“音频前缀梯度为零但注意力为正”，以及为何 SARSteer 须在 SVD 零空间做正交投影才能保持 `0%` 良性误拒？

<a name="sec-4-3"></a>

### 4.3 全书 16 道统一系统设计大题索引（`CAP-01`–`CAP-16`，`[A-一手源码核验]`）

Vol.7 合集 [`exercises/capstones.md`](../../../../exercises/capstones.md) 汇总全书 **16 道架构级系统设计大题**（12 道继承升级 + 4 道 `v3.0` 新增，每题附 100 分自评 Rubric），与 5 座实战营一一衔接：

| 编号 | v3.0 卷章 | 核心架构考题 | 关键量化红线 | 溯源 |
| :-: | :-: | :--- | :--- | :-: |
| [`CAP-01`](../../../../exercises/capstones.md#cap-01) | `V1 Ch02–03` | 多硬件采集、`62.5 ppm` 漂移与 AEC 双路分叉 | 前端 `<= 40 ms`、`60 min` 零脱锁、`15.63 KiB` | `v3.0` 新增 |
| [`CAP-02`](../../../../exercises/capstones.md#cap-02) | `V1 Ch04–07` | 千小时方言/码切流式 ASR（FastConformer/TDT/LLM） | `A800` `32` 路、`<= 320 ms`、`MER <= 8.5%` | `v3.0` 新增 |
| [`CAP-03`](../../../../exercises/capstones.md#cap-03) | `V1 Ch08–09` | 多语会议 ASR、对齐、热词、同传与日志/AVSR | `1×A800` `16` 路、源语 `<= 450 ms`、`LAAL <= 1.8 s` | 旧 `CAP-04` |
| [`CAP-04`](../../../../exercises/capstones.md#cap-04) | `V2 Ch12–14` | 多流交错与 Thinker–Talker（TMRoPE/DeltaNet/MoE） | `TTFA <= 260 ms`、`2 fps`、云 `8` 路 + 端 `16 GiB` | 旧 `CAP-06` |
| [`CAP-05`](../../../../exercises/capstones.md#cap-05) | `V2 Ch10–11,15–16` | 反讽质检防 Audio-Blind 与 AudioSAE/SARSteer | 日 `50,000` 通、漏检 `< 8%`、过拒 `0` | 旧 `CAP-07` |
| [`CAP-06`](../../../../exercises/capstones.md#cap-06) | `V3 Ch17` | 低码率可插拔 Codec、Split-RVQ 四声与接口 | 编码 `<= 80 ms`、声码 `<= 100 ms`、KV `~1 GiB` | 旧 `CAP-03` |
| [`CAP-07`](../../../../exercises/capstones.md#cap-07) | `V3 Ch18` | WebRTC/NetEQ + PBFDAF AEC3 + sVAD 16 步网关 | 急停 `<= 180 ms`、轮次 `<= 280 ms`、附和 `< 2%` | `v3.0` 新增 |
| [`CAP-08`](../../../../exercises/capstones.md#cap-08) | `V3 Ch19–20` | `200 ms` 级全双工外放架构选型与四层许可 | `-8 dB/+45 ms` `0` 自打断、口吃 `< 5%`、`RTT=320 ms` | 旧 `CAP-09` |
| [`CAP-09`](../../../../exercises/capstones.md#cap-09) | `V3 Ch21` | 咖啡馆全双工、`played_ms` 回滚与幂等 MCP/SAGA | `5%` 丢包、`P95 <= 500 ms`、`10 万分/月` | 旧 `CAP-10` |
| [`CAP-10`](../../../../exercises/capstones.md#cap-10) | `V3 Ch22` | A800/H100 与端侧 `200 ms` 三池 Serving 与量化 | `B=32` 路 8K、`TTFA <= 200 ms`、留 `>= 15 GiB` | 旧 `CAP-14` |
| [`CAP-11`](../../../../exercises/capstones.md#cap-11) | `V4 Ch23–24` | 100 万 h 双轨清洗防污染、`varlen` 与 500 条 SFT | 零传染、补零 `~2%`、纯文本不掉智 | 旧 `CAP-11` |
| [`CAP-12`](../../../../exercises/capstones.md#cap-12) | `V4 Ch25–26` | 异步 Rollout、六优化器与 MGRD/AudioRubrics | `4×80 GiB` (7B) / `8×80 GiB` (30B-A3B) | 旧 `CAP-13` |
| [`CAP-13`](../../../../exercises/capstones.md#cap-13) | `V4 Ch27–28` | Thinker 纵深护栏（CADV/AudioGuard/SARSteer）与 7 法规 | 车载 `<= 320 ms`、急救误拒 `0`、RVQ 后 $z \ge 5.0$ | `v3.0` 新增 |
| [`CAP-14`](../../../../exercises/capstones.md#cap-14) | `V5 Ch29–34` | 防污染、抗共偏、2 天 MVP 与四层许可评测平台 | 三隔离、`SIM-o`/同面板 CMOS、`FAD_∞` | 旧 `CAP-15` |
| [`CAP-15`](../../../../exercises/capstones.md#cap-15) | `V6 Ch35–36` | 高并发低 TTFA 流式声学生成（OT-CFM/MaskGCT） | `64` 路、`TTFA <= 180 ms`、`RTF_steady < 0.45` | 旧 `CAP-05` |
| [`CAP-16`](../../../../exercises/capstones.md#cap-16) | `V6 Ch37` | 远场阵列桥接、正向声驱唇数字人与安全急停 | `4` 麦相干、`90 Hz` `[-60,+40] ms`、急停 `< 50 ms` | 旧 `CAP-19` |

---

## 延伸与关联导航

- 实战代码总入口：[`workshops/README.md`](../../../../workshops/README.md) 与共享音频解析夹具 [`workshops/conftest.py`](../../../../workshops/conftest.py)；五座分营操作手册直达：[营 1 README](../../../../workshops/01_voice_agent_duplex/README.md)、[营 2 README](../../../../workshops/02_codec_eval_and_redlines/README.md)、[营 3 README](../../../../workshops/03_omni_sft_data_and_lora/README.md)、[营 4 README](../../../../workshops/04_streaming_edge_and_safety/README.md) 与 [营 5 README](../../../../workshops/05_thinker_rl_and_safety/README.md)；100 行实麦原型 [`codes/recipes/live_mic_100loc.py`](../../../recipes/live_mic_100loc.py) 与 16 道系统设计大题 [`exercises/capstones.md`](../../../../exercises/capstones.md)。
- 同系列研究手册：编解码见 [HB-01](01_codecs_and_tokenizers.md#sec-1)、训练与 RL 见 [HB-03](03_training_sft_and_rl_recipes.md#sec-1)、Serving 与 AEC 修复见 [HB-04](04_serving_edge_and_voice_agents.md#sec-1)、420 题与 18 枚交互工具见 [HB-05](05_exercises_audio_and_labs.md#sec-1)、269 语料基准与四层许可总账见 [HB-06](06_benchmarks_errata_and_licenses.md#sec-0) 及 [HB-00](README.md)。
- 核心对应 v3.0 正文：[`16_mechanistic-interp-audiosae-steer.md`](../../../../chapters/16_mechanistic-interp-audiosae-steer.md)、[`18_full-duplex-16step-webrtc-svad.md`](../../../../chapters/18_full-duplex-16step-webrtc-svad.md)、[`21_voice-agents-frameworks-edge-cases.md`](../../../../chapters/21_voice-agents-frameworks-edge-cases.md)、[`22_streaming-serving-quant-rollback.md`](../../../../chapters/22_streaming-serving-quant-rollback.md)、[`23_data-pipelines-omni-pretraining.md`](../../../../chapters/23_data-pipelines-omni-pretraining.md)、[`24_multimodal-sft-offline-preference.md`](../../../../chapters/24_multimodal-sft-offline-preference.md)、[`25_audio-online-rl-optimizers.md`](../../../../chapters/25_audio-online-rl-optimizers.md)、[`26_audio-online-rl-domains.md`](../../../../chapters/26_audio-online-rl-domains.md)、[`27_audio-llm-safety-guardrails.md`](../../../../chapters/27_audio-llm-safety-guardrails.md)、[`28_forgery-localization-watermarks.md`](../../../../chapters/28_forgery-localization-watermarks.md)、[`31_eval-principles-anti-shortcuts.md`](../../../../chapters/31_eval-principles-anti-shortcuts.md)、[`39_appendix-triage-and-review.md`](../../../../chapters/39_appendix-triage-and-review.md) 与 [`docs/replay-duplex.md`](../../../../docs/replay-duplex.md)。
- 配套交互实验台与图示：[Lab 4 双工延迟与打断](../../../../assets/readme/lab/lab04_duplex_latency_bargein.html)、[Lab 6 量化显存与声码器失真](../../../../assets/readme/lab/lab06_quantization_vram_spatial.html)、[`Sim-21` 打包与掩码](../../../../assets/readme/lab/sim21_token_packing_mask_formats.html)、VAD 施密特滞回 [`fig159`](../../../../figures/fig159_ch11_vad_schmitt_empty_feasible.png)、多流 SFT 防遗忘 [`fig166`](../../../../figures/fig166_concept_multistream_sft_mask_antiforget.png)、生成式降噪伪影 [`fig162`](../../../../figures/fig162_ch15_gen_se_hallucination_urgent.png)。
