# 手册 07 · 端到端全双工 Voice Agent 与全模态微调实战（HB-07）

🌐 **简体中文** ｜ [English](../research_en/07_capstone_voice_agent_and_omni_sft.md)

> **初学者四问导读卡**
>
> - **什么时候看这篇**：已了解前面各章核心概念，准备把零散组件串成可上线的亚 400 ms WebRTC 语音智能体，或走一遍从数据清洗到微调审计部署的完整闭环时看这篇。
> - **看完能解决什么**：先零费用跑通 6 份本地干跑与自动化红线审计脚本，再按标准目录树搭建真实 WebRTC + Remote MCP 通话管线与双语 Omni LoRA 微调部署。
> - **10 分钟最小跑通路径**：无需任何 GPU 或云端 API Key，直接按 §1.4 的 `Stage A` 在根 `.venv` 里依次跑通 `phantom_rollback.py`、`stereo_forensics.py` 与 `tier0_ws1_dry_run.py`。
> - **什么情况可以先跳过**：如果你只关注单一底层模块（如只看编解码器或单条训练配方），可先跳去 `HB-01`～`HB-04`，等做整机系统联调和上线验收时再回到本篇。

> **信息截止日期：2026-12-25**。两套工坊串联全书的语音交互与全模态微调。实战一以首响低于 400 ms 为目标，搭建 WebRTC Voice Agent 并接入非阻塞 Remote MCP。实战二以筛出 500 条中英文音频为目标，演练 `ms-swift` LoRA 微调、四条红线审计与云边量化部署。
>
> **环境与证据**：命令均在独立 `uv` 环境中运行，不改根目录零 GPU `.venv`。徽章按 [`README.md`](README.md) 标注 **`[A-一手源码核验]`**、**`[B-官方文档与论文]`**、**`[C-隔离环境复现配方]`**；许可同步 [`SOURCES.lock.json`](../SOURCES.lock.json)（268 个锁定仓库）与 [HB-06](06_benchmarks_errata_and_licenses.md) `L01`–`L29` 四层许可总账。

---

## 1. 总览、全书串联地图与验收门禁

本手册将前六篇手册的独立模块装配为上线系统，并把每一步操作回锚到正文原理与四条红线。

### 1.1 两套工坊与全书 26 篇主文档映射

| 实战环节 | 串联章节与手册 | 验证核心原理 |
| :--- | :--- | :--- |
| **实战一 · 2.1–2.2** 隔离环境、回滚与 AEC3 | `Ch 9–10`、`Ch 16`、`Ch 22`、[HB-04](04_serving_edge_and_voice_agents.md) | `conversation.item.truncate` 同步已播毫秒；Chromium/iOS/HFP 客户端回声治理 |
| **实战一 · 2.3–2.4** WebRTC + MCP 与取证 | `Ch 0–02`、`Ch 4–05`、`Ch 9–10`、`Ch 15` | 20 ms Opus/UDP 防队头阻塞；Smart-Turn 语义 EOT；非阻塞 MCP 心跳；ERLE 查回声与防 $O(K^2)$ 账单 |
| **实战二 · 3.1** 清洗、MinHash 与许可 | `Ch 2`、`Ch 4`、`Ch 11`、`Ch 15`、[HB-06](06_benchmarks_errata_and_licenses.md) | DNSMOS/SNR 拐点；声学 MinHash 防污；`L01`–`L29` 四层许可零 `NC`/`GPL-3.0` |
| **实战二 · 3.2** `ms-swift` LoRA 回放 | `Ch 3–04`、`Ch 11`、`Ch 12–13`、[HB-03](03_training_sft_and_rl_recipes.md) | `ρ_txt ≈ 0.50` 帕累托膝点抑语音税；ZeRO-3 设 `ENABLE_AUDIO_OUTPUT=0` |
| **实战二 · 3.3–3.4** 红线与云边部署 | `Ch 7–08`、`Ch 14–15`、`Ch 16`、`Ch 3 §3.3.4`、`Ch 20–22` | 词义盲点 SER 探针；声调 $f_0$ 与擦音；帧移 $\mathrm{RTF}_{\mathrm{hop}}$；FP8 与端侧 |

### 1.2 三档硬件分级与四条红线门禁

| 硬件档位 | 典型配置 | 实战一范围 | 实战二范围 |
| :--- | :--- | :--- | :--- |
| **Tier 0 · CPU 零费用干跑** | 笔记本 CPU（16 GiB RAM，零 API Key） | §2.2、§2.4–§2.5 零 API Key 本地干跑闭环（回滚 + 合成双声道取证 + 模拟异步 MCP） | §3.1–§3.3 本地干跑清洗、MinHash、MER、四红线与许可审计（零 GPU） |
| **Tier 1 · 单卡 24 GiB** | 1×RTX 4090 / L4 / A10G | 本地 ASR/TTS 节点 + 实战一闭环 | `Qwen2.5-Omni-7B` LoRA（`r=16`, BF16）或 `Qwen3-ASR-1.7B` 单卡微调与 FP8 |
| **Tier 2 · 多卡集群** | 2×48 GiB L40S / 2×80 GiB H100 | 多路压测与双脑解耦部署 | `Qwen2.5-Omni-7B` / `Fun-Audio-Chat-8B` ZeRO-2/3 + 解耦 `vLLM-Omni`/`SGLang-Omni` |

任一上线门禁未通过时，暂停发布。若该版本已部署，则回滚。

- **实战一**：双声道 V2V `p50 <= 320 ms`、`p95 <= 400 ms`、`p99 <= 550 ms`，打断停播 `<= 250 ms`，回馈误打断 `< 5%`，$\mathrm{ERLE} \ge 20\ \mathrm{dB}$，前缀缓存命中 `>= 80%`。
- **实战二**：四红线 + 第五合规门禁全通——红线 1 配对盲听 CMOS 下界 `>= -0.05`；红线 2 锁定归一化双语 `MER <= 8.0%` 且改善至少 1 个百分点、纯文本退化 `<= 1.5 pp`、四声 $f_0 < 50\ \mathrm{cents}$ 且 `SIM-o >= 0.75`；红线 3 帧移 $\mathrm{RTF}_{\mathrm{hop}} < 0.70$ 且 `TTFA p95 <= 400 ms`；红线 4 量化后 SER 降幅 `<= 2.0 pp`、SI-SDR 跌落 `<= 1.5 dB` 且声码器末层保 FP16/FP32；第五门禁零 `NC`/`GPL-3.0` 且重编码水印存活。

### 1.3 初学者起步准备、前置微实验与工作区文件清单

若首次接触全双工语音系统或全模态微调，建议先花 30 分钟在仓库根 `.venv`（零 GPU、零付费 API）跑通四组前置微实验并打开两座交互实验台，再落盘下方工作区文件：

- **四组零 GPU 前置微实验**：依次演练 `ch09` `E11-03`（MinHash LSH 召回与去重阈值）、`ch10` `E12-02`（文本回放与语音税防遗忘）、`ch11` `E09-02`（施密特双门限 VAD 滞回与防抖）与 `ch12` `E10-05`；可附加 `generate_ch12_audio --custom-loss-rate 0.15` 试听 15% 丢包下的 PLC 补偿劣化（命令索引见 [HB-05](05_exercises_audio_and_labs.md)）。
- **两座浏览器实验台**：先在 [Lab 4](../../../../assets/readme/lab/lab04_duplex_latency_bargein.html) 拖动 `RTF_tts` 与打断时刻观察幻影文本占比，再在 [Lab 6](../../../../assets/readme/lab/lab06_quantization_vram_spatial.html) 对照 `INT4` 量化击穿声码器末层的失真边界。

按正文阅读与依赖顺序创建本地工作区目录树（先保存 §2.2 `phantom_rollback.py`，再保存导入它的 §2.3 `voice_agent_mcp.py`）：

```text
~/omni-capstone/
├── ws1/
│   ├── phantom_rollback.py        # 来自 §2.2；先保存，供 §2.3 voice_agent_mcp.py 导入
│   ├── voice_agent_mcp.py         # 来自 §2.3；Tier-1/2 实时 Pipecat WebRTC 管线
│   ├── stereo_forensics.py        # 来自 §2.4；零 API Key 双声道 V2V/ERLE/缓存审计
│   └── tier0_ws1_dry_run.py       # 来自 §2.5；零 API Key 异步 MCP 心跳与 900 ms 回滚干跑
└── ws2/
    ├── curate_bilingual.py        # 来自 §3.1；质量/削波/MinHash/四层许可门禁
    ├── qwen25_omni_bilingual_lora.yaml  # 来自 §3.2；Stage 2 YAML（加载 output/stage1_aligner）
    ├── validate_mer_retention.py  # 来自 §3.2；中英混说 token 级 MER 与文本留存校验
    └── audit_four_red_lines.py    # 来自 §3.3；四条红线 + 第五合规门禁自动化审计
```

> **目录放置提示**：§2.2 `phantom_rollback.py` 与 §2.3 `voice_agent_mcp.py` 需置于同一目录 `ws1/`（或通过 `PYTHONPATH=~/omni-capstone/ws1` 暴露模块路径）。Tier-0 阶段无需安装 `pipecat-ai` 或准备云端 Key，只需仓库根 `.venv` 即可依次跑通其余 6 份独立 Python 检查点。

### 1.4 四阶段渐进通关路线与可运行检查点

| 阶段 | 硬件与耗时 | 必跑脚本与输入 | 量化通关判据（PASS Checkpoint） | 常见阻断与回跳章节 |
| :--- | :--- | :--- | :--- | :--- |
| **Stage A · Tier-0 零费用干跑闭环** | 笔记本 CPU，`< 15 min`（根 `.venv`） | 依次跑 `phantom_rollback.py`、`stereo_forensics.py`、`tier0_ws1_dry_run.py`、`curate_bilingual.py`、`validate_mer_retention.py`、`audit_four_red_lines.py` | `passed=true`、`dry_run_passed=true`、`curation_stats.kept=2`、`sft_passed=true`、`passing_candidate.approved=true` 且 `blocked_candidate.approved=false` | 漏存 `phantom_rollback.py` 报 `ModuleNotFoundError`；`numpy` 未装时切回仓库根 `.venv` |
| **Stage B · 故障注入与红灯反证演练** | 笔记本 CPU，`30–45 min` | 手工注入 4 类故障：消回声残余 `0.008 -> 0.030`、重叠语音 `350 ms` 盲区探针、非商用 `CC-BY-NC-4.0` 分片、`vocoder_tail_dtype="INT4"` | 审计器全部 fail-closed 拦截：`erle_db < 20`、`gates.aec=false`、`license=1`、`rl4_artifact_probes=false`、`approved=false` | `300–400 ms` 灰区未入 FIR 统计，须回看 §2.4 提示并核查 `user_ends` 与 `Ch 9` |
| **Stage C · 本地环回声路与单卡微调联调** | 耳机/环回 MCP 或 1×24 GiB GPU，`0.5–1.5 days` | `ws1` 先起 [HB-04](04_serving_edge_and_voice_agents.md) §7.2 查单夹具再跑 `voice_agent_mcp.py`；`ws2` 设 `ENABLE_AUDIO_OUTPUT=0` 依次跑 Stage 1 投影器 warmup 与 Stage 2 联合 LoRA | 查单夹具返回 `eta_minutes=18`；双声道实录 `erle_db >= 20`；Stage 2 YAML 正确加载 `output/stage1_aligner` 且文本退化 `<= 1.5 pp` | ZeRO-3 首步死锁查 `ENABLE_AUDIO_OUTPUT=0`（[HB-03](03_training_sft_and_rl_recipes.md) §2.4）；`checkpoint-best` 需先建软链 |
| **Stage D · 端到端全链路签收与复盘** | 单卡 FP8 服务 + 端侧录音 | 完成 Talker/Token2Wav 分片回拼（或纯 Thinker 模式），运行 §3.4 `vllm serve` 与真实双声道通话取证并归档合规台账 | `v2v_ms p95 <= 400 ms`、`TTFA p95 <= 400 ms`、`RTF_hop < 0.70`、四红线+第五门禁全绿且未测项如实标注 `"unverified"` | 缺 Talker 分片触发 `--omni` 报错；`SIM-r` 冒充 `SIM-o` 或遗漏 `hardware_playback` 声明 |

---

## 2. 实战一：亚 400 ms 全双工 WebRTC Voice Agent 与 MCP 工具调用

> **工坊一启动前检查与预期 PASS 输出（Workshop 1 Pre-Flight & Expected PASS Output）**
>
> - **Tier 0 零费用快速验通（推荐初学者第一步，耗时 `< 1 min`）**：无需任何云端 API Key，直接在仓库根 `.venv` 依次运行 §2.2 `phantom_rollback.py`、§2.4 双声道取证脚本与 §2.5 `tier0_ws1_dry_run.py`。
> - **Tier 1/2 真实 WebRTC 通话前置**：在独立 `uv` 环境中装齐 §2.1 依赖，在 `.env` 填齐 `DAILY_*` / `DEEPGRAM_*` / `OPENAI_*` / `CARTESIA_*`，按顺序保存 §2.2 `ws1/phantom_rollback.py`，在终端 1 启动本地 MCP Server（监听 `http://127.0.0.1:8765/mcp`），再在终端 2 运行 §2.3 `voice_agent_mcp.py`。
> - **预期 PASS 关键输出核对（Tier 0 实测基线）**：
>   - §2.2 回滚载荷：`generation_id = 1`，`truncate_event.audio_end_ms = 900`，`trimmed_assistant_turn` 含 `"[interrupted at 900 ms]"`；
>   - §2.4 双声道取证：`v2v_ms = {"p50": 250.0, "p95": 259.0, "p99": 259.8}`，`barge_stop_p95_ms = 160.0`，`backchannel_fir = 0.0`，`erle_db = 21.58`，`cache_hit_ratio = 0.88`，`passed = true`；
>   - §2.5 干跑闭环：`fillers_emitted = ["Checking now."]`，`stale_mcp_result.status = "superseded"`，`fresh_mcp_result.status = "ok"`，`dry_run_passed = true`。

本工坊采用 100% 商用宽松栈：`Pipecat`（BSD-2-Clause）+ `Silero VAD v5`（MIT）+ `Smart-Turn v3`（BSD-2-Clause，8 MB ONNX）+ `mcp`（MIT）。若团队已用 LiveKit SFU/SIP，可按 [HB-04](04_serving_edge_and_voice_agents.md) §7.1 切至 `livekit-agents`（注意 `livekit/turn-detector` 权重仅限在 LiveKit Agents 框架内使用）。

### 2.1 隔离环境搭建与版本锁定（`[C-隔离环境复现配方]`）

```bash
mkdir -p ~/omni-capstone/ws1 && cd ~/omni-capstone/ws1
uv venv --python 3.11 .venv && source .venv/bin/activate
uv pip install "pipecat-ai[daily,silero,local-smart-turn,deepgram,openai,cartesia]==1.18.0" \
  "mcp==1.27.0" "onnxruntime==1.21.1" "numpy==2.2.4" "soundfile==0.13.1" \
  "opentelemetry-sdk==1.33.1" "python-dotenv==1.1.0" "pytest==8.3.5" "pytest-asyncio==0.26.0"

cat <<'EOF' > .env
DAILY_ROOM_URL=https://your-org.daily.co/capstone
DAILY_TOKEN=<token>
DEEPGRAM_API_KEY=<key>
OPENAI_API_KEY=<key>
CARTESIA_API_KEY=<key>
MCP_SERVER_URL=http://127.0.0.1:8765/mcp
EOF
```

### 2.2 幻影上下文回滚与客户端 AEC / 打断闭环（`[B-官方文档与论文]` / `[C-隔离环境复现配方]`）

流式 TTS 以 $\mathrm{RTF}_{\mathrm{tts}} = 0.15$ 超前合成时，0.90 s 处打断会留下 $\rho_{\mathrm{phantom}} = 85\%$ 未播幻影文本（第 10 章 §10.3.2、`E22-09` / 排障卡 `C05`）。先将下方模块保存为 `ws1/phantom_rollback.py`，它既是零依赖 Tier-0 验通脚本（在根 `.venv` 直接运行 `python phantom_rollback.py`），也是下一节 §2.3 `voice_agent_mcp.py` 依赖的回滚核心模块：

```python
"""Workshop 1: Client-playback-synced Phantom Context Rollback (`phantom_rollback.py`)."""
from __future__ import annotations

from dataclasses import dataclass, field
import json
import time
from typing import Any


@dataclass
class PhantomRollbackController:
    history: list[dict[str, Any]] = field(default_factory=list)
    active: dict[str, Any] | None = None
    generation_id: int = 0
    turns: dict[str, dict[str, Any]] = field(default_factory=dict)
    pending_truncations: list[dict[str, Any]] = field(default_factory=list)

    def start_turn(
        self,
        item_id: str,
        text: str,
        total_ms: int,
        started_at_s: float | None = None,
    ) -> None:
        if not item_id or item_id in self.turns:
            raise ValueError("Playback IDs must be unique")
        self.active = {
            "id": item_id,
            "text": text,
            "ms": max(1, total_ms),
            "started_at_s": time.monotonic() if started_at_s is None else started_at_s,
            "cut": False,
        }
        self.turns[item_id] = self.active
        self.history.append({"role": "assistant", "item_id": item_id, "content": text})

    def elapsed_played_ms(self, now_s: float | None = None) -> int:
        if not self.active:
            return 0
        current_s = time.monotonic() if now_s is None else now_s
        elapsed_ms = int(round(max(0.0, current_s - self.active["started_at_s"]) * 1000.0))
        return min(elapsed_ms, self.active["ms"])

    def on_barge_in(
        self,
        played_ms: int | None = None,
        now_s: float | None = None,
        *, item_id: str | None = None,
    ) -> dict[str, Any] | None:
        # Only the single-turn standalone example can omit the ID.
        turn = self.active if item_id is None and len(self.turns) == 1 else self.turns.get(item_id)
        if not turn or turn["cut"]:
            return None
        if played_ms is None:
            if turn is not self.active:
                return None
            played_ms = self.elapsed_played_ms(now_s)
        self.generation_id += 1
        resolved_ms = played_ms
        clamped_ms = max(0, min(int(resolved_ms), turn["ms"]))
        turn["cut"] = True

        total_chars = len(turn["text"])
        keep_chars = int(round(total_chars * (clamped_ms / float(turn["ms"]))))
        spoken_prefix = turn["text"][:keep_chars].rstrip()
        if keep_chars < total_chars:
            spoken_prefix = f"{spoken_prefix} [interrupted at {clamped_ms} ms]".strip()

        for msg in reversed(self.history):
            if msg.get("item_id") == turn["id"]:
                msg["content"] = spoken_prefix
                break

        truncate_event = {
            "type": "conversation.item.truncate",
            "item_id": turn["id"],
            "content_index": 0,
            "audio_end_ms": clamped_ms,
        }
        self.pending_truncations.append(truncate_event)
        return truncate_event


if __name__ == "__main__":
    controller = PhantomRollbackController()
    controller.start_turn(
        item_id="turn_001",
        text="Your order 42 is scheduled for delivery tomorrow between nine and eleven.",
        total_ms=6000,
    )
    event = controller.on_barge_in(played_ms=900)
    assert event is not None and event["audio_end_ms"] == 900
    assert "[interrupted at 900 ms]" in controller.history[-1]["content"]
    print(
        json.dumps(
            {
                "generation_id": controller.generation_id,
                "truncate_event": event,
                "trimmed_assistant_turn": controller.history[-1]["content"],
            },
            indent=2,
        )
    )
```

客户端封堵三类回声陷阱（JS 源码见 [HB-04](04_serving_edge_and_voice_agents.md) §7.3）：**Chromium Bug 687574** 经 `MediaStreamAudioDestinationNode` 接隐藏且 `muted=false` 的 `<audio>` 恢复 AEC3 参考；**iOS** 设 `.playAndRecord` + `.voiceChat` + `.defaultToSpeaker` 并前 1.5 s 渐强；**蓝牙 HFP** 切 8 kHz CVSD 时重标定 VAD 底噪并切窄带 ASR。

### 2.3 全双工管线、幻影回滚接线与非阻塞 Remote MCP（`[C-隔离环境复现配方]`）

外部 API 调用通常耗时 1～4 秒。下方 `voice_agent_mcp.py` 直接导入上一步保存的 `phantom_rollback.py`，串联 WebRTC、`Silero VAD v5`、`Smart-Turn v3` 与异步 Remote MCP。

启动通话前，先按 [HB-04](04_serving_edge_and_voice_agents.md) §7.2 跑起本地查单夹具并确认其返回 `18` 分钟的模拟结果。通话中遇到慢查询时，系统会在 `350 ms` 后播报第一句垫话，此后每 `3 s` 播报一次，直到查单完成、超时或被用户打断；若请求在中途过期，回调只返回 `superseded` 状态用于记账，播放端在开口前仍须再次核对代际号。若后续把只读查单扩展为需要审批的写操作，须按 [HB-04](04_serving_edge_and_voice_agents.md) §4.2 在改向后显式传入派发时记下的任务代际，不要用播放端打断计数替代任务代际。

接入真实业务时，还需配合回复适配器守住四条契约：生成回复时为助手消息和对应整条 TTS 帧写入同一个唯一 `item_id`；收到打断帧时同时带回该 `item_id` 与客户端实测 `played_ms`（缺标识或标识重复时不改写上下文，仅用经过时长估算的进度不可当作精确已播毫秒）；可信打断即便早于首帧播放，也应立刻使在途工具调用失效并拦截过期的 `filler_generation` 垫话；远端会话截断仍需显式发送事件并等待确认，实际帧路由、SDK 兼容性和设备行为须在目标环境独立核验。

> **本文件核心骨架（`voice_agent_mcp.py` 干哪 3 件事）**
> 1. **代际围栏与异步 MCP 桥（`GenerationFence` + `NonBlockingMCPBridge`）**：在后台调用 Remote MCP 并按 `0.35 s / 3.0 s` 播报垫话，一旦用户打断就递增代际号使旧结果失效。
> 2. **帧级打断拦截与回滚接线（`BargeInFenceProcessor`）**：拦截 `InterruptionFrame` 与过期垫话，将 `played_ms` 传给 §2.2 的 `PhantomRollbackController` 同步截断 `LLMContext`。
> 3. **Pipecat 实时管线装配（`main`）**：串联 `DailyTransport`、`DeepgramSTT`、`Silero VAD + Smart-Turn v3`、`OpenAILLM` 与 `CartesiaTTS`，组成完整 WebRTC 语音通道。

```python
"""Workshop 1: Sub-400 ms WebRTC Voice Agent with wired rollback & non-blocking MCP."""
from __future__ import annotations

import asyncio
import json
import logging
import os
from dataclasses import dataclass
from typing import Any

try:
    from phantom_rollback import PhantomRollbackController
except ModuleNotFoundError as exc:
    raise ModuleNotFoundError(
        "Save the §2.2 code block as phantom_rollback.py alongside voice_agent_mcp.py "
        "(e.g. ws1/phantom_rollback.py) before running §2.3 (see HB-07 §1.3 & §2.2)."
    ) from exc

from dotenv import load_dotenv
from mcp import ClientSession
import httpx
from mcp.client.streamable_http import streamable_http_client
from pipecat.audio.turn.smart_turn.local_smart_turn_v3 import LocalSmartTurnAnalyzerV3
from pipecat.audio.vad.silero import SileroVADAnalyzer
from pipecat.audio.vad.vad_analyzer import VADParams
from pipecat.frames.frames import Frame, InterruptionFrame, TTSSpeakFrame
from pipecat.pipeline.pipeline import Pipeline
from pipecat.pipeline.worker import PipelineParams, PipelineWorker
from pipecat.workers.runner import WorkerRunner
from pipecat.processors.aggregators.llm_context import LLMContext
from pipecat.processors.aggregators.llm_response_universal import (
    LLMContextAggregatorPair,
    LLMUserAggregatorParams,
)
from pipecat.processors.frame_processor import FrameDirection, FrameProcessor
from pipecat.services.cartesia.tts import CartesiaTTSService
from pipecat.services.deepgram.stt import DeepgramSTTService
from pipecat.services.llm_service import FunctionCallParams
from pipecat.services.openai.llm import OpenAILLMService
from pipecat.transports.daily.transport import DailyParams, DailyTransport
from pipecat.turns.user_stop import TurnAnalyzerUserTurnStopStrategy
from pipecat.turns.user_turn_strategies import UserTurnStrategies

STATIC_PROMPT = "Concise bilingual voice assistant. Reply in 1-2 spoken sentences."


@dataclass
class GenerationFence:
    """Monotonic epoch guard inspired by Gander (arXiv:2609.08977)."""

    gen: int = 0

    def bump(self) -> int:
        self.gen += 1
        return self.gen


class NonBlockingMCPBridge:
    """Dispatches Remote MCP calls with spoken heartbeats and barge-in rollback fencing."""

    def __init__(
        self,
        url: str,
        fence: GenerationFence,
        rollback: PhantomRollbackController,
    ) -> None:
        self.url = url
        self.fence = fence
        self.rollback = rollback
        self.worker: PipelineWorker | None = None

    def on_user_barge_in(self, played_ms: int | None = None, *, item_id: str | None = None) -> tuple[int, dict[str, Any] | None]:
        """Truncate unspoken phantom text at played_ms and invalidate in-flight MCP replies."""
        if not item_id or item_id not in self.rollback.turns:
            # A trusted interruption invalidates tools even before the first audio frame.
            self.rollback.generation_id = self.fence.bump()
            return self.fence.gen, None
        truncate_event = self.rollback.on_barge_in(played_ms=played_ms, item_id=item_id)
        if truncate_event is None:
            return self.fence.gen, None
        new_gen = self.fence.bump()
        self.rollback.generation_id = new_gen
        return new_gen, truncate_event

    async def _invoke(self, name: str, args: dict[str, Any]) -> str:
        async with (httpx.AsyncClient(trust_env=False) as http,
                    streamable_http_client(self.url, http_client=http) as (read_stream, write_stream, _)):
            async with ClientSession(read_stream, write_stream) as session:
                await session.initialize()
                result = await session.call_tool(name, arguments=args)
                if getattr(result, "isError", False):
                    raise RuntimeError("MCP tool failed")
                return " ".join(getattr(chunk, "text", str(chunk)) for chunk in result.content).strip()

    async def _heartbeat(self, tool_task: asyncio.Task[str], call_gen: int) -> None:
        await asyncio.sleep(0.35)
        filler = "Checking now."
        while not tool_task.done() and call_gen == self.fence.gen:
            if self.worker is not None:
                frame = TTSSpeakFrame(filler)
                frame.filler_generation = call_gen
                await self.worker.queue_frame(frame)
            filler = "Still fetching."
            await asyncio.sleep(3.0)

    async def check_fixture(self) -> None:
        # Only against HB-04's isolated loopback mock.
        data = await asyncio.wait_for(self._invoke("lookup_order_status", {"order_id": "demo"}), 8.0)
        result = json.loads(data)
        if result.get("order_id") != "demo" or result.get("eta_minutes") != 18:
            raise RuntimeError("Unexpected response from order fixture")

    async def handle_tool(self, params: FunctionCallParams) -> None:
        call_gen = self.fence.gen
        tool_task = asyncio.create_task(self._invoke(params.function_name, dict(params.arguments)))
        heartbeat_task = asyncio.create_task(self._heartbeat(tool_task, call_gen))
        outcome, data = "ok", ""
        try:
            data = await asyncio.wait_for(tool_task, timeout=8.0)
        except asyncio.TimeoutError:
            outcome = "timeout"
        except Exception:
            outcome = "error"
        finally:
            heartbeat_task.cancel()
            await asyncio.gather(heartbeat_task, return_exceptions=True)
        current = call_gen == self.fence.gen
        await params.result_callback({
            "generation_id": call_gen, "outcome": outcome,
            "status": outcome if current else "superseded",
            "data": data if current and outcome == "ok" else "",
        })


class BargeInFenceProcessor(FrameProcessor):
    """Wires InterruptionFrame directly into PhantomRollbackController and LLMContext."""

    def __init__(
        self,
        bridge: NonBlockingMCPBridge,
        rollback: PhantomRollbackController,
        context: LLMContext,
    ) -> None:
        super().__init__()
        self.bridge = bridge
        self.rollback = rollback
        self.context = context

    @staticmethod
    def bind_playback(message, frame, item_id):
        """Call from the response adapter before dispatching the whole-reply frame."""
        if not item_id or message.get("role") != "assistant":
            raise ValueError("Expected an assistant message and stable playback ID")
        if message.get("item_id") not in (None, item_id) or getattr(frame, "item_id", None) not in (None, item_id):
            raise ValueError("Conflicting playback ID")
        frame.item_id = item_id
        message["item_id"] = item_id

    def _sync_truncated_assistant_message(self, truncate_event: dict[str, Any]) -> bool:
        item_id = truncate_event.get("item_id")
        history = [m for m in self.rollback.history if m.get("item_id") == item_id]
        targets = [m for m in self.context.messages
                   if m.get("role") == "assistant" and m.get("item_id") == item_id]
        if not item_id or len(history) != 1 or len(targets) != 1:
            logging.warning("Missing or ambiguous playback binding; context unchanged")
            return False
        targets[0]["content"] = history[0]["content"]
        return True

    async def process_frame(self, frame: Frame, direction: FrameDirection) -> None:
        await super().process_frame(frame, direction)
        if isinstance(frame, TTSSpeakFrame) and hasattr(frame, "filler_generation"):
            if frame.filler_generation == self.bridge.fence.gen:
                await self.push_frame(frame, direction)
            return
        if isinstance(frame, TTSSpeakFrame) and frame.text:
            est_ms = max(400, int(len(frame.text) * 65))
            # The response adapter must place the same stable ID on message and frame.
            turn_id = getattr(frame, "item_id", None)
            if not isinstance(turn_id, str) or not turn_id or any(m.get("item_id") == turn_id for m in self.rollback.history):
                logging.warning("Missing or duplicate playback ID; cannot bind this turn")
            else:
                self.rollback.start_turn(turn_id, frame.text, total_ms=est_ms)
        elif isinstance(frame, InterruptionFrame):
            item_id = getattr(frame, "item_id", None)
            played_ms = getattr(frame, "played_ms", None)
            targets = [m for m in self.context.messages
                       if m.get("role") == "assistant" and m.get("item_id") == item_id]
            if (not isinstance(item_id, str) or item_id not in self.rollback.turns
                    or len(targets) != 1 or type(played_ms) is not int or played_ms < 0):
                self.bridge.on_user_barge_in()
                logging.warning("Tools invalidated; no unique playback event and clock for truncation")
            else:
                _, event = self.bridge.on_user_barge_in(played_ms=played_ms, item_id=item_id)
                if event is not None:
                    self._sync_truncated_assistant_message(event)
        await self.push_frame(frame, direction)


async def main() -> None:
    load_dotenv(override=True)
    fence = GenerationFence()
    rollback = PhantomRollbackController()
    bridge = NonBlockingMCPBridge(os.environ["MCP_SERVER_URL"], fence, rollback)
    await bridge.check_fixture()  # Fail before opening audio if the local fixture is unavailable.
    transport = DailyTransport(
        os.environ["DAILY_ROOM_URL"],
        os.environ["DAILY_TOKEN"],
        "CapstoneAgent",
        DailyParams(
            audio_in_enabled=True,
            audio_out_enabled=True,
        ),
    )
    # Swap STT + LLM + TTS with OpenAIRealtimeBetaLLMService for Native S2S.
    # 默认用 gpt-5-mini，避开将于 2027-01-14 退市的 gpt-4o 系列（可用 OPENAI_LLM_MODEL 覆盖）。
    llm = OpenAILLMService(api_key=os.environ["OPENAI_API_KEY"], model=os.getenv("OPENAI_LLM_MODEL", "gpt-5-mini"))
    llm.register_function("lookup_order_status", bridge.handle_tool)
    context = LLMContext(messages=[{"role": "system", "content": STATIC_PROMPT}])
    strategies = UserTurnStrategies(
        stop=[TurnAnalyzerUserTurnStopStrategy(turn_analyzer=LocalSmartTurnAnalyzerV3())]
    )
    user_params = LLMUserAggregatorParams(
        user_turn_strategies=strategies,
        vad_analyzer=SileroVADAnalyzer(params=VADParams(stop_secs=0.2)),
    )
    agg = LLMContextAggregatorPair(context, user_params=user_params)
    pipeline = Pipeline(
        [
            transport.input(),
            DeepgramSTTService(api_key=os.environ["DEEPGRAM_API_KEY"]),
            agg.user(),
            BargeInFenceProcessor(bridge, rollback, context),
            llm,
            CartesiaTTSService(
                api_key=os.environ["CARTESIA_API_KEY"],
                voice_id="79a125e8-cd45-4c13-8a67-188112f4dd22",
            ),
            transport.output(),
            agg.assistant(),
        ]
    )
    worker = PipelineWorker(pipeline, params=PipelineParams(enable_metrics=True))
    bridge.worker = worker
    await WorkerRunner().run(worker)


if __name__ == "__main__":
    asyncio.run(main())
```

> **Pipecat 帧流适配与时间戳截断说明**：在上方 `main()` 拓扑中，`BargeInFenceProcessor` 位于 `llm` 上游，因此可第一时间拦截 `InterruptionFrame` 与入队垫话，但看不到 `llm` 下游流式吐出的 `LLMTextFrame` 回复分片，且 `agg.assistant()` 位于 `transport.output()` 之后。生产落地须在 `llm` 与 TTS 之间挂载下游回复组装拦截器，把分片聚合为带唯一 `item_id` 的整轮记录后再登记回滚；同时优先采用 TTS 返回的词级时间戳，而非简单按字符数比例估算，避免中英混说或语速波动导致截断漂移。

<a name="sec-2-4"></a>

### 2.4 双声道取证、四层 QA 与前缀缓存核账（`[C-隔离环境复现配方]`）

服务端日志看不到下行传输与客户端播放缓冲。需在端侧录制双声道音频（`Ch0=用户上行`，`Ch1=助手下行`），并运行下方 Tier-0 CPU 审计脚本（已装 `soundfile` 时优先调用，否则回退标准库 `wave`）。

用 20 ms 帧对齐上行消回声后麦克风和下行播放两路。每个非回馈语段需要一次独立响应。教学例按先后顺序消耗回复起点，超过 2500 ms 的间隔仍计入样本并阻止放行，缺失回复同样阻止放行。先按线性插值对未舍入间隔求分位，再逐项判定。空值表示未测。时长启发式无法识别意图或并发任务归属，实机需用标注事件复核。

在已知用户静默且远端单讲的窗口内，另录同步、同增益的消除前麦克风回声。播放功率与残余功率比还含声路衰减。示例的消除前后幅度为 0.096 和 0.008，ERLE 为 20 log10(12)，约 21.58 dB。缺参照、残余静音或无有效窗时保留未验证状态。

分别记录合成检查、实机回放、真人会话和辅助技术。每次登记输入、设备与声路、采样率、时钟、预热、网络、事件数、故障数与未测项。真人测试先获同意，仅留必要记录，指定删除责任人和期限。下例仅报告合成数据，两个交接点不足以推断线上尾延迟。

> **本文件核心骨架（`stereo_forensics.py` 干哪 3 件事）**
> 1. **双声道 20 ms 帧切分与交接配对（`handoff_gate`）**：按 `-38 dBFS` 划分用户与助手语段，区分短回馈词与真打断，并按线性插值统计 V2V 的 `p50/p95/p99`。
> 2. **回声抑制与前缀缓存核账（`audit_samples`）**：在独立远端单讲窗内计算 `ERLE`（与消回声前参考比对），同时核验 `cached_tokens` 命中率与每分钟费用。
> 3. **零 API 合成自检夹具（`demo_samples` + `__main__`）**：在纯 CPU 上生成 6 秒确定性双声道测试音频，一键验证全部五项门禁与 fail-closed 拦截逻辑。

```python
"""Workshop 1: Dual-channel stereo forensics & prefix-cache cost auditor."""
from __future__ import annotations

import json
from pathlib import Path
import wave

import numpy as np


def _read_stereo_wav(wav_path: str | Path) -> tuple[np.ndarray, int]:
    """Load stereo audio as float64 in [-1, 1]; uses soundfile if installed, else stdlib wave."""
    try:
        import soundfile as sf  # type: ignore[import-not-found]

        wav, sample_rate = sf.read(str(wav_path), always_2d=True)
        return np.asarray(wav, dtype=np.float64), int(sample_rate)
    except ImportError:
        with wave.open(str(wav_path), "rb") as reader:
            sample_rate = reader.getframerate()
            n_channels = reader.getnchannels()
            raw = reader.readframes(reader.getnframes())
        pcm = np.frombuffer(raw, dtype=np.int16).astype(np.float64) / 32768.0
        return pcm.reshape(-1, n_channels), sample_rate


def _write_stereo_pcm16(wav_path: Path, stereo: np.ndarray, sample_rate: int) -> None:
    """Write float stereo array (N, 2) in [-1, 1] to 16-bit PCM WAV using stdlib wave."""
    clipped = np.clip(stereo, -1.0, 1.0)
    pcm16 = (clipped * 32767.0).astype(np.int16)
    with wave.open(str(wav_path), "wb") as writer:
        writer.setnchannels(2)
        writer.setsampwidth(2)
        writer.setframerate(sample_rate)
        writer.writeframes(pcm16.tobytes())


def _frame_rms_db(signal: np.ndarray, hop_samples: int) -> np.ndarray:
    """Compute per-frame RMS level in dBFS over non-overlapping hop_samples windows."""
    n_frames = len(signal) // hop_samples
    frames = signal[: n_frames * hop_samples].reshape(n_frames, hop_samples)
    mean_square = np.mean(frames * frames, axis=1) + 1e-12
    return 20.0 * np.log10(np.sqrt(mean_square))


def _active_segments(active_mask: np.ndarray, hop_ms: float) -> list[tuple[float, float]]:
    """Convert a boolean frame activity mask into contiguous (start_ms, end_ms) intervals."""
    segments: list[tuple[float, float]] = []
    start_idx: int | None = None
    for idx, is_active in enumerate(active_mask):
        if is_active and start_idx is None:
            start_idx = idx
        elif not is_active and start_idx is not None:
            segments.append((start_idx * hop_ms, idx * hop_ms))
            start_idx = None
    if start_idx is not None:
        segments.append((start_idx * hop_ms, len(active_mask) * hop_ms))
    return segments


def _window_mask(
    n_frames: int,
    hop_ms: float,
    windows_ms: list[tuple[float, float]],
) -> np.ndarray:
    """Build a boolean frame mask selecting frame centers inside any [start_ms, end_ms) window."""
    frame_centers_ms = (np.arange(n_frames) + 0.5) * hop_ms
    mask = np.zeros(n_frames, dtype=bool)
    for start_ms, end_ms in windows_ms:
        mask |= (frame_centers_ms >= start_ms) & (frame_centers_ms < end_ms)
    return mask


def audit_stereo_call(
    wav_path: str | Path,
    usage: list[dict[str, int]],
    minutes: float,
    solo_windows_ms: list[tuple[float, float]] | None = None,
    price_in_per_m: float = 32.0,
    price_cache_per_m: float = 0.40,
    price_out_per_m: float = 64.0,
    *, pre_aec_echo: np.ndarray | None = None,
) -> dict[str, object]:
    """Audit edge-recorded stereo audio (Ch0=user, Ch1=agent) plus token-billing logs."""
    # Step 1: Load dual-channel audio and detect 20 ms speech segments above -38 dBFS.
    wav, sample_rate = _read_stereo_wav(wav_path)
    return audit_samples(wav, sample_rate, usage, minutes, solo_windows_ms,
                         price_in_per_m, price_cache_per_m, price_out_per_m,
                         pre_aec_echo=pre_aec_echo)


def handoff_gate(user_ends_ms, reply_starts_ms):
    """FIFO matching for annotated, ordered events. Each onset can be used once."""
    ends, replies = list(user_ends_ms), list(reply_starts_ms)
    if any(isinstance(t, (bool, np.bool_)) or not isinstance(t, (int, float, np.integer, np.floating))
           or not np.isfinite(t) or t < 0 for t in ends + replies):
        return {"expected": len(ends), "paired": 0, "late": 0, "missing": len(ends),
                "failed_percentiles": ["p50", "p95", "p99"], "error": "invalid_timestamp",
                "v2v_ms": dict.fromkeys(("p50", "p95", "p99")), "passed": False}
    starts = iter(sorted(replies))
    start = next(starts, None)
    gaps, missing, late = [], 0, 0
    for end in sorted(ends):
        while start is not None and start < end:
            start = next(starts, None)
        if start is None:
            missing += 1
            continue
        gap = start - end
        gaps.append(gap)
        late += int(gap > 2500)
        start = next(starts, None)
    limits = {"p50": 320, "p95": 400, "p99": 550}
    ranks = np.percentile(gaps, [50, 95, 99], method="linear") if gaps else [None] * 3
    failed = [key for key, value in zip(limits, ranks)
              if value is None or value > limits[key]]
    return {
        "expected": len(gaps) + missing, "paired": len(gaps), "late": late,
        "missing": missing, "failed_percentiles": failed,
        "v2v_ms": {k: None if v is None else round(float(v), 1)
                   for k, v in zip(limits, ranks)},
        "passed": not (failed or missing or late),
    }


def audit_samples(wav, sample_rate, usage, minutes, solo_windows_ms=None,
                  price_in_per_m=32.0, price_cache_per_m=0.40, price_out_per_m=64.0,
                  *, pre_aec_echo=None):
    if wav.ndim != 2 or wav.shape[1] != 2 or not np.isfinite(wav).all():
        raise ValueError("Expected finite (samples, 2) audio")
    if sample_rate <= 0 or sample_rate % 50 or not np.isfinite(minutes) or minutes <= 0:
        raise ValueError("Need integral 20 ms frames and positive billing duration")
    hop_ms = 20.0
    hop_samples = int(sample_rate * 0.02)
    user_db = _frame_rms_db(wav[:, 0], hop_samples)
    agent_db = _frame_rms_db(wav[:, 1], hop_samples)
    user_active = user_db > -38.0
    agent_active = agent_db > -38.0
    user_segments = _active_segments(user_active, hop_ms)
    agent_segments = _active_segments(agent_active, hop_ms)

    # Step 2: Classify overlapping user speech into short backchannels vs. true barge-ins,
    # and measure turn-handoff V2V latency only on non-backchannel user turns.
    user_ends = []
    barge_in_stop_ms: list[float] = []
    backchannel_count = 0
    backchannel_false_stops = 0

    for user_start_ms, user_end_ms in user_segments:
        utterance_ms = user_end_ms - user_start_ms
        overlapping_agent_ends = [
            agent_end_ms
            for agent_start_ms, agent_end_ms in agent_segments
            if agent_start_ms < user_start_ms < agent_end_ms
        ]

        is_backchannel = bool(overlapping_agent_ends) and (150.0 <= utterance_ms <= 300.0)
        is_true_barge_in = bool(overlapping_agent_ends) and (utterance_ms >= 400.0)

        if is_backchannel:
            backchannel_count += 1
            remaining_agent_ms = overlapping_agent_ends[0] - user_start_ms
            if remaining_agent_ms < 400.0:
                backchannel_false_stops += 1
            continue

        if is_true_barge_in:
            stop_delay_ms = max(0.0, overlapping_agent_ends[0] - user_start_ms)
            barge_in_stop_ms.append(stop_delay_ms)

        user_ends.append(user_end_ms)

    handoff = handoff_gate(user_ends, [start for start, _ in agent_segments])

    # Step 3: use only independently annotated far-end solo windows.
    solo = agent_active & _window_mask(len(agent_db), hop_ms, solo_windows_ms or [])
    erle_db = playback_ratio_db = None
    if np.any(solo):
        samples = wav[:len(solo) * hop_samples].reshape(-1, hop_samples, 2)[solo]
        residual, playback = (np.mean(samples[..., ch]**2) for ch in (0, 1))
        if residual > 0 and playback > 0:
            playback_ratio_db = float(10 * np.log10(playback / residual))
            if pre_aec_echo is not None:
                ref = np.asarray(pre_aec_echo, dtype=np.float64)
                if ref.shape != (len(wav),) or not np.isfinite(ref).all():
                    raise ValueError("Expected aligned pre-AEC microphone echo")
                before = ref[:len(solo) * hop_samples].reshape(-1, hop_samples)[solo]
                power = np.mean(before**2)
                if power > 0:
                    erle_db = float(10 * np.log10(power / residual))

    # Step 4: Audit prefix-cache hit ratio and per-minute LLM token spend.
    valid_usage = isinstance(usage, list) and bool(usage) and all(
        isinstance(t, dict) and all(type(t.get(k)) is int and t[k] >= 0
                                   for k in ("prompt_tokens", "cached_tokens", "output_tokens"))
        and t["cached_tokens"] <= t["prompt_tokens"] for t in usage
    )
    cache_hit_ratio = cost_per_min_usd = None
    if valid_usage:
        prompt = sum(t["prompt_tokens"] for t in usage)
        cached = sum(t["cached_tokens"] for t in usage)
        output = sum(t["output_tokens"] for t in usage)
        if prompt:
            cache_hit_ratio = cached / prompt
            cost_per_min_usd = ((prompt - cached) * price_in_per_m + cached * price_cache_per_m
                                + output * price_out_per_m) / (1e6 * minutes)

    # Step 5: a missing probe cannot pass a release gate.
    stop_p95 = (float(np.percentile(barge_in_stop_ms, 95, method="linear"))
                if barge_in_stop_ms else None)
    fir = backchannel_false_stops / backchannel_count if backchannel_count else None
    gates = {
        "handoff": handoff["passed"],
        "barge": None if stop_p95 is None else stop_p95 <= 250,
        "backchannel": None if fir is None else fir < 0.05,
        "aec": None if erle_db is None else erle_db >= 20,
        "cache": None if cache_hit_ratio is None else cache_hit_ratio >= 0.80,
    }
    passed = all(value is True for value in gates.values())
    return {
        "handoff": handoff, "v2v_ms": handoff["v2v_ms"], "gates": gates,
        "barge_count": len(barge_in_stop_ms), "backchannel_count": backchannel_count,
        "barge_stop_p95_ms": None if stop_p95 is None else round(stop_p95, 1),
        "backchannel_fir": None if fir is None else round(fir, 4),
        "playback_residual_db": None if playback_ratio_db is None else round(playback_ratio_db, 2),
        "erle_db": None if erle_db is None else round(erle_db, 2),
        "cache_hit_ratio": None if cache_hit_ratio is None else round(cache_hit_ratio, 4),
        "cost_per_min_usd": None if cost_per_min_usd is None else round(cost_per_min_usd, 4),
        "passed": passed,
    }


def demo_samples(sample_rate: int = 16000):
    """Generate a deterministic 6 s stereo call WAV on CPU for zero-API-key QA verification."""
    n_samples = int(6.0 * sample_rate)
    t_sec = np.arange(n_samples, dtype=np.float64) / sample_rate
    stereo = np.zeros((n_samples, 2), dtype=np.float64)

    def add_tone(ch: int, start_s: float, end_s: float, freq_hz: float, amp: float) -> None:
        sl = slice(int(start_s * sample_rate), int(end_s * sample_rate))
        stereo[sl, ch] += amp * np.sin(2.0 * np.pi * freq_hz * t_sec[sl])

    # Turn 1: user speaks [0.20, 1.20]s -> agent replies [1.46, 2.80]s (V2V = 260 ms)
    add_tone(0, 0.20, 1.20, 320.0, 0.25)
    add_tone(1, 1.46, 2.80, 440.0, 0.25)
    # Pre-AEC mic echo amplitude 0.096, post-AEC 0.008. No live device here.
    add_tone(0, 1.46, 2.80, 440.0, 0.008)
    # Short backchannel "uh-huh" [2.00, 2.22]s (220 ms); agent keeps talking until 2.80s
    add_tone(0, 2.00, 2.22, 300.0, 0.25)
    # Turn 2: agent speaks [3.20, 4.16]s, user barges in [4.00, 4.70]s -> agent stops in 160 ms
    add_tone(1, 3.20, 4.16, 440.0, 0.25)
    add_tone(0, 4.00, 4.70, 340.0, 0.25)
    # Post-barge-in reply [4.94, 5.60]s (V2V = 240 ms)
    add_tone(1, 4.94, 5.60, 440.0, 0.25)

    pre_aec = 0.096 * np.sin(2 * np.pi * 440 * t_sec)
    return stereo, pre_aec, [(1500.0, 1960.0), (2300.0, 2760.0)]


def synthesize_demo_stereo_call(wav_path: Path, sample_rate: int = 16000):
    stereo, _, windows = demo_samples(sample_rate)
    _write_stereo_pcm16(wav_path, stereo, sample_rate)
    return windows


if __name__ == "__main__":
    demo_usage = [
        {"prompt_tokens": 3000, "cached_tokens": 2640, "output_tokens": 120},
        {"prompt_tokens": 3000, "cached_tokens": 2640, "output_tokens": 120},
        {"prompt_tokens": 3000, "cached_tokens": 2640, "output_tokens": 120},
    ]
    stereo, before, windows = demo_samples()
    report = audit_samples(stereo, 16000, demo_usage, 1.0, windows, pre_aec_echo=before)
    report["validation"] = {
        "simulation": {"passed": report["passed"], "source": "demo_samples",
                       "device": "CPU", "sample_rate": 16000, "clock": "sample index",
                       "warmup": "none", "network": "none",
                       "faults": sum(v is False for v in report["gates"].values())},
        "hardware_playback": "unverified", "human_conversation": "unverified",
        "assistive_technology": "unverified",
    }
    assert report["passed"] is True
    assert not handoff_gate([1000, 4000], [1200, 6520])["passed"]
    assert not audit_samples(stereo, 16000, demo_usage, 1.0, windows)["passed"]
    print(json.dumps(report, indent=2))
```

> **重叠语音 `300～400 ms` 盲区提醒**：在 `audit_samples` 中，时长落在 `300～400 ms` 开区间内的重叠用户语音既不触发 `is_backchannel`（`150～300 ms`），也不触发 `is_true_barge_in`（`>= 400 ms`），因此不会计入回馈词误停或真打断停播统计，但仍会写入 `user_ends` 并要求 `handoff_gate` 匹配一次新回复。生产 QA 应对该灰区单独落盘并结合意图标签复核，避免仅靠时长阈值造成假阴性。

将脚本接入四层 QA：Tier 1 每次 PR（`< 30 s`）单测回滚与围栏；Tier 2 每夜用 WAV + 本地 Kokoro/Moonshine 跑 `pytest-timeout`；Tier 3 发版前注 `tc netem` 2%～5% 丢包分测回馈词与真打断；Tier 4 线上对齐双声道、OTel 与 `cached_tokens`。

### 2.5 Tier-0 零 API Key 本地干跑闭环（Workshop 1 Local Dry-Run Harness）

将下方代码保存为 `tier0_ws1_dry_run.py`，在根 `.venv` 中用 CPU 运行。此例只检查模拟心跳、900 ms 已播回滚和过期回复隔离。双声道验收须另跑 §2.4。 此例要求每次打断只传入一次。若上游重试，须在调用前按事件号去重。即使历史已截断，重复调用仍会递增代际。

```python
"""Workshop 1 Tier-0 Zero-API-Key Local Dry-Run Harness (CPU-only, stdlib + NumPy)."""
from __future__ import annotations

import asyncio
from dataclasses import dataclass, field
import json
from typing import Any


@dataclass
class LocalGenerationFence:
    gen: int = 0

    def bump(self) -> int:
        self.gen += 1
        return self.gen


@dataclass
class LocalPhantomRollback:
    history: list[dict[str, Any]] = field(default_factory=list)
    active: dict[str, Any] | None = None
    generation_id: int = 0

    def start_turn(self, item_id: str, text: str, total_ms: int) -> None:
        self.active = {"id": item_id, "text": text, "ms": max(1, total_ms), "cut": False}
        self.history.append({"role": "assistant", "item_id": item_id, "content": text})

    def on_barge_in(self, played_ms: int) -> dict[str, Any] | None:
        self.generation_id += 1
        if not self.active or self.active["cut"]:
            return None
        clamped_ms = max(0, min(played_ms, self.active["ms"]))
        self.active["cut"] = True
        keep = int(round(len(self.active["text"]) * (clamped_ms / float(self.active["ms"]))))
        spoken = self.active["text"][:keep].rstrip()
        if keep < len(self.active["text"]):
            spoken = f"{spoken} [interrupted at {clamped_ms} ms]".strip()
        for msg in reversed(self.history):
            if msg.get("item_id") == self.active["id"]:
                msg["content"] = spoken
                break
        return {
            "type": "conversation.item.truncate",
            "item_id": self.active["id"],
            "content_index": 0,
            "audio_end_ms": clamped_ms,
        }


class LocalMockMCPBridge:
    """In-process async mirror of NonBlockingMCPBridge for zero-API-key CPU dry runs."""

    def __init__(self, fence: LocalGenerationFence, rollback: LocalPhantomRollback) -> None:
        self.fence = fence
        self.rollback = rollback
        self.spoken_fillers: list[str] = []

    def on_user_barge_in(self, played_ms: int) -> tuple[int, dict[str, Any] | None]:
        truncate_event = self.rollback.on_barge_in(played_ms=played_ms)
        new_gen = self.fence.bump()
        self.rollback.generation_id = new_gen
        return new_gen, truncate_event

    async def _mock_remote_tool(self, order_id: str, delay_s: float) -> str:
        await asyncio.sleep(delay_s)
        return f"order={order_id}, status=out_for_delivery, eta_min=18"

    async def _heartbeat(self, tool_task: asyncio.Task[str], call_gen: int) -> None:
        # Compressed timings for sub-second dry run (production uses 0.35 s / 3.0 s).
        for wait_s, filler in ((0.04, "Checking now."), (0.18, "Still fetching.")):
            await asyncio.sleep(wait_s)
            if not tool_task.done() and call_gen == self.fence.gen:
                self.spoken_fillers.append(filler)

    async def call_order_tool(self, order_id: str, delay_s: float) -> dict[str, str]:
        call_gen = self.fence.gen
        tool_task = asyncio.create_task(self._mock_remote_tool(order_id, delay_s))
        hb_task = asyncio.create_task(self._heartbeat(tool_task, call_gen))
        try:
            data = await asyncio.wait_for(tool_task, timeout=2.0)
        finally:
            hb_task.cancel()
        still_current = call_gen == self.fence.gen
        return {
            "status": "ok" if still_current else "superseded",
            "data": data if still_current else "",
        }


async def run_workshop1_dry_run() -> dict[str, Any]:
    fence = LocalGenerationFence()
    rollback = LocalPhantomRollback()
    bridge = LocalMockMCPBridge(fence, rollback)

    # 1) Start a 6000 ms assistant response while launching a slow 0.16 s Remote MCP query.
    rollback.start_turn(
        item_id="turn_001",
        text="Your order 42 is out for delivery and should arrive by five o'clock today.",
        total_ms=6000,
    )
    stale_call = asyncio.create_task(bridge.call_order_tool(order_id="42", delay_s=0.16))

    # 2) After 0.08 s (heartbeat already spoken), user barges in at client played_ms=900.
    await asyncio.sleep(0.08)
    new_gen, truncate_event = bridge.on_user_barge_in(played_ms=900)
    stale_result = await stale_call

    # 3) Next user request executes on the fresh generation epoch and succeeds cleanly.
    fresh_result = await bridge.call_order_tool(order_id="99", delay_s=0.02)

    assert "Checking now." in bridge.spoken_fillers
    assert truncate_event is not None and truncate_event["audio_end_ms"] == 900
    assert stale_result == {"status": "superseded", "data": ""}
    assert fresh_result["status"] == "ok" and "order=99" in fresh_result["data"]

    return {
        "fillers_emitted": bridge.spoken_fillers,
        "barge_in_generation": new_gen,
        "truncate_event": truncate_event,
        "trimmed_history": rollback.history[-1]["content"],
        "stale_mcp_result": stale_result,
        "fresh_mcp_result": fresh_result,
        "dry_run_passed": True,
    }


if __name__ == "__main__":
    summary = asyncio.run(run_workshop1_dry_run())
    print(json.dumps(summary, indent=2))
```

> **实战一常见故障速查（If X Fails → Check Y）**
>
> | 若出现以下现象（If X Fails） | 优先排查项与立即修复动作（Check Y） |
> | :--- | :--- |
> | MCP 报连接拒绝或返回 `"timeout"` | 确认终端 1 已启动本地 MCP Server 且 `.env` 中 `MCP_SERVER_URL` 包含完整 `/mcp` 路径后缀，放宽 `timeout` 前先用 `curl` 探活 |
> | 助手播音 200 ms 即自打断，且 `erle_db < 20 dB` | 浏览器直接输出 WebAudio 绕过了 AEC3（Chromium Bug 687574）；按 [HB-04](04_serving_edge_and_voice_agents.md) §7.3 补隐藏 `<audio>` 路由，或先戴耳机隔离验证 |
> | `backchannel_fir >= 0.05`（说“嗯/对”即误停播） | 检查 `SileroVADAnalyzer` 是否把 `stop_secs` 调过大或遗漏挂载 `LocalSmartTurnAnalyzerV3` 语义轮次停止策略，施密特滞回边界见 [`fig159`](../../../../figures/fig159_ch11_vad_schmitt_empty_feasible.png) |
> | 打断后下一轮助手坚称念完或旧 MCP 结果插播 | 核对 `BargeInFenceProcessor` 拦截与 `llm` 下游回复组装器是否正确绑定 `item_id`、是否把客户端 `played_ms` 或 TTS 词级时间戳传入 `on_user_barge_in` 并同步递增 `fence.gen` |
> | 多轮账单飙升且 `cache_hit_ratio < 0.80` | 检查 `STATIC_PROMPT` 是否在每轮动态拼入当前时间或临时状态，导致前缀缓存连续击穿并诱发 $O(K^2)$ 全价重算 |

### 2.6 工坊一输出解读与分步调试探针

读懂 JSON 报告中的四个核心数值，即可判断问题出在声学层、打断围栏还是账单层：

- **`v2v_ms` 分位数（`p50=250.0` / `p95=259.0` / `p99=259.8`）**：合成样本含两次非回馈交接（`260 ms` 与 `240 ms`），经线性插值后落在阈内；但仅 2 个样本不能外推线上尾延迟，`validation.human_conversation` 仍保持 `"unverified"`。
- **`erle_db = 21.58` vs `playback_residual_db = 29.9`**：前者比较同一麦克风消除前/后回声（`0.096` 与 `0.008`，即 $20\log_{10} 12$），后者含空气声路衰减（`0.25` 播放幅度对 `0.008` 残余）；缺 `pre_aec_echo` 时 `erle_db` 为 `null` 且门禁自动判否。
- **`barge_in_generation = 1` 与 `cost_per_min_usd = 0.0608`**：前者证明打断瞬间已递增代际并拦截旧 MCP 结果（`status="superseded"`）；后者对应三轮 `9000` 个提示 token 中有 `88%` 命中前缀缓存。

排障时可先插入三条最小打印探针（勿直接修改门禁阈值）：

1. **查交接漏配或 `300～400 ms` 灰区**：当 `handoff_gate` 报 `missing > 0` 或 `late > 0` 时，在 `audit_samples` 内临时打印 `user_segments`、`agent_segments` 与落在开区间 `(300, 400)` 的重叠时长，区分“真漏回”与“时长启发式盲区”。
2. **查 `played_ms` 类型拒收**：在 `BargeInFenceProcessor.process_frame` 中核对 `type(played_ms) is int`；传入 `float`（如 `325.0`）或 `bool` 会触发安全分支——仅递增 `fence.gen` 拦截工具，不改写上下文。
3. **查重试是否误增代际**：在 `tier0_ws1_dry_run.py` 中对同一打断事件重复调用 `bridge.on_user_barge_in(900)`，观察 `fence.gen` 每次仍会递增；接入生产前须先按事件 ID 去重。

---

## 3. 实战二：双语数据清洗、全模态 LoRA 微调与量化部署

> **工坊二启动前检查与预期 PASS 输出（Workshop 2 Pre-Flight & Expected PASS Output）**
>
> - **Tier 0 零 GPU 快速验通（推荐初学者第一步，耗时 `< 1 min`）**：直接在仓库根 `.venv` 依次运行 §3.1 清洗去重与四层许可门禁、§3.2 双语 MER 留存校验与 §3.3 四红线自动化审计脚本，先验证数据与合规护栏逻辑无误。
> - **Tier 1/2 单卡 / 多卡微调前置**：在独立 `uv` 环境中装齐 §3.2 依赖（`torch>=2.5`、`ms-swift`、`qwen-omni-utils`），确认显存 `>= 24 GiB`、磁盘预留 `>= 25 GiB` 权重缓存，并务必显式设置 `ENABLE_AUDIO_OUTPUT=0`。
> - **预期 PASS 关键输出核对（Tier 0 实测基线）**：
>   - §3.1 清洗与许可门禁：`curation_stats = {"kept": 2, "quality": 1, "license": 1, "eval_leak": 1, "dup": 1}`，`jsonl_lines = 2`；
>   - §3.2 双语 MER 留存：`base_mer = 0.2105` 降至 `sft_mer = 0.0`，`text_drop_pp = 0.8`（`<= 1.5 pp`），`sft_passed = true`；
>   - §3.3 四红线 + 第五门禁：`passing_candidate.approved = true`（`rtf_hop = 0.525`、`ser_drop_pp = 1.2`、`si_sdr_drop_db = 0.8`），`blocked_candidate.approved = false`（精准拦下 `rl4_artifact_probes` 与 `gate5_compliance`）。

本工坊以清洗、去重和授权核验后保留 500 条中英文音频为目标。原始候选要留出筛除余量。下例只用 6 条模拟记录演示筛选，其中 2 条通过。`limit=500` 只限制最多写入的条数。进入 §3.2 前，请用自己的已审核数据另备两份训练清单，核对条数及音频路径。

### 3.1 双语音频筛选、声学 MinHash 去重与四层许可预检（目标保留 500 条，`[C-隔离环境复现配方]`）

参照 `Ch 11`（[`11_data-engineering-and-multimodal-pretraining.md`](../../../../chapters/11_data-engineering-and-multimodal-pretraining.md)）与第 12～13 章 `E12-04`/`E12-05`，逐条准备和检查待入库数据。

- **切片**：统一 16/24 kHz WAV，以 `silero-vad`（MIT）配 `pyannote/speaker-diarization-3.1`（MIT）或 `Streaming Sortformer v2`（CC-BY-4.0，`arXiv:2507.18446`）切 3～30 s 单人段。
- **对齐**：用 `Qwen3-ASR-1.7B`（Apache-2.0，`arXiv:2601.21337`）或 `faster-whisper`（MIT）转写并滤掉复读。
- **质量**：卡死 `DNSMOS OVRL >= 3.0`、`SNR >= 15 dB` 与削波 `< 0.1%`。
- **候选检索**。对 4-gram 用 16 带、每带 8 行的 MinHash 提名候选。两侧记录 tokenizer 版本、划分校验值与哈希配置。此处锁定示例整数序列、BLAKE2b-64、下方乘数及小端带键。`build_index` 保留原集合，候选精确 Jaccard 达 0.75 才剔除。约 0.71 的拐点无法保证召回，LSH S 曲线与递归塌缩见 [`fig156`](../../../../figures/fig156_ch09_lsh_scurve_synthetic_collapse.png)。
- **覆盖检查**。对小型标注集穷举。两个精确相似度均为 6/8 的探针中，尾项 88 命中，101 漏检。各留出集须分别报告漏检。单声道 PCM16 削波以调整增益前取到 −32768 或 32767 的样点数除以全部样点数，缺计数不通过质量筛选。
- **入库预检与依赖审查**。隔离 `Emilia-YODAS`（`arXiv:2501.15907`）与原版 `Emilia`。按 §11.2.2 用已核对的台账比对四项元数据。下面仅登记一个虚构授权编号及其对应字段。实际入库要逐条核实授权用途、有效期和撤回状态。`Seed-VC`（`arXiv:2411.09943`）等代码依赖另在 §3.3 的 SBOM 中审查。示例只写 JSONL。

```python
"""Workshop 2: Acoustic MinHash dedup, eval-leak block & 4-layer license gate."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import tempfile
from typing import Any

import numpy as np

# Fictional reviewed record for this dry run only. Load a trusted register in production.
REVIEWED = {
    "demo-consent-001": {"code": "Apache-2.0", "teacher_weights": "Apache-2.0",
                         "raw_audio_split": "CC-BY-4.0"},
}


def grams(tokens):
    if len(tokens) < 4:
        raise ValueError("Expected at least four acoustic tokens")
    return frozenset(tuple(tokens[i:i + 4]) for i in range(len(tokens) - 3))


def clip_ok(rec):
    n, clipped = rec.get("sample_count"), rec.get("clipped_count")
    return (type(n) is int and type(clipped) is int and
            0 <= clipped <= n and 1000 * clipped < n)


def near(a, b):
    # Exact Jaccard >= 3/4 for this exercise, independent of the LSH knee.
    return 4 * len(a & b) >= 3 * len(a | b)


def minhash_sig(tokens: list[int], num_perm: int = 128, ngram: int = 4) -> np.ndarray:
    shingles = {tuple(tokens[i : i + ngram]) for i in range(max(1, len(tokens) - ngram + 1))}
    sig = np.full(num_perm, np.iinfo(np.uint64).max, dtype=np.uint64)
    for shingle in shingles:
        raw = ",".join(map(str, shingle)).encode("utf-8")
        h0 = int.from_bytes(hashlib.blake2b(raw, digest_size=8).digest(), "little")
        for perm_idx in range(num_perm):
            mixed = (h0 * (6364136223846793005 + 2 * perm_idx) + 1442695040888963407) & ((1 << 64) - 1)
            val = np.uint64(mixed)
            if val < sig[perm_idx]:
                sig[perm_idx] = val
    return sig


def lsh_keys(sig: np.ndarray, bands: int = 16, rows: int = 8) -> list[tuple[int, bytes]]:
    return [(band, sig[band * rows : (band + 1) * rows].astype("<u8").tobytes()) for band in range(bands)]


def build_index(sequences):
    index = {}
    for tokens in sequences:
        group = grams(tokens)
        for key in lsh_keys(minhash_sig(tokens)):
            index.setdefault(key, set()).add(group)
    return index


def confirmed(keys, group, index):
    return any(near(group, other) for key in keys for other in index.get(key, ()))


def recall_probe(reference, probes):
    index = build_index([reference])
    actual, missed = 0, []
    for pos, tokens in enumerate(probes):
        if near(grams(reference), grams(tokens)):
            actual += 1
            if not confirmed(lsh_keys(minhash_sig(tokens)), grams(tokens), index):
                missed.append(pos)
    return {"actual": actual, "missed": missed}


def license_violations(layers: object) -> list[str]:
    if not isinstance(layers, dict):
        return ["license_layers"]
    proof = layers.get("consent_proof")
    if not isinstance(proof, str) or proof not in REVIEWED:
        return ["consent_proof"]
    expected = REVIEWED[proof]
    bad = [key for key, value in expected.items() if layers.get(key) != value]
    if layers.keys() - expected.keys() - {"consent_proof"}:
        bad.append("unexpected field")
    return bad


def curate_manifest(
    records: list[dict[str, Any]],
    eval_bands: dict[tuple[int, bytes], set] | set[tuple[int, bytes]],
    out_jsonl: Path,
    limit: int = 500,
) -> dict[str, int]:
    if isinstance(eval_bands, set):
        if eval_bands:
            raise ValueError("Bare keys cannot verify similarity; use build_index(tokens)")
        eval_bands = {}
    seen_bands = {}
    kept_lines: list[str] = []
    stats = {"kept": 0, "quality": 0, "license": 0, "eval_leak": 0, "dup": 0}
    for rec in records:
        if len(kept_lines) >= limit:
            break
        quality_ok = 3.0 <= rec["duration_s"] <= 30.0 and rec["dnsmos_ovrl"] >= 3.0 and rec["snr_db"] >= 15.0
        if not quality_ok or not clip_ok(rec):
            stats["quality"] += 1
            continue
        if license_violations(rec.get("license_layers")):
            stats["license"] += 1
            continue
        keys = lsh_keys(minhash_sig(rec["acoustic_tokens"]))
        group = grams(rec["acoustic_tokens"])
        if confirmed(keys, group, eval_bands):
            stats["eval_leak"] += 1
            continue
        if confirmed(keys, group, seen_bands):
            stats["dup"] += 1
            continue
        for key in keys:
            seen_bands.setdefault(key, set()).add(group)
        kept_lines.append(
            json.dumps(
                {
                    "messages": [
                        {"role": "user", "content": "<audio>Transcribe and summarize intent."},
                        {"role": "assistant", "content": rec["transcript"]},
                    ],
                    "audios": [rec["wav_path"]],
                    "meta": {"clip_id": rec["clip_id"], "lang": rec["lang"],
                             "license_layers": rec["license_layers"]},
                },
                ensure_ascii=False,
            )
        )
        stats["kept"] += 1
    out_jsonl.parent.mkdir(parents=True, exist_ok=True)
    out_jsonl.write_text("\n".join(kept_lines) + ("\n" if kept_lines else ""), encoding="utf-8")
    return stats


if __name__ == "__main__":
    clean_lic = {
        "code": "Apache-2.0",
        "teacher_weights": "Apache-2.0",
        "raw_audio_split": "CC-BY-4.0",
        "consent_proof": "demo-consent-001",
    }
    nc_lic = dict(clean_lic, raw_audio_split="CC-BY-NC-4.0")
    eval_tokens = [901, 902, 903, 904, 905, 906, 907, 908]
    eval_index = build_index([eval_tokens])
    a = [12, 45, 7, 99, 3, 18, 42, 7, 55, 11]
    probe = recall_probe(a, [a[:-1] + [88], a[:-1] + [101]])
    assert probe == {"actual": 2, "missed": [1]}

    demo_records = [
        {
            "clip_id": "zh_001", "lang": "zh", "wav_path": "wav/zh_001.wav",
            "sample_count": 83200, "clipped_count": 0,
            "duration_s": 5.2, "dnsmos_ovrl": 3.6, "snr_db": 22.0,
            "license_layers": clean_lic, "acoustic_tokens": [11, 12, 13, 14, 15, 16, 17, 18],
            "transcript": "Check delivery status for order forty-two.",
        },
        {
            "clip_id": "en_002", "lang": "en", "wav_path": "wav/en_002.wav",
            "sample_count": 76800, "clipped_count": 0,
            "duration_s": 4.8, "dnsmos_ovrl": 3.8, "snr_db": 24.5,
            "license_layers": clean_lic, "acoustic_tokens": [31, 32, 33, 34, 35, 36, 37, 38],
            "transcript": "Please schedule a callback tomorrow at ten.",
        },
        {
            "clip_id": "low_snr_003", "lang": "zh", "wav_path": "wav/low_003.wav",
            "sample_count": 96000, "clipped_count": 0,
            "duration_s": 6.0, "dnsmos_ovrl": 2.4, "snr_db": 9.5,
            "license_layers": clean_lic, "acoustic_tokens": [51, 52, 53, 54, 55, 56, 57, 58],
            "transcript": "High-noise rejected clip",
        },
        {
            "clip_id": "nc_taint_004", "lang": "en", "wav_path": "wav/nc_004.wav",
            "sample_count": 80000, "clipped_count": 0,
            "duration_s": 5.0, "dnsmos_ovrl": 3.9, "snr_db": 25.0,
            "license_layers": nc_lic, "acoustic_tokens": [61, 62, 63, 64, 65, 66, 67, 68],
            "transcript": "Non-commercial corpus sample",
        },
        {
            "clip_id": "eval_leak_005", "lang": "en", "wav_path": "wav/leak_005.wav",
            "sample_count": 88000, "clipped_count": 0,
            "duration_s": 5.5, "dnsmos_ovrl": 3.7, "snr_db": 23.0,
            "license_layers": clean_lic, "acoustic_tokens": list(eval_tokens),
            "transcript": "Leaked benchmark utterance",
        },
        {
            "clip_id": "dup_006", "lang": "zh", "wav_path": "wav/dup_006.wav",
            "sample_count": 83200, "clipped_count": 0,
            "duration_s": 5.2, "dnsmos_ovrl": 3.6, "snr_db": 22.0,
            "license_layers": clean_lic, "acoustic_tokens": [11, 12, 13, 14, 15, 16, 17, 18],
            "transcript": "Check delivery status for order forty-two.",
        },
    ]
    with tempfile.TemporaryDirectory() as tmp_dir:
        out_path = Path(tmp_dir) / "curated_bilingual.jsonl"
        summary = curate_manifest(demo_records, eval_index, out_path, limit=500)
        assert summary == {"kept": 2, "quality": 1, "license": 1, "eval_leak": 1, "dup": 1}
        print(json.dumps({"recall_probe": probe, "curation_stats": summary, "jsonl_lines": len(out_path.read_text(encoding="utf-8").splitlines())}, indent=2))
```

### 3.2 `ms-swift` 多阶段 LoRA SFT 与文本回放防遗忘（`[A-一手源码核验]` / `[C-隔离环境复现配方]`）

沿用 `E12-02` 的回放算例与多流 SFT 防遗忘掩码 [图 166](../../../../figures/fig166_concept_multistream_sft_mask_antiforget.png)，将 500 条筛选后的音频与 500 条已获授权的文本指令按条数配成 `1:1`。等概率抽样时，预期文本样本占比 $\rho_{\mathrm{txt}}=0.50$。两类样本长度可能不同，须另计有效 token 占比。在 **`Qwen/Qwen2.5-Omni-7B`**（`arXiv:2503.20215`）上分两阶段微调。Stage 1 预热音频投影器并输出到 `output/stage1_aligner`。Stage 2 加载该检查点进行联合 LoRA 微调。

若偏向 ASR 或纯语音对话，可换为 Apache-2.0 的 `Qwen/Qwen3-ASR-1.7B` 或 `FunAudioLLM/Fun-Audio-Chat-8B`（`arXiv:2512.20156`）。单卡 24 GiB 或 ZeRO-3 须按 [HB-03](03_training_sft_and_rl_recipes.md) §2.4 设 `ENABLE_AUDIO_OUTPUT=0` 跳过 Talker 防死锁。

```yaml
# ~/omni-capstone/ws2/qwen25_omni_bilingual_lora.yaml
# Stage 2 必须直接加载 Stage 1 投影器 warmup 输出目录，而非重新加载原始基座
# Qwen/Qwen2.5-Omni-7B，否则 Stage 1 投影器 warmup 权重将被丢弃。
model: output/stage1_aligner
tuner_type: lora
torch_dtype: bfloat16
dataset: [data/curated_bilingual_500.jsonl, data/commercial_text_replay_500.jsonl]
split_dataset_ratio: 0.10
num_train_epochs: 3
per_device_train_batch_size: 1
gradient_accumulation_steps: 16
learning_rate: 1.0e-4
warmup_ratio: 0.05
lora_rank: 16
lora_alpha: 32
target_modules: all-linear
freeze_vit: true
freeze_aligner: false
gradient_checkpointing: true
max_length: 2048
output_dir: output/qwen25_omni_bilingual_lora
```

```bash
mkdir -p ~/omni-capstone/ws2 && cd ~/omni-capstone/ws2
uv venv --python 3.11 .venv && source .venv/bin/activate
uv pip install "torch>=2.5" "torchaudio>=2.5" "transformers>=4.50" \
               "qwen-omni-utils>=0.0.9" "soundfile" "deepspeed>=0.15" "ms-swift"

# Stage 1：从基座 warmup 音频投影器（冻结 LLM 与视觉塔），输出 checkpoint 直喂 Stage 2
ENABLE_AUDIO_OUTPUT=0 CUDA_VISIBLE_DEVICES=0 swift sft --model Qwen/Qwen2.5-Omni-7B \
  --tuner_type full --dataset data/curated_bilingual_500.jsonl --torch_dtype bfloat16 \
  --num_train_epochs 1 --freeze_llm true --freeze_vit true --freeze_aligner false \
  --learning_rate 2e-4 --save_only_model true --output_dir output/stage1_aligner

# Stage 2：加载 output/stage1_aligner 运行联合 LoRA + 50% 文本回放，随后合并适配器
ENABLE_AUDIO_OUTPUT=0 CUDA_VISIBLE_DEVICES=0 swift sft --config qwen25_omni_bilingual_lora.yaml
swift export --adapters output/qwen25_omni_bilingual_lora/checkpoint-best \
  --merge_lora true --output_dir output/qwen25_omni_merged
```

> **版本子目录解析与 Talker 权重回拼桥接**：第一，`ms-swift` 默认把检查点写入带版本前缀的子目录（如 `output/stage1_aligner/v0-*/checkpoint-N`），不会自动生成 `checkpoint-best`，进入 Stage 2 YAML 或执行 `swift export --adapters` 前须先解析实际最优目录或建立软链。第二，因 Stage 1/2 均导出 `ENABLE_AUDIO_OUTPUT=0`，导出的 `output/qwen25_omni_merged` 仅含 Thinker 权重、未含 Talker 与 Token2Wav 分片（见 [HB-03](03_training_sft_and_rl_recipes.md) §2.4）；若要在 §3.4 以 `vllm serve --omni` 启用全双工语音输出，须先把原基座 `Qwen/Qwen2.5-Omni-7B` 的 Talker 与 Token2Wav 权重回拼进合并目录，否则仅能以纯 Thinker 文本理解模式部署。

用下方验证脚本核对双语 MER 提升与纯文本留存（要求文本退化 `<= 1.5 pp`）：

```python
"""Workshop 2: Post-SFT bilingual MER & text-replay retention validator."""
from __future__ import annotations

import json
import re
from decimal import Decimal


def tokenize_bilingual(text: str) -> list[str]:
    """Split CJK characters individually and keep alphanumeric Latin words intact."""
    return re.findall(r"[\u4e00-\u9fff]|[a-z0-9]+", text.lower())


def levenshtein_distance(ref_tokens: list[str], hyp_tokens: list[str]) -> int:
    """Compute exact token-level edit distance via standard dynamic programming."""
    prev_row = list(range(len(hyp_tokens) + 1))
    for i, ref_tok in enumerate(ref_tokens, start=1):
        curr_row = [i] + [0] * len(hyp_tokens)
        for j, hyp_tok in enumerate(hyp_tokens, start=1):
            sub_cost = 0 if ref_tok == hyp_tok else 1
            curr_row[j] = min(
                prev_row[j] + 1,          # deletion
                curr_row[j - 1] + 1,      # insertion
                prev_row[j - 1] + sub_cost,  # substitution / match
            )
        prev_row = curr_row
    return prev_row[-1]


def corpus_mer(pairs: list[tuple[str, str]]) -> float | None:
    total_edits = 0
    total_ref_tokens = 0
    for ref_text, hyp_text in pairs:
        ref_tokens = tokenize_bilingual(ref_text)
        hyp_tokens = tokenize_bilingual(hyp_text)
        total_edits += levenshtein_distance(ref_tokens, hyp_tokens)
        total_ref_tokens += len(ref_tokens)
    return total_edits / total_ref_tokens if total_ref_tokens else None


def sft_passed(base_mer: float, sft_mer: float, base_txt: float, sft_txt: float) -> bool:
    if any(v is None for v in (base_mer, sft_mer, base_txt, sft_txt)):
        return False
    bm, sm, bt, st = [Decimal(str(x)) for x in (base_mer, sft_mer, base_txt, sft_txt)]
    return bm - sm >= Decimal("0.01") and bt - st <= Decimal("0.015")


if __name__ == "__main__":
    # Unicode escapes exercise CJK character + Latin word tokenization while keeping source ASCII-clean.
    ref_zh_en_1 = "\u8bf7\u5e2e\u6211\u67e5\u4e00\u4e0b order 42 \u7684\u72b6\u6001"
    hyp_zh_en_1 = "\u8bf7\u5e2e\u6211\u67e5\u4e00\u4e0b older 42 \u7684\u88c5\u6001"
    ref_zh_en_2 = "\u5f00\u542f prefix cache \u964d\u4f4e\u5ef6\u8fdf"
    hyp_zh_en_2 = "\u5f00\u542f pre fix cache \u964d\u4f4e\u5ef6\u8fdf"
    base_pairs = [(ref_zh_en_1, hyp_zh_en_1), (ref_zh_en_2, hyp_zh_en_2)]
    sft_pairs = [(ref_zh_en_1, ref_zh_en_1), (ref_zh_en_2, ref_zh_en_2)]
    base_mer = corpus_mer(base_pairs)
    sft_mer = corpus_mer(sft_pairs)
    passed = sft_passed(base_mer, sft_mer, base_txt=0.812, sft_txt=0.804)
    assert passed is True
    print(
        json.dumps(
            {
                "retention": {
                    "candidate": "demo-adapter", "suite": "demo-zh-en-v1",
                    "base_mer": base_mer, "sft_mer": sft_mer,
                    "base_txt": 0.812, "sft_txt": 0.804,
                },
                "base_mer": round(base_mer, 4),
                "sft_mer": round(sft_mer, 4),
                "text_drop_pp": round((0.812 - 0.804) * 100.0, 2),
                "sft_passed": passed,
            },
            indent=2,
        )
    )
```

### 3.3 上线前“四条评测红线”与第五合规门禁自动化审计（`[B-官方文档与论文]` / `[C-隔离环境复现配方]`）

把 §3.2 的未舍入 `retention` 对象传给 `four_red_lines_audit`。候选标识需绑定基线、模型及量化方案，评测标识需绑定音频与文本划分及归一化器。下例沿用 4/19 降至 0 的合成记录。输入均用比例，`mer_pct` 为最终比例乘 100。未提供记录、标识不符或口径矛盾均标为未验证并阻止放行。

`approved` 仅按工坊要求判定。附录 B §22.4.3 另设 1.5 个百分点的 SER 通过线。两条线同时适用时查看 `workshop_plus_appendix_ser`，还需另核附录的端到端 V2V 等项目。未达附录通过线本身不能直接推出强制驳回。

| 门禁编号（对齐全书四红线） | 核心验收指标 | 生产 CI 放行阈值 |
| :--- | :--- | :--- |
| **红线 1 · 配对盲听 CMOS** (`rl1_blind_cmos`) | 禁止跨面板拼凑绝对 MOS；同面板盲听配对 CMOS 95% 下界 | `same_panel_blind == True` 且 `cmos_ci_low >= -0.05` |
| **红线 2 · 代理/ASR/MER/声调与 `SIM-o`** (`rl2_proxy_mer_sim_o`) | 锁定双边归一化器测双语 MER、四声 $f_0$、原始 `SIM-o`（非 `SIM-r`）与裁判翻转率 | `mer_pct <= 8.0` 且改善至少 1 个百分点、文本退化至多 1.5 个百分点、$f_0 < 50\ \mathrm{cents}$、`sim_o >= 0.75`、`judge_flip <= 0.15` |
| **红线 3 · 帧移流式实时率与尾延迟** (`rl3_streaming_rtf`) | 严格区分因果/流式，按新增帧移归一化 $\mathrm{RTF}_{\mathrm{hop}}$ 与边缘 $p95$ TTFA | $\mathrm{RTF}_{\mathrm{hop}} < 0.70$ 且 `ttfa_p95_ms <= 400.0` |
| **红线 4 · 量化与伪影探针** (`rl4_artifact_probes`) | 对照词义盲点（`2609.26823`）、`T-Mimi`（`2601.20094`）与生成式降噪伪影边界 [`fig162`](../../../../figures/fig162_ch15_gen_se_hallucination_urgent.png) 核查声码器/LM INT4/INT8 量化 SI-SDR、SER 与擦音 | `ser_drop <= 2.0 pp`、`si_sdr_drop <= 1.5 dB`、擦音 `>= 90%`、末层 FP16/FP32 |
| **第五门禁 · 四层许可与水印存活** (`gate5_compliance`) | 对照 [HB-06](06_benchmarks_errata_and_licenses.md) `L01`–`L29` 做四层传递许可 SBOM 审计（零 `NC`/`GPL-3.0`）+ 内生 MIT 水印（`WavMark`/`SilentCipher`）重编码存活 | `sbom_violations == []` 且重编码后水印存活（EU AI Act 第 50 条 / CA SB 1000 / GB 45438-2025，见 `L29`） |

```python
"""Workshop 2: Pre-launch Four Red Lines + Gate 5 Compliance CI auditor."""
from __future__ import annotations

import json
import math
from decimal import Decimal, InvalidOperation
from typing import Any


def retention_gate(m):
    # Ratios in the input record, percentage points in the policy.
    rec = m.get("retention")
    if not isinstance(rec, dict):
        return None
    for key in ("candidate", "suite"):
        if not isinstance(m.get(key), str) or not m[key].strip() or m[key] != rec.get(key):
            return None
    try:
        if any(type(rec[k]) not in (int, float) for k in ("base_mer", "sft_mer", "base_txt", "sft_txt")):
            return None
        bm, sm, bt, st = [Decimal(str(rec[k])) for k in
                          ("base_mer", "sft_mer", "base_txt", "sft_txt")]
        pct = Decimal(str(m["mer_pct"]))
        if not all(v.is_finite() for v in (bm, sm, bt, st, pct)):
            return None
        if min(bm, sm) < 0 or not (0 <= bt <= 1 and 0 <= st <= 1):
            return None
        # Permit only floating conversion noise in the redundant display field.
        canonical_pct = 100 * sm
        if abs(pct - canonical_pct) > Decimal("1e-14"):
            return None
        return 100 * (bm - sm) >= 1 and 100 * (bt - st) <= Decimal("1.5") and canonical_pct <= 8
    except (KeyError, InvalidOperation):
        return None


def four_red_lines_audit(m: dict[str, Any]) -> dict[str, object]:
    limits = {
        "cmos_ci_low": (-3, 3), "mer_pct": (0, math.inf), "tone_f0_cents": (0, math.inf),
        "sim_o": (-1, 1), "judge_flip": (0, 1), "compute_ms": (0, math.inf),
        "hop_ms": (0, math.inf), "ttfa_p95_ms": (0, math.inf),
        "fp16_ser": (0, 1), "quant_ser": (0, 1), "fricative_keep": (0, 1),
        "fp16_si_sdr_db": (-math.inf, math.inf), "quant_si_sdr_db": (-math.inf, math.inf),
    }
    invalid = [k for k, (lo, hi) in limits.items()
               if type(m.get(k)) not in (int, float) or not math.isfinite(m[k])
               or not lo <= m[k] <= hi or (k == "hop_ms" and m[k] == 0)]
    invalid.extend(k for k in ("same_panel_blind", "watermark_survived", "pinned_normalizer")
                   if type(m.get(k)) is not bool)
    if not isinstance(m.get("sbom_violations"), list):
        invalid.append("sbom_violations")
    if not isinstance(m.get("vocoder_tail_dtype"), str):
        invalid.append("vocoder_tail_dtype")
    if invalid:
        return {"approved": False, "workshop_plus_appendix_ser": False,
                "invalid_fields": invalid, "retention": None, "gates": {}}
    rtf_hop = float(m["compute_ms"]) / float(m["hop_ms"])
    fp, quant = [Decimal(str(m[key])) for key in ("fp16_ser", "quant_ser")]
    if not all(v.is_finite() and 0 <= v <= 1 for v in (fp, quant)):
        raise ValueError("SER accuracies must be fractions in [0, 1]")
    ser_drop_pp = (fp - quant) * 100
    workshop_ser = ser_drop_pp <= 2
    appendix_ser = ser_drop_pp <= Decimal("1.5")
    retention = retention_gate(m)
    si_sdr_drop_db = Decimal(str(m["fp16_si_sdr_db"])) - Decimal(str(m["quant_si_sdr_db"]))
    gates = {
        "rl1_blind_cmos": (
            m["same_panel_blind"] is True and float(m["cmos_ci_low"]) >= -0.05
        ),
        "rl2_proxy_mer_sim_o": (
            m["pinned_normalizer"] is True
            and retention is True
            and float(m["tone_f0_cents"]) < 50.0
            and float(m["sim_o"]) >= 0.75
            and float(m["judge_flip"]) <= 0.15
        ),
        "rl3_streaming_rtf": (
            rtf_hop < 0.70 and float(m["ttfa_p95_ms"]) <= 400.0
        ),
        "rl4_artifact_probes": (
            workshop_ser
            and si_sdr_drop_db <= 1.5
            and float(m["fricative_keep"]) >= 0.90
            and str(m["vocoder_tail_dtype"]).upper() in {"FP16", "FP32"}
        ),
        "gate5_compliance": (
            m["sbom_violations"] == [] and m["watermark_survived"] is True
        ),
    }
    return {
        "rtf_hop": round(rtf_hop, 4),
        "ser_drop_pp": round(float(ser_drop_pp), 2),
        "ser_limits": {"workshop": workshop_ser, "appendix_b": appendix_ser},
        "retention": retention,
        "workshop_plus_appendix_ser": all(gates.values()) and appendix_ser,
        "si_sdr_drop_db": round(float(si_sdr_drop_db), 2),
        "gates": gates,
        "approved": all(gates.values()),
    }


if __name__ == "__main__":
    passing_candidate = {
        "candidate": "demo-adapter", "suite": "demo-zh-en-v1",
        "retention": {"candidate": "demo-adapter", "suite": "demo-zh-en-v1",
                      "base_mer": 4 / 19, "sft_mer": 0, "base_txt": 0.812, "sft_txt": 0.804},
        "same_panel_blind": True, "cmos_ci_low": -0.02,
        "pinned_normalizer": True, "mer_pct": 0.0, "tone_f0_cents": 31.5,
        "sim_o": 0.81, "judge_flip": 0.08,
        "compute_ms": 42.0, "hop_ms": 80.0, "ttfa_p95_ms": 340.0,
        "fp16_ser": 0.78, "quant_ser": 0.768,
        "fp16_si_sdr_db": 14.2, "quant_si_sdr_db": 13.4,
        "fricative_keep": 0.94, "vocoder_tail_dtype": "FP16",
        "sbom_violations": [], "watermark_survived": True,
    }
    blocked_candidate = dict(
        passing_candidate,
        quant_ser=0.67,  # -11 pp lexical-blindspot SER drop
        vocoder_tail_dtype="INT4",
        sbom_violations=["upstream_data=CC-BY-NC-4.0"],
    )
    verdict_ok = four_red_lines_audit(passing_candidate)
    verdict_bad = four_red_lines_audit(blocked_candidate)
    assert verdict_ok["approved"] is True
    assert verdict_bad["approved"] is False
    assert not four_red_lines_audit(dict(passing_candidate, retention=None))["approved"]
    drop = dict(passing_candidate["retention"], base_txt=0.81, sft_txt=0.78)
    assert not four_red_lines_audit(dict(passing_candidate, retention=drop))["approved"]
    print(json.dumps({"passing_candidate": verdict_ok, "blocked_candidate": verdict_bad}, indent=2))
```

### 3.4 生产量化部署：云端 FP8 服务与端侧回退（`[C-隔离环境复现配方]`）

通过审计后，云端仅对 Thinker 线性层启用 FP8（音频塔与声码器末层保 BF16/FP16），并配端侧回退应对公网抖动；若启用下方 `--omni` 语音输出，确认 `output/qwen25_omni_merged` 已按 §3.2 桥接说明回拼基座 Talker 与 Token2Wav 分片（仅需文本理解时移除 `--omni` 即可）：

```bash
# 云端 A：vLLM-Omni FP8 服务 + Prometheus SLO 探测（TTFA p95 > 400 ms 告警）
CUDA_VISIBLE_DEVICES=0 vllm serve output/qwen25_omni_merged \
  --omni --quantization fp8 --kv-cache-dtype fp8 --enable-prefix-caching --port 8091
curl -s http://127.0.0.1:8091/metrics | grep -E "vllm:(time_to_first_token|gpu_cache_usage)"

# 云端 B：SGLang-Omni RadixAttention FP8（长对话前缀复用 + /v1/realtime）
CUDA_VISIBLE_DEVICES=0 python3 -m sglang_omni.launch_server \
  --model-path output/qwen25_omni_merged --quantization fp8 --port 8092

# 端侧回退：llama.cpp-omni（5-GGUF）与 sherpa-onnx（Apache-2.0 CPU）
~/src/llama.cpp-omni/build/bin/llama-omni-server \
  -m ~/models/MiniCPM-o-4_5-gguf/MiniCPM-o-4_5-Q4_K_M.gguf --host 127.0.0.1 --port 8093
sherpa-onnx-offline --tokens=tokens.txt --encoder=encoder-epoch.int8.onnx \
  --decoder=decoder-epoch.onnx --joiner=joiner-epoch.int8.onnx test_bilingual.wav
```

> **实战二常见故障速查（If X Fails → Check Y）**
>
> | 若出现以下现象（If X Fails） | 优先排查项与立即修复动作（Check Y） |
> | :--- | :--- |
> | `curate_manifest` 把样本计入 `license` 拒收项 | 逐项比对 `code`、`teacher_weights`、`raw_audio_split` 和 `consent_proof` 与台账记录。仓库审查的 `embedded_deps` 等字段单独保存。 |
> | ZeRO-3 多卡微调首步死锁或参数梯度挂起 | 确认命令行前已显式导出 `ENABLE_AUDIO_OUTPUT=0` 跳过未训 Talker 分支（原理见 [HB-03](03_training_sft_and_rl_recipes.md) §2.4） |
> | Stage 2 训练完成后音频投影器对齐收益归零 | 核对 YAML 中 `model:` 是否指向 `output/stage1_aligner`，避免错指回原始基座导致 Stage 1 权重被静默覆盖 |
> | 微调后双语 MER 改善但纯文本逻辑退化超 `1.5 pp` | 检查 `dataset` 是否包含 `commercial_text_replay_500.jsonl`，核对实际抽样比例和有效 token 占比，再用留出集调节回放比例 |
> | 红线 4 亮红灯（`ser_drop_pp > 2.0` 或声码器蜂鸣） | 核对量化范围是否误将声码器末层压至 `INT4`（须保 `FP16`/`FP32`）或对连续音频编码器启了 `W4A4`（可用 Lab 6 面板 `6A` 对照） |
> | `swift export` 找不到 `checkpoint-best` 或 `vllm serve --omni` 缺 Talker 报错 | 先解析 `ms-swift` 版本子目录 `v0-*/checkpoint-N` 并建软链；因训练期设 `ENABLE_AUDIO_OUTPUT=0` 仅导出了 Thinker，须回拼原基座 Talker/Token2Wav 分片或切回纯 Thinker 文本模式 |
> | 云端 `vllm serve` OOM 或 `TTFA p95 > 400 ms` | 检查是否漏传 `--quantization fp8 --kv-cache-dtype fp8 --enable-prefix-caching`，或并发路数超出单卡 HBM 容量墙 |

### 3.5 工坊二输出解读与分步调试探针

核对下方四个关键字段，即可区分数据召回漏检、评测口径冲突与量化红灯：

- **`recall_probe = {"actual": 2, "missed": [1]}`**：两个探针的精确 Jaccard 均达 `6/8 = 0.75`，但尾项为 `101` 的样本未落入 16×8 带键哈希桶而被 LSH 漏提名；近似检索必须配合精确集合复核并单独披露漏检率。
- **`base_mer = 0.2105`（`4/19`）与 `text_drop_pp = 0.8`**：两句中英混说参考共 19 个 token（汉字逐字切分、英文与数字整词保留），4 处编辑对应 `4/19 ≈ 0.2105`；纯文本留存退化 `0.8 pp <= 1.5 pp`，因此 `sft_passed = true`。
- **`rtf_hop = 0.525` 与 `workshop_plus_appendix_ser`**：前者为 `42.0 / 80.0`，低于 `0.70` 流式门限；后者同时校验工坊 `2.0 pp` 与附录 B `1.5 pp` 两条 SER 线，避免仅看 `approved = true` 漏过附录更严口径。

调试拦截失败时，优先执行三条最小检查探针：

1. **查 `license_violations` 差异**：对被计入 `license` 的样本直接打印 `license_violations(rec.get("license_layers"))`，确认是否混入未登记字段或把 `CC-BY-NC-4.0` 误填入 `raw_audio_split`。
2. **查 `invalid_fields` 与 `retention is None`**：在 `four_red_lines_audit` 返回 `approved: false` 时先看 `invalid_fields`；若为空再查 `retention` 是否为 `None`（例如 `mer_pct = 8.0` 而 `sft_mer = 0.0` 会违反 `abs(pct - 100 * sm) <= 1e-14` 的一致性约束）。
3. **查检查点路径与 Talker 分片**：运行 `swift export` 或 `vllm serve --omni` 前，用 `ls -la output/stage1_aligner output/qwen25_omni_merged` 确认已解析 `v0-*/checkpoint-N` 软链，且未把仅含 Thinker 的目录误当全模态目录启动。

---

## 4. 故障排查手册与进阶扩展挑战

### 4.1 实战高频故障 → 附录 B 六级排障层映射

下表将零基排障层 `L0–L5` 一一映射至附录 B（[`22_appendix-guide.md`](../../../../chapters/22_appendix-guide.md) §22.3.2）`Layer 1–6` 故障码，严格按“上游物理优先”归因：

| 排障层（`L0–L5` ↔ 附录 B） | 实战症状 | 附录 B 故障码 | 探针与修复 |
| :--- | :--- | :--- | :--- |
| **`L0` ↔ Layer 1** 客户端声学 | 播音 200 ms 自打断；蓝牙擦音骤降 | `AEC_REFERENCE_BYPASS`<br>`HFP_OR_PSTN_NARROWBAND` | 测 `ERLE < 20 dB`；经 `MediaStreamAudioDestinationNode` 接 `<audio>`；切机身麦 |
| **`L1` ↔ Layer 2** 前端声码器 | 流式 80 ms 爆音；四声发平 | `VOCODER_CHUNK_BOUNDARY_CLICK`<br>`CODEC_TONAL_F0_COLLAPSE` | 测 $\mathrm{Click}_{\mathrm{dB}}$ 与四声 $\mathrm{RMSE}_{\mathrm{cents}}$；补 10 ms Hann OLA 并留 RVQ |
| **`L2` ↔ Layer 3** 主干与 KV | 超 10 min OOM 或语义错乱 | `KV_PRESSURE_OR_ROPE_SHIFT_BUG` | 查 `gpu_cache_usage`；开 FP8 KV 并在滑窗后调用 `llama_memory_seq_add` |
| **`L3` ↔ Layer 4** 数据与对齐 | 微调后逻辑暴跌或语调机械 | `REWARD_HACKING_PROSODY_COLLAPSE` | 查文本留存率；恢复 $\rho_{\mathrm{txt}}=0.50$ 回放或用 MoLoRA 冻结主干 |
| **`L4` ↔ Layer 5** 双工与工具 | 打断后坚称念完；旧 MCP 插播 | `BARGEIN_ROLLBACK_OR_STALE_TOOL_RACE`<br>`V2V_TAIL_LATENCY_AMPLIFICATION` | 核对 `audio_end_ms` 与 `GenerationFence`；OTel 拆解前两大方差阶段 |
| **`L5` ↔ Layer 6** Serving 成本 | 量化后 SER 暴跌；多轮账单暴涨 | `QUANT_LEXICAL_BLINDSPOT_OR_VOCODER_CLIFF`<br>`QUADRATIC_PREFIX_CACHE_MISS_BILL_SHOCK` | 跑红线审计与 `cached_tokens` 核账；声码器末层保 FP16；冻结前缀 |

### 4.2 四项进阶扩展挑战

1. **双系统升级**：升级实战一为 `Gander`（`arXiv:2609.08977`）式 1 s 小脑 + `faster-whisper` + 三原语 MCP（`context_fetch`/`memory_search`/`share`）。
2. **音频偏好对齐**：按 [HB-03](03_training_sft_and_rl_recipes.md) 用 `verl-omni`/`ms-swift` 对实战二权重跑 `DAPO`/`DiffRO`/`DuplexPO`，验证难度过滤与韵律奖励。
3. **音视频口型同步**：接摄像头与数字人（第 19 章），按所用基座对齐物理时钟：Qwen2.5-Omni 用 `round(t_ms / 40)`，Qwen3-Omni 用 `round(t_ms / 80)` 交错 `[24,20,20]`；参照虚拟人漂移分析 [`fig164`](../../../../figures/fig164_ch18_avatar_drift_and_paradigms.png)，按音频超前为正 $\Delta_{\mathrm{AV}} = t_{\mathrm{vid}} - t_{\mathrm{aud}}$ 守住 ITU-R BT.1359 广播窗 `[-125, +45] ms` 与 EBU R37 紧口型窗 `[-60, +40] ms`。
4. **反伪造与水印压测**：嵌入 `WavMark`/`SilentCipher`（MIT），经 24 kbps Opus 重编码测 BER，上行串联 `AASIST` 反伪造门禁。

### 4.3 综合实战反思自检与毕业验收量表

完成至少 Stage A–B（或进阶至 Stage C–D）后，按下方六维量化量表逐项自检毕业产物：

| 评估维度 | 不通过（Red / Block） | 达标（Tier-0/1 Pass） | 生产就绪（Production-Ready） | 核验产物 |
| :--- | :--- | :--- | :--- | :--- |
| **1. 全双工轮次交接与打断回滚** | 缺失 `item_id` 绑定或旧 MCP 仍可插播；`audio_end_ms` 失同步 | `dry_run_passed=true`、`stale_mcp_result.status="superseded"` | 真实通话 `v2v_ms p95 <= 400 ms`、打断停播 `p95 <= 250 ms`、回馈误停 `< 5%` | `tier0_ws1_dry_run.py` 与双声道审计 JSON |
| **2. 客户端声学与回声消除取证** | 缺 `pre_aec_echo` 却报合格，或 `erle_db < 20 dB` 仍放行 | 合成双声道 `erle_db = 21.58` 且注入残余 `0.030` 时判否 | 实机浏览器/iOS/蓝牙 HFP 三路复测 `ERLE >= 20 dB` 且留存设备清单 | `stereo_forensics.py` 报告与双声道 WAV |
| **3. 数据清洗、声学去重与四层许可** | 削波计数缺失、混入 `CC-BY-NC-4.0` 或仅靠 LSH 裸键判重 | `curation_stats.kept=2`、四层台账全核且披露 `missed=[1]` | 真实 500 条清单逐条核实有效期/撤回状态并完成 SBOM 审计 | `curated_bilingual.jsonl` 与许可台账 |
| **4. 多阶段微调与防遗忘回放** | Stage 2 误加载原始基座，或纯文本退化 `> 1.5 pp` | `base_mer=0.2105` 降至 `0.0` 且 `text_drop_pp=0.8` | 独立留出集双语 `MER <= 8.0%`、改善 `>= 1 pp` 且文本退化 `<= 1.5 pp` | `qwen25_omni_bilingual_lora.yaml` 与留存报告 |
| **5. 四红线与异构量化伪影防线** | `vocoder_tail_dtype="INT4"` 或 `ser_drop_pp > 2.0` 仍批准 | 拦截 `blocked_candidate` 并区分附录 B `1.5 pp` 严线 | `RTF_hop < 0.70`、`TTFA p95 <= 400 ms`、`SI-SDR` 跌落 `<= 1.5 dB`、水印存活 | `audit_four_red_lines.py` 与 Prometheus 抓取 |
| **6. 认识论边界与未测项诚实披露** | 把合成测试结果宣称为“真人通话/实机硬件已通过” | `hardware_playback` 等三项均保留 `"unverified"` | 四类记录（合成/回放/真人/辅助技术）分离归档并注明删除责任人与期限 | 复跑签收单与实验日志 |

在提交毕业复盘前，建议用自己的实测输出书面回答以下 4 个反思问题（每题 2～3 句）：

1. **近似检索与污染漏检（回锚 `Ch 11`）**：为什么 `recall_probe` 中精确 Jaccard 同为 `6/8` 的两个探针会出现 `missed: [1]`？在真实评测集防污染流水线中，为何必须保留精确集合复核并单独报告各留出集的漏检数？
2. **字符比例截断与混说漂移（回锚 `Ch 10` / `Ch 15`）**：`PhantomRollbackController` 用 `len(text) * (played_ms / total_ms)` 估算已播文本，在哪些中英混说或语速突变的 TTS 场景会严重漂移？换成词级时间戳后还需要绑定哪些标识？
3. **Talker 分片与 `ENABLE_AUDIO_OUTPUT=0`（回锚 `Ch 3` / `Ch 13` / `Ch 14`）**：为什么单卡/ZeRO-3 微调必须设置 `ENABLE_AUDIO_OUTPUT=0`，而这一开关又为什么会导致 §3.4 的 `vllm serve --omni` 缺失语音输出能力？发布前应如何二选一闭环？
4. **合成门禁与认识论边界（回锚 `Ch 22`）**：当 `audit_samples` 返回 `simulation.passed = true` 时，哪三项现实维度仍然严格处于 `"unverified"`？如果只看 `approved = true` 而不看 `workshop_plus_appendix_ser`，会漏掉哪一条更严格的发布约束？

---

## 延伸与关联导航

- 训练与 RL 源码见 [HB-03](03_training_sft_and_rl_recipes.md)；Serving、端侧与 AEC 修复见 [HB-04](04_serving_edge_and_voice_agents.md)；338 道零 GPU 练习、18 段真实音频母源 / 112 段对照 WAV 与 14 枚离线交互工具（Lab 1～6 + 8 枚微模拟器）见 [HB-05](05_exercises_audio_and_labs.md)；榜单与 268 仓四层许可总账（`L01`–`L29`）见 [HB-06](06_benchmarks_errata_and_licenses.md) 及 [HB-00](README.md)。
- 对应正文：[`10_voice-agent-engineering.md`](../../../../chapters/10_voice-agent-engineering.md)、[`11_data-engineering-and-multimodal-pretraining.md`](../../../../chapters/11_data-engineering-and-multimodal-pretraining.md)、[`12_multimodal-sft-and-preference.md`](../../../../chapters/12_multimodal-sft-and-preference.md)、[`14_streaming-serving-edge.md`](../../../../chapters/14_streaming-serving-edge.md)、[`15_evaluation-benchmarks-selection.md`](../../../../chapters/15_evaluation-benchmarks-selection.md)、[`22_appendix-guide.md`](../../../../chapters/22_appendix-guide.md)；双工回放与复跑记录见 [`docs/replay-duplex.md`](../../../../docs/replay-duplex.md)。
- 核心验收原理图：VAD 施密特滞回边界 [`fig159`](../../../../figures/fig159_ch11_vad_schmitt_empty_feasible.png)、多流 SFT 掩码与防遗忘 [`fig166`](../../../../figures/fig166_concept_multistream_sft_mask_antiforget.png)、生成式降噪伪影边界 [`fig162`](../../../../figures/fig162_ch15_gen_se_hallucination_urgent.png)。
