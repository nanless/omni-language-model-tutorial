# 手册 07 · 端到端全双工 Voice Agent 与全模态微调实战（HB-07）

🌐 **简体中文** ｜ [English](../research_en/07_capstone_voice_agent_and_omni_sft.md)

> **手册定位**：本手册串联全书 25 章（`Ch 00–21` 含 `Ch 10a`），以两套可运行生产工坊打通实时语音交互与全模态微调闭环：实战一构建亚 400 ms WebRTC Voice Agent 与非阻塞 Remote MCP；实战二完成 500 条双语清洗去重、`ms-swift` LoRA 微调、四条红线审计与云边量化部署。
>
> **环境与证据**：命令均在独立 `uv` 环境中运行，不改根目录零 GPU `.venv`。徽章按 [`README.md`](README.md) 标注 **`[A-一手源码核验]`**、**`[B-官方文档与论文]`**、**`[C-隔离环境复现配方]`**；许可同步 [`SOURCES.lock.json`](../SOURCES.lock.json)。

---

## 1. 总览、全书串联地图与验收门禁

本手册将前六篇手册的独立模块装配为上线系统，并把每一步操作回锚到正文原理与四条红线。

### 1.1 两套工坊与全书 25 章映射

| 实战环节 | 串联章节与手册 | 验证核心原理 |
| :--- | :--- | :--- |
| **实战一 · 2.1–2.2** WebRTC + VAD/EOT + MCP | `Ch 00–02`、`Ch 05–06`、`Ch 09–10`、[HB-04](04_serving_edge_and_voice_agents.md) | 20 ms Opus/UDP 防队头阻塞；Smart-Turn 语义 EOT；非阻塞 MCP 心跳 |
| **实战一 · 2.3–2.4** 回滚、AEC3 与取证 | `Ch 09–10`、`Ch 13`、`Ch 16–17`、`Ch 20` | `conversation.item.truncate` 同步已播毫秒；ERLE 查回声；防 $O(K^2)$ 账单 |
| **实战二 · 3.1** 清洗、MinHash 与许可 | `Ch 02`、`Ch 05`、`Ch 10a`、`Ch 13`、[HB-06](06_benchmarks_errata_and_licenses.md) | DNSMOS/SNR 拐点；声学 MinHash 防污；四层许可零 `NC`/`GPL-3.0` |
| **实战二 · 3.2** `ms-swift` LoRA 回放 | `Ch 03–04`、`Ch 10a`、`Ch 11`、[HB-03](03_training_sft_and_rl_recipes.md) | `ρ_txt ≈ 0.50` 帕累托膝点抑语音税；ZeRO-3 设 `ENABLE_AUDIO_OUTPUT=0` |
| **实战二 · 3.3–3.4** 红线与云边部署 | `Ch 07–08`、`Ch 12–13`、`Ch 16`、`Ch 18 §18.1`、`Ch 19–21` | 词义盲点 SER 探针；声调 $f_0$ 与擦音；帧移 $\mathrm{RTF}_{\mathrm{hop}}$；FP8 与端侧 |

### 1.2 三档硬件分级与四条红线门禁

| 硬件档位 | 典型配置 | 实战一范围 | 实战二范围 |
| :--- | :--- | :--- | :--- |
| **Tier 0 · CPU 干跑** | 笔记本 CPU（16 GiB RAM） | WebRTC + Silero + Smart-Turn ONNX + MCP + 双声道 QA（云端 API） | 500 条清洗、MinHash、四层许可审计、`sherpa-onnx`/`llama.cpp` 端侧推理 |
| **Tier 1 · 单卡 24 GiB** | 1×RTX 4090 / L4 / A10G | 本地 ASR/TTS 节点 + 实战一闭环 | `Qwen2.5-Omni-7B` LoRA（`r=16`, BF16）或 `Qwen3-ASR-1.7B` 单卡微调与 FP8 |
| **Tier 2 · 多卡集群** | 2×48 GiB L40S / 2×80 GiB H100 | 多路压测与双脑解耦部署 | `Qwen2.5-Omni-7B` / `Fun-Audio-Chat-8B` ZeRO-2/3 + 解耦 `vLLM-Omni`/`SGLang-Omni` |

上线阻断门禁（任一未过即回滚）：

- **实战一**：双声道 V2V `p50 <= 320 ms`、`p95 <= 400 ms`、`p99 <= 550 ms`，打断停播 `<= 250 ms`，回馈误打断 `< 5%`，$\mathrm{ERLE} \ge 20\ \mathrm{dB}$，前缀缓存命中 `>= 80%`。
- **实战二**：四红线 + 第五合规门禁全通——红线 1 配对盲听 CMOS 下界 `>= -0.05`；红线 2 锁定归一化双语 `MER <= 8.0%`、纯文本退化 `<= 1.5 pp`、四声 $f_0 < 50\ \mathrm{cents}$ 且 `SIM-o >= 0.75`；红线 3 帧移 $\mathrm{RTF}_{\mathrm{hop}} < 0.70$ 且 `TTFA p95 <= 400 ms`；红线 4 量化后 SER 降幅 `<= 2.0 pp`、SI-SDR 跌落 `<= 1.5 dB` 且声码器末层保 FP16/FP32；第五门禁零 `NC`/`GPL-3.0` 且重编码水印存活。

---

## 2. 实战一：亚 400 ms 全双工 WebRTC Voice Agent 与 MCP 工具调用

本工坊采用 100% 商用宽松栈：`Pipecat`（BSD-2-Clause）+ `Silero VAD v5`（MIT）+ `Smart-Turn v3`（BSD-2-Clause，8 MB ONNX）+ `mcp`（MIT）。若团队已用 LiveKit SFU/SIP，可按 [HB-04](04_serving_edge_and_voice_agents.md) §7.1 切至 `livekit-agents`（注意 `livekit/turn-detector` 仅限 LiveKit 生态内使用）。

### 2.1 隔离环境搭建与版本锁定（`[C-隔离环境复现配方]`）

```bash
mkdir -p ~/omni-capstone/ws1 && cd ~/omni-capstone/ws1
uv venv --python 3.11 .venv && source .venv/bin/activate
uv pip install "pipecat-ai[daily,silero,local-smart-turn-v3,deepgram,openai,cartesia]==0.0.68" \
  "mcp==1.9.4" "onnxruntime==1.21.1" "numpy==2.2.4" "soundfile==0.13.1" \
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

### 2.2 全双工管线与非阻塞 Remote MCP 工具调用（`[C-隔离环境复现配方]`）

外部查单 API 常耗时 1～4 秒。下方 `voice_agent_mcp.py` 串联 WebRTC、`Silero VAD v5`、`Smart-Turn v3` 与异步 Remote MCP：工具超过 `350 ms` 自动播报简短安抚，每 `3.0 s` 输出心跳；用户改口时由借鉴 `Gander`（`arXiv:2609.08977`）的 `GenerationFence` 丢弃旧回调；静态前缀冻结以保缓存命中。

```python
"""Workshop 1: Sub-400 ms WebRTC Voice Agent with non-blocking Remote MCP."""
from __future__ import annotations

import asyncio
import os
from dataclasses import dataclass
from typing import Any

from dotenv import load_dotenv
from mcp import ClientSession
from mcp.client.streamable_http import streamablehttp_client
from pipecat.audio.turn.smart_turn.local_smart_turn_v3 import LocalSmartTurnAnalyzerV3
from pipecat.audio.vad.silero import SileroVADAnalyzer
from pipecat.audio.vad.vad_analyzer import VADParams
from pipecat.frames.frames import Frame, StartInterruptionFrame, TTSSpeakFrame
from pipecat.pipeline.pipeline import Pipeline
from pipecat.pipeline.runner import PipelineRunner
from pipecat.pipeline.task import PipelineParams, PipelineTask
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
    gen: int = 0

    def bump(self) -> int:
        self.gen += 1
        return self.gen


class NonBlockingMCPBridge:
    def __init__(self, url: str, fence: GenerationFence) -> None:
        self.url, self.fence, self.task = url, fence, None

    def on_user_barge_in(self, played_ms: int | None = None) -> int:
        # Advance fence on verified barge-in (paired with client conversation.item.truncate
        # rollback at played_ms) so any in-flight or late Remote MCP reply is dropped.
        return self.fence.bump()

    async def _invoke(self, name: str, args: dict[str, Any]) -> str:
        async with streamablehttp_client(self.url) as (rs, ws, _):
            async with ClientSession(rs, ws) as s:
                await s.initialize()
                res = await s.call_tool(name, arguments=args)
                return " ".join(getattr(c, "text", str(c)) for c in res.content).strip()

    async def _heartbeat(self, fut: asyncio.Task[str], g: int) -> None:
        for wait_s, msg in ((0.35, "Checking now."), (3.0, "Still fetching.")):
            await asyncio.sleep(wait_s)
            if not fut.done() and g == self.fence.gen and self.task:
                await self.task.queue_frame(TTSSpeakFrame(msg))

    async def handle_tool(self, params: FunctionCallParams) -> None:
        g = self.fence.gen
        fut = asyncio.create_task(self._invoke(params.function_name, dict(params.arguments)))
        hb = asyncio.create_task(self._heartbeat(fut, g))
        try:
            data = await asyncio.wait_for(fut, timeout=8.0)
        except asyncio.TimeoutError:
            data = "Tool timed out; ask user to retry."
        finally:
            hb.cancel()
        ok = g == self.fence.gen
        await params.result_callback({"status": "ok" if ok else "superseded", "data": data if ok else ""})


class BargeInFenceProcessor(FrameProcessor):
    def __init__(self, bridge: NonBlockingMCPBridge) -> None:
        super().__init__()
        self.bridge = bridge

    async def process_frame(self, frame: Frame, direction: FrameDirection) -> None:
        await super().process_frame(frame, direction)
        if isinstance(frame, StartInterruptionFrame):
            self.bridge.on_user_barge_in()
        await self.push_frame(frame, direction)


async def main() -> None:
    load_dotenv(override=True)
    bridge = NonBlockingMCPBridge(os.environ["MCP_SERVER_URL"], GenerationFence())
    tp = DailyTransport(
        os.environ["DAILY_ROOM_URL"], os.environ["DAILY_TOKEN"], "CapstoneAgent",
        DailyParams(
            audio_in_enabled=True,
            audio_out_enabled=True,
            vad_analyzer=SileroVADAnalyzer(params=VADParams(stop_secs=0.2)),
        ),
    )
    # Swap STT + LLM + TTS with OpenAIRealtimeBetaLLMService for Native S2S.
    llm = OpenAILLMService(api_key=os.environ["OPENAI_API_KEY"], model="gpt-4o-mini")
    llm.register_function("lookup_order_status", bridge.handle_tool)
    strat = UserTurnStrategies(stop=[TurnAnalyzerUserTurnStopStrategy(LocalSmartTurnAnalyzerV3())])
    agg = LLMContextAggregatorPair(
        LLMContext(messages=[{"role": "system", "content": STATIC_PROMPT}]),
        user_params=LLMUserAggregatorParams(strategies=strat),
    )
    pipe = Pipeline([
        tp.input(),
        DeepgramSTTService(api_key=os.environ["DEEPGRAM_API_KEY"]),
        agg.user(),
        BargeInFenceProcessor(bridge),
        llm,
        CartesiaTTSService(
            api_key=os.environ["CARTESIA_API_KEY"],
            voice_id="79a125e8-cd45-4c13-8a67-188112f4dd22",
        ),
        tp.output(),
        agg.assistant(),
    ])
    task = PipelineTask(pipe, PipelineParams(allow_interruptions=True, enable_metrics=True))
    bridge.task = task
    await PipelineRunner().run(task)


if __name__ == "__main__":
    asyncio.run(main())
```

### 2.3 幻影上下文回滚与客户端 AEC / 打断闭环（`[B-官方文档与论文]` / `[C-隔离环境复现配方]`）

流式 TTS 以 $\mathrm{RTF}_{\mathrm{tts}} = 0.15$ 超前合成时，0.90 s 处打断会留下 $\rho_{\mathrm{phantom}} = 85\%$ 未播幻影文本（第 10 章 §10.3.2、`E20-09`）。下方控制器按客户端已播毫秒 `played_ms` 发出 `conversation.item.truncate`、裁剪本地历史并递增代际号拦截旧 MCP 回调。

```python
"""Workshop 1: Client-playback-synced Phantom Context Rollback."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass
class PhantomRollbackController:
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
        ms = max(0, min(played_ms, self.active["ms"]))
        self.active["cut"] = True
        keep = int(round(len(self.active["text"]) * (ms / float(self.active["ms"]))))
        spoken = self.active["text"][:keep].rstrip()
        if keep < len(self.active["text"]):
            spoken = f"{spoken} [interrupted at {ms} ms]".strip()
        for msg in reversed(self.history):
            if msg.get("item_id") == self.active["id"]:
                msg["content"] = spoken
                break
        return {"type": "conversation.item.truncate", "item_id": self.active["id"],
                "content_index": 0, "audio_end_ms": ms}
```

客户端封堵三类回声陷阱（JS 源码见 [HB-04](04_serving_edge_and_voice_agents.md) §7.2）：**Chromium Bug 687574** 经 `MediaStreamAudioDestinationNode` 接隐藏且 `muted=false` 的 `<audio>` 恢复 AEC3 参考；**iOS** 设 `.playAndRecord` + `.voiceChat` + `.defaultToSpeaker` 并前 1.5 s 渐强；**蓝牙 HFP** 切 8 kHz CVSD 时重标定 VAD 底噪并切窄带 ASR。

### 2.4 双声道取证、四层 QA 与前缀缓存核账（`[C-隔离环境复现配方]`）

边缘录制双声道音频（`Ch0=用户上行`，`Ch1=智能体下行`），运行下方纯 NumPy 脚本（Tier 0 CPU 可跑）同步核验真实 V2V `p50/p95/p99`、打断停播、回馈误打断率、已知远端单讲标定窗 `solo_windows_ms` 内的 `ERLE`（避免用受回声污染的 `~u_on` 漏报强回声失效）及前缀缓存命中成本。

```python
"""Workshop 1: Dual-channel stereo forensics & prefix-cache cost auditor."""
from __future__ import annotations

import numpy as np
import soundfile as sf


def _rms_db(x: np.ndarray, hop: int) -> np.ndarray:
    frames = x[: (len(x) // hop) * hop].reshape(-1, hop)
    return 20.0 * np.log10(np.sqrt(np.mean(frames * frames, axis=1) + 1e-12))


def _segments(mask: np.ndarray, hop_ms: float) -> list[tuple[float, float]]:
    out, start = [], None
    for i, on in enumerate(mask):
        if on and start is None:
            start = i
        elif not on and start is not None:
            out.append((start * hop_ms, i * hop_ms))
            start = None
    return out + ([(start * hop_ms, len(mask) * hop_ms)] if start is not None else [])


def _window_mask(
    n_frames: int, hop_ms: float, windows_ms: list[tuple[float, float]]
) -> np.ndarray:
    t_ms = (np.arange(n_frames) + 0.5) * hop_ms
    mask = np.zeros(n_frames, dtype=bool)
    for start_ms, end_ms in windows_ms:
        mask |= (t_ms >= start_ms) & (t_ms < end_ms)
    return mask


def audit_stereo_call(
    wav_path: str,
    usage: list[dict[str, int]],
    minutes: float,
    solo_windows_ms: list[tuple[float, float]] | None = None,
    p_in: float = 32.0,
    p_cache: float = 0.40,
    p_out: float = 64.0,
) -> dict[str, object]:
    wav, sr = sf.read(wav_path, always_2d=True)
    hop_ms, hop = 20.0, int(sr * 0.02)
    u_db, a_db = _rms_db(wav[:, 0], hop), _rms_db(wav[:, 1], hop)
    u_on, a_on = u_db > -38.0, a_db > -38.0
    u_segs, a_segs = _segments(u_on, hop_ms), _segments(a_on, hop_ms)

    v2v = [min(d) for _, ue in u_segs if (d := [a0 - ue for a0, _ in a_segs if 0 <= a0 - ue <= 2500])]
    stops, bc_n, bc_err = [], 0, 0
    for us, ue in u_segs:
        ov = [a1 for a0, a1 in a_segs if a0 < us < a1]
        if ov and 150.0 <= ue - us <= 300.0:
            bc_n += 1
            bc_err += int((ov[0] - us) < 400.0)
        elif ov and ue - us >= 400.0:
            stops.append(max(0.0, ov[0] - us))

    # Measure single-talk ERLE strictly on known far-end-only / quiet-user windows
    # rather than gating on echo-contaminated ~u_on (which hides loud-echo AEC failure).
    solo = a_on & _window_mask(len(a_db), hop_ms, solo_windows_ms) if solo_windows_ms else a_on
    erle = float(10.0 * np.log10((np.mean(10.0 ** (a_db[solo] / 10.0)) + 1e-12) /
                                 (np.mean(10.0 ** (u_db[solo] / 10.0)) + 1e-12))) if np.any(solo) else 0.0
    pt, ct, ot = (sum(t.get(k, 0) for t in usage) for k in ("prompt_tokens", "cached_tokens", "output_tokens"))
    hit = ct / max(1, pt)
    cpm = ((max(0, pt - ct) * p_in + ct * p_cache + ot * p_out) / 1e6) / max(0.01, minutes)
    p50, p95, p99 = (float(np.percentile(v2v or [9999.0], q)) for q in (50, 95, 99))
    stop_p95, fir = float(np.percentile(stops or [0.0], 95)), bc_err / max(1, bc_n)
    return {
        "v2v_ms": {"p50": round(p50, 1), "p95": round(p95, 1), "p99": round(p99, 1)},
        "barge_stop_p95_ms": round(stop_p95, 1), "backchannel_fir": round(fir, 4),
        "erle_db": round(erle, 2), "cache_hit_ratio": round(hit, 4), "cost_per_min_usd": round(cpm, 4),
        "passed": p95 <= 400.0 and stop_p95 <= 250.0 and fir < 0.05 and erle >= 20.0 and hit >= 0.80,
    }
```

将脚本接入四层 QA：Tier 1 每次 PR（`< 30 s`）单测回滚与围栏；Tier 2 每夜用 WAV + 本地 Kokoro/Moonshine 跑 `pytest-timeout`；Tier 3 发版前注 `tc netem` 2%～5% 丢包分测回馈词与真打断；Tier 4 线上对齐双声道、OTel 与 `cached_tokens`。

---

## 3. 实战二：双语数据清洗、全模态 LoRA 微调与量化部署

本工坊示范从 500 条中英双语录音出发，用 100% 商用合规栈完成清洗去重、`ms-swift` LoRA 微调、四条红线审计与云边量化部署。

### 3.1 500 条双语清洗、声学 MinHash 去重与四层许可门禁（`[C-隔离环境复现配方]`）

参照 `Ch 10a`（`10a_data-engineering-and-multimodal-pretraining.md`）与第 11 章 `E11-04`/`E11-05`，入库执行五道过滤：

- **切片**：统一 16/24 kHz WAV，以 `silero-vad`（MIT）配 `pyannote/speaker-diarization-3.1`（MIT）或 `Streaming Sortformer v2`（CC-BY-4.0，`arXiv:2507.18446`）切 3～30 s 单人段。
- **对齐**：用 `Qwen3-ASR-1.7B`（Apache-2.0，`arXiv:2601.21337`）或 `faster-whisper`（MIT）转写并滤掉复读。
- **质量**：卡死 `DNSMOS OVRL >= 3.0`、`SNR >= 15 dB` 与削波 `< 0.1%`。
- **去重防污**：对 4-gram 声学 token 做 $b=16, r=8$（128 哈希）MinHash LSH 去重（$s^* \approx 0.71$），阻断 `LibriSpeech`/`AISHELL`/`Seed-TTS-Eval`/`MMAU`/`VoiceBench` 泄漏。
- **四层许可**：隔离商用 **`Emilia-YODAS`**（CC-BY-4.0，`arXiv:2501.15907`）与非商用 `Emilia`/`WenetSpeech`/`Qwen2.5-Omni-3B`，封禁 **`GPL-3.0`**（如 `Seed-VC`，`arXiv:2411.09943`）。

```python
"""Workshop 2: Acoustic MinHash dedup, eval-leak block & 4-layer license gate."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import re
from typing import Any

import numpy as np

# Match strong-copyleft (GPL/AGPL) and non-commercial tokens on SPDX boundaries
# so weak-copyleft LGPL-3.0 is never falsely blocked.
BANNED_LICENSE_RE = re.compile(
    r"(?<![A-Z0-9-])(?:A?GPL(?:V?|-)(?:2(?:\.0)?|3(?:\.0)?)|CC-BY-NC(?:-[A-Z0-9.]+)*|CPML-NC|NON-?COMMERCIAL)(?![A-Z0-9])"
)


def minhash_sig(tokens: list[int], num_perm: int = 128, ngram: int = 4) -> np.ndarray:
    shingles = {tuple(tokens[i : i + ngram]) for i in range(max(1, len(tokens) - ngram + 1))}
    sig = np.full(num_perm, np.iinfo(np.uint64).max, dtype=np.uint64)
    for sh in shingles:
        h0 = int.from_bytes(hashlib.blake2b(",".join(map(str, sh)).encode(), digest_size=8).digest(), "little")
        for i in range(num_perm):
            v = np.uint64((h0 * (6364136223846793005 + 2 * i) + 1442695040888963407) & ((1 << 64) - 1))
            if v < sig[i]:
                sig[i] = v
    return sig


def lsh_keys(sig: np.ndarray, bands: int = 16, rows: int = 8) -> list[tuple[int, bytes]]:
    return [(b, sig[b * rows : (b + 1) * rows].tobytes()) for b in range(bands)]


def license_violations(layers: dict[str, str]) -> list[str]:
    bad: list[str] = []
    for k in ("code", "weights", "upstream_data", "embedded_deps"):
        v = layers.get(k, "UNKNOWN").upper().strip()
        if not v or v == "UNKNOWN" or BANNED_LICENSE_RE.search(v):
            bad.append(f"{k}={v or 'UNKNOWN'}")
    return bad


def curate_manifest(
    records: list[dict[str, Any]], eval_bands: set[tuple[int, bytes]], out_jsonl: Path, limit: int = 500
) -> dict[str, int]:
    seen: set[tuple[int, bytes]] = set()
    lines, st = [], {"kept": 0, "quality": 0, "license": 0, "eval_leak": 0, "dup": 0}
    for r in records:
        if len(lines) >= limit:
            break
        if not (3.0 <= r["duration_s"] <= 30.0 and r["dnsmos_ovrl"] >= 3.0 and r["snr_db"] >= 15.0):
            st["quality"] += 1
            continue
        if license_violations(r["license_layers"]):
            st["license"] += 1
            continue
        keys = lsh_keys(minhash_sig(r["acoustic_tokens"]))
        if any(k in eval_bands for k in keys):
            st["eval_leak"] += 1
            continue
        if any(k in seen for k in keys):
            st["dup"] += 1
            continue
        seen.update(keys)
        lines.append(json.dumps({
            "messages": [{"role": "user", "content": "<audio>Transcribe and summarize intent."},
                         {"role": "assistant", "content": r["transcript"]}],
            "audios": [r["wav_path"]], "meta": {"clip_id": r["clip_id"], "lang": r["lang"]},
        }, ensure_ascii=False))
        st["kept"] += 1
    out_jsonl.parent.mkdir(parents=True, exist_ok=True)
    out_jsonl.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
    return st
```

### 3.2 `ms-swift` 多阶段 LoRA SFT 与文本回放防遗忘（`[A-一手源码核验]` / `[C-隔离环境复现配方]`）

纯音频微调（$\rho_{\mathrm{txt}}=0$）会诱发 `E11-02` 语音税滑坡。依据 `Ch 10a`/`Ch 11` 的 `ρ_txt` 帕累托膝点（0.45～0.55），将 500 条音频与 500 条商用文本指令按 `1:1`（$\rho_{\mathrm{txt}}=0.50$）混合，在 Apache-2.0 的 **`Qwen/Qwen2.5-Omni-7B`**（`arXiv:2503.20215`）上分两阶段微调：Stage 1 先 warmup 音频投影器并输出至 `output/stage1_aligner`，Stage 2 直接加载该 checkpoint 进行联合 LoRA 微调。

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

用下方验证脚本核对双语 MER 提升与纯文本留存（要求文本退化 `<= 1.5 pp`）：

```python
"""Workshop 2: Post-SFT bilingual MER & text-replay retention validator."""
from __future__ import annotations

import re


def corpus_mer(pairs: list[tuple[str, str]]) -> float:
    edits = ref_n = 0
    for rs, hs in pairs:
        r = re.findall(r"[\u4e00-\u9fff]|[a-z0-9]+", rs.lower())
        h = re.findall(r"[\u4e00-\u9fff]|[a-z0-9]+", hs.lower())
        dp = list(range(len(h) + 1))
        for i, rt in enumerate(r, 1):
            prev, dp[0] = dp[0], i
            for j, ht in enumerate(h, 1):
                cur, dp[j] = dp[j], min(dp[j] + 1, dp[j - 1] + 1, prev + int(rt != ht))
                prev = cur
        edits += dp[-1]
        ref_n += len(r)
    return edits / max(1, ref_n)


def sft_passed(base_mer: float, sft_mer: float, base_txt: float, sft_txt: float) -> bool:
    return (sft_mer <= base_mer - 0.01) and ((base_txt - sft_txt) <= 0.015)
```

### 3.3 上线前“四条评测红线”与第五合规门禁自动化审计（`[B-官方文档与论文]` / `[C-隔离环境复现配方]`）

合并与量化后的 checkpoint 须严格按全书 `AGENTS.md §3`、第 13 章 `§13.1` 与第 20 章 `§20.4.3` 的统一顺序通过四条音频评测红线及独立的第五合规门禁；生产 CI 将第 20 章教学底线 `CMOS >= -0.10` / `SIM-o >= 0.70` 进一步收紧至 `-0.05` / `0.75`：

| 门禁编号（对齐全书四红线） | 核心验收指标 | 生产 CI 放行阈值 |
| :--- | :--- | :--- |
| **红线 1 · 配对盲听 CMOS** (`rl1_blind_cmos`) | 禁止跨面板拼凑绝对 MOS；同面板盲听配对 CMOS 95% 下界 | `same_panel_blind == True` 且 `cmos_ci_low >= -0.05` |
| **红线 2 · 代理/ASR/MER/声调与 `SIM-o`** (`rl2_proxy_mer_sim_o`) | 锁定双边归一化器测双语 MER、四声 $f_0$、原始 `SIM-o`（非 `SIM-r`）与裁判翻转率 | `mer_pct <= 8.0`、$f_0 < 50\ \mathrm{cents}$、`sim_o >= 0.75`、`judge_flip <= 0.15` |
| **红线 3 · 帧移流式实时率与尾延迟** (`rl3_streaming_rtf`) | 严格区分因果/流式，按新增帧移归一化 $\mathrm{RTF}_{\mathrm{hop}}$ 与边缘 $p95$ TTFA | $\mathrm{RTF}_{\mathrm{hop}} < 0.70$ 且 `ttfa_p95_ms <= 400.0` |
| **红线 4 · 量化与伪影探针** (`rl4_artifact_probes`) | 对照词义盲点（`2609.26823`）与 `T-Mimi`（`2601.20094`）核查声码器/LM INT4/INT8 量化 SI-SDR、SER 与擦音 | `ser_drop <= 2.0 pp`、`si_sdr_drop <= 1.5 dB`、擦音 `>= 90%`、末层 FP16/FP32 |
| **第五门禁 · 四层许可与水印存活** (`gate5_compliance`) | 四层传递许可 SBOM 审计（零 `NC`/`GPL-3.0`）+ 内生 MIT 水印（`WavMark`/`SilentCipher`）重编码存活 | `sbom_violations == []` 且重编码后水印存活（EU AI Act 第 50 条 / GB 45438-2025） |

```python
"""Workshop 2: Pre-launch Four Red Lines + Gate 5 Compliance CI auditor."""
from __future__ import annotations

from typing import Any


def four_red_lines_audit(m: dict[str, Any]) -> dict[str, object]:
    rtf_hop = float(m["compute_ms"]) / max(1e-6, float(m["hop_ms"]))
    ser_drop_pp = (float(m["fp16_ser"]) - float(m["quant_ser"])) * 100.0
    si_sdr_drop_db = float(m["fp16_si_sdr_db"]) - float(m["quant_si_sdr_db"])
    gates = {
        "rl1_blind_cmos": (
            bool(m["same_panel_blind"]) and float(m["cmos_ci_low"]) >= -0.05
        ),
        "rl2_proxy_mer_sim_o": (
            bool(m["pinned_normalizer"])
            and float(m["mer_pct"]) <= 8.0
            and float(m["tone_f0_cents"]) < 50.0
            and float(m["sim_o"]) >= 0.75
            and float(m["judge_flip"]) <= 0.15
        ),
        "rl3_streaming_rtf": (
            rtf_hop < 0.70 and float(m["ttfa_p95_ms"]) <= 400.0
        ),
        "rl4_artifact_probes": (
            ser_drop_pp <= 2.0
            and si_sdr_drop_db <= 1.5
            and float(m["fricative_keep"]) >= 0.90
            and str(m["vocoder_tail_dtype"]).upper() in {"FP16", "FP32"}
        ),
        "gate5_compliance": (
            (not m["sbom_violations"]) and bool(m["watermark_survived"])
        ),
    }
    return {
        "rtf_hop": round(rtf_hop, 4),
        "ser_drop_pp": round(ser_drop_pp, 2),
        "si_sdr_drop_db": round(si_sdr_drop_db, 2),
        "gates": gates,
        "approved": all(gates.values()),
    }
```

### 3.4 生产量化部署：云端 FP8 服务与端侧回退（`[C-隔离环境复现配方]`）

通过审计后，云端仅对 Thinker 线性层启用 FP8（音频塔与声码器末层保 BF16/FP16），并配端侧回退应对公网抖动：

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

---

## 4. 故障排查手册与进阶扩展挑战

### 4.1 实战高频故障 → 附录 B 六级排障层映射

下表将零基排障层 `L0–L5` 一一映射至附录 B（`20_appendix-guide.md` §20.3.2）`Layer 1–6` 故障码，严格按“上游物理优先”归因：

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
3. **音视频口型同步**：接摄像头与数字人（第 17 章），用 `round(t_ms / 40)` 对齐 TMRoPE，守住 ITU-R BT.1359 广播窗 `[-45, +125] ms` 与紧口型窗 `[-40, +60] ms`。
4. **反伪造与水印压测**：嵌入 `WavMark`/`SilentCipher`（MIT），经 24 kbps Opus 重编码测 BER，上行串联 `AASIST` 反伪造门禁。

---

## 延伸与关联导航

- 训练与 RL 源码见 [HB-03](03_training_sft_and_rl_recipes.md)；Serving、端侧与 AEC 修复见 [HB-04](04_serving_edge_and_voice_agents.md)；零 GPU 练习与 Lab 1～6 见 [HB-05](05_exercises_audio_and_labs.md)；榜单与许可总账见 [HB-06](06_benchmarks_errata_and_licenses.md) 及 [HB-00](README.md)。
- 对应正文：`10_voice-agent-engineering.md`、`10a_data-engineering-and-multimodal-pretraining.md`、`11_sft-preference-and-audio-rl.md`、`12_streaming-serving-edge.md`、`13_evaluation-benchmarks-selection.md`、`20_appendix-guide.md`。
