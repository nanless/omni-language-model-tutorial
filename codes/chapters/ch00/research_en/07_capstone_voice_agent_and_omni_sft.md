# Handbook 07: End-to-End Full-Duplex Voice Agent & Omni SFT Capstone (HB-07)

🌐 [简体中文](../research/07_capstone_voice_agent_and_omni_sft.md) ｜ **English**

> **Information Cutoff: 2026-12-25**. Workshop 1 builds a WebRTC Voice Agent with non-blocking Remote MCP and targets a first response under 400 ms. Workshop 2 aims to retain 500 Mandarin and English clips for `ms-swift` LoRA tuning, the Four Red Lines audit, and quantized deployment in the cloud and at the edge.
>
> **Environment & Evidence**: Run commands inside isolated `uv` envs without modifying root zero-GPU `.venv`. Badges follow [`README.md`](README.md) (`[A-Source Verified]`, `[B-Official Docs & Paper]`, `[C-Isolated GPU Recipe]`); licenses align with [`SOURCES.lock.json`](../SOURCES.lock.json) (268 locked repositories) and [HB-06](06_benchmarks_errata_and_licenses.md) (`L01`–`L29`).

---

## 1. Overview, Full-Book Map & Acceptance Gates

This handbook assembles the standalone modules of Handbooks 01–06 into two shippable production loops, anchoring every step to the book's mathematical limits and evaluation gates.

### 1.1 Two-Workshop Map Across All 26 Core Documents

| Capstone Stage | Chapters & Handbooks Linked | Core Principle Verified |
| :--- | :--- | :--- |
| **Workshop 1 · 2.1–2.2** WebRTC + VAD/EOT + MCP | `Ch 0–02`, `Ch 4–05`, `Ch 9–10`, [HB-04](04_serving_edge_and_voice_agents.md) | 20 ms Opus/UDP avoids HoL blocking; Smart-Turn EOT; async MCP heartbeat |
| **Workshop 1 · 2.3–2.4** Rollback, AEC3 & QA | `Ch 9–10`, `Ch 15`, `Ch 16`, `Ch 22` | `conversation.item.truncate` sync; ERLE check; prefix cache vs $O(K^2)$ cost |
| **Workshop 2 · 3.1** Curation, MinHash & License | `Ch 2`, `Ch 4`, `Ch 11`, `Ch 15`, [HB-06](06_benchmarks_errata_and_licenses.md) | DNSMOS/SNR knee; acoustic MinHash leak block; `L01`–`L29` 4-layer zero `NC`/`GPL-3.0` |
| **Workshop 2 · 3.2** `ms-swift` LoRA & Replay | `Ch 3–04`, `Ch 11`, `Ch 12–13`, [HB-03](03_training_sft_and_rl_recipes.md) | `ρ_txt ≈ 0.50` Pareto knee curbs voice tax; `ENABLE_AUDIO_OUTPUT=0` |
| **Workshop 2 · 3.3–3.4** Red Lines & Serving | `Ch 7–08`, `Ch 14–15`, `Ch 16`, `Ch 3 §3.3.4`, `Ch 20–22` | Lexical-blindspot SER; tonal $f_0$ & fricatives; $\mathrm{RTF}_{\mathrm{hop}}$; FP8 & edge |

### 1.2 Hardware Tiers & Hard Release Gates

| Hardware Tier | Typical Spec | Workshop 1 Scope | Workshop 2 Scope |
| :--- | :--- | :--- | :--- |
| **Tier 0 · CPU Dry-Run** | Laptop CPU (16 GiB RAM, zero API keys) | §2.3–§2.5 zero-API-key dry-run loop (rollback + mock async MCP + synthetic stereo QA) | §3.1–§3.3 zero-GPU dry runs for curation, MinHash, MER, Four Red Lines & license audit |
| **Tier 1 · Single 24 GiB** | 1×RTX 4090 / L4 / A10G | Local ASR/TTS + full Workshop 1 loop | `Qwen2.5-Omni-7B` LoRA (`r=16`, BF16) or `Qwen3-ASR-1.7B` SFT & FP8 |
| **Tier 2 · Multi-GPU** | 2×48 GiB L40S / 2×80 GiB H100 | Multi-stream load & dual-brain serving | `Qwen2.5-Omni-7B` / `Fun-Audio-Chat-8B` ZeRO-2/3 + `vLLM-Omni`/`SGLang-Omni` |

If any release gate fails, block the launch. If the version is already deployed, roll it back.

- **Workshop 1**: Edge stereo V2V `p50 <= 320 ms`, `p95 <= 400 ms`, `p99 <= 550 ms`, barge-in stop `<= 250 ms`, backchannel false-interruption `< 5%`, single-talk $\mathrm{ERLE} \ge 20\ \mathrm{dB}$, and prefix-cache hit `>= 80%`.
- **Workshop 2**: All Four Red Lines plus Gate 5 pass—Red Line 1 blind paired CMOS lower CI `>= -0.05`; Red Line 2 pinned-normalizer bilingual `MER <= 8.0%` and a gain of at least 1 pp, text drop `<= 1.5 pp`, Mandarin $f_0 < 50\ \mathrm{cents}$, and `SIM-o >= 0.75`; Red Line 3 hop $\mathrm{RTF}_{\mathrm{hop}} < 0.70$ and `TTFA p95 <= 400 ms`; Red Line 4 quantized SER drop `<= 2.0 pp`, SI-SDR drop `<= 1.5 dB`, and FP16/FP32 vocoder tails; Gate 5 zero `NC`/`GPL-3.0` and watermark survives transcoding.

### 1.3 Beginner Preparation, Prerequisite Micro-Labs & Workspace File Map

If this is your first full-duplex voice agent or omni fine-tuning build, spend 30 minutes in the root `.venv` (zero GPU, zero API keys) on four prerequisite drills and two browser labs before creating the workspace files:

- **Four zero-GPU micro-labs**: Run `ch09` `E11-03` (MinHash LSH recall and dedup threshold), `ch10` `E12-02` (text-replay retention against voice tax), `ch11` `E09-02` (Schmitt VAD hysteresis bounds), and `ch12` `E10-05`; optionally run `generate_ch12_audio --custom-loss-rate 0.15` to hear PLC degradation at 15% packet loss (command index in [HB-05](05_exercises_audio_and_labs.md)).
- **Two interactive browser labs**: Open [Lab 4](../../../../assets/readme/lab/lab04_duplex_latency_bargein.html?lang=en) to sweep `RTF_tts` and barge-in timing for phantom text share, then inspect [Lab 6](../../../../assets/readme/lab/lab06_quantization_vram_spatial.html?lang=en) for `INT4` vocoder-tail cliffs.

To prevent import errors (such as running §2.2 before saving §2.3 and hitting `ModuleNotFoundError`), create your scratch workspace in the exact tree and **save order** below:

```text
~/omni-capstone/
├── ws1/
│   ├── phantom_rollback.py        # [SAVE FIRST] From §2.3; imported by voice_agent_mcp.py
│   ├── stereo_forensics.py        # From §2.4; zero-API-key stereo V2V/ERLE/cache auditor
│   ├── tier0_ws1_dry_run.py       # From §2.5; zero-API-key async MCP heartbeat & 900 ms rollback harness
│   └── voice_agent_mcp.py         # [RUN AFTER §2.3] From §2.2; Tier-1/2 live Pipecat WebRTC pipeline
└── ws2/
    ├── curate_bilingual.py        # From §3.1; quality/clip/MinHash/4-layer license gate
    ├── qwen25_omni_bilingual_lora.yaml  # From §3.2; Stage 2 YAML (loads output/stage1_aligner)
    ├── validate_mer_retention.py  # From §3.2; bilingual CJK+Latin token-level MER & text-drop validator
    └── audit_four_red_lines.py    # From §3.3; Four Red Lines + Gate 5 compliance release gate
```

> **Save & Import Order Note**: Keep §2.3 `phantom_rollback.py` alongside §2.2 `voice_agent_mcp.py` in `ws1/` (or export `PYTHONPATH=~/omni-capstone/ws1`). Tier-0 runs need neither `pipecat-ai` nor cloud API keys—only the root `.venv` executes all six standalone Python checkpoints.

### 1.4 Four-Stage Progression Roadmap & Runnable Checkpoints

| Stage | Hardware & Time | Required Scripts & Inputs | Quantitative PASS Checkpoint | Common Blockers & Back-Links |
| :--- | :--- | :--- | :--- | :--- |
| **Stage A · Tier-0 Zero-Cost Dry-Run Loop** | Laptop CPU, `< 15 min` (root `.venv`) | Run `phantom_rollback.py`, `stereo_forensics.py`, `tier0_ws1_dry_run.py`, `curate_bilingual.py`, `validate_mer_retention.py`, and `audit_four_red_lines.py` | `passed=true`, `dry_run_passed=true`, `curation_stats.kept=2`, `sft_passed=true`, `passing_candidate.approved=true`, `blocked_candidate.approved=false` | Missing `phantom_rollback.py` raises `ModuleNotFoundError`; use root `.venv` if `numpy` is missing |
| **Stage B · Fault Injection & Fail-Closed Drills** | Laptop CPU, `30–45 min` | Inject 4 faults: post-AEC echo `0.008 -> 0.030`, `350 ms` overlap dead-zone probe, `CC-BY-NC-4.0` shard, and `vocoder_tail_dtype="INT4"` | Every auditor fails closed: `erle_db < 20`, `gates.aec=false`, `license=1`, `rl4_artifact_probes=false`, `approved=false` | `300–400 ms` overlap bypasses FIR stats; review §2.4 note and `Ch 9` |
| **Stage C · Loopback Audio & Single-GPU SFT** | Headphones/loopback MCP or 1×24 GiB GPU, `0.5–1.5 days` | `ws1`: start [HB-04](04_serving_edge_and_voice_agents.md) §7.2 order fixture then `voice_agent_mcp.py`; `ws2`: export `ENABLE_AUDIO_OUTPUT=0` and run Stage 1 warmup then Stage 2 LoRA | Fixture returns `eta_minutes=18`; recorded stereo call `erle_db >= 20`; Stage 2 YAML loads `output/stage1_aligner` with text drop `<= 1.5 pp` | ZeRO-3 hang requires `ENABLE_AUDIO_OUTPUT=0` ([HB-03](03_training_sft_and_rl_recipes.md) §2.4); symlink `checkpoint-best` |
| **Stage D · End-to-End Sign-Off & Debrief** | Single-GPU FP8 server + edge recording | Re-assemble Talker/Token2Wav shards (or serve Thinker-only), launch §3.4 `vllm serve`, audit real stereo call logs, archive compliance dossier | `v2v_ms p95 <= 400 ms`, `TTFA p95 <= 400 ms`, `RTF_hop < 0.70`, Four Red Lines + Gate 5 green, untested scopes kept `"unverified"` | Missing Talker breaks `--omni`; watch `SIM-r` vs `SIM-o` and `hardware_playback` claims |

---

## 2. Workshop 1: Sub-400 ms Full-Duplex WebRTC Voice Agent with MCP

> **Workshop 1 Pre-Flight & Expected PASS Output**
>
> - **Tier 0 Zero-Cost Dry Run (Recommended First Step, `< 1 min`)**: No cloud API keys needed—run §2.3 `phantom_rollback.py`, §2.4 stereo forensics, and §2.5 `tier0_ws1_dry_run.py` directly inside the root `.venv`.
> - **Tier 1/2 Live WebRTC Call Pre-Flight**: Install §2.1 dependencies in an isolated `uv` venv, populate `DAILY_*` / `DEEPGRAM_*` / `OPENAI_*` / `CARTESIA_*` in `.env`, **save §2.3 as `ws1/phantom_rollback.py` first** (imported by §2.2), start the local MCP server in Terminal 1 (`http://127.0.0.1:8765/mcp`), then run §2.2 `voice_agent_mcp.py` in Terminal 2.
> - **Expected PASS Outputs (Verified Tier-0 Baselines)**:
>   - §2.3 rollback payload: `generation_id = 1`, `truncate_event.audio_end_ms = 900`, `trimmed_assistant_turn` includes `"[interrupted at 900 ms]"`;
>   - §2.4 stereo forensics: `v2v_ms = {"p50": 250.0, "p95": 259.0, "p99": 259.8}`, `barge_stop_p95_ms = 160.0`, `backchannel_fir = 0.0`, `erle_db = 21.58`, `cache_hit_ratio = 0.88`, `passed = true`;
>   - §2.5 dry-run harness: `fillers_emitted = ["Checking now."]`, `stale_mcp_result.status = "superseded"`, `fresh_mcp_result.status = "ok"`, `dry_run_passed = true`.

This workshop uses a 100% permissive commercial stack: `Pipecat` (BSD-2-Clause), `Silero VAD v5` (MIT), `Smart-Turn v3` (BSD-2-Clause, 8 MB CPU ONNX), and `mcp` (MIT). Teams operating LiveKit SFU/SIP can swap to `livekit-agents` per [HB-04](04_serving_edge_and_voice_agents.md) §7.1, noting that `livekit/turn-detector` weights are restricted to LiveKit Agents.

### 2.1 Isolated Environment Setup & Pinned Versions (`[C-Isolated GPU Recipe]`)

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

### 2.2 Full-Duplex Pipeline, Wired Rollback & Non-Blocking MCP (`[C-Isolated GPU Recipe]`)

External APIs often take 1–4 s. Below, `voice_agent_mcp.py` wires WebRTC, `Silero VAD v5`, `Smart-Turn v3`, §2.3's `PhantomRollbackController`, and async Remote MCP. **Save §2.3 as `phantom_rollback.py` in the same directory before running this file (see §1.3 workspace tree).**

Use HB-04 §7.2's local order fixture. Check the 18-minute mock reply before opening audio. The first filler is due at 350 ms, then every 3 s until completion, timeout or interruption. Never speak a superseded result. Pass it to the accounting callback only. The sink must check the generation again before playback. If you extend this read-only lookup to request approval, follow HB-04 §4.2. After a redirect, supply the task generation saved at dispatch. The playback counter tracks a different event.

The integration sketch requires an adapter. Assign one unique `item_id` when generating each reply. Store it on the assistant context message and the matching whole-reply TTS frame. Supply that same ID and client `played_ms` on the interruption frame. Reject stale `filler_generation` values at playback too. A trusted interruption always invalidates pending tools, even before playback. Missing or ambiguous IDs prevent context edits. Elapsed time is only an estimate. Remote truncation still requires explicit event delivery and acknowledgment. Verify frame routing, SDK compatibility and device behavior on the target system.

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
        "Save the §2.3 code block as phantom_rollback.py alongside voice_agent_mcp.py "
        "(e.g. ws1/phantom_rollback.py) before running §2.2 (see HB-07 §1.3 & §2.3)."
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
    # Defaults to gpt-5-mini to avoid the gpt-4o family retiring 2027-01-14 (override via OPENAI_LLM_MODEL).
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

> **Pipecat Frame-Flow & Timestamp Truncation Adaptation**: In `main()` above, `BargeInFenceProcessor` sits upstream of `llm` so it intercepts `InterruptionFrame` and queued heartbeat fillers immediately, but it never observes downstream token-level `LLMTextFrame` chunks emitted by `llm` (and `agg.assistant()` sits after `transport.output()`). Production pipelines attach a downstream response assembler between `llm` and TTS to bind each turn's `item_id` before synthesis, and prefer word-level TTS alignment timestamps over character-proportional scaling (`len(text) * played_ms / total_ms`) so uneven prosody and CJK–English mixes do not drift.

### 2.3 Phantom Context Rollback & Client AEC / Barge-In (`[B-Official Docs & Paper]` / `[C-Isolated GPU Recipe]`)

At streaming TTS $\mathrm{RTF}_{\mathrm{tts}} = 0.15$, interrupting at 0.90 s leaves $\rho_{\mathrm{phantom}} = 85\%$ unspoken text (Ch 10 §10.3.2, `E22-09` / Triage Card `C05`). **Save the module below first as `ws1/phantom_rollback.py` (imported by §2.2 `voice_agent_mcp.py`)**, or run `python phantom_rollback.py` directly on CPU to inspect the truncation event:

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

Close three client echo traps before launch (browser JS fix in [HB-04](04_serving_edge_and_voice_agents.md) §7.3):

- **Chromium Bug 687574**: Route `AudioWorklet` via `MediaStreamAudioDestinationNode` to a hidden unmuted (`muted=false`) `<audio>` element so `libwebrtc` AEC3 receives the speaker reference.
- **iOS Hardware AEC**: Use `.playAndRecord` + `.voiceChat` + `.defaultToSpeaker` with a 1.5 s greeting ramp for filter convergence.
- **Bluetooth HFP**: Recalibrate VAD noise floors on 8 kHz CVSD route switches and select narrowband-safe ASR.

<a name="sec-2-4"></a>

### 2.4 Stereo Forensics, 4-Tier QA & Prefix-Cache Billing (`[C-Isolated GPU Recipe]`)

Server logs miss downlink transit and client audio buffers. Record dual-channel edge audio (`Ch0=user uplink`, `Ch1=agent downlink`) and run the Tier-0 CPU script below (uses `soundfile` when installed, with stdlib `wave` fallback).

Use 20 ms frames on aligned uplink (post-AEC mic) and playback channels. Each non-backchannel segment needs a separate response. The teaching rule consumes reply onsets in time order. A gap over 2500 ms stays in the sample and blocks acceptance. Missing replies also block it. Linear percentiles use unrounded gaps. A null gate means untested. The duration heuristic cannot identify intent or match overlapping tasks. Replay with labeled events before interpreting live traffic.

Measure ERLE with a synchronized pre-AEC microphone signal at the same gain in known quiet-user windows. Playback divided by residual power includes acoustic coupling. With tone amplitudes 0.096 and 0.008, ERLE is 20 log10(12), about 21.58 dB. Missing reference, silent residual or no valid window leaves ERLE unverified.

Keep four separate records for synthetic checks, device replay, human calls and assistive technology. Each run needs the input, device and route, sample rate, clock, warm-up, network, event counts, failures and untested conditions. Obtain consent before human sessions, minimize retention, and set an owner and deadline for deletion. Only the synthetic fixture below has a local result. Two handoffs cannot establish production tail latency.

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

> **Overlap `300–400 ms` Dead Zone**: Inside `audit_samples`, overlapping user speech strictly between `300 ms` and `400 ms` triggers neither `is_backchannel` (`150–300 ms`) nor `is_true_barge_in` (`>= 400 ms`), so it is omitted from backchannel FIR and barge-in stop-delay aggregates, yet still appends to `user_ends` and demands a fresh reply in `handoff_gate`. Production QA harnesses should log this grey zone separately with explicit intent labels rather than relying on duration thresholds alone.

Wire this auditor into a 4-tier QA pyramid:

- **Tier 1 (PR, `< 30 s`)**: Unit-test rollback and `GenerationFence`; **Tier 2 (nightly)**: run fixed bilingual WAV fixtures with local Kokoro/Moonshine and `pytest-timeout`.
- **Tier 3 (pre-release)**: Inject `tc netem` 2–5% loss on split backchannel vs barge-in suites; **Tier 4 (prod)**: align edge stereo recordings, OTel spans, and `cached_tokens` invoices.

### 2.5 Tier-0 Zero-API-Key Local Dry-Run Harness (Workshop 1 CPU Verification)

Without paid cloud keys (Daily, Deepgram, OpenAI, or Cartesia), save `tier0_ws1_dry_run.py` below and run `.venv/bin/python tier0_ws1_dry_run.py` on CPU.

This CPU fixture covers mock heartbeats, rollback at 900 ms and generation fencing. Run §2.4 separately for stereo QA. The fixture expects one event per interruption. Deduplicate retries by event ID before calling the handler. A second call advances the generation even when the history has already been truncated.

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

> **Workshop 1 Common Failure Triage (If X Fails → Check Y)**
>
> | If X Fails | Check Y (First Diagnostics & Immediate Fix) |
> | :--- | :--- |
> | MCP connection refused or returns `"timeout"` | Verify Terminal 1 is running the local MCP server and `MCP_SERVER_URL` in `.env` includes the `/mcp` suffix; probe with `curl` before raising `timeout` |
> | Assistant self-interrupts at 200 ms with `erle_db < 20 dB` | Browser WebAudio bypassed AEC3 (Chromium Bug 687574); add the hidden `<audio>` sink per [HB-04](04_serving_edge_and_voice_agents.md) §7.3, or test on headphones first |
> | `backchannel_fir >= 0.05` ("uh-huh" stops playback) | Check whether `SileroVADAnalyzer` `stop_secs` was tuned too high or `LocalSmartTurnAnalyzerV3` semantic turn-stop strategy was omitted; see Schmitt hysteresis bounds in [`fig159`](../../../../figures_en/fig159_ch11_vad_schmitt_empty_feasible.png) |
> | Next turn claims unspoken text or plays stale MCP output | Confirm `BargeInFenceProcessor` and a downstream `LLMTextFrame` response assembler bind matching `item_id`s, pass client `played_ms` (or word-level TTS timestamps) to `on_user_barge_in`, and increment `fence.gen` |
> | Multi-turn bill spikes with `cache_hit_ratio < 0.80` | Check whether `STATIC_PROMPT` interpolates timestamps or dynamic state per turn, busting prefix caching into $O(K^2)$ full-price re-billing |

### 2.6 Workshop 1 Output Interpretation & Step-by-Step Debugging Probes

Reading four key JSON numbers tells you immediately whether a failure sits in acoustics, interruption fencing, or billing:

- **`v2v_ms` percentiles (`p50=250.0`, `p95=259.0`, `p99=259.8`)**: The synthetic fixture holds two non-backchannel handoffs (`260 ms` and `240 ms`), linearly interpolated inside thresholds; two samples cannot bound production tail latency, so `validation.human_conversation` remains `"unverified"`.
- **`erle_db = 21.58` vs `playback_residual_db = 29.9`**: The former compares pre- vs post-AEC echo on the same microphone (`0.096` vs `0.008`, i.e., $20\log_{10} 12$); the latter includes acoustic path loss (`0.25` playback vs `0.008` residual). Omitting `pre_aec_echo` leaves `erle_db` as `null` and fails the gate.
- **`barge_in_generation = 1` and `cost_per_min_usd = 0.0608`**: The epoch bump proves the stale MCP reply returned `status="superseded"`; the spend reflects an `88%` prefix-cache hit across `9000` prompt tokens.

When debugging a failure, start with three minimal inspection probes before touching any threshold:

1. **Inspect missing handoffs or the `300–400 ms` grey zone**: If `handoff_gate` reports `missing > 0` or `late > 0`, print `user_segments`, `agent_segments`, and any overlap strictly inside `(300, 400)` ms inside `audit_samples` to separate dropped replies from the duration-heuristic dead zone.
2. **Check `played_ms` strict type validation**: In `BargeInFenceProcessor.process_frame`, verify `type(played_ms) is int`; passing a `float` (like `325.0`) or `bool` triggers the fail-safe path that bumps `fence.gen` to block tools without editing context history.
3. **Check retry idempotency on `fence.gen`**: Call `bridge.on_user_barge_in(900)` twice in `tier0_ws1_dry_run.py` and confirm `fence.gen` increments on every call; production handlers must deduplicate retries by event ID upstream.

---

## 3. Workshop 2: Bilingual Curation, Omni LoRA SFT & Quantized Serving

> **Workshop 2 Pre-Flight & Expected PASS Output**
>
> - **Tier 0 Zero-GPU Dry Run (Recommended First Step, `< 1 min`)**: Run §3.1 curation & 4-layer license gate, §3.2 bilingual MER retention validator, and §3.3 Four Red Lines automated auditor directly in the root `.venv` to confirm data and compliance gates first.
> - **Tier 1/2 Single/Multi-GPU Fine-Tuning Pre-Flight**: Install §3.2 dependencies (`torch>=2.5`, `ms-swift`, `qwen-omni-utils`) in an isolated `uv` venv, confirm `>= 24 GiB` VRAM and `>= 25 GiB` disk cache, and always set `ENABLE_AUDIO_OUTPUT=0`.
> - **Expected PASS Outputs (Verified Tier-0 Baselines)**:
>   - §3.1 curation & license gate: `curation_stats = {"kept": 2, "quality": 1, "license": 1, "eval_leak": 1, "dup": 1}`, `jsonl_lines = 2`;
>   - §3.2 bilingual MER retention: `base_mer = 0.2105` drops to `sft_mer = 0.0`, `text_drop_pp = 0.8` (`<= 1.5 pp`), `sft_passed = true`;
>   - §3.3 Four Red Lines + Gate 5: `passing_candidate.approved = true` (`rtf_hop = 0.525`, `ser_drop_pp = 1.2`, `si_sdr_drop_db = 0.8`), `blocked_candidate.approved = false` (flags `rl4_artifact_probes` and `gate5_compliance`).

The goal is to retain 500 Mandarin and English clips after cleaning, deduplication and authorization checks. Allow for rejections when preparing candidates. The example uses six simulated records and keeps two. The `limit=500` argument caps the output count. Before §3.2, prepare both training manifests from independently reviewed data and verify the counts and audio paths.

### 3.1 Bilingual Curation, Acoustic MinHash and Four-Layer License Checks (Target of 500 Retained Clips, `[C-Isolated GPU Recipe]`)

Following `Ch 11` ([`11_data-engineering-and-multimodal-pretraining.md`](../../../../chapters_en/11_data-engineering-and-multimodal-pretraining.md)) and Ch 12 `E12-04`/`E12-05`, prepare and check each record as follows.

- **Segmentation**: 16/24 kHz mono WAV; slice 3–30 s single-speaker spans via `silero-vad` (MIT) plus `pyannote/speaker-diarization-3.1` (MIT) or `Streaming Sortformer v2` (CC-BY-4.0, `arXiv:2507.18446`).
- **ASR Alignment**: Transcribe with `Qwen3-ASR-1.7B` (Apache-2.0, `arXiv:2601.21337`) or `faster-whisper` (MIT), dropping repetition loops.
- **Quality Gate**: Enforce `DNSMOS OVRL >= 3.0`, `SNR >= 15 dB`, and clipping `< 0.1%`.
- **Candidate retrieval**. Use 4-gram MinHash (16 bands of 8) to propose pairs. Record tokenizer revision, split checksum and hash configuration for both sources. This fixed integer fixture uses the listed tokens, BLAKE2b-64, the multipliers below and little-endian keys. Store the original sets with `build_index`. Confirm a candidate at exact Jaccard ≥0.75. The approximate knee of 0.71 cannot guarantee recall; see LSH S-curve and collapse in [`fig156`](../../../../figures_en/fig156_ch09_lsh_scurve_synthetic_collapse.png).
- **Coverage**. Compare every pair in a small labeled fixture. Of two probes with exact similarity 6/8, only the one ending in 88 matches. The one ending in 101 is missed. Report misses separately for each held-out suite. For 16-bit mono PCM count both rails (−32768 and 32767) over all original samples before gain changes. Missing counts fail quality screening.
- **Ingestion and dependency checks**. Keep `Emilia-YODAS` (`arXiv:2501.15907`) separate from original `Emilia`. Check the four fields from §11.2.2 against a reviewed record. The fixture below recognizes one fictitious permission ID and one matching set of metadata. For actual data, check scope, expiry and withdrawal for each clip independently. Audit code dependencies such as `Seed-VC` (`arXiv:2411.09943`) separately in the §3.3 SBOM. The example writes JSONL only.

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

### 3.2 Multi-Stage `ms-swift` LoRA SFT & Anti-Forgetting Text Replay (`[A-Source Verified]` / `[C-Isolated GPU Recipe]`)

Following the replay example in `E12-02` and the multi-stream SFT mask in [Figure 166](../../../../figures_en/fig166_concept_multistream_sft_mask_antiforget.png), combine 500 retained clips with 500 authorized text instructions. Uniform sampling gives an expected text example fraction of $\rho_{\mathrm{txt}}=0.50$. Track the fraction of effective tokens separately because examples can differ in length.

On Apache-2.0 **`Qwen/Qwen2.5-Omni-7B`** (`arXiv:2503.20215`), Stage 1 warms up the audio aligner into `output/stage1_aligner`, and Stage 2 loads that checkpoint directly for joint LoRA SFT.

For ASR or voice-chat scopes, swap `--model` to Apache-2.0 `Qwen/Qwen3-ASR-1.7B` or `FunAudioLLM/Fun-Audio-Chat-8B` (`arXiv:2512.20156`). On 24 GiB GPUs or ZeRO-3, set `ENABLE_AUDIO_OUTPUT=0` per [HB-03](03_training_sft_and_rl_recipes.md) §2.4 to bypass the unused Talker and prevent deadlocks.

```yaml
# ~/omni-capstone/ws2/qwen25_omni_bilingual_lora.yaml
# Load Stage 1 audio-aligner warmup checkpoint directly into Stage 2 LoRA SFT
# (do NOT reload raw Qwen/Qwen2.5-Omni-7B or Stage 1 projector warmup is discarded).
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

# Stage 1: Warm up audio aligner from base model (LLM and vision tower frozen)
ENABLE_AUDIO_OUTPUT=0 CUDA_VISIBLE_DEVICES=0 swift sft --model Qwen/Qwen2.5-Omni-7B \
  --tuner_type full --dataset data/curated_bilingual_500.jsonl --torch_dtype bfloat16 \
  --num_train_epochs 1 --freeze_llm true --freeze_vit true --freeze_aligner false \
  --learning_rate 2e-4 --save_only_model true --output_dir output/stage1_aligner

# Stage 2: Load output/stage1_aligner for joint LoRA SFT + 50% text replay, then merge
ENABLE_AUDIO_OUTPUT=0 CUDA_VISIBLE_DEVICES=0 swift sft --config qwen25_omni_bilingual_lora.yaml
swift export --adapters output/qwen25_omni_bilingual_lora/checkpoint-best \
  --merge_lora true --output_dir output/qwen25_omni_merged
```

> **Checkpoint Path Resolution & Talker Re-Assembly Bridge**: First, `ms-swift` writes checkpoints under versioned subdirectories (`output/stage1_aligner/v0-*/checkpoint-N`) and does not auto-create `checkpoint-best`, so resolve or symlink the selected checkpoint explicitly before feeding Stage 2 YAML or `swift export --adapters`. Second, because Stages 1 and 2 set `ENABLE_AUDIO_OUTPUT=0`, `output/qwen25_omni_merged` contains **Thinker weights only** with Talker and Token2Wav shards stripped (see [HB-03](03_training_sft_and_rl_recipes.md) §2.4); before serving full speech output via `vllm serve --omni` in §3.4, re-assemble the untouched Talker and Token2Wav shards from `Qwen/Qwen2.5-Omni-7B` onto the merged Thinker directory, or launch Thinker-only text serving without `--omni`.

Verify bilingual MER improvement and text-replay retention (`<= 1.5 pp` text drop) before auditing:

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

### 3.3 Pre-Launch Four Red Lines & Gate 5 Compliance Automated Audit (`[B-Official Docs & Paper]` / `[C-Isolated GPU Recipe]`)

Supply the unrounded `retention` object from §3.2 to `four_red_lines_audit`. Pin the candidate (including its baseline and quantization recipe) and suite (including both splits and normalizer) to the same IDs. Here the synthetic 4/19 to 0 case is reused. Rates are fractions, `mer_pct` is 100 times the final rate. A missing or mismatched record is unverified and blocks approval.

`approved` covers this workshop. Appendix B §22.4.3 has a separate 1.5 pp SER limit. If both limits apply, check `workshop_plus_appendix_ser` and assess the other appendix criteria separately, including end-to-end V2V. Missing the appendix pass line alone does not establish a mandatory rejection.

| Gate (Canonical Book Order) | Required Quantitative Audit | Production CI Pass Threshold |
| :--- | :--- | :--- |
| **Red Line 1 · Blind Paired CMOS** (`rl1_blind_cmos`) | Reject cross-panel MOS; same-panel blind paired CMOS lower 95% CI | `same_panel_blind == True` and `cmos_ci_low >= -0.05` |
| **Red Line 2 · Proxy / ASR / MER / Tonal & `SIM-o`** (`rl2_proxy_mer_sim_o`) | Pinned normalizer bilingual MER, Mandarin 4-tone $f_0$, raw `SIM-o` (never `SIM-r`), and judge flip | `mer_pct <= 8.0` with ≥1 pp gain and ≤1.5 pp text loss, $f_0 < 50\ \mathrm{cents}$, `sim_o >= 0.75`, `judge_flip <= 0.15` |
| **Red Line 3 · Hop Streaming RTF & Tail** (`rl3_streaming_rtf`) | Separate causal/streaming; hop-normalized $\mathrm{RTF}_{\mathrm{hop}}$ and edge $p95$ TTFA | $\mathrm{RTF}_{\mathrm{hop}} < 0.70$ and `ttfa_p95_ms <= 400.0` |
| **Red Line 4 · Quantization & Artifact Probes** (`rl4_artifact_probes`) | Per lexical-blindspot (`2609.26823`), `T-Mimi` (`2601.20094`), and generative SE artifact bounds [`fig162`](../../../../figures_en/fig162_ch15_gen_se_hallucination_urgent.png), check INT4/INT8 SI-SDR, SER, and fricatives | `ser_drop <= 2.0 pp`, `si_sdr_drop <= 1.5 dB`, fricatives `>= 90%`, FP16/FP32 tail |
| **Gate 5 · 4-Layer License & Watermark** (`gate5_compliance`) | Four-layer transitive license SBOM against [HB-06](06_benchmarks_errata_and_licenses.md) `L01`–`L29` (zero `NC`/`GPL-3.0`) + MIT watermark (`WavMark`/`SilentCipher`) survival | `sbom_violations == []` and watermark survives transcoding (EU AI Act Art. 50 / CA SB 1000 / GB 45438-2025; see `L29`) |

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

### 3.4 Production Quantized Deployment: Cloud FP8 & Edge Fallback (`[C-Isolated GPU Recipe]`)

After the audit passes, use FP8 only for the Thinker’s linear layers in the cloud. Keep the audio encoder and final vocoder layers in BF16/FP16 and provide local fallback for network jitter. Before running `--omni` with audio output below, ensure `output/qwen25_omni_merged` has its base Talker and Token2Wav shards re-assembled per §3.2 (or drop `--omni` for Thinker-only text serving):

```bash
# Cloud A: vLLM-Omni FP8 server + Prometheus SLO check (alert if TTFA p95 > 400 ms)
CUDA_VISIBLE_DEVICES=0 vllm serve output/qwen25_omni_merged \
  --omni --quantization fp8 --kv-cache-dtype fp8 --enable-prefix-caching --port 8091
curl -s http://127.0.0.1:8091/metrics | grep -E "vllm:(time_to_first_token|gpu_cache_usage)"

# Cloud B: SGLang-Omni RadixAttention FP8 (multi-turn prefix reuse + /v1/realtime)
CUDA_VISIBLE_DEVICES=0 python3 -m sglang_omni.launch_server \
  --model-path output/qwen25_omni_merged --quantization fp8 --port 8092

# Edge fallback: llama.cpp-omni (5-GGUF) and sherpa-onnx (Apache-2.0 CPU)
~/src/llama.cpp-omni/build/bin/llama-omni-server \
  -m ~/models/MiniCPM-o-4_5-gguf/MiniCPM-o-4_5-Q4_K_M.gguf --host 127.0.0.1 --port 8093
sherpa-onnx-offline --tokens=tokens.txt --encoder=encoder-epoch.int8.onnx \
  --decoder=decoder-epoch.onnx --joiner=joiner-epoch.int8.onnx test_bilingual.wav
```

> **Workshop 2 Common Failure Triage (If X Fails → Check Y)**
>
> | If X Fails | Check Y (First Diagnostics & Immediate Fix) |
> | :--- | :--- |
> | `curate_manifest` rejects a clip under `license` | Check the four fields `code`, `teacher_weights`, `raw_audio_split` and `consent_proof` against the reviewed entry. Keep repository metadata such as `embedded_deps` outside this object. |
> | ZeRO-3 multi-GPU SFT deadlocks or hangs on step 1 | Verify `ENABLE_AUDIO_OUTPUT=0` is exported before `swift sft` to bypass the unused Talker branch (details in [HB-03](03_training_sft_and_rl_recipes.md) §2.4) |
> | Stage 2 finishes yet audio aligner warmup gains vanish | Check that `model:` in YAML points to `output/stage1_aligner`, not the raw base model (which silently discards Stage 1 weights) |
> | Bilingual MER improves but pure-text logic drops `> 1.5 pp` | Check that `dataset` includes `commercial_text_replay_500.jsonl`. Inspect the sampled example mix and effective token counts, then tune replay on held-out data |
> | Red Line 4 fails (`ser_drop_pp > 2.0` or metallic vocoder buzz) | Check whether quantization accidentally pushed vocoder tail layers to `INT4` (keep `FP16`/`FP32`) or ran `W4A4` on the continuous audio encoder (verify in Lab 6 Tab `6A`) |
> | `swift export` misses `checkpoint-best` or `vllm serve --omni` errors on missing Talker | Resolve `ms-swift` versioned `v0-*/checkpoint-N` subdirs via symlink; because `ENABLE_AUDIO_OUTPUT=0` exports Thinker weights only, re-assemble base Talker/Token2Wav shards or serve Thinker-only mode |
> | Cloud `vllm serve` hits OOM or `TTFA p95 > 400 ms` | Verify `--quantization fp8 --kv-cache-dtype fp8 --enable-prefix-caching` flags are set and concurrency fits within single-GPU HBM bandwidth |

### 3.5 Workshop 2 Output Interpretation & Step-by-Step Debugging Probes

Checking four JSON fields immediately separates approximate-retrieval misses, schema mismatches, and quantization cliffs:

- **`recall_probe = {"actual": 2, "missed": [1]}`**: Both probes hit exact Jaccard `6/8 = 0.75`, yet the probe ending in `101` misses all 16×8 LSH bands; approximate retrieval must pair with exact set confirmation and separate miss reporting.
- **`base_mer = 0.2105` (`4/19`) and `text_drop_pp = 0.8`**: Two code-switched references span 19 tokens (single CJK characters plus intact Latin words/numbers) with 4 edits (`4/19 ≈ 0.2105`); the `0.8 pp` text drop stays inside `<= 1.5 pp`, yielding `sft_passed = true`.
- **`rtf_hop = 0.525` and `workshop_plus_appendix_ser`**: `42.0 / 80.0` sits under the `0.70` streaming limit; `workshop_plus_appendix_ser` jointly checks the workshop `2.0 pp` line and Appendix B's tighter `1.5 pp` SER limit.

When diagnosing a rejected candidate, run three minimal inspection probes:

1. **Diff `license_violations` against `REVIEWED`**: Print `license_violations(rec.get("license_layers"))` for any clip counted under `license` to spot unexpected extra keys or a `CC-BY-NC-4.0` split.
2. **Separate `invalid_fields` from `retention is None`**: On `approved: false`, inspect `invalid_fields` first; if empty, check whether `retention` is `None` (for example, passing `mer_pct = 8.0` alongside `sft_mer = 0.0` breaks `abs(pct - 100 * sm) <= 1e-14`).
3. **Verify checkpoint symlinks and Talker shards**: Before `swift export` or `vllm serve --omni`, run `ls -la output/stage1_aligner output/qwen25_omni_merged` to confirm `v0-*/checkpoint-N` is resolved and Thinker-only weights are not launched with `--omni`.

---

## 4. Troubleshooting Playbook & Extension Challenges

### 4.1 Workshop Failure Modes → Appendix B Triage Layers (`L0–L5`)

Zero-indexed operational layers `L0–L5` map 1-to-1 to Appendix B ([`22_appendix-guide.md`](../../../../chapters_en/22_appendix-guide.md) §22.3.2) `Layer 1–6` fault codes under the upstream-physics-first rule:

| Triage Layer (`L0–L5` ↔ App. B) | Observed Capstone Failure | Appendix B Fault Code | Minimal Probe & Immediate Fix |
| :--- | :--- | :--- | :--- |
| **`L0` ↔ Layer 1** Client Acoustics | 200 ms self-barge-in; Bluetooth fricatives lost | `AEC_REFERENCE_BYPASS`<br>`HFP_OR_PSTN_NARROWBAND` | Check `ERLE < 20 dB`; route via `MediaStreamAudioDestinationNode` to `<audio>`; phone mic |
| **`L1` ↔ Layer 2** Front-End / Vocoder | 80 ms clicks; flattened Mandarin tones | `VOCODER_CHUNK_BOUNDARY_CLICK`<br>`CODEC_TONAL_F0_COLLAPSE` | Measure $\mathrm{Click}_{\mathrm{dB}}$ & $f_0$ $\mathrm{RMSE}_{\mathrm{cents}}$; add 10 ms Hann OLA & RVQ |
| **`L2` ↔ Layer 3** Backbone & KV | OOM or gibberish past 10 min | `KV_PRESSURE_OR_ROPE_SHIFT_BUG` | Check `gpu_cache_usage`; enable FP8 KV & shift RoPE via `llama_memory_seq_add` |
| **`L3` ↔ Layer 4** Data & Alignment | Post-SFT logic drop or robotic prosody | `REWARD_HACKING_PROSODY_COLLAPSE` | Audit text retention; restore $\rho_{\mathrm{txt}}=0.50$ replay or MoLoRA freeze |
| **`L4` ↔ Layer 5** Duplex & Tools | Claims unspoken clauses; late MCP reply | `BARGEIN_ROLLBACK_OR_STALE_TOOL_RACE`<br>`V2V_TAIL_LATENCY_AMPLIFICATION` | Verify `audio_end_ms` & `GenerationFence`; decompose top-2 OTel variance hops |
| **`L5` ↔ Layer 6** Serving & Billing | Post-quant SER drop; 5× multi-turn bill | `QUANT_LEXICAL_BLINDSPOT_OR_VOCODER_CLIFF`<br>`QUADRATIC_PREFIX_CACHE_MISS_BILL_SHOCK` | Run Red Lines & `cached_tokens` audit; keep vocoder tail FP16; freeze prefix |

### 4.2 Four Extension Challenges

1. **Dual-Brain Upgrade**: Move Workshop 1 to a `Gander`-style (`arXiv:2609.08977`) 1 s cerebellum + `faster-whisper` + 3-primitive MCP (`context_fetch`, `memory_search`, `share`).
2. **Post-SFT Audio RL**: Run `verl-omni`/`ms-swift` (`DAPO`, `DiffRO`, `DuplexPO` per [HB-03](03_training_sft_and_rl_recipes.md)) on merged Workshop 2 weights with difficulty filtering and prosody rewards.
3. **Live AV & Lip-Sync**: Add camera and avatar streams (Ch 19), align TMRoPE to your backbone clock (`round(t_ms / 40)` for Qwen2.5-Omni; `round(t_ms / 80)` interleaved `[24,20,20]` for Qwen3-Omni), and following avatar drift bounds in [`fig164`](../../../../figures_en/fig164_ch18_avatar_drift_and_paradigms.png), hold audio-lead ($\Delta_{\mathrm{AV}} = t_{\mathrm{vid}} - t_{\mathrm{aud}}$) ITU-R BT.1359 `[-125, +45] ms` and EBU R37 tight lip-sync `[-60, +40] ms`.
4. **Anti-Spoofing & Watermarks**: Embed `WavMark`/`SilentCipher` (MIT) downlink, test BER after 24 kbps Opus transcoding, and gate uplink with `AASIST`.

### 4.3 Capstone Reflection Prompts & Quantitative Acceptance Rubric

After completing Stages A–B (or advancing through Stages C–D), score your capstone artifacts against the six-dimension rubric below:

| Dimension | Red / Block | Tier-0/1 Pass | Production-Ready | Verification Artifact |
| :--- | :--- | :--- | :--- | :--- |
| **1. Turn-Taking & Phantom Rollback** | Missing `item_id` binding, stale MCP playback, or drifted `audio_end_ms` | `dry_run_passed=true` and `stale_mcp_result.status="superseded"` | Live `v2v_ms p95 <= 400 ms`, stop `p95 <= 250 ms`, backchannel FIR `< 5%` | `tier0_ws1_dry_run.py` & stereo JSON report |
| **2. Client Acoustics & Stereo ERLE** | Missing `pre_aec_echo` marked pass, or `erle_db < 20 dB` released | Synthetic `erle_db = 21.58`, fails closed when residual hits `0.030` | Browser/iOS/Bluetooth HFP verified `ERLE >= 20 dB` with route log | `stereo_forensics.py` report & stereo WAV |
| **3. Curation, MinHash & 4-Layer License** | Missing clipping counts, `CC-BY-NC-4.0` leak, or bare LSH keys | `curation_stats.kept=2`, 4-layer match, `missed=[1]` reported | 500 reviewed clips checked for expiry/withdrawal plus SBOM audit | `curated_bilingual.jsonl` & license ledger |
| **4. Two-Stage LoRA & Text Replay** | Stage 2 reloads raw base weights, or text drop `> 1.5 pp` | `base_mer=0.2105` → `0.0` with `text_drop_pp=0.8` | Held-out bilingual `MER <= 8.0%`, `>= 1 pp` gain, text drop `<= 1.5 pp` | `qwen25_omni_bilingual_lora.yaml` & retention log |
| **5. Four Red Lines & Hetero Quantization** | `vocoder_tail_dtype="INT4"` or `ser_drop_pp > 2.0` approved | `blocked_candidate` rejected; Appendix B `1.5 pp` checked | `RTF_hop < 0.70`, `TTFA p95 <= 400 ms`, `SI-SDR` drop `<= 1.5 dB`, watermark live | `audit_four_red_lines.py` & Prometheus scrape |
| **6. Epistemic Honesty & Unverified Disclosure** | Claims live-human or device pass from synthetic fixtures | `hardware_playback` and peer fields kept `"unverified"` | Synthetic/replay/human/assistive logs separated with deletion owner/date | Capstone sign-off sheet & run logs |

Before signing off your capstone debrief, answer these four concise reflection prompts (2–3 sentences each) grounded in your own run outputs:

1. **Approximate Retrieval & Leak Misses (`Ch 11`)**: Why did two probes with identical exact Jaccard `6/8` yield `missed: [1]` in `recall_probe`? In a real benchmark decontamination pipeline, why must you pair LSH candidates with exact set confirmation and report misses separately per held-out suite?
2. **Character-Proportional Truncation Drift (`Ch 10` / `Ch 15`)**: Under what code-switched or variable-prosody TTS conditions does `len(text) * (played_ms / total_ms)` in `PhantomRollbackController` misplace the cut? When you upgrade to word-level TTS timestamps, which IDs must still stay bound?
3. **Talker Shards & `ENABLE_AUDIO_OUTPUT=0` (`Ch 3` / `Ch 13` / `Ch 14`)**: Why do single-GPU and ZeRO-3 runs require `ENABLE_AUDIO_OUTPUT=0`, and why does that setting strip speech output from §3.4's `vllm serve --omni`? What two valid paths close the loop before launch?
4. **Synthetic Gates & Epistemic Boundaries (`Ch 22`)**: When `audit_samples` reports `simulation.passed = true`, which three real-world scopes remain strictly `"unverified"`? What stricter release check could you miss by inspecting `approved = true` without checking `workshop_plus_appendix_ser`?

---

## Further Navigation

- Training recipes, ZeRO-3 internals, and `verl-omni`: [HB-03](03_training_sft_and_rl_recipes.md); serving, edge runtimes, and AEC fixes: [HB-04](04_serving_edge_and_voice_agents.md); 338 zero-GPU exercises, 18 real-audio masters / 112 contrastive WAVs, and 14 offline interactive tools (Labs 1–6 + 8 chapter micro-simulators): [HB-05](05_exercises_audio_and_labs.md); benchmarks and 268-repo 4-layer license ledger (`L01`–`L29`): [HB-06](06_benchmarks_errata_and_licenses.md) and [HB-00](README.md).
- Companion core chapters: [`10_voice-agent-engineering.md`](../../../../chapters_en/10_voice-agent-engineering.md), [`11_data-engineering-and-multimodal-pretraining.md`](../../../../chapters_en/11_data-engineering-and-multimodal-pretraining.md), [`12_multimodal-sft-and-preference.md`](../../../../chapters_en/12_multimodal-sft-and-preference.md), [`14_streaming-serving-edge.md`](../../../../chapters_en/14_streaming-serving-edge.md), [`15_evaluation-benchmarks-selection.md`](../../../../chapters_en/15_evaluation-benchmarks-selection.md), and [`22_appendix-guide.md`](../../../../chapters_en/22_appendix-guide.md); duplex replay logs live in [`docs/replay-duplex.md`](../../../../docs/replay-duplex.md#english).
- Core acceptance figures: VAD Schmitt hysteresis bounds [`fig159`](../../../../figures_en/fig159_ch11_vad_schmitt_empty_feasible.png), multi-stream SFT mask and anti-forgetting [`fig166`](../../../../figures_en/fig166_concept_multistream_sft_mask_antiforget.png), and generative SE artifact bounds [`fig162`](../../../../figures_en/fig162_ch15_gen_se_hallucination_urgent.png).
