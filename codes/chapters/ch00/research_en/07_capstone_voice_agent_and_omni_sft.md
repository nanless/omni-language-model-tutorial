# Handbook 07: End-to-End Full-Duplex Voice Agent & Omni SFT Capstone (HB-07)

🌐 [简体中文](../research/07_capstone_voice_agent_and_omni_sft.md) ｜ **English**

> **Handbook Scope**: Ties together all 25 chapters (`Ch 00–21` plus `Ch 10a`) via two runnable production builds: Workshop 1 builds a sub-400 ms WebRTC Voice Agent with non-blocking Remote MCP; Workshop 2 runs 500-clip bilingual curation, `ms-swift` LoRA SFT, Four Red Lines auditing, and cloud/edge quantized serving.
>
> **Environment & Evidence**: Run commands inside isolated `uv` envs without modifying root zero-GPU `.venv`. Badges follow [`README.md`](README.md) (`[A-Source Verified]`, `[B-Official Docs & Paper]`, `[C-Isolated GPU Recipe]`); licenses align with [`SOURCES.lock.json`](../SOURCES.lock.json).

---

## 1. Overview, Full-Book Map & Acceptance Gates

This handbook assembles the standalone modules of Handbooks 01–06 into two shippable production loops, anchoring every step to the book's mathematical limits and evaluation gates.

### 1.1 Two-Workshop Map Across All 25 Chapters

| Capstone Stage | Chapters & Handbooks Linked | Core Principle Verified |
| :--- | :--- | :--- |
| **Workshop 1 · 2.1–2.2** WebRTC + VAD/EOT + MCP | `Ch 00–02`, `Ch 05–06`, `Ch 09–10`, [HB-04](04_serving_edge_and_voice_agents.md) | 20 ms Opus/UDP avoids HoL blocking; Smart-Turn EOT; async MCP heartbeat |
| **Workshop 1 · 2.3–2.4** Rollback, AEC3 & QA | `Ch 09–10`, `Ch 13`, `Ch 16–17`, `Ch 20` | `conversation.item.truncate` sync; ERLE check; prefix cache vs $O(K^2)$ cost |
| **Workshop 2 · 3.1** Curation, MinHash & License | `Ch 02`, `Ch 05`, `Ch 10a`, `Ch 13`, [HB-06](06_benchmarks_errata_and_licenses.md) | DNSMOS/SNR knee; acoustic MinHash leak block; 4-layer zero `NC`/`GPL-3.0` |
| **Workshop 2 · 3.2** `ms-swift` LoRA & Replay | `Ch 03–04`, `Ch 10a`, `Ch 11`, [HB-03](03_training_sft_and_rl_recipes.md) | `ρ_txt ≈ 0.50` Pareto knee curbs voice tax; `ENABLE_AUDIO_OUTPUT=0` |
| **Workshop 2 · 3.3–3.4** Red Lines & Serving | `Ch 07–08`, `Ch 12–13`, `Ch 16`, `Ch 18 §18.1`, `Ch 19–21` | Lexical-blindspot SER; tonal $f_0$ & fricatives; $\mathrm{RTF}_{\mathrm{hop}}$; FP8 & edge |

### 1.2 Hardware Tiers & Hard Release Gates

| Hardware Tier | Typical Spec | Workshop 1 Scope | Workshop 2 Scope |
| :--- | :--- | :--- | :--- |
| **Tier 0 · CPU Dry-Run** | Laptop CPU (16 GiB RAM) | WebRTC + Silero + Smart-Turn ONNX + MCP + stereo QA (cloud API) | 500-clip curation, MinHash, 4-layer license audit, `sherpa-onnx`/`llama.cpp` |
| **Tier 1 · Single 24 GiB** | 1×RTX 4090 / L4 / A10G | Local ASR/TTS + full Workshop 1 loop | `Qwen2.5-Omni-7B` LoRA (`r=16`, BF16) or `Qwen3-ASR-1.7B` SFT & FP8 |
| **Tier 2 · Multi-GPU** | 2×48 GiB L40S / 2×80 GiB H100 | Multi-stream load & dual-brain serving | `Qwen2.5-Omni-7B` / `Fun-Audio-Chat-8B` ZeRO-2/3 + `vLLM-Omni`/`SGLang-Omni` |

Hard release gates (any single failure blocks launch):

- **Workshop 1**: Edge stereo V2V `p50 <= 320 ms`, `p95 <= 400 ms`, `p99 <= 550 ms`, barge-in stop `<= 250 ms`, backchannel false-interruption `< 5%`, single-talk $\mathrm{ERLE} \ge 20\ \mathrm{dB}$, and prefix-cache hit `>= 80%`.
- **Workshop 2**: All Four Red Lines plus Gate 5 pass—Red Line 1 blind paired CMOS lower CI `>= -0.05`; Red Line 2 pinned-normalizer bilingual `MER <= 8.0%`, text drop `<= 1.5 pp`, Mandarin $f_0 < 50\ \mathrm{cents}$, and `SIM-o >= 0.75`; Red Line 3 hop $\mathrm{RTF}_{\mathrm{hop}} < 0.70$ and `TTFA p95 <= 400 ms`; Red Line 4 quantized SER drop `<= 2.0 pp`, SI-SDR drop `<= 1.5 dB`, and FP16/FP32 vocoder tails; Gate 5 zero `NC`/`GPL-3.0` and watermark survives transcoding.

---

## 2. Workshop 1: Sub-400 ms Full-Duplex WebRTC Voice Agent with MCP

This workshop uses a 100% permissive commercial stack: `Pipecat` (BSD-2-Clause), `Silero VAD v5` (MIT), `Smart-Turn v3` (BSD-2-Clause, 8 MB CPU ONNX), and `mcp` (MIT). Teams operating LiveKit SFU/SIP can swap to `livekit-agents` per [HB-04](04_serving_edge_and_voice_agents.md) §7.1, noting that `livekit/turn-detector` weights are restricted to LiveKit Agents.

### 2.1 Isolated Environment Setup & Pinned Versions (`[C-Isolated GPU Recipe]`)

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

### 2.2 Full-Duplex Pipeline & Non-Blocking Remote MCP Calling (`[C-Isolated GPU Recipe]`)

External APIs often take 1–4 s. Below, `voice_agent_mcp.py` joins WebRTC, `Silero VAD v5`, `Smart-Turn v3`, and async Remote MCP: slow calls emit a `350 ms` filler and `3.0 s` heartbeat, `GenerationFence` (`Gander`, `arXiv:2609.08977`) drops stale results on barge-in, and the frozen prompt guards prefix caching.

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

### 2.3 Phantom Context Rollback & Client AEC / Barge-In (`[B-Official Docs & Paper]` / `[C-Isolated GPU Recipe]`)

At streaming TTS $\mathrm{RTF}_{\mathrm{tts}} = 0.15$, interrupting at 0.90 s leaves $\rho_{\mathrm{phantom}} = 85\%$ unspoken text (Ch 10 §10.3.2, `E20-09`). The controller below syncs to client `played_ms`, emits `conversation.item.truncate`, trims local history, and bumps `generation_id`.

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

Close three client echo traps before launch (browser JS fix in [HB-04](04_serving_edge_and_voice_agents.md) §7.2):

- **Chromium Bug 687574**: Route `AudioWorklet` via `MediaStreamAudioDestinationNode` to a hidden unmuted (`muted=false`) `<audio>` element so `libwebrtc` AEC3 receives the speaker reference.
- **iOS Hardware AEC**: Use `.playAndRecord` + `.voiceChat` + `.defaultToSpeaker` with a 1.5 s greeting ramp for filter convergence.
- **Bluetooth HFP**: Recalibrate VAD noise floors on 8 kHz CVSD route switches and select narrowband-safe ASR.

### 2.4 Stereo Forensics, 4-Tier QA & Prefix-Cache Billing (`[C-Isolated GPU Recipe]`)

Server logs miss downlink transit and client audio buffers. Record dual-channel edge audio (`Ch0=user uplink`, `Ch1=agent downlink`) and run the Tier-0 CPU NumPy auditor below to verify V2V `p50/p95/p99` TTFA, barge-in stop latency, backchannel false-interruption rate, single-talk `ERLE` over known quiet-user windows `solo_windows_ms` (avoiding `~u_on` loud-echo bias), and prefix-cache cost.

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

Wire this auditor into a 4-tier QA pyramid:

- **Tier 1 (PR, `< 30 s`)**: Unit-test rollback and `GenerationFence`; **Tier 2 (nightly)**: run fixed bilingual WAV fixtures with local Kokoro/Moonshine and `pytest-timeout`.
- **Tier 3 (pre-release)**: Inject `tc netem` 2–5% loss on split backchannel vs barge-in suites; **Tier 4 (prod)**: align edge stereo recordings, OTel spans, and `cached_tokens` invoices.

---

## 3. Workshop 2: Bilingual Curation, Omni LoRA SFT & Quantized Serving

This workshop starts from 500 raw ZH/EN clips and walks through commercial-safe curation, contamination blocking, `ms-swift` LoRA SFT, the Four Red Lines audit, and cloud/edge quantized deployment.

### 3.1 500-Clip Bilingual Curation, Acoustic MinHash & 4-Layer License Gate (`[C-Isolated GPU Recipe]`)

Following `Ch 10a` (`10a_data-engineering-and-multimodal-pretraining.md`) and Ch 11 `E11-04`/`E11-05`, apply five consecutive gates:

- **Segmentation**: 16/24 kHz mono WAV; slice 3–30 s single-speaker spans via `silero-vad` (MIT) plus `pyannote/speaker-diarization-3.1` (MIT) or `Streaming Sortformer v2` (CC-BY-4.0, `arXiv:2507.18446`).
- **ASR Alignment**: Transcribe with `Qwen3-ASR-1.7B` (Apache-2.0, `arXiv:2601.21337`) or `faster-whisper` (MIT), dropping repetition loops.
- **Quality Gate**: Enforce `DNSMOS OVRL >= 3.0`, `SNR >= 15 dB`, and clipping `< 0.1%`.
- **Acoustic MinHash & Leak Block**: Run $b=16, r=8$ (128-hash) MinHash LSH on 4-gram acoustic tokens ($s^* \approx 0.71$) to dedup and block `LibriSpeech`/`AISHELL`/`Seed-TTS-Eval`/`MMAU`/`VoiceBench` leaks.
- **4-Layer License Gate**: Isolate commercial **`Emilia-YODAS`** (CC-BY-4.0, `arXiv:2501.15907`) from NC `Emilia`/`WenetSpeech`/`Qwen2.5-Omni-3B` and reject **`GPL-3.0`** deps like `Seed-VC` (`arXiv:2411.09943`).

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

### 3.2 Multi-Stage `ms-swift` LoRA SFT & Anti-Forgetting Text Replay (`[A-Source Verified]` / `[C-Isolated GPU Recipe]`)

Audio-only tuning ($\rho_{\mathrm{txt}}=0$) triggers `E11-02` voice-tax forgetting. Matching the `Ch 10a`/`Ch 11` Pareto knee ($\rho_{\mathrm{txt}} \in [0.45, 0.55]$), we mix 500 curated clips 1:1 with 500 commercial text replay items ($\rho_{\mathrm{txt}}=0.50$) on Apache-2.0 **`Qwen/Qwen2.5-Omni-7B`** (`arXiv:2503.20215`): Stage 1 warms up the audio aligner into `output/stage1_aligner`, and Stage 2 loads that checkpoint directly for joint LoRA SFT.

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

Verify bilingual MER improvement and text-replay retention (`<= 1.5 pp` text drop) before auditing:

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

### 3.3 Pre-Launch Four Red Lines & Gate 5 Compliance Automated Audit (`[B-Official Docs & Paper]` / `[C-Isolated GPU Recipe]`)

Merged and quantized checkpoints must pass the Four Audio Evaluation Red Lines in the exact canonical order of `AGENTS_EN.md §3`, Chapter 13 `§13.1`, and Chapter 20 `§20.4.3`, plus a separate fifth compliance gate (tightening Chapter 20's academic floor `CMOS >= -0.10` / `SIM-o >= 0.70` to production CI defaults `-0.05` / `0.75`):

| Gate (Canonical Book Order) | Required Quantitative Audit | Production CI Pass Threshold |
| :--- | :--- | :--- |
| **Red Line 1 · Blind Paired CMOS** (`rl1_blind_cmos`) | Reject cross-panel MOS; same-panel blind paired CMOS lower 95% CI | `same_panel_blind == True` and `cmos_ci_low >= -0.05` |
| **Red Line 2 · Proxy / ASR / MER / Tonal & `SIM-o`** (`rl2_proxy_mer_sim_o`) | Pinned normalizer bilingual MER, Mandarin 4-tone $f_0$, raw `SIM-o` (never `SIM-r`), and judge flip | `mer_pct <= 8.0`, $f_0 < 50\ \mathrm{cents}$, `sim_o >= 0.75`, `judge_flip <= 0.15` |
| **Red Line 3 · Hop Streaming RTF & Tail** (`rl3_streaming_rtf`) | Separate causal/streaming; hop-normalized $\mathrm{RTF}_{\mathrm{hop}}$ and edge $p95$ TTFA | $\mathrm{RTF}_{\mathrm{hop}} < 0.70$ and `ttfa_p95_ms <= 400.0` |
| **Red Line 4 · Quantization & Artifact Probes** (`rl4_artifact_probes`) | Per lexical-blindspot (`2609.26823`) and `T-Mimi` (`2601.20094`), check INT4/INT8 SI-SDR, SER, and fricatives | `ser_drop <= 2.0 pp`, `si_sdr_drop <= 1.5 dB`, fricatives `>= 90%`, FP16/FP32 tail |
| **Gate 5 · 4-Layer License & Watermark** (`gate5_compliance`) | Four-layer transitive license SBOM (zero `NC`/`GPL-3.0`) + MIT watermark (`WavMark`/`SilentCipher`) survival | `sbom_violations == []` and watermark survives transcoding (EU AI Act Art. 50 / GB 45438-2025) |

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

### 3.4 Production Quantized Deployment: Cloud FP8 & Edge Fallback (`[C-Isolated GPU Recipe]`)

Deploy Thinker linear layers in FP8 while keeping audio encoders and vocoder tail layers in BF16/FP16, paired with local edge failover for WAN jitter or quota trips:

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

---

## 4. Troubleshooting Playbook & Extension Challenges

### 4.1 Workshop Failure Modes → Appendix B Triage Layers (`L0–L5`)

Zero-indexed operational layers `L0–L5` map 1-to-1 to Appendix B (`20_appendix-guide.md` §20.3.2) `Layer 1–6` fault codes under the upstream-physics-first rule:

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
3. **Live AV & Lip-Sync**: Add camera and avatar streams (Ch 17), align TMRoPE via `round(t_ms / 40)`, and hold ITU-R BT.1359 `[-45, +125] ms` and tight lip-sync `[-40, +60] ms`.
4. **Anti-Spoofing & Watermarks**: Embed `WavMark`/`SilentCipher` (MIT) downlink, test BER after 24 kbps Opus transcoding, and gate uplink with `AASIST`.

---

## Further Navigation

- Training recipes, ZeRO-3 internals, and `verl-omni`: [HB-03](03_training_sft_and_rl_recipes.md); serving, edge runtimes, and AEC fixes: [HB-04](04_serving_edge_and_voice_agents.md); 331 zero-GPU exercises and Labs 1–6: [HB-05](05_exercises_audio_and_labs.md); benchmarks and 4-layer license ledger: [HB-06](06_benchmarks_errata_and_licenses.md) and [HB-00](README.md).
- Companion core chapters: `10_voice-agent-engineering.md`, `10a_data-engineering-and-multimodal-pretraining.md`, `11_sft-preference-and-audio-rl.md`, `12_streaming-serving-edge.md`, `13_evaluation-benchmarks-selection.md`, `20_appendix-guide.md`.
