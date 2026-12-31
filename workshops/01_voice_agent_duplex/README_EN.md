# Workshop 1: Sub-400 ms Full-Duplex Voice Agent and Async MCP

🌐 [简体中文](README.md) ｜ **English**

This directory is the runnable codebase for the full-duplex real-time voice agent workshop. By default, it runs end-to-end self-checks in a CPU-only environment using bundled real WAV audio, with no GPU or cloud API keys required. It also preserves `local-open` and `cloud-pipecat` preflight modes for migrating to local open-source or cloud real-time voice pipelines.

## Workshop Objectives

- Verify a decoupled dual-processor topology: the upstream processor filters user barge-ins and stale filler frames, while the downstream processor assembles streaming LLM chunks and binds a unique `item_id` with word-level timestamps.
- Verify unplayed phantom-context truncation by word-level timestamps, together with `event_id` idempotent deduplication to prevent retried signals from incrementing `GenerationFence` twice.
- Verify an asynchronous local-loopback MCP order-lookup service: filler speech is emitted automatically during slow tool calls, interrupted calls return `superseded`, and fresh turns return `ok`.
- Verify single-clock stereo forensic gates: measure V2V latency, barge-in stop latency, backchannel false-stop rate, prefix-cache hit rate, 300–400 ms grey-zone logging, and the $\mathrm{ERLE} \ge 20\ \mathrm{dB}$ fail-closed gate.

## Module Data Flow

```text
  Real WAV (Ch0 User Uplink / Ch1 Assistant Downlink) ──▶ stereo_forensics.py (16 kHz Single-Clock Forensics / ERLE & Grey-Zone Gate)

  InterruptionFrame / Filler Frames               LLMTextFrame Chunks
            │                                          │
            ▼                                          ▼
  [BargeInFenceProcessor] ──▶ [StreamingLLMStub] ──▶ [AssistantTurnAssembler] ──▶ [PlaybackSinkProcessor]
  (Upstream: Dedup / Gen Fence)     │                (Downstream: Assemble / item_id) (TTS Playback Sink)
            │                       ▼                              │
            ├──────────▶ [NonBlockingMCPBridge]                    ▼
            │            (Loopback JSON-RPC Fixture)   [PhantomRollbackController]
            └──────────────── Sync Truncate ──────────▶ (Word-Timestamp Rollback + LLMContext)
```

## File Manifest and Responsibilities

| File | Responsibility |
| :--- | :--- |
| [`__init__.py`](__init__.py) | Package entry point for Workshop 1 |
| [`src/__init__.py`](src/__init__.py) | Source subpackage initialization |
| [`src/rollback.py`](src/rollback.py) | Word-level timestamp (`WordTiming`) phantom-context truncation, `event_id` idempotent deduplication, and `GenerationFence` generation tracking |
| [`src/mcp_server_fixture.py`](src/mcp_server_fixture.py) | Zero-dependency localhost (`127.0.0.1`) JSON-RPC 2.0 order-lookup fixture and optional `FastMCP` factory |
| [`src/duplex_pipeline.py`](src/duplex_pipeline.py) | Upstream `BargeInFenceProcessor` + downstream `AssistantTurnAssembler` dual-processor full-duplex pipeline and async MCP bridge |
| [`src/stereo_forensics.py`](src/stereo_forensics.py) | 16 kHz single-clock stereo forensics on bundled real WAVs, 300–400 ms grey-zone event logging, and `ERLE < 20 dB` fail-closed blocking |
| [`src/run_agent.py`](src/run_agent.py) | CLI entry point supporting `--mode cpu-offline`, `local-open`, and `cloud-pipecat` |
| [`tests/__init__.py`](tests/__init__.py) | Test subpackage initialization |
| [`tests/test_ws01_smoke.py`](tests/test_ws01_smoke.py) | 6 smoke tests covering word-level rollback, loopback MCP, dual-processor pipeline, stereo forensics, CLI, and Audio Pack v2 resolution |

## Quick Run and Unit Test Verification

Run from the repository root (requires only the repository `.venv`; runtime ~1–2 s):

```bash
# 1. Zero-GPU offline check of the full-duplex pipeline and stereo forensics (exit code 0, overall_passed: true in JSON)
.venv/bin/python workshops/01_voice_agent_duplex/src/run_agent.py --mode cpu-offline

# 2. Run all 6 unit tests for this workshop
.venv/bin/python -m unittest discover -s workshops/01_voice_agent_duplex/tests -v
```

Offline self-checks resolve bundled real speech assets automatically via [`../conftest.py`](../conftest.py). To inspect local open-source or cloud Pipecat dependency and environment readiness, switch `--mode` to `local-open` or `cloud-pipecat`.

## Companion Reading and Related Links

- Workshops overview: [`workshops/README_EN.md`](../README_EN.md)
- Handbook 07 Workshop 1 walkthrough: [HB-07 · Workshop 1: Sub-400 ms Full-Duplex Voice Agent and Async MCP](../../codes/chapters/ch00/research_en/07_capstone_voice_agent_and_omni_sft.md#ws-01)
- Related engineering handbook: [HB-04 · Streaming Serving, Edge Engines, and Voice Agent Source Analysis](../../codes/chapters/ch00/research_en/04_serving_edge_and_voice_agents.md)
- Linked textbook chapters: [Chapter 18 · Full-Duplex Real-Time Interaction Foundations](../../chapters_en/18_full-duplex-16step-webrtc-svad.md), [Chapter 19 · Full-Duplex Dialogue Architectures (Part I): Parallel Dual-Stream, Time-Division Multiplexing, and Codec-Free Continuous Streams](../../chapters_en/19_full-duplex-parallel-tdm-continuous.md), [Chapter 21 · Real-Time Voice Agent Architecture, Production Edge Cases, and System Selection](../../chapters_en/21_voice-agents-frameworks-edge-cases.md)
