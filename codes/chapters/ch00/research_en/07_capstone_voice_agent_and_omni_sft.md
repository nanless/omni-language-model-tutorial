# Handbook 07: End-to-End Full-Duplex Voice Agent & Omni SFT Capstone (HB-07)

🌐 [简体中文](../research/07_capstone_voice_agent_and_omni_sft.md) ｜ **English**

> **Beginner Four-Question Orientation Card**
>
> - **When to read**: Read this once you grasp core chapters and want to wire codecs, full-duplex dialogue, bilingual SFT, streaming serving, and watermarking into testable code.
> - **What you gain**: Run four real, importable repositories under [`workshops/`](../../../../workshops/README_EN.md), passing all 20 unit tests and 4 offline loops in under 5 seconds on a laptop CPU before scaling to GPUs.
> - **10-minute minimal path**: No GPU or cloud API key needed. Run `.venv/bin/python -m unittest discover -s workshops -v`, then execute all four `--mode cpu-offline` runners from §1.3.
> - **What to skip first**: If you only need one low-level module or training flag, read `HB-01`–`HB-06` first and return here for end-to-end integration.

> **Information cutoff: 2026-12-25**. This handbook is the master guide to the top-level [`workshops/`](../../../../workshops/README_EN.md) engineering suite, replacing bulky static Markdown listings. All logic, YAML configs, local loopback fixtures, and smoke tests run on disk against real bundled WAV audio.
>
> **Environment & Evidence**: Every `cpu-offline` path uses only the root `.venv` (Python stdlib + NumPy). GPU and real-time voice extensions run in separate `uv` venvs. Badges follow [`README.md`](README.md) (`[A-Source Verified]`, `[B-Official Docs & Paper]`, `[C-Isolated GPU Recipe]`), and licenses match [`SOURCES.lock.json`](../SOURCES.lock.json) and [HB-06](06_benchmarks_errata_and_licenses.md#sec-3-3) `L01`–`L29`.

---

<a name="sec-1"></a>

## 1. Overview, Four-Workshop Topology & Hardware Tiers

<a name="sec-1-1"></a>

### 1.1 Four-Workshop End-to-End Pipeline

The four workshops chain **full-duplex dialogue → acoustic & Four-Red-Lines CI → curation, SFT & stitching → streaming capacity & safety gates**, sharing real WAV resolution and `ws01`–`ws04` package setup in [`workshops/conftest.py`](../../../../workshops/conftest.py):

![End-to-end topology of the four zero-GPU engineering workshops (Workshop 1-4)](../../../../figures_en/svg/svg_arch_hb07_four_workshops_capstone_map.svg)

Trace the shared audio bus across all four workshops. `workshops/conftest.py` resolves `assets/audio/v2/` first and falls back automatically to the 18 bundled 16 kHz PCM16 voice masters, driving `ws01` dual-processor barge-in, `ws02` measured-JSON Four-Red-Lines CI, `ws03` 50% text replay with three-tower shard stitching, and `ws04` hop-normalized `RTF_hop`, watermark washing, and factory E-stop safety gates into one closed loop.

> **Failure boundary**: Every workshop enforces fail-closed verification. Replacing measured WAV JSON with hardcoded dummy dictionaries, launching `--omni` without `ws03` Talker shard stitching, or presenting offline simulations as verified hardware playback or human trials is rejected immediately by the rubric and CI gates.

```text
  [Real WAV Assets] assets/audio/v2/ (primary)
         │          └──▶ fallback assets/audio/real_voice/downloaded/ (18 x 16kHz PCM16)
         │
         ├──▶ Workshop 1 (01_voice_agent_duplex)
         │      Sub-400 ms Full-Duplex Voice Agent + Async MCP
         │      Input ─▶ BargeInFenceProcessor
         │                 (upstream barge-in / event_id dedup / GenerationFence)
         │                   └─▶ LLM + Loopback MCP (0.35 s / 3.0 s filler heartbeat)
         │                         └─▶ AssistantTurnAssembler
         │                               (downstream streaming assembly / word timings / item_id)
         │                               └─▶ TTS ─▶ Single-clock stereo forensics
         │                                     (ERLE>=20dB + 300-400ms grey zone)
         │
         ├──▶ Workshop 2 (02_codec_eval_and_redlines)
         │      Codec Probes, Bilingual MER & Four-Red-Lines CI
         │      Real WAV ─▶ 4-tone f0 cents / 4-8kHz fricatives / SI-SDR
         │                  + pinned MER/CER/WER word diff
         │                   └─▶ Measured JSON
         │                         ─▶ Four Red Lines + Gate 5 SBOM automated fail-closed audit
         │
         ├──▶ Workshop 3 (03_omni_sft_data_and_lora)
         │      Bilingual Curation, Anti-Forgetting SFT & Talker Stitching
         │      Real WAV dir ─▶ PCM16 clipping / SNR / 16x8 MinHash / 4-layer license ledger
         │                   └─▶ 0% vs 50% text replay backprop
         │                         ─▶ v0-*/checkpoint-N resolver & Talker+Token2Wav stitch
         │
         └──▶ Workshop 4 (04_streaming_edge_and_safety)
                Streaming Capacity, Edge Fallback, Watermarks & E-Stop
                Hop RTF_hop / KV-FP8 VRAM ledger + spread/latent watermark RVQ wash
                + PartialSpoof/McAdams + AV/E-stop
```

<a name="sec-1-2"></a>

### 1.2 Workshop Directory, Chapter Links & Hardware Tiers

| Workshop | Code Directory | Linked Chapters & Handbooks | Tier 0 (Laptop CPU, Free) | Tier 1 (24 GiB GPU) / Tier 2 (Multi-GPU) |
| :--- | :--- | :--- | :--- | :--- |
| **WS 1 · Duplex & MCP** | [`workshops/01_voice_agent_duplex/`](../../../../workshops/01_voice_agent_duplex/README.md) | `Ch 9–10`, `Ch 22`, [HB-04](04_serving_edge_and_voice_agents.md#sec-7) | Loopback MCP + dual-processor barge-in + real WAV stereo forensics | Pipecat / Daily WebRTC + local or cloud STT/LLM/TTS |
| **WS 2 · Codec & Red-Lines CI** | [`workshops/02_codec_eval_and_redlines/`](../../../../workshops/02_codec_eval_and_redlines/README.md) | `Ch 3–4`, `Ch 15`, [HB-01](01_codecs_and_tokenizers.md#sec-3), [HB-06](06_benchmarks_errata_and_licenses.md#sec-1-1) | Real WAV 4-tone $f_0$ / fricatives / SI-SDR + bilingual MER + JSON CI | Real codec outputs + paired human CMOS panel JSON |
| **WS 3 · Curation, SFT & Stitch** | [`workshops/03_omni_sft_data_and_lora/`](../../../../workshops/03_omni_sft_data_and_lora/README.md) | `Ch 11–13`, [HB-03](03_training_sft_and_rl_recipes.md#sec-2-4) | Real WAV curation/LSH/license + NumPy 0%/50% replay + mock shard stitch | `ms-swift` two-stage `Qwen2.5-Omni-7B` LoRA + real Talker shard stitch |
| **WS 4 · Serving, Edge & Safety** | [`workshops/04_streaming_edge_and_safety/`](../../../../workshops/04_streaming_edge_and_safety/README.md) | `Ch 14`, `Ch 16`, `Ch 19`, [HB-04](04_serving_edge_and_voice_agents.md#sec-5-2) | Hop `RTF_hop` + 24 GiB FP8 ledger + RVQ watermark wash + PartialSpoof/McAdams + E-stop | `vLLM-Omni` / `SGLang-Omni` FP8 + `sherpa-onnx` / `llama.cpp-omni` edge fallback |

<a name="sec-1-3"></a>

### 1.3 Four-Stage Progression & One-Command Verification

| Stage | Hardware & Time | Commands & Actions | Quantitative Pass Gate |
| :--- | :--- | :--- | :--- |
| **Stage A · Offline CPU Loop** | Laptop CPU, `< 5 min` | Run full unit tests + all 4 `--mode cpu-offline` scripts | All 20 smoke tests pass (`< 5 s`); all 4 report `overall_passed = true` |
| **Stage B · Fail-Closed Drills** | Laptop CPU, `15–30 min` | Trigger WS 1 high echo, WS 2 INT4+NC taint, WS 3 0% replay & missing shard, WS 4 overspeed E-stop | Every fault probe blocks fail-closed and writes `300–400 ms` grey-zone JSON |
| **Stage C · Loopback & Single GPU** | Headset / `1×24 GiB` GPU | Run WS 1 loopback MCP & local stack; run WS 3 Stage 1/2 YAMLs and shard stitcher | Live stereo `ERLE >= 20 dB`; Stage 2 loads Stage 1 `checkpoint-best`; text drop `<= 1.5 pp` |
| **Stage D · Production Sign-Off** | Single-GPU FP8 / Edge | Serve `vllm serve --omni` and probe with WS 4 `--mode vllm-probe` & `--mode onnx-edge` | `RTF_hop < 0.70`, `TTFA p95 <= 400 ms`, all 5 gates green, untested tiers `"unverified"` |

Run Stage A from the repository root:

```bash
# Run all 20 smoke tests across all 4 workshops (unified CLI or unittest; pytest works in isolated envs)
.venv/bin/python scripts/omni_lab.py workshop smoke
.venv/bin/python -m unittest discover -s workshops -v

# Execute all 4 pure-CPU offline end-to-end loops (< 5 s total against real bundled WAVs)
.venv/bin/python workshops/01_voice_agent_duplex/src/run_agent.py --mode cpu-offline
.venv/bin/python workshops/02_codec_eval_and_redlines/src/run_eval_suite.py --mode cpu-offline
.venv/bin/python workshops/03_omni_sft_data_and_lora/src/run_sft_workflow.py --mode cpu-offline
.venv/bin/python workshops/04_streaming_edge_and_safety/src/run_edge_gate.py --mode cpu-offline
```

> **Audio Asset Auto-Resolution & Interactive Warm-Up**
>
> - [`workshops/conftest.py`](../../../../workshops/conftest.py) resolves `assets/audio/v2/` first and falls back transparently to the 18 bundled 16 kHz PCM16 masters in [`assets/audio/real_voice/downloaded/`](../../../../assets/audio/real_voice/MANIFEST.json).
> - Build intuition before reading code with [Lab 4: Duplex Latency & Barge-In](../../../../assets/readme/lab/lab04_duplex_latency_bargein.html?lang=en) (`RTF_tts` vs. phantom ratio) and [Lab 6: Quantization VRAM & Vocoder Distortion](../../../../assets/readme/lab/lab06_quantization_vram_spatial.html?lang=en).

---

<a name="sec-2"></a>

## 2. Four Workshops: Module Contracts & Verified Baselines

<a id="ws-01"></a>

<a name="sec-2-1"></a>

### 2.1 Workshop 1: Sub-400 ms Full-Duplex Voice Agent & Async MCP (`[B-Official Docs & Paper]` / `[C-Isolated GPU Recipe]`)

Workshop 1 uses a 100% commercially permissive stack (Pipecat BSD-2-Clause, Silero VAD MIT, Smart-Turn v3 BSD-2-Clause, MCP MIT) gated on four production SLOs: stereo V2V `p50 <= 320 ms` / `p95 <= 400 ms` / `p99 <= 550 ms`, barge-in stop `p95 <= 250 ms`, backchannel false interruption `< 5%`, far-end single-talk $\mathrm{ERLE} \ge 20\ \mathrm{dB}$, and prefix cache hit `>= 80%`.

| Module File | Core Responsibility & Engineering Contract |
| :--- | :--- |
| [`rollback.py`](../../../../workshops/01_voice_agent_duplex/src/rollback.py) | Truncates unplayed phantom context using TTS word timestamps (`WordTiming`); deduplicates retries by `event_id`; rejects `float` or `bool` `played_ms` |
| [`mcp_server_fixture.py`](../../../../workshops/01_voice_agent_duplex/src/mcp_server_fixture.py) | Standalone loopback order-lookup server from [HB-04](04_serving_edge_and_voice_agents.md#sec-7-2) §7.2 bound to `http://127.0.0.1:<port>/mcp` with zero-dependency JSON-RPC 2.0 and optional `FastMCP` |
| [`duplex_pipeline.py`](../../../../workshops/01_voice_agent_duplex/src/duplex_pipeline.py) | Decoupled dual-processor topology: upstream `BargeInFenceProcessor` intercepts `InterruptionFrame` and stale fillers; downstream `AssistantTurnAssembler` aggregates `LLMTextFrame` with a unique `item_id` |
| [`stereo_forensics.py`](../../../../workshops/01_voice_agent_duplex/src/stereo_forensics.py) | Aligns `zh_female_clean.wav` and `en_female_clean.wav` on one 16 kHz clock; logs `300–400 ms` grey-zone overlaps to JSON; blocks when $\mathrm{ERLE} < 20\ \mathrm{dB}$ or `pre_aec_echo` is missing |
| [`run_agent.py`](../../../../workshops/01_voice_agent_duplex/src/run_agent.py) / [`test_ws01_smoke.py`](../../../../workshops/01_voice_agent_duplex/tests/test_ws01_smoke.py) | Supports `--mode cpu-offline | local-open | cloud-pipecat` plus 6 smoke tests |

![VAD Schmitt hysteresis and dual-threshold feasible region](../../../../figures_en/fig159_ch11_vad_schmitt_empty_feasible.png)

- **Verified CPU baseline (`--mode cpu-offline`)**: Three streamed chunks assemble into 18 words and truncate cleanly at `played_ms = 900` (5 words kept, phantom ratio `0.7222`), while duplicate `event_id` keeps `barge_in_generation = 1`. A slow lookup emits `"Checking now."` before being marked `status = "superseded"`, and the fresh turn returns `status = "ok"`. Stereo forensics on real WAVs measure `erle_db = 22.18`, `barge_stop_p95_ms = 160.0`, `backchannel_fir = 0.0`, `cache_hit_ratio = 0.88`, and `grey_zone_count = 1`; injecting high echo trips `aec_gate = false`.
- **Epistemic boundary & client AEC**: Offline reports keep `hardware_playback`, `human_conversation`, and `assistive_technology` marked `"unverified"`. On real browsers, route playback via `MediaStreamAudioDestinationNode` to an unmuted hidden `<audio>` element per [HB-04](04_serving_edge_and_voice_agents.md#sec-7-3) §7.3 (Chromium Bug 687574); on iOS use `.playAndRecord` + `.voiceChat` with a `1.5 s` ramp; recalibrate VAD on 8 kHz Bluetooth HFP.
- **Tier 1/2 live upgrade**: Install `pipecat-ai[daily,silero,local-smart-turn,deepgram,openai,cartesia]==1.18.0` and `mcp==1.27.0` in an isolated `uv` venv, populate `.env`, and verify with `run_agent.py --mode cloud-pipecat`.

<a id="ws-02"></a>

<a name="sec-2-2"></a>

### 2.2 Workshop 2: Codec Probes, Bilingual MER & Four-Red-Lines CI (`[B-Official Docs & Paper]` / `[C-Isolated GPU Recipe]`)

Workshop 2 turns the book's Four Audio Evaluation Red Lines and Gate 5 compliance into file-driven CI: real WAV probes and a pinned normalizer write JSON artifacts first, and the auditor validates those files independently with zero hardcoded dummy metrics.

| Module File | Core Responsibility & Engineering Contract |
| :--- | :--- |
| [`mer_normalizer.py`](../../../../workshops/02_codec_eval_and_redlines/src/mer_normalizer.py) | `PinnedBilingualNormalizer` (`omni-bilingual-norm-v1.0` + SHA-256 fingerprint) applies identical NFKC and contraction rules to reference and hypothesis, outputting MER, CER, WER, and word-level DP diff |
| [`acoustic_probes.py`](../../../../workshops/02_codec_eval_and_redlines/src/acoustic_probes.py) | Reads `zh_four_tones.wav` and `zh_female_clean.wav` in pure NumPy to compute Mandarin 4-tone $f_0$ RMSE (cents), 4–8 kHz `fricative_keep`, and zero-mean SI-SDR (dB) |
| [`redlines_ci.py`](../../../../workshops/02_codec_eval_and_redlines/src/redlines_ci.py) | `audit_metrics_file()` checks Red Lines 1–4 and Gate 5 from measured JSON, reporting both workshop SER `<= 2.0 pp` and strict App B `<= 1.5 pp` thresholds and blocking field conflicts |
| [`run_eval_suite.py`](../../../../workshops/02_codec_eval_and_redlines/src/run_eval_suite.py) / [`test_ws02_smoke.py`](../../../../workshops/02_codec_eval_and_redlines/tests/test_ws02_smoke.py) | Supports `--mode cpu-offline` measurement and `--metrics-json <path>` auditing of external runs plus 3 smoke tests |

| Gate | Evaluation Scope | Production CI Pass Threshold |
| :--- | :--- | :--- |
| **Red Line 1 · Paired Blind CMOS** | Same-panel blind CMOS (no cross-panel absolute MOS) | `same_panel_blind == true` and `cmos_ci_low >= -0.05` |
| **Red Line 2 · Proxies, MER & `SIM-o`** | Pinned bilingual MER, text retention, 4-tone $f_0$, raw `SIM-o`, judge flip | `mer_pct <= 8.0` (`>= 1 pp` gain), text drop `<= 1.5 pp`, $f_0 < 50\ \mathrm{cents}$, `sim_o >= 0.75`, `judge_flip <= 0.15` |
| **Red Line 3 · Hop-Normalized RTF** | New-hop $\mathrm{RTF}_{\mathrm{hop}}$ and edge $p95$ TTFA | $\mathrm{RTF}_{\mathrm{hop}} < 0.70$ and `ttfa_p95_ms <= 400.0` |
| **Red Line 4 · Quant & Artifact Probes** | Lexical-blindspot SER drop, SI-SDR drop, 4–8 kHz fricatives, vocoder tail | `ser_drop <= 2.0 pp` (App B `<= 1.5 pp`), `si_sdr_drop <= 1.5 dB`, fricatives `>= 90%`, tail `FP16`/`FP32` |
| **Gate 5 · License & Watermark** | Four-layer SBOM vs. [HB-06](06_benchmarks_errata_and_licenses.md#sec-3-3) `L01`–`L29` & post-codec watermark | `sbom_violations == []` and `watermark_survived == true` |

- **Verified CPU baseline (`--mode cpu-offline`)**: Pinned normalizer measures `base_mer = 0.1818` (CER `0.0465` / WER `0.3636`) improving to `sft_mer = 0.0`. Real WAV probes measure FP16 baseline `SI-SDR = 19.20 dB`, $f_0$ `6.33 cents`, fricatives `1.0`; Thinker-FP8 + FP16 vocoder scores `SI-SDR = 18.30 dB` (`-0.90 dB`) and passes CI. The INT4 vocoder + narrowband + `CC-BY-NC-4.0` candidate drops to `SI-SDR = 13.99 dB` and `fricative_keep = 0.238`, tripping both Red Line 4 and Gate 5.

<a id="ws-03"></a>

<a name="sec-2-3"></a>

### 2.3 Workshop 3: Bilingual Curation, Anti-Forgetting Tiny SFT & Talker Stitching (`[A-Source Verified]` / `[C-Isolated GPU Recipe]`)

Workshop 3 covers real WAV curation, four-layer license gating, two-stage `ms-swift` LoRA fine-tuning, checkpoint resolution, and Talker shard stitching. On a laptop CPU (`~0.1 s`), real backpropagation reproduces `0%` text-replay forgetting vs. `50%` replay preservation.

| Module & Config File | Core Responsibility & Engineering Contract |
| :--- | :--- |
| [`stage1_aligner.yaml`](../../../../workshops/03_omni_sft_data_and_lora/configs/stage1_aligner.yaml) / [`stage2_bilingual_lora.yaml`](../../../../workshops/03_omni_sft_data_and_lora/configs/stage2_bilingual_lora.yaml) | Stage 1 freezes LLM/vision to warm up the audio aligner; Stage 2 loads resolved Stage 1 `checkpoint-best` for `r = 16, alpha = 32` LoRA + 50% text replay (`ENABLE_AUDIO_OUTPUT=0`) |
| [`curate_audio_pipeline.py`](../../../../workshops/03_omni_sft_data_and_lora/src/curate_audio_pipeline.py) | Scans real WAVs for unscaled PCM16 clipping and frame SNR, runs 16×8 BLAKE2b-64 MinHash LSH + exact Jaccard `>= 0.75` dedup and eval-leak blocking, and enforces four-layer licenses |
| [`tiny_projector_replay.py`](../../../../workshops/03_omni_sft_data_and_lora/src/tiny_projector_replay.py) | Pure-NumPy shared backbone + audio projector backprop comparing `rho_txt = 0.0` vs. `rho_txt = 0.50` text forgetting under shifted audio SFT |
| [`resolve_and_stitch.py`](../../../../workshops/03_omni_sft_data_and_lora/src/resolve_and_stitch.py) | Resolves `ms-swift` `v0-*/checkpoint-N` into `checkpoint-best` symlink; stitches base `talker.*` and `token2wav.*` shards into merged Thinker weights with SHA-256 verification |
| [`run_sft_workflow.py`](../../../../workshops/03_omni_sft_data_and_lora/src/run_sft_workflow.py) / [`test_ws03_smoke.py`](../../../../workshops/03_omni_sft_data_and_lora/tests/test_ws03_smoke.py) | Supports `--mode cpu-offline | gpu-ms-swift` plus 5 smoke tests |

![Multi-stream SFT masking and text replay anti-forgetting mechanism](../../../../figures_en/fig166_concept_multistream_sft_mask_antiforget.png)

- **Verified CPU baseline (`--mode cpu-offline`)**: Scanning 10 bundled voice WAVs (last clip held out as leak anchor + 4 negative controls) yields `kept = 9, quality = 1, license = 1, eval_leak = 1, dup = 1` and transparently logs LSH recall probe `missed = [1]`. In `103.3 ms`, tiny NumPy backprop starts at `99.58%` text accuracy: `rho_txt = 0.0` hits `99.17%` audio but crashes text to `52.50%` (`-47.08 pp`), whereas `rho_txt = 0.50` hits `99.58%` audio and `100.0%` text. `resolve_and_stitch.py` blocks unstitched Thinker exports and validates all three towers after stitching.
- **Tier 1/2 GPU training**: Install `torch>=2.5`, `ms-swift`, `qwen-omni-utils`, and `deepspeed>=0.15` in an isolated `uv` venv and run `run_sft_workflow.py --mode gpu-ms-swift` to emit the full two-stage `ENABLE_AUDIO_OUTPUT=0` training, resolution, and stitching pipeline.

<a id="ws-04"></a>
<a name="sec-2-4"></a>

### 2.4 Workshop 4: Streaming Capacity, Edge Fallback, Watermarks & E-Stop Safety (`[B-Official Docs & Paper]` / `[C-Isolated GPU Recipe]`)

Workshop 4 audits pre-launch streaming capacity, watermark survival under neural codec washing, anti-spoofing/privacy trade-offs, and physical E-stop clearance, bridging cloud `vLLM-Omni`/`SGLang-Omni` FP8 to edge `sherpa-onnx`/`llama.cpp-omni`.

| Module File | Core Responsibility & Engineering Contract |
| :--- | :--- |
| [`streaming_rtf_bench.py`](../../../../workshops/04_streaming_edge_and_safety/src/streaming_rtf_bench.py) | Measures chunked hop-normalized $\mathrm{RTF}_{\mathrm{hop}}$ and `TTFA` quantiles on real WAVs; computes binary `GiB` 10-min streaming concurrency for BF16 vs. Thinker-FP8 + KV-FP8 (FP16 vocoder) |
| [`watermark_stress.py`](../../../../workshops/04_streaming_edge_and_safety/src/watermark_stress.py) | Compares 4–7 kHz spread-spectrum vs. 400–2800 Hz interleaved latent QIM watermarks on real WAVs under pure-NumPy 4-stage RVQ re-encoding |
| [`spoof_and_privacy.py`](../../../../workshops/04_streaming_edge_and_safety/src/spoof_and_privacy.py) | Splices `zh_female_clean.wav` and `zh_male_clean.wav` for PartialSpoof noise-floor localization; runs Levinson–Durbin LPC McAdams $\alpha$ anonymization sweep |
| [`av_estop_guard.py`](../../../../workshops/04_streaming_edge_and_safety/src/av_estop_guard.py) | Checks ITU-R BT.1359 `[-125, +45] ms`, EBU R37 `[-60, +40] ms`, and Qwen2.5/3-Omni clock grids under $\Delta_{\mathrm{AV}} = t_{\mathrm{vid}} - t_{\mathrm{aud}}$; mixes `ind_machine_fault_real.wav` for factory E-stop clearance |
| [`run_edge_gate.py`](../../../../workshops/04_streaming_edge_and_safety/src/run_edge_gate.py) / [`test_ws04_smoke.py`](../../../../workshops/04_streaming_edge_and_safety/tests/test_ws04_smoke.py) | Supports `--mode cpu-offline | onnx-edge | vllm-probe` plus 6 smoke tests |

- **Verified CPU baseline (`--mode cpu-offline`)**: Hop-normalized `RTF_hop p95 = 0.5160` (`< 0.70`), `TTFA p95 = 262.6 ms` (`<= 400 ms`). On a `24 GiB` GPU for 10-min calls, BF16 uses `16.39 GiB` weights (max `7` streams), while Thinker-FP8 + KV-FP8 (FP16 vocoder) drops weights to `9.31 GiB` (max `31` streams, **`4.43×`** concurrency). Under 4-stage RVQ washing, high-band spread-spectrum BER degrades from `0.0` to `0.5625` (washed out), whereas latent QIM holds `0.0625` (survived). PartialSpoof localizes a `[1100, 2200] ms` splice at `[1150, 1920] ms` (`IoU = 0.70`); McAdams $\alpha \in \{1.0, 0.90, 0.80, 0.72\}$ traces a monotonic shift-intelligibility curve; factory E-stop measures `SNR = 9.71 dB`, passing at `1.4 m/s` (`+0.2102 m` margin) and blocking at `2.4 m/s` (`-0.802 m`) or without ISO 13850 hardware E-stop.
- **Cloud serving & edge fallback probe**:

```bash
# Cloud FP8 serving (point to Workshop 3 stitched dir; drop --omni for text-only)
CUDA_VISIBLE_DEVICES=0 vllm serve output/qwen25_omni_stitched \
  --omni --quantization fp8 --kv-cache-dtype fp8 --enable-prefix-caching --port 8091

# Probe Prometheus TTFA/KV metrics and edge ONNX fallback with Workshop 4
.venv/bin/python workshops/04_streaming_edge_and_safety/src/run_edge_gate.py --mode vllm-probe
.venv/bin/python workshops/04_streaming_edge_and_safety/src/run_edge_gate.py --mode onnx-edge
```

---

<a name="sec-3"></a>

## 3. Two Critical Engineering Pitfalls & Six-Layer Triage Map

<a name="sec-3-1"></a>

### 3.1 Pitfall 1: Single-Processor Break → Decoupled Upstream Fence & Downstream Assembler

Early prototypes placed barge-in interception and turn registration inside a single upstream `BargeInFenceProcessor` ahead of the LLM. In real streaming pipelines, downstream `LLMTextFrame` chunks never flow back upstream, so `rollback.start_turn` misses real text, word timings, and `item_id` bindings, forcing crude character-ratio truncation.

[`duplex_pipeline.py`](../../../../workshops/01_voice_agent_duplex/src/duplex_pipeline.py) closes this gap with a **decoupled dual-processor topology**:

1. **Upstream `BargeInFenceProcessor` (user aggregator → LLM)**: Captures `InterruptionFrame` immediately, deduplicates network retries by `event_id` so `GenerationFence` never double-increments, marks in-flight MCP calls `superseded`, and drops stale fillers.
2. **Downstream `AssistantTurnAssembler` (LLM → TTS)**: Aggregates real streamed `LLMTextFrame` chunks, attaches word timings and a unique `item_id`, writes both `LLMContext` and `PhantomRollbackController`, and forwards `TTSSpeakFrame`. When barge-in returns `item_id` and integer `played_ms`, truncation cuts cleanly on word boundaries.

<a name="sec-3-2"></a>

### 3.2 Pitfall 2: `ENABLE_AUDIO_OUTPUT=0` Missing Talker Shards → Auto-Resolve & Stitch

Fine-tuning `Qwen2.5-Omni-7B` on `24 GiB` GPUs or under DeepSpeed ZeRO-3 requires `ENABLE_AUDIO_OUTPUT=0` so unused Talker weights do not deadlock gradient synchronization (see [HB-03](03_training_sft_and_rl_recipes.md#sec-2-4) §2.4). That guard triggers two deployment traps:

1. **Checkpoint path drift**: `ms-swift` writes timestamped `v0-YYYYMMDD-HHMMSS/checkpoint-N` folders without creating `checkpoint-best`, breaking hardcoded Stage 2 or export paths.
2. **Missing audio towers**: Merged weights contain only `thinker.*` tensors; launching `vllm serve --omni` crashes because `talker.*` and `token2wav.*` shards are absent.

[`resolve_and_stitch.py`](../../../../workshops/03_omni_sft_data_and_lora/src/resolve_and_stitch.py) makes both bridges fail-closed: `resolve_swift_checkpoint()` parses `trainer_state.json` (`best_model_checkpoint`, or latest step) to refresh `checkpoint-best`, and `stitch_talker_and_token2wav()` copies base `talker.*` and `token2wav.*` shards under isolated filenames, restores `enable_audio_output = true`, and verifies every tower key and SHA-256.

![Generative denoising and quantization artifact boundary](../../../../figures_en/fig162_ch15_gen_se_hallucination_urgent.png)

<a name="sec-3-3"></a>

### 3.3 Workshop Fault Map to Appendix B Six-Layer Triage

Following upstream-physical-first attribution, map recurring failures straight to Appendix B ([`22_appendix-guide.md`](../../../../chapters_en/22_appendix-guide.md) §22.3.2):

| Triage Layer (`L0–L5` ↔ App B) | Typical Failure | Appendix B Fault Code | First Probe & Fix |
| :--- | :--- | :--- | :--- |
| **`L0` ↔ Layer 1** Client Acoustics | 200 ms self-barge-in; Bluetooth fricatives vanish | `AEC_REFERENCE_BYPASS`<br>`HFP_OR_PSTN_NARROWBAND` | Run WS 1 `stereo_forensics.py` (`ERLE < 20 dB`); apply [HB-04](04_serving_edge_and_voice_agents.md#sec-7-3) §7.3 `<audio>` fix |
| **`L1` ↔ Layer 2** Front-End / Vocoder | Chunk clicks; flat tones or lost fricatives | `VOCODER_CHUNK_BOUNDARY_CLICK`<br>`CODEC_TONAL_F0_COLLAPSE` | Run WS 2 `acoustic_probes.py` for 4-tone $f_0$ & 4–8 kHz energy; keep vocoder tail FP16 |
| **`L2` ↔ Layer 3** Backbone & KV | Long-call OOM or sliding-window drift | `KV_PRESSURE_OR_ROPE_SHIFT_BUG` | Check WS 4 `streaming_rtf_bench.py` `GiB` ledger; enable FP8 KV & prefix caching |
| **`L3` ↔ Layer 4** Data & Alignment | Post-SFT text math crash or eval leakage | `REWARD_HACKING_PROSODY_COLLAPSE` | Run WS 3 `curate_audio_pipeline.py` & `tiny_projector_replay.py`; restore 50% text replay |
| **`L4` ↔ Layer 5** Duplex & Tools | Phantom context claims; stale MCP replies | `BARGEIN_ROLLBACK_OR_STALE_TOOL_RACE`<br>`V2V_TAIL_LATENCY_AMPLIFICATION` | Verify WS 1 dual-processor `item_id`, `event_id` dedup, and `GenerationFence` |
| **`L5` ↔ Layer 6** Serving & Cost | Post-quant SER cliff; multi-turn bill surge | `QUANT_LEXICAL_BLINDSPOT_OR_VOCODER_CLIFF`<br>`QUADRATIC_PREFIX_CACHE_MISS_BILL_SHOCK` | Run WS 2 `redlines_ci.py` & WS 1 cache audit; freeze static system prompt prefix |

---

<a name="sec-4"></a>

## 4. Capstone Grading Rubric, Reflection & Navigation

<a name="sec-4-1"></a>

### 4.1 Six-Dimension Capstone Acceptance Rubric

| Dimension | Blocking Condition (Red) | Tier-0 CPU Pass Bar | Production-Ready Bar |
| :--- | :--- | :--- | :--- |
| **1. Duplex & Rollback** | Missing `AssistantTurnAssembler` or retry double-bumps epoch | All 6 `ws01` tests pass; `barge_in_generation = 1`; stale MCP `superseded` | Live stereo `v2v_ms p95 <= 400 ms`, barge-in `<= 250 ms`, BC FIR `< 5%` |
| **2. Acoustic & AEC Audit** | Passes without `pre_aec_echo` or drops `300–400 ms` grey zone | Real WAV `erle_db >= 20 dB` passes; high echo blocks; grey zone logged | Browser, iOS, and Bluetooth HFP verified `ERLE >= 20 dB` with device matrix |
| **3. Codec & Red-Lines CI** | Hardcodes fake dicts or passes `vocoder_tail_dtype = "INT4"` | All 3 `ws02` tests pass; real WAV JSON drives CI; bad quant & NC taint fail-closed | Holdout bilingual `MER <= 8.0%` (`>= 1 pp` gain) & blind `CMOS >= -0.05` |
| **4. Curation, Replay & Stitch** | Missing clipping check, text drop `> 1.5 pp`, or unstitched `--omni` | All 5 `ws03` tests pass; 0% vs. 50% replay reproduced; 3-tower stitch passes | 500 real clips license-audited; stitched 3-tower weights boot in `vllm serve` |
| **5. Serving, Watermark & E-Stop** | Misses 4-stage RVQ washout or uses voice to replace hardware E-stop | All 6 `ws04` tests pass; `RTF_hop < 0.70`; latent watermark survives; overspeed blocks | Multi-stream Prometheus SLOs green; independent ISO 13850 hardware E-stop intact |
| **6. Epistemic Honesty** | Claims offline simulations verify hardware or human trials | Report marks `hardware_playback` & 2 peers `"unverified"` | Synthetic, hardware, human, and assistive logs stored separately with retention rules |

<a name="sec-4-2"></a>

### 4.2 Four Post-Capstone Reflection Questions

After running all four workshops, write 2–3 concise sentences per question grounded in your JSON outputs:

1. **Dual processors & word timings (`Ch 10`)**: Why can an upstream processor alone never capture streamed replies, and what drift do word timestamps fix compared to character-ratio truncation on bilingual speech?
2. **Approximate LSH recall & four-layer licensing (`Ch 11`)**: Why can a probe with exact Jaccard `6/8` still trigger `missed = [1]` in WS 3 `recall_probe`, and how should exact verification pair with LSH?
3. **Text replay & Talker stitching (`Ch 12` / `HB-03`)**: Why do `0%` and `50%` text replay diverge so starkly in WS 3, and what step is mandatory before serving a model trained with `ENABLE_AUDIO_OUTPUT=0`?
4. **Physical safety & evaluation red lines (`Ch 15–16` / `Ch 22`)**: Why does high-band spread-spectrum watermarking collapse under 4-stage RVQ while latent subband QIM survives, and why can voice E-stop only assist an ISO 13850 hardware switch?

---

## Further Navigation

- Workshop codebase root: [`workshops/README_EN.md`](../../../../workshops/README_EN.md) and shared audio fixture [`workshops/conftest.py`](../../../../workshops/conftest.py); per-workshop guides: [Workshop 1 README](../../../../workshops/01_voice_agent_duplex/README.md), [Workshop 2 README](../../../../workshops/02_codec_eval_and_redlines/README.md), [Workshop 3 README](../../../../workshops/03_omni_sft_data_and_lora/README.md), and [Workshop 4 README](../../../../workshops/04_streaming_edge_and_safety/README.md).
- Companion handbooks: codecs in [HB-01](01_codecs_and_tokenizers.md#sec-1), training & RL in [HB-03](03_training_sft_and_rl_recipes.md#sec-1), serving & AEC fixes in [HB-04](04_serving_edge_and_voice_agents.md#sec-1), exercises & 17 interactive tools in [HB-05](05_exercises_audio_and_labs.md#sec-1), leaderboards & four-layer licenses in [HB-06](06_benchmarks_errata_and_licenses.md#sec-0), and [HB-00](README.md).
- Linked core chapters: [`10_voice-agent-engineering.md`](../../../../chapters_en/10_voice-agent-engineering.md), [`11_data-engineering-and-multimodal-pretraining.md`](../../../../chapters_en/11_data-engineering-and-multimodal-pretraining.md), [`12_multimodal-sft-and-preference.md`](../../../../chapters_en/12_multimodal-sft-and-preference.md), [`14_streaming-serving-edge.md`](../../../../chapters_en/14_streaming-serving-edge.md), [`15_evaluation-benchmarks-selection.md`](../../../../chapters_en/15_evaluation-benchmarks-selection.md), [`16_safety-watermarking-privacy.md`](../../../../chapters_en/16_safety-watermarking-privacy.md), [`22_appendix-guide.md`](../../../../chapters_en/22_appendix-guide.md), and [`docs/replay-duplex.md`](../../../../docs/replay-duplex.md#english).
- Interactive labs & figures: [Lab 4](../../../../assets/readme/lab/lab04_duplex_latency_bargein.html?lang=en), [Lab 6](../../../../assets/readme/lab/lab06_quantization_vram_spatial.html?lang=en), [`fig159`](../../../../figures_en/fig159_ch11_vad_schmitt_empty_feasible.png), [`fig166`](../../../../figures_en/fig166_concept_multistream_sft_mask_antiforget.png), and [`fig162`](../../../../figures_en/fig162_ch15_gen_se_hallucination_urgent.png).
