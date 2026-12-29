# Handbook 07: End-to-End Full-Duplex Voice Agent, Omni SFT and Thinker RL Safety Capstone (HB-07)

🌐 [简体中文](../research/07_capstone_voice_agent_and_omni_sft.md) ｜ **English**

> **Beginner Four-Question Orientation Card**
>
> - **When to read**: Read this once you grasp core chapters and want to wire codecs, full-duplex dialogue, bilingual SFT, Thinker RL/safety guardrails, streaming serving, and live microphone capture into testable code.
> - **What you gain**: Run **five real, importable repositories (`workshops/01..05/`, 28 smoke tests: `6+5+5+6+6`)** and the 100-LOC live-mic prototype [`codes/recipes/live_mic_100loc.py`](../../../recipes/live_mic_100loc.py) on a laptop CPU, then scale to GPUs alongside `CAP-01..16` and `codes/recipes/r01..r08`.
> - **10-minute minimal path**: No GPU or cloud API key needed. Run `.venv/bin/python scripts/omni_lab.py workshop smoke` (28 tests), then execute all five `--mode cpu-offline` runners and `live_mic_100loc.py --mode dry-run`.
> - **What to skip first**: If you only need one low-level module or training flag, read `HB-01`–`HB-06` first and return here for end-to-end integration.

> **Information cutoff: 2026-12-25 (v3.0 calibrated)**. This handbook is the master guide to the top-level [`workshops/01..05/`](../../../../workshops/README_EN.md) engineering suite, replacing bulky static Markdown listings. All logic, YAML configs, local loopback fixtures, and 28 non-circular smoke tests run on disk against real bundled WAV audio, with chapter references calibrated to the v3.0 eight-volume numbering (noting legacy equivalents).
>
> **Environment and Evidence**: Every `cpu-offline` path and `live_mic_100loc.py --mode dry-run` uses only the root `.venv` (Python stdlib + NumPy). GPU and real-time voice extensions run in separate `uv` venvs. Badges follow [`README.md`](README.md) (`[A-Source Verified]`, `[B-Official Docs & Paper]`, `[C-Isolated GPU Recipe]`), and licenses match [`SOURCES.lock.json`](../SOURCES.lock.json) (278 repos) and [HB-06](06_benchmarks_errata_and_licenses.md#sec-3-3) `L01`–`L29`.

---

<a name="sec-1"></a>

## 1. Overview, Five-Workshop Topology and Hardware Tiers

<a name="sec-1-1"></a>

### 1.1 Five-Workshop End-to-End Pipeline

The five workshops chain **full-duplex dialogue → acoustic and Four-Red-Lines CI → curation, SFT and stitching → streaming capacity and E-stop → Thinker RL/MGRD and SARSteer safety red-teaming**, sharing real WAV resolution and `ws01`–`ws05` package setup in [`workshops/conftest.py`](../../../../workshops/conftest.py):

![Base end-to-end topology of the first four zero-GPU engineering workshops (Workshop 1–4; see the five-workshop pipeline below and HB-03 diagram for Workshop 5)](../../../../figures_en/svg/svg_arch_hb07_four_workshops_capstone_map.svg)

Trace the shared audio bus across all five workshops. `workshops/conftest.py` resolves `assets/audio/v2/` first and falls back automatically to the 18 bundled 16 kHz PCM16 voice masters. This bus drives `ws01` dual-processor barge-in, `ws02` measured-JSON Four-Red-Lines CI, `ws03` 50% text replay with three-tower shard stitching, and `ws04` hop-normalized `RTF_hop`, watermark washing, and factory E-stop gates. Version 3.0 adds `ws05` for Thinker varlen packing, six RLVR optimizers, MGRD counterfactual unblinding, and SARSteer red-teaming to close the loop.

> **Failure boundary**: Every workshop enforces fail-closed verification. Replacing measured WAV JSON with hardcoded dummy dictionaries, launching `--omni` without `ws03` Talker shard stitching, skipping `ws05` `cu_seqlens` isolation or `AR-01..08` safety gates, or presenting offline simulations as verified hardware playback or human trials is rejected immediately by the rubric and CI gates.

```text
  [Real WAV Assets] assets/audio/v2/ (primary) + codes/recipes/live_mic_100loc.py (16 kHz live-mic demo)
         │          └──▶ fallback assets/audio/real_voice/downloaded/ (18 x 16kHz PCM16)
         │
         ├──▶ Workshop 1 (01_voice_agent_duplex, 6 smoke)
         │      Sub-400 ms Full-Duplex Voice Agent + Async MCP
         │      Input ─▶ BargeInFenceProcessor ─▶ LLM + Loopback MCP
         │                   └─▶ AssistantTurnAssembler ─▶ TTS ─▶ Single-clock stereo forensics (ERLE>=20dB)
         │
         ├──▶ Workshop 2 (02_codec_eval_and_redlines, 5 smoke)
         │      Codec Probes, Bilingual MER & Four-Red-Lines CI
         │      Real WAV ─▶ 4-tone f0 / 4-8kHz fricatives / SI-SDR + pinned MER/CER/WER
         │                   └─▶ Measured JSON ─▶ Four Red Lines + Gate 5 SBOM automated fail-closed audit
         │
         ├──▶ Workshop 3 (03_omni_sft_data_and_lora, 5 smoke)
         │      Bilingual Curation, Anti-Forgetting SFT & Talker Stitching
         │      Real WAV dir ─▶ PCM16 clipping / SNR / 16x8 MinHash / 4-layer license ledger
         │                   └─▶ 0% vs 50% text replay backprop ─▶ v0-*/checkpoint-N & Talker+Token2Wav stitch
         │
         ├──▶ Workshop 4 (04_streaming_edge_and_safety, 6 smoke)
         │      Streaming Capacity, Edge Fallback, Watermarks & E-Stop
         │      Hop RTF_hop / KV-FP8 VRAM ledger + spread/latent watermark RVQ wash + PartialSpoof/McAdams + E-stop
         │
         └──▶ Workshop 5 (05_thinker_rl_and_safety, 6 smoke, v3.0 new)
                Thinker Packing, Six RLVR Optimizers, MGRD/DuplexPO & SARSteer Red Team
                cu_seqlens block-diagonal mask + labels=-100 ─▶ GRPO/Dr.GRPO/DAPO/GSPO/CISPO/SAPO + KL k3
                  └─▶ MGRD unblinding + DuplexPO critical window ─▶ SARSteer SVD null-space + AR-01..08 + sarcasm WAV
```

<a name="sec-1-2"></a>

### 1.2 Workshop Directory, v3.0 Chapter Links and Hardware Tiers

| Workshop (Smoke) | Code Directory | Linked v3.0 Chapters (Legacy) and Handbooks | Tier 0 (Laptop CPU, Free) | Tier 1 (24 GiB GPU) / Tier 2 (Multi-GPU) |
| :--- | :--- | :--- | :--- | :--- |
| **WS 1 · Duplex & MCP** (`6`) | [`workshops/01_voice_agent_duplex/`](../../../../workshops/01_voice_agent_duplex/README.md) | `V3 Ch18–21`, `Ch39` (legacy `Ch9–10, 22`), [HB-04](04_serving_edge_and_voice_agents.md#sec-7) | Loopback MCP + dual-processor barge-in + real WAV stereo forensics | Pipecat / Daily WebRTC + local or cloud STT/LLM/TTS |
| **WS 2 · Codec & Red-Lines CI** (`5`) | [`workshops/02_codec_eval_and_redlines/`](../../../../workshops/02_codec_eval_and_redlines/README.md) | `V1 Ch06–08`, `V3 Ch17`, `V5 Ch31–34` (legacy `Ch3–4, 15`), [HB-01](01_codecs_and_tokenizers.md#sec-3), [HB-06](06_benchmarks_errata_and_licenses.md#sec-1-1) | Real WAV 4-tone $f_0$ / fricatives / SI-SDR + bilingual MER + JSON CI | Real codec outputs + paired human CMOS panel JSON |
| **WS 3 · Curation, SFT & Stitch** (`5`) | [`workshops/03_omni_sft_data_and_lora/`](../../../../workshops/03_omni_sft_data_and_lora/README.md) | `V4 Ch23–24` (legacy `Ch11–12`), [HB-03](03_training_sft_and_rl_recipes.md#sec-2-4) | Real WAV curation/LSH/license + NumPy 0%/50% replay + mock shard stitch | `ms-swift` two-stage `Qwen2.5-Omni-7B` LoRA + real Talker shard stitch |
| **WS 4 · Serving, Edge & Safety** (`6`) | [`workshops/04_streaming_edge_and_safety/`](../../../../workshops/04_streaming_edge_and_safety/README.md) | `V3 Ch22`, `V4 Ch28`, `V6 Ch37` (legacy `Ch14, 16, 19`), [HB-04](04_serving_edge_and_voice_agents.md#sec-5-2) | Hop `RTF_hop` + 24 GiB FP8 ledger + RVQ watermark wash + PartialSpoof/McAdams + E-stop | `vLLM-Omni` / `SGLang-Omni` FP8 + `sherpa-onnx` / `llama.cpp-omni` edge fallback |
| **WS 5 · Thinker RL & Safety** (`6`) | [`workshops/05_thinker_rl_and_safety/`](../../../../workshops/05_thinker_rl_and_safety/README.md) | `V2 Ch16`, `V4 Ch23–27` (legacy `Ch7, 11–13, 16`), [HB-03](03_training_sft_and_rl_recipes.md#sec-1), [HB-06](06_benchmarks_errata_and_licenses.md#sec-3-4) | `cu_seqlens` packing + `labels=-100` + six RLVR/KL $k_3$ + MGRD/DuplexPO + SARSteer/`AR-01..08` | Connect `codes/recipes/r03_qwen_omni_grpo_mgrd_a800.py` and `r07_sarsteer_audiosae_guard_a800.py` |

<a name="sec-1-3"></a>

### 1.3 Four-Stage Progression and One-Command Verification

| Stage | Hardware & Time | Commands & Actions | Quantitative Pass Gate |
| :--- | :--- | :--- | :--- |
| **Stage A · Offline CPU Loop** | Laptop CPU, `< 5 min` | Run all 5 workshop smoke tests + 5 `--mode cpu-offline` scripts + `live_mic_100loc.py --mode dry-run` | **All 28 smoke tests pass (`6+5+5+6+6`)**; all 5 report `overall_passed = true` |
| **Stage B · Fail-Closed Drills** | Laptop CPU, `15–30 min` | Trigger WS 1 echo, WS 2 INT4+NC taint, WS 3 0% replay & missing shard, WS 4 overspeed E-stop, WS 5 cross-sample leak & MGRD blind probe | Every fault probe blocks fail-closed and writes `300–400 ms` grey-zone and red-team JSON |
| **Stage C · Loopback & Single GPU** | Headset / `1×24 GiB` or `1×A800` | Run WS 1 MCP + `live_mic_100loc.py --mode live`; run WS 3 YAMLs and `r02`/`r03`/`r07` recipes | Live stereo `ERLE >= 20 dB`; Stage 2 loads Stage 1 `checkpoint-best`; text drop `<= 1.5 pp` |
| **Stage D · Production Sign-Off** | `A800` BF16 / `H100` FP8 / Edge | Serve `vllm serve --omni` and probe with WS 4 `--mode vllm-probe`, WS 5 `AR-01..08`, and `eval_bench.py` | `RTF_hop < 0.70`, `TTFA p95 <= 400 ms`, all 5 workshops and `AR-01..08` green, untested tiers `"unverified"` |

Run Stage A from the repository root:

```bash
# Run all 28 smoke tests across all 5 workshops (6+5+5+6+6; unified CLI or unittest)
.venv/bin/python scripts/omni_lab.py workshop smoke
.venv/bin/python -m unittest discover -s workshops -v

# Execute all 5 pure-CPU offline loops plus the 100-LOC live-mic VAD prototype against real bundled WAVs
.venv/bin/python workshops/01_voice_agent_duplex/src/run_agent.py --mode cpu-offline
.venv/bin/python workshops/02_codec_eval_and_redlines/src/run_eval_suite.py --mode cpu-offline
.venv/bin/python workshops/03_omni_sft_data_and_lora/src/run_sft_workflow.py --mode cpu-offline
.venv/bin/python workshops/04_streaming_edge_and_safety/src/run_edge_gate.py --mode cpu-offline
.venv/bin/python workshops/05_thinker_rl_and_safety/src/run_thinker_rl_safety.py --mode cpu-offline
.venv/bin/python codes/recipes/live_mic_100loc.py --mode dry-run
```

> **Audio Asset Auto-Resolution and Interactive Warm-Up**
>
> - [`workshops/conftest.py`](../../../../workshops/conftest.py) resolves `assets/audio/v2/` first and falls back transparently to the 18 bundled 16 kHz PCM16 masters in [`assets/audio/real_voice/downloaded/`](../../../../assets/audio/real_voice/MANIFEST.json).
> - Build intuition before reading code with [Lab 4: Duplex Latency and Barge-In](../../../../assets/readme/lab/lab04_duplex_latency_bargein.html?lang=en) (`RTF_tts` vs. phantom ratio), [Lab 6: Quantization VRAM and Vocoder Distortion](../../../../assets/readme/lab/lab06_quantization_vram_spatial.html?lang=en), and [`Sim-21`](../../../../assets/readme/lab/sim21_token_packing_mask_formats.html?lang=en) (`cu_seqlens` packing and `labels=-100` masks).

---

<a name="sec-2"></a>

## 2. Five Workshops, Live-Mic Prototype and Verified Baselines

<a id="ws-01"></a>

<a name="sec-2-1"></a>

### 2.1 Workshop 1: Sub-400 ms Full-Duplex Voice Agent and Async MCP (`[B-Official Docs and Paper]` / `[C-Isolated GPU Recipe]`)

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

### 2.2 Workshop 2: Codec Probes, Bilingual MER and Four-Red-Lines CI (`[B-Official Docs and Paper]` / `[C-Isolated GPU Recipe]`)

Workshop 2 turns the book's Four Audio Evaluation Red Lines and Gate 5 compliance into file-driven CI: real WAV probes and a pinned normalizer write JSON artifacts first, and the auditor validates those files independently with zero hardcoded dummy metrics.

| Module File | Core Responsibility & Engineering Contract |
| :--- | :--- |
| [`mer_normalizer.py`](../../../../workshops/02_codec_eval_and_redlines/src/mer_normalizer.py) | `PinnedBilingualNormalizer` (`omni-bilingual-norm-v1.0` + SHA-256 fingerprint) applies identical NFKC and contraction rules to reference and hypothesis, outputting MER, CER, WER, and word-level DP diff |
| [`acoustic_probes.py`](../../../../workshops/02_codec_eval_and_redlines/src/acoustic_probes.py) | Reads `zh_four_tones.wav` and `zh_female_clean.wav` in pure NumPy to compute Mandarin 4-tone $f_0$ RMSE (cents), 4–8 kHz `fricative_keep`, and zero-mean SI-SDR (dB) |
| [`redlines_ci.py`](../../../../workshops/02_codec_eval_and_redlines/src/redlines_ci.py) | `audit_metrics_file()` checks Red Lines 1–4 and Gate 5 from measured JSON, reporting both workshop SER `<= 2.0 pp` and strict App B `<= 1.5 pp` thresholds and blocking field conflicts |
| [`run_eval_suite.py`](../../../../workshops/02_codec_eval_and_redlines/src/run_eval_suite.py) / [`test_ws02_smoke.py`](../../../../workshops/02_codec_eval_and_redlines/tests/test_ws02_smoke.py) | Supports `--mode cpu-offline` measurement and `--metrics-json <path>` auditing of external runs plus 5 smoke tests |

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

### 2.3 Workshop 3: Bilingual Curation, Anti-Forgetting Tiny SFT and Talker Stitching (`[A-Source Verified]` / `[C-Isolated GPU Recipe]`)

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

### 2.4 Workshop 4: Streaming Capacity, Edge Fallback, Watermarks and E-Stop Safety (`[B-Official Docs and Paper]` / `[C-Isolated GPU Recipe]`)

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

<a id="ws-05"></a>

<a name="sec-2-5"></a>

### 2.5 Workshop 5: Thinker Packing, Six RLVR Optimizers, MGRD/DuplexPO and SARSteer Safety Red Team (`[A-Source Verified]` / `v3.0` New)

Workshop 5 ([`workshops/05_thinker_rl_and_safety/`](../../../../workshops/05_thinker_rl_and_safety/README.md)) closes the final mathematical and safety verification gates for Thinker post-training (`V4 Ch23–27`) and connects directly to stations S04–S06 of `codes/omni_mini/`. For KL regularization, the suite verifies exact finite-difference parity of Schulman's unbiased non-negative $k_3$ KL estimator:

$$
\hat{D}_{\mathrm{KL}}^{(k_3)}(r) = (r - 1) - \ln r, \qquad r = \frac{\pi_\theta(y \mid x)}{\pi_{\mathrm{ref}}(y \mid x)} \tag{H7-1}
$$

In this estimator, $\hat{D}_{\mathrm{KL}}^{(k_3)}(r)$ denotes the non-negative unbiased KL penalty, $r$ denotes the probability ratio between the active and reference policies for response $y$ given input $x$, $\pi_\theta(y \mid x)$ denotes the trainable policy probability, and $\pi_{\mathrm{ref}}(y \mid x)$ denotes the frozen reference policy probability.

| Module File | Core Responsibility and Engineering Contract |
| :--- | :--- |
| [`packing_and_masking.py`](../../../../workshops/05_thinker_rl_and_safety/src/packing_and_masking.py) | Verifies `cu_seqlens` block-diagonal causal packing parity against unbatched forwards (`max_abs_diff < 10^{-12}`), counts cross-sample leakage pairs, and verifies zero gradient yet positive attention on `labels = -100` audio prefixes |
| [`rlvr_and_duplexpo.py`](../../../../workshops/05_thinker_rl_and_safety/src/rlvr_and_duplexpo.py) | Verifies GRPO, Dr.GRPO, DAPO, GSPO, CISPO, SAPO, and KL $k_3$ analytic vs. finite-difference gradients, MGRD counterfactual stripping of text-shortcut samples, and DuplexPO frame-level critical-window gating |
| [`sarsteer_and_redteam.py`](../../../../workshops/05_thinker_rl_and_safety/src/sarsteer_and_redteam.py) | Implements economy-SVD null-space SARSteer orthogonal safety steering and executes fail-closed `AR-01`–`AR-08` audio red-team auditing |
| [`run_thinker_rl_safety.py`](../../../../workshops/05_thinker_rl_and_safety/src/run_thinker_rl_safety.py) / [`test_ws05_smoke.py`](../../../../workshops/05_thinker_rl_and_safety/tests/test_ws05_smoke.py) | Loads real bundled sarcasm WAVs (`sarcasm_zh_ironic.wav` and `sarcasm_zh_sincere.wav`) for JSON reporting with 6 non-circular smoke tests (`WS05-01`–`WS05-06`) |

- **Verified CPU baseline (`--mode cpu-offline`)**: With `cu_seqlens = [0, 4, 10]`, packing yields `31` valid attention pairs, `24` leaked pairs if unmasked, and `< 10^{-12}` parity error against split forwards. On `labels = -100`, prefix gradient max-abs is `0.0`, reply gradient $L_2$ is `0.411349`, and minimum reply-to-prefix attention is `0.18164`. KL $k_3$ equals `0.130812` (gradient error `< 10^{-10}`); Dr.GRPO eliminates length bias; DAPO clips on `[0.8, 1.28]` and drops zero-variance groups; CISPO preserves gradient coefficient `0.6` at the clip boundary; SAPO ($\tau = 4.0$) matches finite differences within `< 10^{-9}`. MGRD strips one text-shortcut blind answer (`1.0` to `0.0`), DuplexPO restricts non-zero gradients strictly to `[10, 14)`, SARSteer holds `< 10^{-12}` orthogonality error with `0.0%` benign false refusal and `100%` harm detection, all `AR-01`–`AR-08` rules pass, and real sarcasm WAVs (`3.138 s` vs. `1.216 s`) verify shared RMS `0.12589`.
- **GPU recipe bridge**: On `1×A800-80GB` (`sm_80` / BF16 / CUDA 12.4), scale directly via [`codes/recipes/r03_qwen_omni_grpo_mgrd_a800.py`](../../../recipes/r03_qwen_omni_grpo_mgrd_a800.py) and [`codes/recipes/r07_sarsteer_audiosae_guard_a800.py`](../../../recipes/r07_sarsteer_audiosae_guard_a800.py).

<a name="sec-2-6"></a>

### 2.6 100-LOC Live Microphone Chunked VAD Prototype (`codes/recipes/live_mic_100loc.py`, `[A-Source Verified]`)

[`codes/recipes/live_mic_100loc.py`](../../../recipes/live_mic_100loc.py) implements a `< 120`-line pure-stdlib + NumPy `16 kHz` chunked VAD and fixed-capacity ring buffer (`RingBufferVAD`) bridging offline testing to live microphone capture before Workshop 1 deployment:

- **Deterministic CPU baseline (`--mode dry-run`)**: Processes `1.8 s` of synthetic `16 kHz` audio in `320`-sample (`20.0 ms`) chunks (`90` chunks processed, `16,000`-sample ring buffer peak fill), detecting `46` speech chunks (`speech_start = 0.4 s`, `speech_end = 1.32 s`) via RMS/ZCR thresholding with 6-frame hangover.
- **Live capture with fail-closed guard (`--mode live`)**: Lazily imports optional `sounddevice` for real microphone callbacks and exits fail-closed with code `3` and JSON guidance when absent, keeping the zero-GPU root `.venv` untouched.
- **Eight GPU production recipes (`codes/recipes/r01..r08`)**: Cover Whisper LoRA (`r01`), Qwen-Omni Thinker SFT (`r02`), GRPO+MGRD (`r03`), Parakeet-TDT streaming export (`r04`), DiariZen+ReDimNet diarization (`r05`), vLLM-Omni serving (`r06`), SARSteer+AudioSAE guardrails (`r07`), and codec/vocoder heterogeneous quantization (`r08`).

---

<a name="sec-3"></a>

## 3. Two Critical Engineering Pitfalls and Six-Layer Triage Map

<a name="sec-3-1"></a>

### 3.1 Pitfall 1: Single-Processor Break → Decoupled Upstream Fence and Downstream Assembler

Early prototypes placed barge-in interception and turn registration inside a single upstream `BargeInFenceProcessor` ahead of the LLM. In real streaming pipelines, downstream `LLMTextFrame` chunks never flow back upstream, so `rollback.start_turn` misses real text, word timings, and `item_id` bindings, forcing crude character-ratio truncation.

[`duplex_pipeline.py`](../../../../workshops/01_voice_agent_duplex/src/duplex_pipeline.py) closes this gap with a **decoupled dual-processor topology**:

1. **Upstream `BargeInFenceProcessor` (user aggregator → LLM)**: Captures `InterruptionFrame` immediately, deduplicates network retries by `event_id` so `GenerationFence` never double-increments, marks in-flight MCP calls `superseded`, and drops stale fillers.
2. **Downstream `AssistantTurnAssembler` (LLM → TTS)**: Aggregates real streamed `LLMTextFrame` chunks, attaches word timings and a unique `item_id`, writes both `LLMContext` and `PhantomRollbackController`, and forwards `TTSSpeakFrame`. When barge-in returns `item_id` and integer `played_ms`, truncation cuts cleanly on word boundaries.

<a name="sec-3-2"></a>

### 3.2 Pitfall 2: `ENABLE_AUDIO_OUTPUT=0` Missing Talker Shards → Auto-Resolve and Stitch

Fine-tuning `Qwen2.5-Omni-7B` on `24 GiB` GPUs or under DeepSpeed ZeRO-3 requires `ENABLE_AUDIO_OUTPUT=0` so unused Talker weights do not deadlock gradient synchronization (see [HB-03](03_training_sft_and_rl_recipes.md#sec-2-4) §2.4). That guard triggers two deployment traps:

1. **Checkpoint path drift**: `ms-swift` writes timestamped `v0-YYYYMMDD-HHMMSS/checkpoint-N` folders without creating `checkpoint-best`, breaking hardcoded Stage 2 or export paths.
2. **Missing audio towers**: Merged weights contain only `thinker.*` tensors; launching `vllm serve --omni` crashes because `talker.*` and `token2wav.*` shards are absent.

[`resolve_and_stitch.py`](../../../../workshops/03_omni_sft_data_and_lora/src/resolve_and_stitch.py) makes both bridges fail-closed: `resolve_swift_checkpoint()` parses `trainer_state.json` (`best_model_checkpoint`, or latest step) to refresh `checkpoint-best`, and `stitch_talker_and_token2wav()` copies base `talker.*` and `token2wav.*` shards under isolated filenames, restores `enable_audio_output = true`, and verifies every tower key and SHA-256.

![Generative denoising and quantization artifact boundary](../../../../figures_en/fig162_ch15_gen_se_hallucination_urgent.png)

<a name="sec-3-3"></a>

### 3.3 Workshop Fault Map to Appendix B Six-Layer Triage

Following upstream-physical-first attribution, map recurring failures straight to Appendix B (`V7 Ch39` [`39_appendix-triage-and-review.md`](../../../../chapters_en/39_appendix-triage-and-review.md#sec-39-2) §B.2):

| Triage Layer (`L0–L5` ↔ App B) | Typical Failure | Appendix B Fault Code | First Probe & Fix |
| :--- | :--- | :--- | :--- |
| **`L0` ↔ Layer 1** Client Acoustics | 200 ms self-barge-in; Bluetooth fricatives vanish | `AEC_REFERENCE_BYPASS`<br>`HFP_OR_PSTN_NARROWBAND` | Run WS 1 `stereo_forensics.py` (`ERLE < 20 dB`) and `live_mic_100loc.py`; apply [HB-04](04_serving_edge_and_voice_agents.md#sec-7-3) §7.3 `<audio>` fix |
| **`L1` ↔ Layer 2** Front-End / Vocoder | Chunk clicks; flat tones or lost fricatives | `VOCODER_CHUNK_BOUNDARY_CLICK`<br>`CODEC_TONAL_F0_COLLAPSE` | Run WS 2 `acoustic_probes.py` for 4-tone $f_0$ & 4–8 kHz energy; keep vocoder tail FP16 |
| **`L2` ↔ Layer 3** Backbone & KV | Long-call OOM or sliding-window drift | `KV_PRESSURE_OR_ROPE_SHIFT_BUG` | Check WS 4 `streaming_rtf_bench.py` `GiB` ledger; enable FP8 KV & prefix caching |
| **`L3` ↔ Layer 4** Data & Alignment | Post-SFT text crash, packing leak, or shortcut gaming | `REWARD_HACKING_PROSODY_COLLAPSE` | Run WS 3 50% text replay and WS 5 `packing_and_masking.py` / MGRD / SARSteer gates |
| **`L4` ↔ Layer 5** Duplex & Tools | Phantom context claims; stale MCP replies | `BARGEIN_ROLLBACK_OR_STALE_TOOL_RACE`<br>`V2V_TAIL_LATENCY_AMPLIFICATION` | Verify WS 1 dual-processor `item_id`, `event_id` dedup, and `GenerationFence` |
| **`L5` ↔ Layer 6** Serving & Cost | Post-quant SER cliff; multi-turn bill surge | `QUANT_LEXICAL_BLINDSPOT_OR_VOCODER_CLIFF`<br>`QUADRATIC_PREFIX_CACHE_MISS_BILL_SHOCK` | Run WS 2 `redlines_ci.py` & WS 1 cache audit; freeze static system prompt prefix |

---

<a name="sec-4"></a>

## 4. Capstone Grading Rubric, Reflection and `CAP-01..16` Index

<a name="sec-4-1"></a>

### 4.1 Six-Dimension Capstone Acceptance Rubric

| Dimension | Blocking Condition (Red) | Tier-0 CPU Pass Bar | Production-Ready Bar |
| :--- | :--- | :--- | :--- |
| **1. Duplex & Rollback** | Missing `AssistantTurnAssembler` or retry double-bumps epoch | All 6 `ws01` tests pass; `barge_in_generation = 1`; stale MCP `superseded` | Live stereo `v2v_ms p95 <= 400 ms`, barge-in `<= 250 ms`, BC FIR `< 5%` |
| **2. Acoustic & AEC Audit** | Passes without `pre_aec_echo` or drops `300–400 ms` grey zone | Real WAV `erle_db >= 20 dB` passes; high echo blocks; grey zone logged | Browser, iOS, and Bluetooth HFP verified `ERLE >= 20 dB` with device matrix |
| **3. Codec & Red-Lines CI** | Hardcodes fake dicts or passes `vocoder_tail_dtype = "INT4"` | All 5 `ws02` tests pass; real WAV JSON drives CI; bad quant & NC taint fail-closed | Holdout bilingual `MER <= 8.0%` (`>= 1 pp` gain) & blind `CMOS >= -0.05` |
| **4. Curation, Replay & Stitch** | Missing clipping check, text drop `> 1.5 pp`, or unstitched `--omni` | All 5 `ws03` tests pass; 0% vs. 50% replay reproduced; 3-tower stitch passes | 500 real clips license-audited; stitched 3-tower weights boot in `vllm serve` |
| **5. Serving, Thinker RL & Safety** | Misses RVQ washout, voice replaces E-stop, packing leaks, or `AR-01..08` fails | All 6 `ws04` + 6 `ws05` tests pass; `RTF_hop < 0.70`; SARSteer `0%` false refusal | Multi-stream Prometheus SLOs green; ISO 13850 hardware E-stop & `AR-01..08` active |
| **6. Epistemic Honesty** | Claims offline simulations verify hardware or human trials | Report marks `hardware_playback` & 2 peers `"unverified"` | Synthetic, hardware, human, and assistive logs stored separately with retention rules |

<a name="sec-4-2"></a>

### 4.2 Five Post-Capstone Reflection Questions

After running all five workshops, write 2–3 concise sentences per question grounded in your JSON outputs:

1. **Dual processors and word timings (`V3 Ch21` / legacy `Ch10`)**: Why can an upstream processor alone never capture streamed replies, and what drift do word timestamps fix compared to character-ratio truncation on bilingual speech?
2. **Approximate LSH recall and four-layer licensing (`V4 Ch23` / legacy `Ch11`)**: Why can a probe with exact Jaccard `6/8` still trigger `missed = [1]` in WS 3 `recall_probe`, and how should exact verification pair with LSH?
3. **Text replay and Talker stitching (`V4 Ch24` / `HB-03`)**: Why do `0%` and `50%` text replay diverge so starkly in WS 3, and what step is mandatory before serving a model trained with `ENABLE_AUDIO_OUTPUT=0`?
4. **Physical safety and evaluation red lines (`V4 Ch28`, `V5 Ch31` / legacy `Ch15–16`)**: Why does high-band spread-spectrum watermarking collapse under 4-stage RVQ while latent subband QIM survives, and why can voice E-stop only assist an ISO 13850 hardware switch?
5. **Packing isolation and orthogonal steering (`V2 Ch16`, `V4 Ch25–27`)**: Why must `labels = -100` maintain strictly zero gradient yet strictly positive attention on audio prefixes, and why does SARSteer project into an SVD null space to preserve `0%` benign over-refusal?

<a name="sec-4-3"></a>

### 4.3 Master Index of All 16 System-Design Capstones (`CAP-01`–`CAP-16`, `[A-Source Verified]`)

The Vol.7 unified capstone anthology (`exercises/capstones.md`, combining 12 upgraded legacy capstones with 4 new `v3.0` capstones and 100-point rubrics) aligns directly with Workshops 1–5:

| ID | v3.0 Chapters | Core Architecture Design Problem | Key Quantitative Red Lines | Lineage |
| :-: | :-: | :--- | :--- | :-: |
| `CAP-01` | `V1 Ch02–03` | Multi-hardware capture, `62.5 ppm` SRO drift & dual-path AEC gateway | Front-end `<= 40 ms`, `60 min` lock, `15.63 KiB` | `v3.0` new |
| `CAP-02` | `V1 Ch04–07` | 1,000 h dialect/code-switch streaming ASR (FastConformer/TDT/LLM) | `A800` `32` streams, `<= 320 ms`, `MER <= 8.5%` | `v3.0` new |
| `CAP-03` | `V1 Ch08–09` | Multilingual meeting ASR, hotwords, simultaneous ST & diarization/AVSR | `1×A800` `16` streams, source `<= 450 ms`, `LAAL <= 1.8 s` | Legacy `CAP-04` |
| `CAP-04` | `V2 Ch12–14` | Multi-stream interleaving & Thinker–Talker (TMRoPE/DeltaNet/MoE) | `TTFA <= 260 ms`, `2 fps`, cloud `8` streams + edge `16 GiB` | Legacy `CAP-06` |
| `CAP-05` | `V2 Ch10–11,15–16` | Sarcasm QA anti-Audio-Blind reasoning & AudioSAE/SARSteer defense | `50,000` calls/day, miss `< 8%`, `0` over-refusal | Legacy `CAP-07` |
| `CAP-06` | `V3 Ch17` | Low-bitrate pluggable codec, Split-RVQ Mandarin tones & Talker bus | Encode `<= 80 ms`, vocode `<= 100 ms`, KV `~1 GiB` | Legacy `CAP-03` |
| `CAP-07` | `V3 Ch18` | WebRTC/NetEQ + PBFDAF AEC3 + semantic sVAD 16-step gateway | Stop `<= 180 ms`, turn `<= 280 ms`, backchannel `< 2%` | `v3.0` new |
| `CAP-08` | `V3 Ch19–20` | `200 ms` speakerphone full-duplex architecture & four-layer licenses | `-8 dB/+45 ms` `0` self-barge, stutter `< 5%`, `RTT=320 ms` | Legacy `CAP-09` |
| `CAP-09` | `V3 Ch21` | Cafe full-duplex, `played_ms` rollback & idempotent MCP/SAGA | `5%` packet loss, `P95 <= 500 ms`, `100k min/mo` | Legacy `CAP-10` |
| `CAP-10` | `V3 Ch22` | A800/H100 & edge `200 ms` three-pool serving & heterogeneous quant | `B=32` at 8K, `TTFA <= 200 ms`, `>= 15 GiB` headroom | Legacy `CAP-14` |
| `CAP-11` | `V4 Ch23–24` | 1M h dual-track cleaning, `varlen` packing & 500-clip anti-forgetting SFT | Zero NC taint, `~2%` padding, zero text drop | Legacy `CAP-11` |
| `CAP-12` | `V4 Ch25–26` | Async rollout, six RLVR optimizers & MGRD/AudioRubrics | `4×80 GiB` (7B) / `8×80 GiB` (30B-A3B) | Legacy `CAP-13` |
| `CAP-13` | `V4 Ch27–28` | Thinker defense-in-depth (CADV/AudioGuard/SARSteer) & 7 statutes | Cabin `<= 320 ms`, `0` emergency refusal, post-RVQ $z \ge 5.0$ | `v3.0` new |
| `CAP-14` | `V5 Ch29–34` | Anti-contamination, 2-day MVP & four-layer license eval platform | 3-way isolation, `SIM-o`/paired CMOS, `FAD_∞` | Legacy `CAP-15` |
| `CAP-15` | `V6 Ch35–36` | High-concurrency low-TTFA streaming synthesis (OT-CFM/MaskGCT) | `64` streams, `TTFA <= 180 ms`, `RTF_steady < 0.45` | Legacy `CAP-05` |
| `CAP-16` | `V6 Ch37` | Far-field array bridge, lip-sync avatar & voice-assisted E-stop | `4`-mic coherence, `90 Hz` `[-60,+40] ms`, E-stop `< 50 ms` | Legacy `CAP-19` |

---

## Further Navigation

- Workshop codebase root: [`workshops/README_EN.md`](../../../../workshops/README_EN.md) and shared audio fixture [`workshops/conftest.py`](../../../../workshops/conftest.py); per-workshop guides: [Workshop 1 README](../../../../workshops/01_voice_agent_duplex/README.md), [Workshop 2 README](../../../../workshops/02_codec_eval_and_redlines/README.md), [Workshop 3 README](../../../../workshops/03_omni_sft_data_and_lora/README.md), [Workshop 4 README](../../../../workshops/04_streaming_edge_and_safety/README.md), and [Workshop 5 README](../../../../workshops/05_thinker_rl_and_safety/README.md); 100-LOC live-mic demo [`codes/recipes/live_mic_100loc.py`](../../../recipes/live_mic_100loc.py) and unified capstones `exercises/capstones.md`.
- Companion handbooks: codecs in [HB-01](01_codecs_and_tokenizers.md#sec-1), training and RL in [HB-03](03_training_sft_and_rl_recipes.md#sec-1), serving and AEC fixes in [HB-04](04_serving_edge_and_voice_agents.md#sec-1), 420 exercises and 18 interactive tools in [HB-05](05_exercises_audio_and_labs.md#sec-1), 269 datasets/benchmarks and four-layer licenses in [HB-06](06_benchmarks_errata_and_licenses.md#sec-0), and [HB-00](README.md).
- Linked v3.0 core chapters: [`16_mechanistic-interp-audiosae-steer.md`](../../../../chapters_en/16_mechanistic-interp-audiosae-steer.md), [`18_full-duplex-16step-webrtc-svad.md`](../../../../chapters_en/18_full-duplex-16step-webrtc-svad.md), [`21_voice-agents-frameworks-edge-cases.md`](../../../../chapters_en/21_voice-agents-frameworks-edge-cases.md), [`22_streaming-serving-quant-rollback.md`](../../../../chapters_en/22_streaming-serving-quant-rollback.md), [`23_data-pipelines-omni-pretraining.md`](../../../../chapters_en/23_data-pipelines-omni-pretraining.md), [`24_multimodal-sft-offline-preference.md`](../../../../chapters_en/24_multimodal-sft-offline-preference.md), [`25_audio-online-rl-optimizers.md`](../../../../chapters_en/25_audio-online-rl-optimizers.md), [`26_audio-online-rl-domains.md`](../../../../chapters_en/26_audio-online-rl-domains.md), [`27_audio-llm-safety-guardrails.md`](../../../../chapters_en/27_audio-llm-safety-guardrails.md), [`28_forgery-localization-watermarks.md`](../../../../chapters_en/28_forgery-localization-watermarks.md), [`31_eval-principles-anti-shortcuts.md`](../../../../chapters_en/31_eval-principles-anti-shortcuts.md), [`39_appendix-triage-and-review.md`](../../../../chapters_en/39_appendix-triage-and-review.md), and [`docs/replay-duplex.md`](../../../../docs/replay-duplex.md#english).
- Interactive labs and figures: [Lab 4](../../../../assets/readme/lab/lab04_duplex_latency_bargein.html?lang=en), [Lab 6](../../../../assets/readme/lab/lab06_quantization_vram_spatial.html?lang=en), [`Sim-21`](../../../../assets/readme/lab/sim21_token_packing_mask_formats.html?lang=en), [`fig159`](../../../../figures_en/fig159_ch11_vad_schmitt_empty_feasible.png), [`fig166`](../../../../figures_en/fig166_concept_multistream_sft_mask_antiforget.png), and [`fig162`](../../../../figures_en/fig162_ch15_gen_se_hallucination_urgent.png).
