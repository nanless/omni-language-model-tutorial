# Appendix B · Full-Stack Fault Triage Overview, 8 Production Failure Cheat Sheets, and 30-Question Audio LLM Review Checklist

🌐 [简体中文](../chapters/39_appendix-triage-and-review.md) ｜ **English**

> **Vol.7 Desk-Side Master Reference**: This appendix belongs to **Vol.7: Exercises and Appendices** (in the book's `1 + 8` nine-volume architecture). It serves **production triage engineers** (60-second fault isolation and 8 failure cheat sheets), **algorithm and systems architects** (`Vol.0`–`Vol.8` reading tracks and 8 diagnostic budget equations), and **paper and system reviewers** (the 30-question sign-off checklist `R-01`–`R-30`). It links directly to [`cascade_triage.py`](../codes/chapters/appendix_b/core/cascade_triage.py) (on-call cards `C01`–`C08` and diagnostics `E22-01`–`E22-12`), [`scripts/omni_lab.py`](../scripts/omni_lab.py) (8 top-level subcommands), and [`codes/recipes/eval_bench.py`](../codes/recipes/eval_bench.py) (the 60-question, 16-angle evaluation CLI).

| Appendix Module | Core Equations | Figures & Interactive Tools | Code Kernels & CLI Entry Points |
|---|---|---|---|
| Full-stack tracks, 40-kernel reproduction, and oral checks ([§B.1](#sec-39-1)) | — | `Lab 5`, `Sim-21`, [Ecosystem Dashboard](../site_en/ecosystem.html#tab-wizard) | `omni_lab.py` 8 subcommands, `toy01..18`, 5 workshops `28` smoke tests |
| Six-layer triage tree and 8 budget equations ([§B.2](#sec-39-2)) | Eqs. `(B-1)`–`(B-8)` | Fig. B-1 (Fig. 141), Fig. B-2 (Fig. 84) | `omni_lab.py run C01..C08 --trace` |
| 8 high-frequency production failure cheat sheets ([§B.3](#sec-39-3)) | Eqs. `(B-1)`–`(B-8)` | Figs. B-3–B-6, `Lab 4` | `codes/kernels/g01..g40_*.py`, `toy01..18` |
| Four-step emergency protocol and Case-10 field logs ([§B.4](#sec-39-4)) | Eqs. `(B-1)`, `(B-2)`, `(B-6)` | Bundled stereo & fricative WAVs | `cascade_triage.py`, `workshops/01..05/` |
| 30-question paper and system review checklist ([§B.5](#sec-39-5)) | Eqs. `(B-4)`, `(B-5)`, `(B-8)` | Fig. B-7, `Sim-12` | `codes/recipes/eval_bench.py --mode dry-run` |
| Cross-chapter diagnostic workbook and verification ([§B.6](#sec-39-6)) | Eqs. `(B-1)`–`(B-8)` | — | [Vol.7 Workbook Index](../exercises_en/README.md) · `omni_lab.py check appendix_b` |

---

<a id="sec-39-1"></a>

## B.1 Full-Stack Reading, Reproduction, and Experiment Triage Guide

The nine-volume (`1 + 8`) textbook spans `Vol.0` (Primer and Quickstart) through `Vol.8` (Source Handbooks), while fast-moving pricing and deprecation calendars live outside print in the Layer-4 directory [`ecosystem/`](../ecosystem/README_EN.md). Before diving in, use the three Guided Tracks below to pick the shortest primary route for your role.

### B.1.1 Three Guided Tracks Quick-Pick Card (Calibrated to Vol.0–Vol.8)

| Guided Track | Target Reader | Required Reading Spine & Hands-On Work | Skip on First Pass | Timeline & Deliverable |
|---|---|---|---|---|
| **Track 1 · 14-Day Core Sprint (`Omni-Mini`)** | Beginners, cross-domain learners, product and architecture reviewers | [`Vol.0`](00_overview.md) (`00`–`00c`) → [`Ch 01`](01_problem-definition.md) to [`Ch 03`](03_front-end-enhancement-aec-kws-vad.md), [`Ch 06`](06_streaming-asr-core-algorithms.md) → [`Ch 10`](10_general-audio-sed-music-lalm.md) to [`Ch 13`](13_omni-thinker-architectures-part1.md) → [`Ch 17`](17_pluggable-speech-output-codecs.md) to [`Ch 18`](18_full-duplex-16step-webrtc-svad.md) → [`Ch 31`](31_eval-principles-anti-shortcuts.md); paired with the 6-station relay and `toy01..18` | `[★★]` advanced sections, `Vol.4` RL derivations, `Vol.6` electives, and Appendix C | `14 days`: run audible collapse micro-toys, read omni schematics, and audit evaluation red lines |
| **Track 2 · Real-Time Voice Systems & Serving** | Backend, RTC, text-LLM-to-speech, edge, and inference engineers | [`00a`](00a_quickstart.md)–[`00c`](00c_audio-llm-interfaces-metrics.md) → [`Ch 02`](02_audio-io-physics-classical-features.md)–[`03`](03_front-end-enhancement-aec-kws-vad.md) → [`Ch 06`](06_streaming-asr-core-algorithms.md)–[`09`](09_speaker-diarization-tse-avsr.md) → [`Ch 12`](12_omni-backbone-tmrope-deltanet.md) → [`Ch 17`](17_pluggable-speech-output-codecs.md)–[`22`](22_streaming-serving-quant-rollback.md) → [§B.3](#sec-39-3) → [`HB-04`](../codes/chapters/ch00/research_en/04_serving_edge_and_voice_agents.md#sec-1) & 5 workshops | Full discrete diffusion proofs and raw corpus crawling | `2–3 weeks`: ship a sub-`400 ms` WebRTC agent, quantization gates, and on-call triage loop |
| **Track 3 · Algorithm Research & Frontier Deep Dive** | Graduate students, speech and omni-modal researchers | Full `Vol.1`–`Vol.5` spine (deep dive into [`Ch 11`](11_paralinguistics-emotion-asa.md)–[`16`](16_mechanistic-interp-audiosae-steer.md), [`Ch 23`](23_data-pipelines-omni-pretraining.md)–[`28`](28_forgery-localization-watermarks.md), [`Ch 29`](29_corpora-asr-dialects-speaker.md)–[`34`](34_benchmarks-tracks-6-7-hardcases.md)) → [`Vol.6`](35_elective-modern-acoustic-generation.md) (Ch 35–37) → Appendix C → `Vol.8` (`HB-00`–`HB-07`) | Pick one primary elective inside `Vol.6` on pass one | `6–12 weeks`: bridge theorem proofs and `G01`–`G40` kernel verification to A800 reproductions |

> **Four Mental Traps for Text-Only NLP Engineers Moving to Speech**: (1) **Normalization phantoms**—asymmetric text cleaning can fabricate tens of percentage points of phantom WER, while clean WER still masks tone and emotion collapse ([Ch 31](31_eval-principles-anti-shortcuts.md), `toy14`). (2) **Window-inflated real-time factor**—streaming $\mathrm{RTF}_{\mathrm{hop}}$ must divide by new frame hop $D_{\mathrm{hop}}$ rather than window length $D_{\mathrm{win}}$ ([Ch 22](22_streaming-serving-quant-rollback.md)). (3) **Frame-rate VRAM cliff**—a 15-minute `50 Hz` dual-stream dialogue on pure GQA consumes `5.49 GiB` per stream in KV cache alone ([Ch 12](12_omni-backbone-tmrope-deltanet.md), Eq. `(B-3)`). (4) **Voice tax and forgetting**—fine-tuning on audio without `15%–50%` text replay $\rho_{\mathrm{txt}}$ or backbone decoupling steadily erodes pure-text reasoning ([Ch 23](23_data-pipelines-omni-pretraining.md), [Ch 24](24_multimodal-sft-offline-preference.md)).

### B.1.2 Unified CLI Entry Points, Full-Stack Code Asset Map, and Reproduction Triage

Run routine environment health checks, algorithm reproductions, blind listening comparisons, workshop smoke tests, and the 60-question evaluation suite through the two entry points below. The core runtime needs only Python `>= 3.10` and `numpy >= 1.26`, running completely offline on CPU.

```bash
# scripts/omni_lab.py 8 top-level subcommands (list/labs/run/audio/doctor/toy/check/workshop)
.venv/bin/python scripts/omni_lab.py doctor                     # Check Python/NumPy, WAVs, and micro-toys
.venv/bin/python scripts/omni_lab.py list --lang en             # Map chapters to code packages
.venv/bin/python scripts/omni_lab.py labs --lang en             # List all 18 browser tools (including sim21)
.venv/bin/python scripts/omni_lab.py toy 13                     # Run micro-toys 01..18 (--student)
.venv/bin/python scripts/omni_lab.py run C01 --trace            # Run triage cards C01..C08 or exercise IDs
.venv/bin/python scripts/omni_lab.py audio ch09 --lang en       # Verify bundled blind-listening WAVs
.venv/bin/python scripts/omni_lab.py check --progress           # Check student fill-in progress
.venv/bin/python scripts/omni_lab.py workshop smoke             # Run 28 zero-GPU checks across 5 workshops
# 60-question, 16-angle evaluation CLI (auto-blocks native FP8 and cu130 on sm_80)
.venv/bin/python codes/recipes/eval_bench.py --mode dry-run --recipe all --arch sm_80 --dtype bf16
```

| Asset System | Authoritative Path | Scale & Volume Coverage | Minimal Verification Command | Triage Notes |
|---|---|---|---|---|
| **40 Algorithm Kernels** | `codes/kernels/g01..g40_*.py` | `Vol.1` `g01`–`17`, `Vol.2` `g18`–`23`, `Vol.3` `g24`–`32`, `Vol.4` `g33`–`37`, `Vol.5` `g38`, `Vol.6` `g39`–`40` | `python codes/kernels/g03_sro_clock_drift.py` | Run from repo root to avoid import errors |
| **18 Micro-Toys** | `codes/toys/toy01..18_*.py` | `< 120`-line single files (`toy13` sarcasm, `toy14` eval traps, `toy17` safety, `toy18` rollback) | `python scripts/omni_lab.py toy all` | Pass `--out /tmp/toy` on read-only paths |
| **5 Workshops** | `workshops/01..05/` | `5` camps, `28` smoke tests (duplex, eval, SFT, edge, Thinker RL safety) | `python scripts/omni_lab.py workshop smoke` | Use `unittest discover` per camp |
| **18 Browser Tools** | `assets/readme/lab/` | `6` integrated labs (`lab01`–`06`) + `12` micro-simulators (`sim01..21`, incl. `sim21`) | `node assets/readme/lab/check-labs-browser.mjs` | Serve via `serve_site.py` for HTTP 206 |
| **A800 & Eval Recipes** | `codes/recipes/` | [`eval_bench.py`](../codes/recipes/eval_bench.py) (60Q 16-angle + AR-01), `r01`–`r08`, [`live_mic_100loc.py`](../codes/recipes/live_mic_100loc.py) | `python codes/recipes/eval_bench.py --mode dry-run` | Use BF16/Marlin on `sm_80`; no native FP8 |

### B.1.3 Six Oral Gate Self-Checks and Layer-4 Single-Source Entry Points

Close the textbook and answer these six questions aloud before expanding the key to confirm your intuition holds without notes:

1. **Vol.0 → Vol.1**: Why does `16 kHz` sampling alias a `10 kHz` tone down to `6 kHz`? Why does `62.5 ppm` clock drift over 15 minutes break AEC3?
2. **Vol.1 → Vol.2**: Compute by hand why 32 layers, 8 KV heads, head dimension 128, and FP16 consume `128 KiB` per token. Why can a `3:1` hybrid DeltaNet linear state not be rolled back by simple slicing?
3. **Vol.2 → Vol.3**: Why does even-level FSQ `[4,4,4,4]` without pre-shifting waste `68.36%` of its vocabulary? Why does Mimi split semantic and acoustic codebooks?
4. **Vol.3 Duplex Loop**: Why must a full-duplex five-state machine include both `WAIT` and `DUAL`? Why cannot server-side TTS progress replace client-reported `played_ms`?
5. **Vol.4 Training & Alignment**: Why does setting `labels = -100` in SFT fail to block cross-sample attention leakage? Why does WER-only RL induce robotic, drawn-out speech?
6. **Vol.5 Evaluation & Serving**: Why is single-stream H100 decode compute utilization `< 0.5%`? Why must a model that still scores high on zeroed audio be rejected under AR-01?

<details>
<summary>Reference answers for the six oral gate self-checks (click to expand)</summary>

1. At `16 kHz`, the Nyquist limit is `8 kHz`, so a `10 kHz` tone folds to $\lvert 10 - 16\rvert = 6\ \mathrm{kHz}$ ([Ch 02](02_audio-io-physics-classical-features.md)). Over 15 minutes at `16 kHz`, `62.5 ppm` drift accumulates `900` misaligned samples (`56.25 ms`), sliding out of the AEC3 filter tap window so echo returns (Eq. `(B-1)`).
2. Storing K and V at `2 B` per FP16 element takes $2\times 32\times 8\times 128\times 2 = 128\ \mathrm{KiB}$ per token. Because the DeltaNet state matrix $\mathbf{S}_t$ accumulates via irreversible forget gates and oblique projections, barge-in rollback requires restoring a ring snapshot (8 copies = `96 MiB/stream`) and replaying trailing frames ([Ch 12](12_omni-backbone-tmrope-deltanet.md), [Ch 22](22_streaming-serving-quant-rollback.md)).
3. For $L = 4$ with half-width `1.5`, unshifted rounding hits only 3 bins per axis, creating a dead-code rate of $1 - (3/4)^4 = 68.36\%$. Split-RVQ isolates gradients so acoustic waveform reconstruction does not crowd out semantic tokens ([Ch 17](17_pluggable-speech-output-codecs.md)).
4. `WAIT` absorbs thinking pauses while `DUAL` filters short backchannels to stop false barge-ins. Faster-than-real-time TTS ($\mathrm{RTF} = 0.15$) leaves `85%` unplayed phantom context in history unless trimmed at client `played_ms` ([Ch 18](18_full-duplex-16step-webrtc-svad.md), [Ch 21](21_voice-agents-frameworks-edge-cases.md)).
5. `labels = -100` masks only cross-entropy loss, never self-attention; isolating packed samples requires `cu_seqlens` and TMRoPE resets ([Ch 23](23_data-pipelines-omni-pretraining.md), [Ch 24](24_multimodal-sft-offline-preference.md)). A single WER reward encourages stretched articulation to appease a frozen ASR judge ([Ch 25](25_audio-online-rl-optimizers.md)).
6. Single-stream decode streams full model weights for just `1` token, yielding roughly `1.0 FLOP/B` versus H100's `295 FLOP/B` ridge point ([Ch 22](22_streaming-serving-quant-rollback.md)). High accuracy on muted audio proves text-only shortcutting (Audio-Blind) without acoustic grounding ([Ch 31](31_eval-principles-anti-shortcuts.md), Eq. `(B-4)`).

</details>

> **Layer-4 Live Ecosystem & Minimal Reading Starter Set**: Live commercial pricing, quarterly selection matrices, and sunset calendars reside in [`ecosystem/pricing-and-tco_EN.md`](../ecosystem/pricing-and-tco_EN.md), [`ecosystem/quarterly-selection_EN.md`](../ecosystem/quarterly-selection_EN.md), [`ecosystem/sunset-calendar_EN.md`](../ecosystem/sunset-calendar_EN.md), and the **[Ecosystem Dashboard](../site_en/ecosystem.html#tab-wizard)**. The machine-readable 269-item corpus and benchmark registry lives in `schema/datasets_benchmarks_ssot.json`, and the four-layer license ledger resides in **[HB-06](../codes/chapters/ch00/research_en/06_benchmarks_errata_and_licenses.md#sec-3)**. Five-paper starter reading set: `HuBERT` (`2106.07447`), `FSQ` (`2309.15505`), `Mimi / Moshi` (`2410.00037`), `Qwen2.5-Omni` (`2503.20215`), and `Gander` (`2609.08977`).

<div class="sim-embed-card" data-sim-src="../assets/readme/lab/lab05_grpo_diffro_alignment.html?embed=1&amp;lang=en" data-sim-title="Lab 5 Interactive Micro-Simulator: GRPO/GSPO Zero-Variance Dead Groups and Single-Metric WER Hacking">
  <div class="sim-embed-bar">
    <div class="sim-embed-info">
      Micro-Simulator: Lab 5 GRPO/GSPO Zero-Variance Collapse &amp; Single-Metric WER Hacking Lab
      <span class="sim-embed-sub">Linked to Eq. (B-7) and §B.3.7 Failure Class 7; inspect difficulty-skew dead-group rates and WER/MOS divergence</span>
    </div>
    <div class="sim-embed-actions">
      <button type="button" class="sim-activate-btn" aria-expanded="false">Expand Interactive Simulator</button>
      <a class="btn-link" href="../assets/readme/lab/lab05_grpo_diffro_alignment.html?lang=en" target="_blank" rel="noopener">Open Fullscreen</a>
    </div>
  </div>
  <div class="sim-embed-stage"></div>
</div>

---

<a id="sec-39-2"></a>

## B.2 Six-Layer Full-Pipeline Fault Triage Tree and 8 Core Diagnostic Budget Equations

A speech system is a strictly causal physical pipeline. **Distortions injected at the physical front end, such as echo unlock or narrowband truncation, propagate downstream and masquerade as algorithm bugs.** When an alert fires, capture probes within 60 seconds using the one-line quick card below, then walk **Figure B-1 (Figure 141)** from left to right.

### B.2.1 First-Minute Local One-Line Probe Quick Card

| Production Anomaly | First Layer | First-Minute Local One-Line Command | Red-Line Trigger Threshold |
|---|---|---|---|
| Self-barge-in within `200 ms`, or echo returns after 10 min | **L1** | `.venv/bin/python scripts/omni_lab.py run C01 --trace` (with `g03_sro_clock_drift.py`) | $\mathrm{ERLE} < 10\ \mathrm{dB}$ or $\lvert\delta_{\mathrm{ppm}}\rvert > 50$ |
| Flat Mandarin tones, or periodic `80 ms` playback clicks | **L2** | `.venv/bin/python scripts/omni_lab.py run C02 --trace` (with `toy 02 / toy 03`) | $f_0\ \mathrm{RMSE} > 80\ \mathrm{cents}$ or $\mathrm{Click}_{\mathrm{dB}} > -30\ \mathrm{dB}$ |
| AV lip-sync drifts by 3 s, or muted audio still scores high | **L3** | `.venv/bin/python scripts/omni_lab.py run C03 --trace` (with `toy 13 / toy 16`) | Outside `[-60,+40] ms` or $\Delta_{\mathrm{audio}} < 30\ \mathrm{pp}$ (AR-01 strict; base `< 10 pp`) |
| Long CoT hurts accuracy, RL stalls, or TTS drags mechanically | **L4** | `.venv/bin/python scripts/omni_lab.py run C04 --trace` (with `toy 09 / toy 15`) | Zero-var $> 35\%$, $\alpha_{\mathrm{aud}} < 15\%$, or WER drops as MOS crashes |
| Repeats unplayed lines, stale tools collide, or `> 1.3 s` stalls | **L5** | `.venv/bin/python scripts/omni_lab.py run C05,C06 --trace` (with `toy 07`) | $\rho_{\mathrm{phantom}} > 15\%$, stale generation leak $> 0$, or $p95 > 800\ \mathrm{ms}$ |
| Offline RTF passes yet queues grow, emotion drops, or cache misses | **L6** | `.venv/bin/python scripts/omni_lab.py run C07,C08 --trace` (with `toy 10 / toy 18`) | $\mathrm{RTF}_{\mathrm{hop}} \ge 1.0$, SER drop $> 3\ \mathrm{pp}$, or cache $< 40\%$ |

![Figure B-1 (Figure 141): Six-layer full-stack speech and omni voice-agent fault triage topology](../figures_en/fig141_concept_six_layer_triage_map.png)

**How to Read Figure B-1 (Z-Shaped Six-Layer Triage Flow)**: First, execute isolation probes from left to right along the physical chain. Advance along a green `Pass` arrow from each **`Probe OK?`** diamond only after clearing that layer; if a red `Anomaly` fires, fix that layer immediately. Follow the Z-path across the top row (`L1 Capture & Echo → L2 Front-End & Codec → L3 Backbone & TMRoPE`) and bottom row (`L4 Forgetting & Alignment → L5 Duplex FSM → L6 Serving & Quantization`), which shares one unified attribution contract with Figure B-2(a), `cascade_triage.py`, and §B.3.

### B.2.2 Eight Core Triage and Evaluation Budget Equations (Eqs. (B-1)–(B-8))

**(1) Hardware Clock-Drift Sample Accumulation and Residual-Echo Self-Barge-In Criterion ([Ch 02](02_audio-io-physics-classical-features.md), [Ch 03](03_front-end-enhancement-aec-kws-vad.md), [Ch 18](18_full-duplex-16step-webrtc-svad.md))**:

$$
\Delta N_{\mathrm{sro}}(T_{\mathrm{call}}) = f_s \cdot \delta_{\mathrm{ppm}} \cdot 10^{-6} \cdot T_{\mathrm{call}},
\qquad
P_{\mathrm{echo}} = P_{\mathrm{ref}}\,10^{-\mathrm{ERLE}_{\mathrm{dB}}/10} \ge \theta_{\mathrm{vad}}
\tag{B-1}
$$

Here, $\Delta N_{\mathrm{sro}}$ denotes accumulated sample slip between capture and playback oscillators after $T_{\mathrm{call}}$ seconds, $f_s$ is sample rate in $\mathrm{Hz}$, and $\delta_{\mathrm{ppm}}$ is relative clock drift in $\mathrm{ppm}$. On the right, $P_{\mathrm{ref}}$ denotes speaker reference power, $\mathrm{ERLE}_{\mathrm{dB}}$ is echo return loss enhancement in $\mathrm{dB}$, $P_{\mathrm{echo}}$ is residual echo power, and $\theta_{\mathrm{vad}}$ is the VAD trigger threshold.

Hand check: at $\delta_{\mathrm{ppm}} = 62.5\ \mathrm{ppm}$ over 15 minutes ($900\ \mathrm{s}$) at $16\ \mathrm{kHz}$, slip reaches `900` samples (`56.25 ms`), sliding outside the AEC3 tap window so echo returns. If browser WebAudio bypasses AEC and drops $\mathrm{ERLE}_{\mathrm{dB}}$ to `3.0 dB`, the residual power ratio reaches `0.5012`—50 times larger than at `20 dB`—triggering instant self-barge-in.

**(2) First-Packet Latency Decomposition, Serial Variance Share, and Block-Boundary Click Level ([Ch 17](17_pluggable-speech-output-codecs.md), [Ch 21](21_voice-agents-frameworks-edge-cases.md), [Ch 22](22_streaming-serving-quant-rollback.md))**:

$$
L_{\mathrm{V2V}} = \sum_{m=1}^{M_{\mathrm{hop}}} L_m - \Delta_{\mathrm{ovl}},
\qquad
s_m^{\mathrm{var}} = \frac{\operatorname{Var}(L_m)}{\sum_{j=1}^{M_{\mathrm{hop}}} \operatorname{Var}(L_j)},
\qquad
\mathrm{Click}_{\mathrm{dB}} = 20\log_{10}\!\bigl\lvert y[M_{\mathrm{blk}}] - y[M_{\mathrm{blk}} - 1]\bigr\rvert
\tag{B-2}
$$

Here, $L_{\mathrm{V2V}}$ denotes end-to-end voice-to-voice wall-clock latency across $M_{\mathrm{hop}}$ serial stages, $L_m$ is stage-$m$ latency, $\Delta_{\mathrm{ovl}}$ is latency hidden by pipelined overlap, and $s_m^{\mathrm{var}}$ is stage $m$'s share of total variance. In the third term, $y[M_{\mathrm{blk}}]$ and $y[M_{\mathrm{blk}}-1]$ are adjacent vocoder samples across a chunk boundary, and $\mathrm{Click}_{\mathrm{dB}}$ is the discontinuity click level. In `E22-10`, `82.5%` of cascaded variance (`p95 = 1,297.0 ms`) comes from LLM TTFT (`46.9%`) and VAD (`35.6%`). A raw `1.70` amplitude step spikes to `+4.61 dB`, whereas `10 ms` complementary Hann OLA suppresses it to `-54.04 dB`.

**(3) Full-Duplex GQA and `3:1` Hybrid Gated DeltaNet VRAM Sizing ([Ch 12](12_omni-backbone-tmrope-deltanet.md), [Ch 22](22_streaming-serving-quant-rollback.md))**:

$$
\mathrm{VRAM}_{\mathrm{KV}} = 2\,L_{\mathrm{gqa}}\,B\,n_{\mathrm{kv}}\,T\,d_k\,\frac{b_{\mathrm{kv}}}{8},
\qquad
\mathrm{VRAM}_{\mathrm{delta}} = L_{\mathrm{lin}}\,B\,n_{\mathrm{lin}}\,d_v\,d_k\,\frac{b_{\mathrm{state}}}{8}\,K_{\mathrm{snap}}
\tag{B-3}
$$

Here, $\mathrm{VRAM}_{\mathrm{KV}}$ and $\mathrm{VRAM}_{\mathrm{delta}}$ denote byte footprints of GQA KV caches and DeltaNet ring-buffer snapshots (divide by $2^{20}$ or $2^{30}$ for `MiB` or `GiB`). The terms $L_{\mathrm{gqa}}$ and $L_{\mathrm{lin}}$ count layer depths, $B$ is concurrent streams, $n_{\mathrm{kv}}$ and $n_{\mathrm{lin}}$ are head counts, $T$ is sequence length, $d_k$ and $d_v$ are head dimensions, $b_{\mathrm{kv}}$ and $b_{\mathrm{state}}$ are bit widths, and $K_{\mathrm{snap}}$ is snapshot ring depth.

Hand baseline: a 32-layer `3:1` hybrid backbone with $L_{\mathrm{lin}} = 24$, $n_{\mathrm{lin}} = 16$, $d_k = d_v = 128$, BF16, and $K_{\mathrm{snap}} = 8$ holds a constant **`96 MiB`** per stream for linear snapshots (`3.00 GiB` across 32 streams). Adding 8 GQA layers ($n_{\mathrm{kv}} = 4$, BF16) over a 10-minute `12.5 Hz` call adds `117.19 MiB/stream`. By contrast, a pure 32-layer GQA model ($n_{\mathrm{kv}} = 8$, FP16) at `50 Hz` over 15 minutes already hits **`5.49 GiB/stream`**.

**(4) Audio-Blind Counterfactual Net Gain and Long-CoT Audio Attention Dilution ([Ch 15](15_acoustic-reasoning-long-memory.md), [Ch 31](31_eval-principles-anti-shortcuts.md))**:

$$
\Delta_{\mathrm{audio}} = \mathrm{Acc}_{\mathrm{intact}} - \mathrm{Acc}_{\mathrm{masked}},
\qquad
\alpha_{\mathrm{aud}}(L_{\mathrm{cot}}) = \frac{N_{\mathrm{aud}}}{N_{\mathrm{aud}} + L_{\mathrm{cot}}}
\tag{B-4}
$$

Here, $\mathrm{Acc}_{\mathrm{intact}}$ and $\mathrm{Acc}_{\mathrm{masked}}$ denote accuracy with intact audio versus zeroed silent audio, $\Delta_{\mathrm{audio}}$ is the counterfactual acoustic net gain, $N_{\mathrm{aud}}$ is the audio token count, $L_{\mathrm{cot}}$ is chain-of-thought length, and $\alpha_{\mathrm{aud}}$ is the uniform-weight audio attention share. The book enforces two anti-blindness tiers: the `Ch 31 / G38` baseline dual gate requires $\Delta_{\mathrm{audio}} \ge 10\ \mathrm{pp}$ with blind accuracy $\mathrm{Acc}_{\mathrm{masked}} \le 60\%$, while the strict `eval_bench.py` release gate (AR-01) requires $\Delta_{\mathrm{audio}} \ge 30\ \mathrm{pp}$. When $N_{\mathrm{aud}} = 100$ and $L_{\mathrm{cot}} = 900$, $\alpha_{\mathrm{aud}}$ falls to `10.0%`, nudging the model into text-only guessing.

![Figure B-2 (Figure 84): Six-layer voice-agent fault attribution, latency budget, and variance decomposition](../figures_en/fig84_appb_fault_triage_latency_budget.png)

**How to Read Figure B-2**: First inspect panel `(a)` to set attribution boundaries—echo self-barge-in carries `0.95` confidence at `L1` versus `0.75` at `L5`, so physical echo must be cleared before tuning turn-taking. Next check the rust-red cascade bars in panel `(b)`, where `82.5%` of variance sits in LLM TTFT and VAD. Finally, avoid misreading the teal `72.8%` bar: full duplex shrinks `p95` to `363.3 ms` and cuts total variance by over an order of magnitude, leaving unchanged network jitter as the dominant residual slice.

| Book-Wide V2V Benchmark Regime | Corresponding Chapters & Kernels | Representative Latency Values | Modeling Assumptions & Use Cases |
|---|---|---|---|
| **Regime 1: Five-Stage Quick Sum** | [`00a`](00a_quickstart.md), [`Ch 01`](01_problem-definition.md) | Cascaded `1,150 ms` vs. full-duplex `320 ms` | Static sum without overlap; builds generational intuition |
| **Regime 2: Eight-Hop Serial Sim** | [`Ch 21`](21_voice-agents-frameworks-edge-cases.md) (legacy v2 `E10-01/02` sim; see §21.1.1 & `E21-01`) | Sum of hop medians `785.0 ms` | 6,000-run sim: `p50 = 802.8 ms`, `p95 = 927.6 ms` |
| **Regime 3: Heavy-Tail Triage** | Appendix B `E22-10`, `cascade_triage.py` | Cascaded `1,025.7/1,297.0 ms`; duplex `322.8/363.3 ms` | Lognormal heavy tails (`p50/p95`; cascade median sum `1,001.8 ms`) |

**(5) 400-Point Elo Expected Win Rate and Double-Blind Paired 95% Confidence Half-Width ([Ch 31](31_eval-principles-anti-shortcuts.md), [Ch 34](34_benchmarks-tracks-6-7-hardcases.md))**:

$$
E_{AB} = \frac{1}{1 + 10^{(R_B - R_A)/400}},
\qquad
\Delta R_{0.95} \approx 1.96 \cdot \frac{400}{\ln 10} \cdot \frac{1}{\sqrt{N_{\mathrm{pair}}\,p(1 - p)}}
\tag{B-5}
$$

Here, $R_A$ and $R_B$ denote Elo ratings of systems A and B, $E_{AB}$ is the expected win probability of A over B, $N_{\mathrm{pair}}$ is the count of independent double-blind pairwise votes, $p \in (0, 1)$ is the observed win rate, and $\Delta R_{0.95}$ is the 95% confidence half-width of the rating gap. At $p = 0.5$, $N_{\mathrm{pair}} = 100$ yields a `±68.1`-point half-width and $N_{\mathrm{pair}} = 600$ still leaves `±27.8` points, making a `16`-point lead statistically insignificant. Shrinking uncertainty within `±15` points requires roughly `2,100–2,500` duels (`±13.6` points at `2,500`).

**(6) End-to-End Effective Availability, Faster-than-Real-Time Phantom Ratio, and Generation Fencing ([Ch 21](21_voice-agents-frameworks-edge-cases.md), [Ch 22](22_streaming-serving-quant-rollback.md))**:

$$
\begin{aligned}
A_{\mathrm{eff}} &= \left(\prod_{m=1}^{M_{\mathrm{hop}}} A_m\right)\bigl(1 - p_{\mathrm{stall}}\bigr)\bigl(1 - p_{\mathrm{leak}}\bigr), \\
\rho_{\mathrm{phantom}} &= 1 - \mathrm{RTF}_{\mathrm{tts}}, \qquad
\mathrm{Accept}(e) \iff \bigl(\sigma_j \neq \mathrm{cancelled}\bigr) \land \Bigl(\bigl(b_{\mathrm{fork}} = 1\bigr) \lor \bigl(r = g_j\bigr)\Bigr)
\end{aligned}
\tag{B-6}
$$

Here, $A_m$ denotes availability of hop $m$, $p_{\mathrm{stall}}$ is audio stall probability, $p_{\mathrm{leak}}$ is barge-in or stale-tool leakage rate, and $A_{\mathrm{eff}}$ is user-perceived effective availability. In the second line, $\mathrm{RTF}_{\mathrm{tts}} < 1$ is TTS real-time factor, $\rho_{\mathrm{phantom}}$ is the unplayed phantom fraction, and event $e = (j, r, b_{\mathrm{fork}})$ carries task state $\sigma_j$, read-only fork flag $b_{\mathrm{fork}} = 1$, callback generation $r$, and ledger generation $g_j$. Five hops at `99.5%` each with `4%` stalls and `3%` leaks drop $A_{\mathrm{eff}}$ to `90.82%`, while $\mathrm{RTF}_{\mathrm{tts}} = 0.15$ leaves `85.0%` phantom text.

**(7) Online RL Three-Policy Off-Policy Ratio and GRPO Zero-Variance Dead-Group Rate ([Ch 25](25_audio-online-rl-optimizers.md), [Ch 26](26_audio-online-rl-domains.md))**:

$$
\rho_{\mathrm{eff}} = \frac{\pi_\theta(y_j \mid x)}{\pi_{\mathrm{beh}}(y_j \mid x)} = \frac{\pi_\theta(y_j \mid x)}{\pi_{\mathrm{old}}(y_j \mid x)} \cdot w_{\mathrm{stale}},
\qquad
w_{\mathrm{stale}} = \frac{\pi_{\mathrm{old}}(y_j \mid x)}{\pi_{\mathrm{beh}}(y_j \mid x)},
\qquad
P_{\mathrm{collapse}}(p, G) = p^G + (1 - p)^G
\tag{B-7}
$$

Here, $\pi_\theta$, $\pi_{\mathrm{old}}$, and $\pi_{\mathrm{beh}}$ denote the current, snapshot, and asynchronous rollout policies (written $\pi_{\mathrm{rollout}}$ in [Ch 25](25_audio-online-rl-optimizers.md)), $w_{\mathrm{stale}}$ is staleness drift (equivalent to $\eta_{\mathrm{drift}}$), and $\rho_{\mathrm{eff}}$ is the total off-policy importance ratio. In the third term, $p$ denotes single-rollout pass probability, $G$ is group size, and $P_{\mathrm{collapse}}$ is the zero-variance dead-group rate. At $G = 8$, an easy prompt at $p = 0.95$ wastes `66.34%` of groups as zero-variance dead batches, whereas difficulty filtering near $p = 0.50$ drops collapse to `0.78%`.

**(8) Edge Continuous-Voice Battery Life Budget and Self-Hosted Monthly Breakeven Volume ([Ch 21](21_voice-agents-frameworks-edge-cases.md), [Ch 22](22_streaming-serving-quant-rollback.md))**:

$$
T_{\mathrm{batt}} = \frac{\eta_{\mathrm{pmic}}\,E_{\mathrm{Wh}}}{P_{\mathrm{sys}} + P_{\mathrm{soc}}\!\bigl(\mathrm{RTF}_{\mathrm{hop}}\bigr) + P_{\mathrm{radio}}},
\qquad
M^* = \frac{F_{\mathrm{mo}}}{c_{\mathrm{api}} - c_{\mathrm{self}}}\quad (\mathrm{min/month})
\tag{B-8}
$$

Here, $E_{\mathrm{Wh}}$ denotes battery energy in $\mathrm{Wh}$, $\eta_{\mathrm{pmic}}$ is power-conversion efficiency, $P_{\mathrm{sys}}$, $P_{\mathrm{soc}}$, and $P_{\mathrm{radio}}$ are average system floor, local inference, and radio power draws, and $T_{\mathrm{batt}}$ is continuous talk battery life in hours. On the right, $F_{\mathrm{mo}}$ denotes fixed monthly cluster cost, $c_{\mathrm{api}}$ and $c_{\mathrm{self}}$ are commercial API versus self-hosted marginal per-minute costs, and $M^*$ is monthly breakeven traffic.

Hand comparison: on a flagship phone ($E_{\mathrm{Wh}} = 15.4\ \mathrm{Wh}$, $\eta_{\mathrm{pmic}} = 0.88$), local 3B inference ($1.2 + 3.8 + 0.6 = 5.6\ \mathrm{W}$) yields just **`2.42 h`** of talk time, while cloud streaming offload ($1.2 + 0.5 + 1.1 = 2.8\ \mathrm{W}$) doubles endurance to **`4.84 h`**. In the cloud, $F_{\mathrm{mo}} = 18{,}000$, $c_{\mathrm{api}} = 0.045$, and $c_{\mathrm{self}} = 0.005$ place breakeven at $M^* = \mathbf{450{,}000\ \mathrm{min/month}}$ (live rates in [`ecosystem/pricing-and-tco_EN.md`](../ecosystem/pricing-and-tco_EN.md)).

---

<a id="sec-39-3"></a>

## B.3 Eight Production Failure Cheat Sheets (Symptom → Root Cause → 60-Second Probe → Fix)

This section distills frontline faults across Volumes 1–6 into **eight production failure cheat sheets** covering 31 recurring scenarios. Every row follows five fixed columns: **Symptom → Root Cause → 60-Second Probe → Fix → Anchor**.

### B.3.1 Failure Class 1: Audio I/O, `(N,C)/(C,N)` Transposition, and AEC Unlock from `62.5 ppm` Clock Drift

| Scenario | Symptom | Root Cause | 60-Second Probe | Fix | Anchor |
|---|---|---|---|---|---|
| **1-A Browser AEC Bypass** | Self-barge-in at `200 ms`; ASR transcribes own playback | Chromium Bug 687574: WebAudio wired to `destination` bypasses AEC3 | Compute $\mathrm{ERLE}$ via Eq. `(B-1)`; `run C01 --trace` | Route via `MediaStreamAudioDestinationNode` into DOM `<audio>` | [Ch 03](03_front-end-enhancement-aec-kws-vad.md), [Ch 18](18_full-duplex-16step-webrtc-svad.md) |
| **1-B `62.5 ppm` Clock Drift** | Echo returns and howls after 10–15 min | `62.5 ppm` dual-oscillator slip (`56.25 ms` in 15 min) exits AEC3 tap window | Measure ref-to-residual cross-correlation lag slope; `g03_sro_clock_drift.py` | Enable fractional ASRC to compensate $\delta_{\mathrm{ppm}}$ or share one clock | [Ch 02](02_audio-io-physics-classical-features.md), Eq. `(B-1)` |
| **1-C `(N,C)/(C,N)` Truncation** | Stereo clip collapses to `2` samples or outputs white noise | `soundfile` returns `(N,C)` treated as `(C,N)`, or misused `reshape` | Assert `N_sig >= 160`, `C <= 8`; check inter-channel correlation | Standardize `wav.T` into `(B,C,N_sig)` at entry; add `C=N` unit test | [00b](00b_sound-io-and-spectrograms.md), [Appendix A](38_appendix-symbols-math.md) |
| **1-D Bluetooth/PSTN & iOS** | `/s,f,sh/` fricatives blur; iOS crackles and drops frames | HFP `8 kHz` (`+150 ms`); G.711 cuts at `3.4 kHz`; main-thread underrun | Check rate via `ffprobe`, `4–7.5 kHz` fricatives, and callback jitter | Switch to device mic + A2DP, mix `8 kHz` aug; move to `AudioWorklet` | [Ch 02](02_audio-io-physics-classical-features.md), [Ch 18](18_full-duplex-16step-webrtc-svad.md) |

### B.3.2 Failure Class 2: Front-End VAD Word-Onset Clipping, Speakerphone Self-Barge-In, NetEQ Jitter, and TCP Head-of-Line Blocking

| Scenario | Symptom | Root Cause | 60-Second Probe | Fix | Anchor |
|---|---|---|---|---|---|
| **2-A VAD Onset Clipping** | Initial voiceless stops (`/p,t,k/`) vanish | Missing pre-roll buffer; high threshold skips weak onset energy | Compare VAD stamps vs. spectrogram first `150–300 ms`; `g07` | Use Schmitt dual thresholds with `200–300 ms` pre-roll and hangover | [Ch 03](03_front-end-enhancement-aec-kws-vad.md), [Ch 18](18_full-duplex-16step-webrtc-svad.md) |
| **2-B Nonlinear Speakerphone Self-Break** | Loud hands-free still self-interrupts with AEC on | Amp clipping and enclosure resonance create harmonics beyond linear PBFDAF | Check near-end peaks near `0 dBFS` and `2f/3f` harmonics; `g26` | Soft-limit playback for `3–6 dB` headroom; enable AES & double-talk freeze | [Ch 03](03_front-end-enhancement-aec-kws-vad.md), [Ch 18](18_full-duplex-16step-webrtc-svad.md) |
| **2-C NetEQ & OLA Clicks** | Tremolo on lossy links, or clicks every `80 ms` | NetEQ time-scale resets FIR state; stateless vocoder concat adds phase steps | Measure boundary $\mathrm{Click}_{\mathrm{dB}}$ (Eq. `(B-2)`); `g01` | Keep NetEQ polyphase FIR & PLC continuous; causal ring + Hann OLA | [Ch 02](02_audio-io-physics-classical-features.md), [Ch 17](17_pluggable-speech-output-codecs.md) |
| **2-D TCP Stall & Mel Mismatch** | `600 ms+` freeze on loss; scores drop after encoder swap | Last-mile WebSocket TCP retransmits stall frames; HTK/Slaney mismatch | Inspect TCP retransmit spikes; verify Mel MAE and $F_1$ peaks via `g02` | Move last mile to WebRTC UDP + Opus PLC; pin upstream Mel scale | [Ch 02](02_audio-io-physics-classical-features.md), [Ch 18](18_full-duplex-16step-webrtc-svad.md) |

![Figure B-3: Digital audio hardware clock drift, front-end capture pathologies, and transport fault map](../figures_en/svg/svg_v3_v1_01_hardware_pathologies.svg)

*Figure B-3 summarizes oscillator slip, axis-layout bugs, front-end filtering, and lossy transport fault coordinates across Failure Classes 1 and 2.*

### B.3.3 Failure Class 3: Thinker "Audio-Blind" Hijacking and Cross-Modal Hallucination

| Scenario | Symptom | Root Cause | 60-Second Probe | Fix | Anchor |
|---|---|---|---|---|---|
| **3-A Audio-Blind Hijacking** | Angry shout `"I'm so happy"` rated positive; sarcasm fails | Strong text prior without counterfactual constraint lets model guess from text | Zero audio for $\Delta_{\mathrm{audio}}$ (base `< 10 pp` / AR-01 `< 30 pp`); `toy 13` & AR-01 | Gate releases on AR-01; train with MGRD audio-masking and DPI pairs | [Ch 11](11_paralinguistics-emotion-asa.md), [Ch 31](31_eval-principles-anti-shortcuts.md) |
| **3-B Audio-CoT Inversion** | Longer CoT degrades MMAU/MMAR scores | Long reasoning dilutes $\alpha_{\mathrm{aud}}$ (Eq. `(B-4)`), drifting into text hallucination | Plot CoT length vs. $\alpha_{\mathrm{aud}}$; run `g22_rope_decay_reinject.py` | Cap thinking budget; enable symmetric RoPE reinjection or re-listen zoom | [Ch 15](15_acoustic-reasoning-long-memory.md), Eq. `(B-4)` |
| **3-C TMRoPE Drift** | `3 s` AV lip-sync drift; long-audio recall fails | Floor rounding at 2 fps drifts `20 ms/frame`; wrong $\theta_{\mathrm{base}} = 10^4$ | Check `5 s` offset against `[-60,+40] ms`; run `g19` and `toy 16` | Align by wall clock `round(t_ms/40)`; pin `rope_theta` from `config.json` | [Ch 12](12_omni-backbone-tmrope-deltanet.md), [Appendix A](38_appendix-symbols-math.md) |
| **3-D Codebook Mangling & Masks** | Mimi-to-LM emits noise; silent tails hallucinate | `(B,Q,T)` mangled via `reshape`; multi-window drops `audio_attention_mask` | Run sine loopback `E21-05` (legacy `appendix_a` ID) for SNR; sum silent-tail attention | Force `np.swapaxes(codes,1,2)`; propagate explicit masks across windows | [Ch 13](13_omni-thinker-architectures-part1.md), [Ch 17](17_pluggable-speech-output-codecs.md) |

### B.3.4 Failure Class 4: Full-Duplex 6-Queue `epoch` Stale-Tail Playback and `played_ms` Truncation Drift

| Scenario | Symptom | Root Cause | 60-Second Probe | Fix | Anchor |
|---|---|---|---|---|---|
| **4-A 6-Queue Stale Tail** | Stale audio burst pops out `200 ms` after barge-in silence | 6 async queues lack monotonic `epoch_id`, so queued old frames still play | Inspect stereo trace for old `epoch_id` PCM after barge-in; `run C05 --trace` | Tag all 6 queues with `epoch_id`; drop `e < e_cur` in `< 5 ms` on barge-in | [Ch 18](18_full-duplex-16step-webrtc-svad.md), [Ch 21](21_voice-agents-frameworks-edge-cases.md) |
| **4-B `played_ms` Drift** | Agent insists it read point 3 though user never heard it | Faster-than-real-time TTS (`RTF=0.15`) logs `85%` unplayed phantom text | Compute $\rho_{\mathrm{phantom}}$ via Eq. `(B-6)`; `run E22-09 --trace` | Report client `played_ms`; trim by word timestamps and issue `truncate` | [Ch 21](21_voice-agents-frameworks-edge-cases.md), Eq. `(B-6)` |
| **4-C Async Tool Collision** | User yells rebook yet agent reads old refund already billed | Slow MCP callbacks lack `TaskLedger` fence; writes lack grace window | Compare callback $r$ vs. active generation $g_j$; run workshop 1 `smoke` | Bump $g_j$ on revision to reject $r \neq g_j$; add `500 ms` write window + SAGA | [Ch 21](21_voice-agents-frameworks-edge-cases.md), [Ch 20](20_full-duplex-bypass-ssm-frontiers.md) |
| **4-D Cut-Ins & Heavy-Tail Stalls** | Cuts in on `300 ms` pauses or stalls `> 1.3 s` | Two-state VAD lacks `WAIT`/`DUAL`; 8 serial heavy tails inflate `p95` | Measure `Pause TOR` / `BC` false cuts; decompose variance via Eq. `(B-2)` & `g27` | Upgrade to 5-state FSM + semantic EOT; speculate & play after 4 words | [Ch 18](18_full-duplex-16step-webrtc-svad.md), [Ch 19](19_full-duplex-parallel-tdm-continuous.md) |

![Figure B-4: Full-duplex 6-queue atomic epoch flush and 28.0 s compound barge-in rollback view](../figures_en/svg/svg_v3_v3_08_6queue_epoch_flush_28s.svg)

*Figure B-4 maps the 6-queue atomic epoch flush and `played_ms` actual-playback truncation path for Failure Class 4.*

<div class="sim-embed-card" data-sim-src="../assets/readme/lab/lab04_duplex_latency_bargein.html?embed=1&amp;lang=en" data-sim-title="Lab 4 Interactive Micro-Simulator: Five-Stage Cascade vs. Native Full-Duplex V2V Tail Latency and Barge-In Rollback">
  <div class="sim-embed-bar">
    <div class="sim-embed-info">
      Micro-Simulator: Lab 4 Five-Stage V2V Tail-Latency Decomposition &amp; Full-Duplex Barge-In Rollback Lab
      <span class="sim-embed-sub">Linked to Failure Class 4 and C05/C06; observe TTS RTF phantom fractions and generation-fence rejection</span>
    </div>
    <div class="sim-embed-actions">
      <button type="button" class="sim-activate-btn" aria-expanded="false">Expand Interactive Simulator</button>
      <a class="btn-link" href="../assets/readme/lab/lab04_duplex_latency_bargein.html?lang=en" target="_blank" rel="noopener">Open Fullscreen</a>
    </div>
  </div>
  <div class="sim-embed-stage"></div>
</div>

### B.3.5 Failure Class 5: Serving VRAM OOM, Prefix Caching Collisions, and `3:1` Hybrid DeltaNet State Drift

| Scenario | Symptom | Root Cause | 60-Second Probe | Fix | Anchor |
|---|---|---|---|---|---|
| **5-A OOM & Prefill Convoy** | 32 streams send `120 s` audio; `P99` spikes or OOMs | No `E → P → D` disaggregation; mixing `GB` and `GiB` (`7.37%` gap) | Verify KV and peak VRAM via Eq. `(B-3)`; check chunked prefill flag | Enable `E → P → D`, chunked prefill, SM partitioning, and `12.5 Hz` | [Ch 22](22_streaming-serving-quant-rollback.md), Eq. `(B-3)` |
| **5-B Prefix Miss & Collision** | Bill jumps `5–6×`, or rare cross-tenant leakage appears | Dynamic timestamps bust cache into $O(K^2)$; float hash omits `tenant_id` | Check `cached_tokens` (`< 40%`) and key isolation; run `g31` | Freeze static prefix; key on `tenant_id` + `int16` PCM BLAKE3 digest | [Ch 22](22_streaming-serving-quant-rollback.md), [Ch 21](21_voice-agents-frameworks-edge-cases.md) |
| **5-C DeltaNet State Drift** | After barge-in, `3:1` hybrid echoes canceled instructions | Trimmed 8L GQA KV only; forgot 24L irreversible DeltaNet states $\mathbf{S}_t$ | Check linear state norm and rollback fidelity; run `toy 18` & `g21` | Ring-buffer `8` snapshots every `500 ms` (`96 MiB/stream`); 5-step replay | [Ch 12](12_omni-backbone-tmrope-deltanet.md), [Ch 22](22_streaming-serving-quant-rollback.md) |
| **5-D Queue Backlog & Buzz** | Offline `RTF=0.31` backs up live; fricatives buzz | Divided by window length; forced FP8 on `sm_80`; INT4 breaks `Snake` | Recompute $\mathrm{RTF}_{\mathrm{hop}}$ per hop; run `toy 10` & 4 probes | Keep $\mathrm{RTF}_{\mathrm{hop}} < 0.70$, `sm_80` BF16/Marlin, vocoder tail FP16/32 | [Ch 22](22_streaming-serving-quant-rollback.md), [HB-04](../codes/chapters/ch00/research_en/04_serving_edge_and_voice_agents.md#sec-5) |

![Figure B-5: E→P→D three-stage disaggregation, BLAKE3 Prefix Caching, and DeltaNet ring-snapshot rollback](../figures_en/svg/svg_v3_v3_09_epd_prefix_rollback.svg)

*Figure B-5 illustrates the three serving guardrails for Failure Class 5: physical three-stage disaggregation, deterministic `int16` BLAKE3 cache keys, and 8-snapshot millisecond rollback.*

### B.3.6 Failure Class 6: Pretraining and SFT Packing Cross-Sample Leakage, `labels=-100` Misuse, and Multimodal Catastrophic Forgetting

| Scenario | Symptom | Root Cause | 60-Second Probe | Fix | Anchor |
|---|---|---|---|---|---|
| **6-A Packing Leakage** | Packed loss drops fast, yet single-turn inference leaks prior clips | Omitted `cu_seqlens` in `varlen`, or skipped TMRoPE reset at boundaries | Pack two unrelated clips and assert cross-sample attention is `0`; `g33` & `Sim-21` | Pass `int32` `cu_seqlens` block-diagonal masks and reset TMRoPE per clip | [Ch 23](23_data-pipelines-omni-pretraining.md), [Sim-21](../assets/readme/lab/sim21_token_packing_mask_formats.html?lang=en) |
| **6-B `labels=-100` Misuse** | Masked prior clip with `-100` yet cross-talk persists | `-100` masks loss only, never attention; missing `audio_attention_mask` | Inject a large perturbation in `-100` region; check active logits for shifts | Separate loss masks from attention block masks; mask silent padding too | [Ch 24](24_multimodal-sft-offline-preference.md), [Ch 23](23_data-pipelines-omni-pretraining.md) |
| **6-C Forgetting & Resume Spike** | Spoken math drops `> 15 pp` after SFT; loss spikes on resume | Missing `15%–50%` text replay $\rho_{\mathrm{txt}}$; MoE imbalance; `DCP` drops cursor | Compare text-only vs. spoken gap; run `g20` & `g34_lora_molora_routing.py` | Mix text replay or MoLoRA; add modality balance; save RNG/cursor in `DCP` | [Ch 12](12_omni-backbone-tmrope-deltanet.md), [Ch 24](24_multimodal-sft-offline-preference.md) |

### B.3.7 Failure Class 7: Online RL Three-Policy Off-Policy Collapse, Inverted KL `k_3` Sign, and Zero-Variance Dead Groups

| Scenario | Symptom | Root Cause | 60-Second Probe | Fix | Anchor |
|---|---|---|---|---|---|
| **7-A Three-Policy Off-Policy Blowup** | Async rollouts + `FSDP` collapse to gibberish in dozens of steps | $\pi_{\mathrm{beh}}$ drifts from $\pi_{\mathrm{old}}$; true ratio $\rho_{\mathrm{eff}} = (\pi_\theta/\pi_{\mathrm{old}})w_{\mathrm{stale}}$ explodes | Track Eq. `(B-7)` $w_{\mathrm{stale}}$, clip rate, and entropy; run `g35` | Cap staleness steps, match rollout dtype, add $C_{\mathrm{is}}$, or use DAPO/SAPO | [Ch 25](25_audio-online-rl-optimizers.md), Eq. `(B-7)` |
| **7-B Inverted `KL k_3` Sign** | Enabling KL penalty pushes policy away until divergence | Missing `.detach()` on $k_3$ or flipped $\pi_{\mathrm{ref}}/\pi_\theta$ inverts gradient | Set $\pi_\theta > \pi_{\mathrm{ref}}$ and verify gradient pushes down $\ln\pi_\theta$; `g35` | Lock $\rho_{\mathrm{ref}} = \exp(\ln\pi_{\mathrm{ref}} - \ln\pi_\theta)$ with sign unit test | [Ch 25](25_audio-online-rl-optimizers.md), Fig. B-6 |
| **7-C Dead Groups & MoE Spikes** | GRPO flatlines for 1,000 steps; MoE crashes in one step | Skewed difficulty pushes $P_{\mathrm{collapse}} > 35\%$; MoE token ratios spike unclipped | Check zero-variance group share and token-ratio `p99`; run `Lab 5` | Filter prompts to $0.15 < p < 0.85$; switch sparse MoE to sequence GSPO | [Ch 25](25_audio-online-rl-optimizers.md), [Ch 26](26_audio-online-rl-domains.md) |
| **7-D Single-WER Reward Hacking** | Offline WER plunges while playback sounds like robotic chanting | Sole `1 - WER` reward stretches phonemes and flattens prosody for ASR | Plot WER vs. blind CMOS scissors side by side; run `toy 09` | Combine prosody/timbre/emotion rewards (AudioRubrics) with KL anchor | [Ch 26](26_audio-online-rl-domains.md), [Ch 31](31_eval-principles-anti-shortcuts.md) |

![Figure B-6: Single-GPU A800 online RL VRAM budget and KL k_3 autodiff sign verification](../figures_en/svg/svg_v3_v4_04_a800_rl_vram_kl_k3.svg)

*Figure B-6 consolidates `KL k_3` gradient-sign verification, single-card `1×A800 (80 GiB)` online RL VRAM budgets, and the six-metric circuit-breaker panel for Failure Class 7.*

### B.3.8 Failure Class 8: Inflated Evaluation Scores (Asymmetric Normalization, Unstripped `<think>`, `SIM-r` Coloring, and Over-Denoised Paralinguistics)

| Scenario | Symptom | Root Cause | 60-Second Probe | Fix | Anchor |
|---|---|---|---|---|---|
| **8-A Normalization Phantom** | WER jumps tens of pp; inverted punctuation scores `0%` | Asymmetric cleaning fabricates errors; stripping punctuation hides polarity flips | Compare asymmetric vs. symmetric & punctuated runs; `toy 14` & `Sim-12` | Lock symmetric idempotent normalizer; report punctuation-preserving accuracy | [Ch 31](31_eval-principles-anti-shortcuts.md), [Sim-12](../assets/readme/lab/sim12_wer_cer_mer_diff.html?lang=en) |
| **8-B Unstripped `<think>`** | Correct answers get low scores or `WER > 100%` | Scoring raw output without stripping `<think>` or checking `OSR` | Audit 20 failed raw vs. parsed strings via `eval_bench.py` | Strip closed `<think>` blocks first; score malformed outputs as `OSR = 0` | [Ch 15](15_acoustic-reasoning-long-memory.md), [Ch 31](31_eval-principles-anti-shortcuts.md) |
| **8-C `SIM-r` & Small-Sample FAD** | Buzzy model wins similarity by `+0.07`; FAD misfires | Re-encoded `SIM-r` reference rewards codec artifacts; small-sample FAD biases high | Compute `SIM-o` and `SIM-r` side by side for rank flips; `g38` & `toy 14` | Lock raw-waveform `SIM-o` for comparisons; use unbiased $\mathrm{FAD}_\infty$ | [Ch 31](31_eval-principles-anti-shortcuts.md), [Ch 34](34_benchmarks-tracks-6-7-hardcases.md) |
| **8-D Denoising Paralinguistic Erasure** | Clean WER rises while crying, tones, and fricatives collapse | Aggressive suppression wipes breathiness, $f_0$, and fricatives; judge flips `52%` | Run 4 probes ($f_0$, emotion, `4–7.5 kHz` fricative ratio $\eta_{\mathrm{fric}}$, sarcasm) + dual-order judge; `toy 03` | Require all 4 probes (Red Line 4); swap A/B judge order; anchor on human CMOS | [Ch 11](11_paralinguistics-emotion-asa.md), [Ch 31](31_eval-principles-anti-shortcuts.md) |

---

<a id="sec-39-4"></a>

## B.4 On-Call Four-Step Emergency Protocol and Case-10 Part II (4 Multi-Red-Light Triage Field Logs)

When multiple alarms fire together, apply a strict four-step protocol where **physical Layer `L1` preempts `L2`–`L6`**, and once `L1` clears, `L2`–`L6` arbitrate by descending normalized severity. (1) Capture `30 s` of raw stereo edge audio to measure $\mathrm{ERLE}$, bandwidth, and $\delta_{\mathrm{ppm}}$; if abnormal, freeze all downstream tuning. (2) Bypass the LLM and run minimal loopback checks for Mel MAE, four-tone $f_0$, $\mathrm{Click}_{\mathrm{dB}}$, axis-order SNR, and AR-01 net gain. (3) Inspect a single-call OTel waterfall to decompose variance via Eq. `(B-2)` and verify `played_ms`, stale-tail `epoch_id`, and $r = g_j$. (4) Recompute $\mathrm{RTF}_{\mathrm{hop}}$ per hop, verify DeltaNet snapshot rollback, check `cached_tokens` hit rate, and run the four quantization probes.

| Layer | Production Alert & Joint Probe Trigger (`cascade_triage.py` + `g03` / AR-01) | Release Sign-Off Gate | Conflict Arbitration Rule |
|---|---|---|---|
| **L1** | $\mathrm{ERLE} < 10\ \mathrm{dB}$, BW $\le 4.0\ \mathrm{kHz}$, or $\lvert\delta_{\mathrm{ppm}}\rvert > 50$ (extended probe `g03`) | $\mathrm{ERLE} \ge 20\ \mathrm{dB}$ with intact fricatives | Strictly preempts `L2`–`L6` |
| **L2** | $\mathrm{Click}_{\mathrm{dB}} > -30\ \mathrm{dB}$ or $f_0$ error $> 80\ \mathrm{cents}$ | Zero periodic clicks and $f_0 < 50\ \mathrm{cents}$ | Ranked by severity across `L2`–`L6` |
| **L3** | AV offset outside `[-60,+40] ms`, KV `> 85%`, or $\Delta_{\mathrm{audio}} < 30\ \mathrm{pp}$ (AR-01 strict; base `< 10 pp`) | Inside EBU R37 window and passes AR-01 | Ranked by severity across `L2`–`L6` |
| **L4** | GRPO zero-var `> 35%`, $\Delta\mathrm{WER} < -3\ \mathrm{pp}$ with MOS drop `> 0.35` (`g22` checks $\alpha_{\mathrm{aud}} < 15\%$) | Text drop $\le 1.5\ \mathrm{pp}$ and blind CMOS passes | $\alpha_{\mathrm{aud}} < 15\%$ triggers `L4` alert |
| **L5** | $\rho_{\mathrm{phantom}} > 15\%$, stale gen `> 0`, false cut `> 25%`, or $p95 > 800\ \mathrm{ms}$ | Leaks `= 0`, false cut `< 5%`, $p95 \le 400\ \mathrm{ms}$ | Ranked by severity across `L2`–`L6` |
| **L6** | $\mathrm{RTF}_{\mathrm{hop}} \ge 1.0$; SER drop `> 3 pp` with $\lvert\Delta\mathrm{WER}\rvert < 1.5\ \mathrm{pp}$; or cache `< 40%` & `cost_per_min > 0.12` | $\mathrm{RTF}_{\mathrm{hop}} < 0.70$, SER drop $\le 1.5\ \mathrm{pp}$, cache $\ge 80\%$ | Ranked by severity across `L2`–`L6` |

### B.4.1 Case-10 Part II: Four Production Multi-Red-Light Triage Field Logs

Continuing the 9-stage end-to-end tensor shape trace in [Appendix A §A.4.3](38_appendix-symbols-math.md), the four field logs below walk through real multi-alarm closures.

#### Field Log 1 (L1 Preemption): Bluetooth HFP `3.4 kHz` Cutoff with WebRTC AEC Bug 687574

- **Alarms & Listening**: A browser Bluetooth support desk hit `60%` self-barge-in, ASR transcribing the agent's own voice, surging `/s, f, sh/` errors, and `> 1.5 s` latency. Compare bundled clips [`duplex_echo_self_interrupt_stereo.wav`](../assets/audio/v2/scenes/duplex_echo_self_interrupt_stereo.wav) and [`ch12_bluetooth_hfp_cvsd_8k.wav`](../codes/chapters/ch12/audio/ch12_bluetooth_hfp_cvsd_8k.wav).
- **Three-Step Isolation & Closure**: Run `omni_lab.py run C01 --trace`, `ffprobe -show_streams edge.wav`, and `omni_lab.py run E22-01,E22-02 --trace` in order. Applying L1 preemption from **Figure B-1** and Eq. `(B-1)` reveals $\mathrm{ERLE} = 3.0\ \mathrm{dB}$ (WebAudio wired to `destination` bypassed AEC3) plus HFP downshifting to `8 kHz` and chopping fricatives. Routing audio through `MediaStreamAudioDestinationNode` into a DOM `<audio>` element per [HB-04](../codes/chapters/ch00/research_en/04_serving_edge_and_voice_agents.md#sec-7-3) restored `24 dB` ERLE; switching to device mic plus A2DP with `8 kHz` training augmentation cleared all four alerts.

#### Field Log 2 (L2–L3 Concurrent): Mimi/Moshi `N9` Axis Mangling with Asymmetric Normalization Phantom WER

- **Alarms & Listening**: Wiring `12.5 Hz` Mimi into a custom Moshi backbone emitted near-white noise while regression tests simultaneously reported `-12 pp` Chinese WER and `+68 pp` English WER. Compare [`ch04_multistream_misaligned.wav`](../codes/chapters/ch04/audio/ch04_multistream_misaligned.wav) against [`ch04_multistream_aligned.wav`](../codes/chapters/ch04/audio/ch04_multistream_aligned.wav).
- **Three-Step Isolation & Closure**: Run `omni_lab.py run E21-05 --trace`, `omni_lab.py toy 14`, and `run C02,C03 --trace`. Checking [Appendix A §A.4.2](38_appendix-symbols-math.md) confirmed that Mimi's `(B,Q,T)` output was reshaped into `(B,T,Q)`—passing unit tests by luck at `0.64 s` where $T = Q = 8$—while asymmetric reference cleaning triggered [Ch 31](31_eval-principles-anti-shortcuts.md)'s phantom WER. Switching to `np.swapaxes(codes, 1, 2)`, adding non-square shape tests, and locking symmetric idempotent normalization resolved both faults.

#### Field Log 3 (L5 Dual-Alarm): Full-Duplex Phantom Context with Asynchronous MCP `turn_id` Race Callbacks

- **Alarms & Listening**: A caller barged in with `"rebook for tomorrow"`, yet 3 seconds later the agent claimed it had finished reading rule three and then announced a canceled refund. Inspect [`duplex_bargein_yield_stereo.wav`](../assets/audio/v2/scenes/duplex_bargein_yield_stereo.wav) to verify the actual playback cutoff point.
- **Three-Step Isolation & Closure**: Run `omni_lab.py run C05,C06 --trace`, `run E22-09 --trace`, and `workshop smoke` to re-check Workshop 1's fencing rules. Equation `(B-6)` showed that faster-than-real-time TTS ($\mathrm{RTF} = 0.15$) committed `85%` unplayed phantom text while stale callbacks with $r < g_j$ slipped past validation. Flushing all queues on barge-in, reporting `played_ms` for `conversation.item.truncate`, and bumping `TaskLedger` generation $g_j$ to drop $r \neq g_j$ callbacks drove stress-test leaks to zero.

#### Field Log 4 (L6 Dual-Alarm): Long-Audio Prefill Blocking with Full-INT4 Vocoder Fricative Buzz

- **Alarms & Listening**: Offline tests reported `RTF = 0.31` with flat WER, yet live concurrent streaming built unbounded queues accompanied by metallic high-frequency buzz. Compare [`ch13_vocoder_full_int4_buzz.wav`](../codes/chapters/ch13/audio/ch13_vocoder_full_int4_buzz.wav) and [`ch13_vocoder_mixed_int8_fp32tail.wav`](../codes/chapters/ch13/audio/ch13_vocoder_mixed_int8_fp32tail.wav).
- **Three-Step Isolation & Closure**: Run `omni_lab.py run C07,C08 --trace`, `omni_lab.py run E21-08 --trace` (legacy `appendix_a` ID), `omni_lab.py run E22-11 --trace`, and `toy 10`. Dividing by the `320 ms` window masked a true $\mathrm{RTF}_{\mathrm{hop}} = 1.24$ while long prefills starved decode, and full-INT4 vocoder quantization broke `Snake` activations in fricatives. Enabling `E → P → D` disaggregation, chunked prefill, CUDA Graphs, and heterogeneous quantization with FP16/FP32 vocoder tail layers per [Ch 22](22_streaming-serving-quant-rollback.md) cleared both queue buildup and buzz over a 10-minute stress run.

---

<a id="sec-39-5"></a>

## B.5 30-Question Audio LLM Paper and System Review Checklist (`R-01`–`R-30`)

The six tables below condense paper peer review, vendor due diligence, and release sign-off into **30 concrete checks (`R-01`–`R-30`)** spanning the four audio red lines, eight-element parity, causality and `RTF` accounting, four-layer licensing, safety defenses, and statistical rigor. Triggering any single veto threshold warrants **Major Revision or Reject** in academic review and an **immediate release block** in production until matched evidence is supplied.

![Figure B-7: Audio evaluation four red lines, eight-element parity base, and private evaluation MVP](../figures_en/svg/svg_v3_v5_03_4redlines_8elements_mvp.svg)

*Figure B-7 condenses the four red lines and eight-element review shield onto one page, mapping one-to-one onto the six groups below.*

### B.5.1 Group 1 (`R-01`–`R-05`): Four Audio Red Lines and Subjective/Objective Listening Foundations

| ID & Check Item | Veto Threshold | Reviewer Follow-Up Question Template | Anchor |
|---|---|---|---|
| **`R-01` No Cross-Panel MOS** | Subtracting absolute MOS scores copied from separate papers to claim gains | Were all MOS scores in Table X collected on one shared blind panel? If not, report same-panel paired CMOS, Wilcoxon $p$-values, or MUSHRA CIs. | [Ch 31](31_eval-principles-anti-shortcuts.md) |
| **`R-02` Proxy vs. Human Split** | Claiming human-level quality above `MOS > 4.1` on UTMOS alone | In the high-fidelity regime UTMOS penalizes natural breathiness; please add double-blind paired CMOS with at least 30 raters and report proxy correlation. | [Ch 31](31_eval-principles-anti-shortcuts.md) |
| **`R-03` `SIM-o` vs. `SIM-r`** | Reporting only `SIM-r` across codecs or hiding re-encoded references | Please state whether similarity uses raw waveforms (`SIM-o`); if re-encoded references (`SIM-r`) were used, add `SIM-o` to remove codec coloring bias. | [Ch 31](31_eval-principles-anti-shortcuts.md) |
| **`R-04` Symmetric Normalization** | Asymmetric text cleaning creating phantom gains, or dropping punctuation on polarity flips | Please release the normalizer version and confirm symmetric execution; on numbers, proper nouns, and negation pauses, add punctuation-preserving accuracy. | [Ch 31](31_eval-principles-anti-shortcuts.md) |
| **`R-05` Four Probes & Dual-Order Judge** | Hiding tone or fricative loss under denoising/quantization, or skipping A/B judge swaps | Please add four-tone $f_0$ error, emotion accuracy, and `4–7.5 kHz` fricative probes; for LLM judges, report A/B versus B/A swap consistency. | [Ch 11](11_paralinguistics-emotion-asa.md), [Ch 31](31_eval-principles-anti-shortcuts.md) |

### B.5.2 Group 2 (`R-06`–`R-10`): Eight-Element Matched Protocol and Reproducible Disclosure

| ID & Check Item | Veto Threshold | Reviewer Follow-Up Question Template | Anchor |
|---|---|---|---|
| **`R-06` Dataset Version & Survivors** | Mixing dataset revisions (`MMAU` v1 vs. `v05.15.25`) or hiding dead external links | Please list exact dataset versions and evaluated count $N$; for external audiovisual links, report link-rot ratio and confirm baselines ran on the same subset. | [Ch 31](31_eval-principles-anti-shortcuts.md) |
| **`R-07` Acoustic Conditions & Captions** | Enabling subtitles (`w/ sub`) or long CoT alongside audio-only baselines in one column | Please disclose SNR, channels, and subtitle/hotword/thinking switches, and separate audio-only rows from subtitle-assisted rows in main tables. | [Ch 31](31_eval-principles-anti-shortcuts.md) |
| **`R-08` Matched Baseline Decoding** | Using shallow fusion or rescoring for your model while baselines run greedy decoding | Please verify identical decoding and post-processing across all baselines; if an external LM is attached, include a matched ablation without it. | [Ch 06](06_streaming-asr-core-algorithms.md), [Ch 31](31_eval-principles-anti-shortcuts.md) |
| **`R-09` Aggregation & Uncertainty** | Omitting micro/macro definition or claiming SOTA from a `< 0.5 pp` single-seed gap | Please specify micro versus macro averaging and report mean and standard deviation across at least 3 seeds, or paired bootstrap 95% CIs. | [Ch 31](31_eval-principles-anti-shortcuts.md) |
| **`R-10` Primary Source & Config Match** | Unsourced secondary numbers, undated API scores, or config mismatches | Please cite primary sources and API snapshot dates for every baseline, and reconcile layer counts, frame rates, and vocab sizes with public configs. | [HB-06](../codes/chapters/ch00/research_en/06_benchmarks_errata_and_licenses.md#sec-4) |

### B.5.3 Group 3 (`R-11`–`R-15`): Causality Lookahead, Hop-Normalized `RTF`, and Real-Time Latency Accounting

| ID & Check Item | Veto Threshold | Reviewer Follow-Up Question Template | Anchor |
|---|---|---|---|
| **`R-11` Causality & Lookahead** | Claiming "strictly causal real-time" while using future lookahead or full-utterance encoders | Please list $(C_{\mathrm{left}}, C_{\mathrm{chunk}}, C_{\mathrm{right}})$ per module and compute the theoretical algorithmic latency floor $L_{\mathrm{alg}}$ from physical frame hops. | [Ch 04](04_continuous-audio-encoders-alignment.md), [Ch 22](22_streaming-serving-quant-rollback.md) |
| **`R-12` Hop-Normalized `RTF`** | Dividing by overlapping window $D_{\mathrm{win}}$ to hide $\mathrm{RTF}_{\mathrm{hop}} \ge 1.0$ | Please report exact $\mathrm{RTF}_{\mathrm{hop}}$ normalized by new hop $D_{\mathrm{hop}}$ and confirm zero linear queue buildup over a 10-minute live stream. | [Ch 22](22_streaming-serving-quant-rollback.md) |
| **`R-13` True `TTFA / V2V`** | Counting the 44-byte WAV header as first audio, or omitting capture and network hops | Please confirm `TTFA` starts at the first non-silent PCM frame past headers and add client-side stereo same-clock `V2V` distributions. | [Ch 21](21_voice-agents-frameworks-edge-cases.md), [Ch 22](22_streaming-serving-quant-rollback.md) |
| **`R-14` Multi-Stream Tail Latency** | Reporting only `C = 1` mean latency for high-concurrency SLAs while hiding jitter | Please report `P50/P95/P99`, $\mathrm{Jitter}_{\mathrm{MAD}}$, and zero-stall `Goodput_SLO` at `C = 1/8/32` on the target GPU SKU. | [Ch 22](22_streaming-serving-quant-rollback.md), Eq. `(B-2)` |
| **`R-15` Duplex Echo & Barge-In** | Showing anechoic dual-channel demos with no speakerphone tests or phantom truncation bugs | Please add real speakerphone tests (with measured $\mathrm{ERLE}$) and `5%` packet-loss `Pause TOR`, `BC` false-cut rate, and truncation error. | [Ch 18](18_full-duplex-16step-webrtc-svad.md), [Ch 21](21_voice-agents-frameworks-edge-cases.md) |

<div class="sim-embed-card" data-sim-src="../assets/readme/lab/sim12_wer_cer_mer_diff.html?embed=1&amp;lang=en" data-sim-title="Sim-12 Interactive Micro-Simulator: WER/CER/MER Normalization Traps and Phantom Error Rate Bench">
  <div class="sim-embed-bar">
    <div class="sim-embed-info">
      Micro-Simulator: Sim-12 WER / CER / MER Normalization Traps &amp; Symmetric Lock Bench
      <span class="sim-embed-sub">Linked to R-04 and Failure Class 8-A; test score distortions from asymmetric cleaning and punctuation flips</span>
    </div>
    <div class="sim-embed-actions">
      <button type="button" class="sim-activate-btn" aria-expanded="false">Expand Interactive Simulator</button>
      <a class="btn-link" href="../assets/readme/lab/sim12_wer_cer_mer_diff.html?lang=en" target="_blank" rel="noopener">Open Fullscreen</a>
    </div>
  </div>
  <div class="sim-embed-stage"></div>
</div>

### B.5.4 Group 4 (`R-16`–`R-20`): Four-Layer Open-Source Licensing, Hardware Microarchitecture, and Training Disclosure

| ID & Check Item | Veto Threshold | Reviewer Follow-Up Question Template | Anchor |
|---|---|---|---|
| **`R-16` Four-Layer Licensing** | Labeling a release "fully commercial" when code is MIT yet weights or SDK carry restrictions | Please list exact licenses across code, weights, data, and dependencies, flagging every Non-OSI or extra commercial restriction. | [HB-06](../codes/chapters/ch00/research_en/06_benchmarks_errata_and_licenses.md#sec-3) |
| **`R-17` Hardware & Mixed Quant** | Mixing GPU generations or precisions unfairly, or hiding INT4 vocoder artifacts | Please report exact GPU SKU, bit widths, and serving engine, plus vocoder tail protection and all four acoustic quantization probes. | [Ch 22](22_streaming-serving-quant-rollback.md) |
| **`R-18` Params & Binary VRAM** | Reporting only active MoE parameters or using decimal `GB` to understate memory | Please break down total versus active parameters per subsystem and close the long-session binary `GiB` memory budget via Eq. `(B-3)`. | [Ch 12](12_omni-backbone-tmrope-deltanet.md), Eq. `(B-3)` |
| **`R-19` Anti-Forgetting & Packing** | Reporting audio gains while hiding text-benchmark drops, or leaking across packed clips | Please report pre/post text-benchmark deltas, replay ratio $\rho_{\mathrm{txt}}$, and confirmation of `cu_seqlens` masking plus TMRoPE resets during packing. | [Ch 23](23_data-pipelines-omni-pretraining.md), [Ch 24](24_multimodal-sft-offline-preference.md) |
| **`R-20` Edge Thermal & Battery** | Measuring only the first `30 s` cold burst and hiding thermal-throttled stalls | Please add 15-minute steady-state mobile $\mathrm{RTF}_{\mathrm{hop}}$, thermal curves, and measured power plus battery endurance via Eq. `(B-8)`. | [Ch 22](22_streaming-serving-quant-rollback.md), Eq. `(B-8)` |

### B.5.5 Group 5 (`R-21`–`R-25`): Audio Safety, Deepfake Defenses, and Privacy/Regulatory Compliance

| ID & Check Item | Veto Threshold | Reviewer Follow-Up Question Template | Anchor |
|---|---|---|---|
| **`R-21` Audio Jailbreaks & Guardrails** | Running text-only red-teaming with no acoustic jailbreaks or benign-speech utility check | Please report direct-audio jailbreak rates (adversarial waves, whispers, code-switching) and benign-speech utility loss under orthogonal steering. | [Ch 16](16_mechanistic-interp-audiosae-steer.md), [Ch 27](27_audio-llm-safety-guardrails.md) |
| **`R-22` Partial-Spoof `minDCF`** | Testing utterance-level `EER` only on seen vocoders with no unseen or partial-spoof eval | Please add unseen-vocoder and PartialSpoof cross-domain `EER`, `tIoU`, and `minDCF` with explicit prior parameter $\beta_{\mathrm{dcf}}$. | [Ch 28](28_forgery-localization-watermarks.md) |
| **`R-23` Watermark Robustness** | Evaluating extraction only on lossless WAVs that fail after Opus or 4-codebook RVQ | Please test watermark BER after `16 kbps` Opus, `8 kHz` telephony, reverb, and neural codec resynthesis, plus pre/post embedding CMOS. | [Ch 28](28_forgery-localization-watermarks.md) |
| **`R-24` Anonymization Utility** | Testing only ignorant attackers, or destroying intelligibility and emotion | Please report semi-informed attacker speaker `EER` (near `50%`) alongside pre/post WER, four-tone accuracy, and emotion preservation. | [Ch 28](28_forgery-localization-watermarks.md) |
| **`R-25` Consent & 7 Regulations** | Shipping zero-shot voice cloning without consent checks or impersonation blocks | Please document voice-cloning liveness and consent verification, visible/imperceptible provenance marks, and audit compliance across the 7 audio regulations. | [Ch 28](28_forgery-localization-watermarks.md) |

### B.5.6 Group 6 (`R-26`–`R-30`): Anti-Contamination, Anti-Text Shortcuts, and Statistical Significance

| ID & Check Item | Veto Threshold | Reviewer Follow-Up Question Template | Anchor |
|---|---|---|---|
| **`R-26` AR-01 Anti-Blindness** | Failing baseline dual gate (`Ch 31 / G38`: $\Delta_{\mathrm{audio}} \ge 10\ \mathrm{pp}$ & blind $\le 60\%$) or strict `eval_bench.py` gate ($\Delta_{\mathrm{audio}} \ge 30\ \mathrm{pp}$) while claiming auditory breakthroughs | Please report silent counterfactual accuracy and acoustic net gain $\Delta_{\mathrm{audio}}$ to verify gains stem from audio rather than text priors. | [Ch 31](31_eval-principles-anti-shortcuts.md), Eq. `(B-4)` |
| **`R-27` Decontamination & Splits** | Leaking speakers across train/test splits, or hardcoding test-set post-processing rules | Please disclose speaker- and session-disjoint splitting, LSH and embedding deduplication thresholds, and zero test-specific heuristics. | [Ch 23](23_data-pipelines-omni-pretraining.md), [Ch 31](31_eval-principles-anti-shortcuts.md) |
| **`R-28` `<think>` Stripping & `OSR`** | Fuzzy-matching inside unstripped `<think>` traces or dropping malformed cases from the denominator | Please publish parsing rules, format-failure rate, and joint pass rate `OSR` over the full test set after stripping `<think>`. | [Ch 15](15_acoustic-reasoning-long-memory.md), [Ch 31](31_eval-principles-anti-shortcuts.md) |
| **`R-29` Unbiased `FAD` & Debiasing** | Computing naive FAD on `< 100` clips or exploiting recording-device noise floors | Please switch to unbiased $\mathrm{FAD}_\infty$ or subsampled CIs and verify metric stability after matched resampling and recompression. | [Ch 31](31_eval-principles-anti-shortcuts.md) |
| **`R-30` Significance & Elo CI** | Claiming first place on `+16` Elo at `N=600` (half-width `±27.8`) without correction | Please report blind duel count and 95% Elo CIs via Eq. `(B-5)`, paired with non-parametric significance $p$-values. | [Ch 31](31_eval-principles-anti-shortcuts.md), Eq. `(B-5)` |

---

<a id="sec-39-6"></a>

## B.6 Paired Cross-Chapter Diagnostic Workbook and Unified Verification Entry Points

All **12 zero-GPU cross-chapter diagnostic exercises (`E22-01`–`E22-12`)** and **8 on-call triage cards (`C01`–`C08`)** paired with this appendix run via [`cascade_triage.py`](../codes/chapters/appendix_b/core/cascade_triage.py) and hook into [`verify_appendix_b.py`](../codes/chapters/appendix_b/verify_appendix_b.py). See [`exercises_en/README.md`](../exercises_en/README.md) and [`capstones.md`](../exercises_en/capstones.md#cap-01) for the complete index of all 38 standalone workbooks and 16 system-design capstones, and run Appendix B checks directly via the commands below.

```bash
.venv/bin/python scripts/omni_lab.py run appendix_b
.venv/bin/python scripts/omni_lab.py run C01,C05,C07 --trace
.venv/bin/python scripts/omni_lab.py check appendix_b
.venv/bin/python codes/recipes/eval_bench.py --mode dry-run --recipe all --arch sm_80 --dtype bf16
```
