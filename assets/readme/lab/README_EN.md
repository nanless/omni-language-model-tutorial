# Zero-Install Offline Interactive Browser Labs & Micro-Simulators (`assets/readme/lab/`)

🌐 [简体中文](README.md) ｜ **English**

This directory contains all **14** zero-install, offline-runnable interactive browser tools with one-click Chinese/English switching, light/dark theme support, and `?embed=1&tab=<name>` single-concept focused embedding: **6 comprehensive labs (`Lab 1`–`Lab 6`) + 8 chapter micro-simulators (`Sim-01`–`Sim-16`)**. Every tool runs deterministic mathematics and Canvas/SVG rendering locally in the browser with zero backend, GPU, or external CDN requirements. The **9** tools with synthesized audio, live WebAudio playback, or bundled real-speech audition strips from Audio Pack v2 (**Labs 1, 3, 4, 5, 6** and **Sim-01, 02, 13, 16**) start muted with autoplay disabled (static WAV players use `controls preload="none"`), share fixed export gains, and display a visible volume-safety notice. Each tool keeps guided prompts in both standalone and `?embed=1` embedded modes (tightening the header automatically when embedded) and supports direct sub-panel focus via `?tab=...`.

> **Suggested Starting Order**: First-time learners can start with **Lab 1**, **Lab 4**, and **Sim-01** (★ Beginner Essentials, ~3 min each), follow chapter micro-simulators (**Sim-02 / 04 / 09 / 12 / 13 / 14 / 16**) alongside **Lab 2 / Lab 3** (★★ Architecture & Generation), and finish with **Lab 5 / Lab 6** (★★★ Alignment & Serving).

## 1. Six Comprehensive Interactive Labs (`lab01`–`lab06`)

| Lab | Level / Time | Online (GitHub Pages `?lang=en`) | Offline (local `.html`) | Linked Chapters | Core Experiment, Focused Tabs & One-Click Counterexamples | Status |
|---|---|---|---|---|---|---|
| **Lab 1** | ★ Beginner · 3 min | [▶ Open Online](https://nanless.github.io/omni-language-model-tutorial/assets/readme/lab/lab01_mel_rvq_codec.html?lang=en) | [`lab01_mel_rvq_codec.html`](lab01_mel_rvq_codec.html) | Quickstart, Ch. 2, 3, 20 | Real RVQ / FSQ codebook depth ($Q = 1\text{–}8$) rate–distortion listening test and residual PSD; integrates Audio Pack v2 real cafe and dense-sibilant audition strips; counterexample: Mandarin four-tone $f_0$ contours flatten into coarse steps at ultra-low bitrate ($Q=1$) | Published |
| **Lab 2** | ★★ Interm. · 4 min | [▶ Open Online](https://nanless.github.io/omni-language-model-tutorial/assets/readme/lab/lab02_delay_pattern_tmrope.html?lang=en) | [`lab02_delay_pattern_tmrope.html`](lab02_delay_pattern_tmrope.html) | Ch. 6 | Six multi-stream autoregressive and AV sync layouts (Flatten / Parallel / MusicGen Delay / Moshi RQ-Depth / Qwen2.5 40 ms & Qwen3 80 ms 3D TMRoPE); counterexample: flattening 10 min of 75 Hz × 8 codebooks causes KV-cache and step explosion | Published |
| **Lab 3** | ★★ Interm. · 4 min | [▶ Open Online](https://nanless.github.io/omni-language-model-tutorial/assets/readme/lab/lab03_flow_matching_ode.html?lang=en) | [`lab03_flow_matching_ode.html`](lab03_flow_matching_ode.html) | Ch. 5, 8 | Straight OT-CFM flows, curved VP-SDE diffusion, and 2-step MeanFlow distillation ODE solvers with formant synthesis; integrates Audio Pack v2 same-text four-emotion audition strips; counterexample A: $w_{\mathrm{cfg}}=8.0$ overshoot metallic clipping; counterexample B: 2-step naive Euler collapse on curved diffusion | Published |
| **Lab 4** | ★ Beginner · 3 min | [▶ Open Online](https://nanless.github.io/omni-language-model-tutorial/assets/readme/lab/lab04_duplex_latency_bargein.html?lang=en) | [`lab04_duplex_latency_bargein.html`](lab04_duplex_latency_bargein.html) | Quickstart, Ch. 9, 10 | Cascaded pipeline (1150 ms) vs. native full-duplex (320 ms) five-state machine, latency waterfall, three-track real-time billing, and barge-in rollback trace; integrates Audio Pack v2 stereo backchannel, barge-in, and echo self-interruption audition strips; counterexample: cafe noise plus user "uh-huh / yeah" backchannel triggers false interruption | Published |
| **Lab 5** | ★★★ Deep Dive · 5 min | [▶ Open Online](https://nanless.github.io/omni-language-model-tutorial/assets/readme/lab/lab05_grpo_diffro_alignment.html?lang=en) | [`lab05_grpo_diffro_alignment.html`](lab05_grpo_diffro_alignment.html) | Ch. 13, App. C (§23.1) | **Tab 1** compares synthetic audio, proxy WER, and simulated naturalness alongside Audio Pack v2 bilingual sincere vs. ironic audition strips; **Tab 2** explores tied GRPO rewards; **Tab 3** compares GSPO and GRPO routing variability; **Tab 4** varies DiffRO temperature for soft vs. straight-through gradients (supports `?tab=wer\|grpo\|gspo\|diffro`) | Published |
| **Lab 6** | ★★★ Deep Dive · 5 min | [▶ Open Online](https://nanless.github.io/omni-language-model-tutorial/assets/readme/lab/lab06_quantization_vram_spatial.html?lang=en) | [`lab06_quantization_vram_spatial.html`](lab06_quantization_vram_spatial.html) | Ch. 14, 18, App. C (§23.6) | **6A** estimates H100 capacity, sweeps activation kurtosis, and compares T-Mimi Table 2 50k-step PESQ-WB (2.99 mixed / 2.74 INT8 / 2.32 INT4) with synthetic buzz audio; **6B** drags an azimuth compass driving live WebAudio StereoPanner / ITD-ILD binaural panning and mono collapse (supports `?tab=6a\|6b`) | Published |

## 2. Eight Chapter Micro-Simulators (`sim01`–`sim16`)

| Micro-Sim | Level / Time | Online (GitHub Pages `?lang=en`) | Offline (local `.html`) | Linked Chapters | Core Mathematical Kernel & Interactive Counterexamples | Status |
|---|---|---|---|---|---|---|
| **Sim-01** | ★ Beginner · 3 min | [▶ Open Online](https://nanless.github.io/omni-language-model-tutorial/assets/readme/lab/sim01_math_sampling_stft_rope.html?lang=en) | [`sim01_math_sampling_stft_rope.html`](sim01_math_sampling_stft_rope.html) | Ch. 0 (Math Foundations) | Exact Radix-2 FFT aliasing and uniform quantization (with WebAudio original high-frequency vs. aliased-tone playback), periodic Hann STFT time–frequency tradeoff, and orthogonal RoPE complex-plane rotation (supports `?tab=all\|a\|b\|c`) | Published |
| **Sim-02** | ★★ Interm. · 3 min | [▶ Open Online](https://nanless.github.io/omni-language-model-tutorial/assets/readme/lab/sim02_frontend_mel_rf.html?lang=en) | [`sim02_frontend_mel_rf.html`](sim02_frontend_mel_rf.html) | Ch. 2 | HTK unit-peak vs. Slaney unit-area Mel filterbanks and white-noise high-frequency tilt; integrates Audio Pack v2 bilingual dense-sibilant and cafe-noise audition strips; multi-layer causal/centered/dilated Conv1D exact receptive field (supports `?tab=mel\|rf`) | Published |
| **Sim-04** | ★★ Interm. · 4 min | [▶ Open Online](https://nanless.github.io/omni-language-model-tutorial/assets/readme/lab/sim04_ctc_rnnt_lattice.html?lang=en) | [`sim04_ctc_rnnt_lattice.html`](sim04_ctc_rnnt_lattice.html) | Ch. 4 | Exact log-space CTC forward-backward DP (blank $\varepsilon$ splitting repeated characters) and 2D $(t, u)$ RNN-T / TDT duration-skip lattice DP; counterexample: fast speech $U > T$ gives 0 CTC paths while RNN-T succeeds (supports `?tab=ctc\|rnnt`) | Published |
| **Sim-09** | ★★ Interm. · 4 min | [▶ Open Online](https://nanless.github.io/omni-language-model-tutorial/assets/readme/lab/sim09_data_mix_replay.html?lang=en) | [`sim09_data_mix_replay.html`](sim09_data_mix_replay.html) | Ch. 11, 12 | Temperature-scaled five-domain mixing $p_i \propto D_i^{1/T_{\mathrm{mix}}}$ & Shannon entropy, closed-form text-replay anti-forgetting ODE (Eqs. 12-4–12-5) & §11.5.3 drift bound, and long-speech DPO length-bias sign flip vs. SimPO (supports `?tab=mix\|replay\|dpo`) | Published |
| **Sim-12** | ★ Beginner · 3 min | [▶ Open Online](https://nanless.github.io/omni-language-model-tutorial/assets/readme/lab/sim12_wer_cer_mer_diff.html?lang=en) | [`sim12_wer_cer_mer_diff.html`](sim12_wer_cer_mer_diff.html) | Ch. 15 | Six independent text normalizers and exact Wagner-Fischer Levenshtein DP alignment decomposing WER / CER / bilingual MER; counterexample: one-sided normalization creating phantom errors | Published |
| **Sim-13** | ★★ Interm. · 4 min | [▶ Open Online](https://nanless.github.io/omni-language-model-tutorial/assets/readme/lab/sim13_watermark_privacy.html?lang=en) | [`sim13_watermark_privacy.html`](sim13_watermark_privacy.html) | Ch. 16 | Three-generation audio watermark exact binomial $p$-value & Shannon capacity (Eq. 16-12) plus Deepfake-Eval-2024 wild AUC stress test, McAdams pole-angle warping (Eqs. 16-14–16-15), and 2026-12-25 compliance matrix; integrates Audio Pack v2 clean vs. +5 dB noisy master strips (supports `?tab=wm\|mc\|law`) | Published |
| **Sim-14** | ★★★ Deep Dive · 4 min | [▶ Open Online](https://nanless.github.io/omni-language-model-tutorial/assets/readme/lab/sim14_masked_diffusion_lm.html?lang=en) | [`sim14_masked_diffusion_lm.html`](sim14_masked_diffusion_lm.html) | Ch. 17 | Absorbing-mask discrete diffusion (MDLM) parallel unmasking with exact $1/\tau$ ELBO invariance (2.7726 nats), plus $\sigma$-VAE 1 kbps strict band $[0.1414, 0.25]$ and high-dimension capacity checks (supports `?tab=mdlm\|sigma`) | Published |
| **Sim-16** | ★★ Interm. · 4 min | [▶ Open Online](https://nanless.github.io/omni-language-model-tutorial/assets/readme/lab/sim16_av_lipsync_estop.html?lang=en) | [`sim16_av_lipsync_estop.html`](sim16_av_lipsync_estop.html) | Ch. 19 | ITU-R BT.1359-1 / EBU R37 asymmetric AV lip-sync tolerance windows with manual muted-by-default flash-click beat demo, plus embodied robot voice E-stop braking clearance and 25→90 Hz resampling jitter; integrates Audio Pack v2 120 BPM real djembe (0 ms / +120 ms) and industrial bearing-noise E-stop strips (supports `?tab=sync\|estop`) | Published |

## 3. Shared Core Assets & Offline Same-Directory Requirement

All 14 interactive tools load two shared, zero-dependency files via relative paths from this same directory:

| Shared File | Role | Offline Packaging Requirement |
|---|---|---|
| [`lab_core.css`](lab_core.css) | Light/dark theme tokens, high-contrast controls, and responsive layout styles | Must stay in the same directory as each `.html` tool |
| [`lab_core.js`](lab_core.js) | Chinese/English switching, theme persistence, fixed-gain PCM16 WAV encoder, and shared UI helpers | Must stay in the same directory as each `.html` tool |

> **Offline launch**: Double-click any `.html` file directly from your local file manager (when opened directly without `?lang=en`, click the top-right language button inside the page to switch to English), or open it from the [`site_en/index.html`](../../../site_en/index.html) navigation bar. **When copying any `.html` tool elsewhere for standalone offline use, copy `lab_core.css` and `lab_core.js` alongside it in the same directory** (and preserve relative paths to `assets/audio/v2/` if using the Audio Pack v2 audition strips), or styling, themes, and bilingual controls will not load. Lower your device volume before playing audio in the 9 audio-enabled tools (Labs 1, 3, 4, 5, 6 and Sim-01, 02, 13, 16), and wear headphones for Lab 6 Tab 6B to hear binaural azimuth shifts clearly.

## Offline interaction checks

Two offline verification scripts are available from the repository root:

1. **Deterministic math kernel & bilingual VM contract (all 14 tools + 6-lab math/WAV invariants)**: run `node assets/readme/lab/export-labs.mjs --check` to verify offline policy, the 14-tool switcher, and `?lang=en` zero CJK across all 14 tools, plus numerical invariants, shared export gains, WAV encoding, and simulated UI events on the 6 comprehensive labs.
2. **Real headless browser integration check (all 14 tools: 6 labs + 8 micro-simulators)**: requires Node.js 22+ and Chrome or Chromium. Set `CHROME_BIN` to the executable if installed in a custom location:

```bash
node assets/readme/lab/check-labs-browser.mjs
```

This command launches a muted headless browser with a temporary profile, takes the page offline, and verifies all 14 local `.html` files across 390 px and 1366 px viewports in both Chinese and English entry modes. It replays tabs, controls, counterexamples, resets, and language round trips while checking for zero JS exceptions, zero nonfinite numbers (`NaN`/`Infinity`), zero horizontal overflow, zero external requests, and inline SVG favicons. Canvas and SVG checks exclude blank outputs; review graphical semantics, touch interaction, and audible playback separately.

## What the checks establish

Record date, input, device and route, sample rate, clock, warm-up, network, event counts and failures per run. Use [HB-07 §2.4](../../../codes/chapters/ch00/research_en/07_capstone_voice_agent_and_omni_sft.md) to generate a synthetic timing record.

| Test | Evidence and current scope |
|---|---|
| Simulation | Synthetic signals and offline browser interaction checks across all 14 tools. Record the selected mode and counterexample. |
| Hardware playback | Unverified here. Replay on target speakers and headset, logging echo and interruptions. |
| Human sessions | Unverified here. Obtain consent first, minimize retained data and define deletion date and owner. Report paired results and uncertainty separately. |
| Assistive technology | Unverified here. Record OS, browser and screen reader. Check keyboard focus, labels, updates and mobile touch operation. |
