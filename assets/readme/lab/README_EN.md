# Zero-Install Offline Interactive Browser Labs (`assets/readme/lab/`)

🌐 [简体中文](README.md) ｜ **English**

This directory contains all **6** single-file, zero-install, offline-runnable interactive browser labs with one-click Chinese/English switching. All six labs use deterministic mathematics and Canvas rendering. Five labs add local 16 kHz PCM/WebAudio synthesis with zero backend or GPU requirements. Autoplay is strictly disabled—all comparison clips share a fixed export gain with a visible volume-safety banner—and labs feature a top **"3-Step Guided Discovery (① Click → ② Drag → ③ Scale to Production LLMs)"** card, plain-language metric glosses, and one-click **"Critical Counterexample"** triggers.

> **Suggested Starting Order**: First-time learners should start with **Lab 1** and **Lab 4** (★ Beginner Essentials, ~3 min each), continue to **Lab 2 / Lab 3** (★★ Architecture), and then dive into **Lab 5 / Lab 6** (★★★ Alignment & Serving Deep Dives, organized into focused tabs).

| Lab | Level / Time | Filename | Linked Chapters | Core Experiment, Focused Tabs & One-Click Counterexamples | Status |
|---|---|---|---|---|---|
| **Lab 1** | ★ Beginner · 3 min | [`lab01_mel_rvq_codec.html`](lab01_mel_rvq_codec.html?lang=en) | Quickstart, Ch. 2, 3, 19 | Mel spectrogram and RVQ codebook depth ($Q = 1\text{–}8$) rate–distortion listening test; counterexample: Mandarin four-tone $f_0$ contours flatten into coarse steps at ultra-low bitrate ($Q=1$) | Published |
| **Lab 2** | ★★ Interm. · 4 min | [`lab02_delay_pattern_tmrope.html`](lab02_delay_pattern_tmrope.html?lang=en) | Ch. 6 | Six multi-stream autoregressive and AV sync layouts (Flatten / Parallel / MusicGen Delay / Moshi RQ-Depth / Qwen2.5 40 ms & Qwen3 80 ms 3D TMRoPE); counterexample: flattening 10 min of 75 Hz × 8 codebooks causes KV-cache and step explosion | Published |
| **Lab 3** | ★★ Interm. · 4 min | [`lab03_flow_matching_ode.html`](lab03_flow_matching_ode.html?lang=en) | Ch. 5, 8 | Straight OT-CFM flows, curved VP-SDE diffusion, and 2-step MeanFlow distillation ODE solvers with formant synthesis; counterexample A: $w_{\mathrm{cfg}}=8.0$ overshoot metallic clipping; counterexample B: 2-step naive Euler collapse on curved diffusion | Published |
| **Lab 4** | ★ Beginner · 3 min | [`lab04_duplex_latency_bargein.html`](lab04_duplex_latency_bargein.html?lang=en) | Quickstart, Ch. 11, 12 | Cascaded pipeline (1150 ms) vs. native full-duplex (320 ms) five-state machine, latency waterfall, and barge-in rollback trace; counterexample: cafe background noise plus user "uh-huh / yeah" backchannel triggers false interruption | Published |
| **Lab 5** | ★★★ Deep Dive · 5 min | [`lab05_grpo_diffro_alignment.html`](lab05_grpo_diffro_alignment.html?lang=en) | Ch. 10, App. C (§22.1) | **Tab 1** compares synthetic audio, proxy WER and simulated naturalness. The DuplexPO mask removes direct contributions from outside the window. Shared weights can still change. **Tab 2** explores tied GRPO rewards. **Tab 3** compares GSPO and GRPO routing variability. **Tab 4** varies DiffRO temperature to compare soft and straight-through estimators. | Published |
| **Lab 6** | ★★★ Deep Dive · 5 min | [`lab06_quantization_vram_spatial.html`](lab06_quantization_vram_spatial.html?lang=en) | Ch. 13, 15, App. C (§22.6) | **6A** estimates H100 capacity and varies activation kurtosis. At 50k steps, T-Mimi Table 2 reports PESQ-WB of 2.99, 2.74 and 2.32 for mixed precision, full INT8 and full INT4. The player illustrates buzz with synthetic audio. **6B** uses a draggable compass to compare AmbiX FOA active intensity with binaural playback. | Published |

> **Offline launch**: Double-click any `.html` file directly from your local filesystem, or open it from the [`site_en/index.html`](../../../site_en/index.html) navigation bar. Lower your device volume before playing audio in Labs 1, 3, 4, 5, and 6, and wear headphones for Lab 6 Tab 6B to hear binaural azimuth shifts clearly.

## Offline interaction checks

From the repository root, run `node assets/readme/lab/export-labs.mjs --check` for model values, shared gains and simulated page events. The separate browser check requires Node.js 22 or later and Chrome or Chromium. Set `CHROME_BIN` to the executable if it is installed in a custom location.

```bash
node assets/readme/lab/check-labs-browser.mjs
```

This command launches a muted headless browser with a temporary profile and takes the page offline before loading local files. It reports parameter changes, counterexamples, resets and language round trips for both entry languages at widths of 390 and 1366 pixels. Canvas checks exclude blank or solid-color plots. Review the graphical content, touch interaction and audible playback separately.

## What the checks establish

Record date, input, device and route, sample rate, clock, warm-up, network, event counts and failures per run. Use [HB-07 §2.4](../../../codes/chapters/ch00/research_en/07_capstone_voice_agent_and_omni_sft.md) to generate a synthetic timing record.

| Test | Evidence and current scope |
|---|---|
| Simulation | Synthetic signals and interaction checks only. Record the selected mode and counterexample. |
| Hardware playback | Unverified here. Replay on target speakers and headset, logging echo and interruptions. |
| Human sessions | Unverified here. Obtain consent first, minimize retained data and define deletion date and owner. Report paired results and uncertainty separately. |
| Assistive technology | Unverified here. Record OS, browser and screen reader. Check keyboard focus, labels, updates and mobile touch operation. |
