# Zero-Install Offline Interactive Browser Labs (`assets/readme/lab/`)

🌐 [简体中文](README.md) ｜ **English**

This directory contains all **6** single-file, zero-install, offline-runnable interactive browser labs with one-click Chinese/English switching. All six labs use deterministic mathematics and Canvas rendering. Five labs add local 16 kHz PCM/WebAudio synthesis with zero backend or GPU requirements. Autoplay is strictly disabled—all comparison clips share a fixed export gain with a visible volume-safety banner—and labs feature a top **"3-Step Guided Discovery (① Click → ② Drag → ③ Scale to Production LLMs)"** card, plain-language metric glosses, and one-click **"Critical Counterexample"** triggers.

> **Suggested Starting Order**: First-time learners should start with **Lab 1** and **Lab 4** (★ Beginner Essentials, ~3 min each), continue to **Lab 2 / Lab 3** (★★ Architecture), and then dive into **Lab 5 / Lab 6** (★★★ Alignment & Serving Deep Dives, organized into focused tabs).

| Lab | Level / Time | Filename | Linked Chapters | Core Experiment, Focused Tabs & One-Click Counterexamples | Status |
|---|---|---|---|---|---|
| **Lab 1** | ★ Beginner · 3 min | [`lab01_mel_rvq_codec.html`](lab01_mel_rvq_codec.html?lang=en) | Quickstart, Ch. 2, 3, 19 | Mel spectrogram and RVQ codebook depth ($Q = 1\text{–}8$) rate–distortion listening test; counterexample: Mandarin four-tone $f_0$ contours flatten into coarse steps at ultra-low bitrate ($Q=1$) | Published |
| **Lab 2** | ★★ Interm. · 4 min | [`lab02_delay_pattern_tmrope.html`](lab02_delay_pattern_tmrope.html?lang=en) | Ch. 4 | Six multi-stream autoregressive and AV sync layouts (Flatten / Parallel / MusicGen Delay / Moshi RQ-Depth / Qwen2.5 40 ms & Qwen3 80 ms 3D TMRoPE); counterexample: flattening 10 min of 75 Hz × 8 codebooks causes KV-cache and step explosion | Published |
| **Lab 3** | ★★ Interm. · 4 min | [`lab03_flow_matching_ode.html`](lab03_flow_matching_ode.html?lang=en) | Ch. 6, 8 | Straight OT-CFM flows, curved VP-SDE diffusion, and 2-step MeanFlow distillation ODE solvers with formant synthesis; counterexample A: $w_{\mathrm{cfg}}=8.0$ overshoot metallic clipping; counterexample B: 2-step naive Euler collapse on curved diffusion | Published |
| **Lab 4** | ★ Beginner · 3 min | [`lab04_duplex_latency_bargein.html`](lab04_duplex_latency_bargein.html?lang=en) | Quickstart, Ch. 11, 12 | Cascaded pipeline (1150 ms) vs. native full-duplex (320 ms) five-state machine, latency waterfall, and barge-in rollback trace; counterexample: cafe background noise plus user "uh-huh / yeah" backchannel triggers false interruption | Published |
| **Lab 5** | ★★★ Deep Dive · 5 min | [`lab05_grpo_diffro_alignment.html`](lab05_grpo_diffro_alignment.html?lang=en) | Ch. 10, App. C (§22.1) | **4 Focused Tabs + 3-Step Guide**: **Tab 1 (Default)** WER Reward Hacking A/B audition (natural prosody vs. 142 Hz robotic monotone, plus collapsible DuplexPO surgical mask $W_i$); **Tab 2** GRPO zero-variance U-wall $p^G+(1-p)^G$; **Tab 3** GSPO vs. GRPO MoE routing stability with exact i.i.d. sequence geometric mean (theoretical SD of the mean log ratio scales as $1/\sqrt{L}$ under independence); **Tab 4** DiffRO nonlinear MTR Pure-Soft vs. Straight-Through (ST) Gumbel-Softmax bias–variance curves. Counterexamples A/B auto-switch to their matching tab | Published |
| **Lab 6** | ★★★ Deep Dive · 5 min | [`lab06_quantization_vram_spatial.html`](lab06_quantization_vram_spatial.html?lang=en) | Ch. 13, 15, App. C (§22.6) | **6A / 6B Split Tabs + 3-Step Guide**: **Tab 6A (Default)** three-subsystem heterogeneous quantization & H100 binary `GiB` calculator highlighting the **"+0 streams gained yet PESQ 3.16→2.32 cliff"** vocoder INT4 trap and LLM lexical blindspot, plus an interactive **activation kurtosis $\kappa$ slider** showing live 4-bit SQNR collapse (App. C Fig. 87); **Tab 6B** draggable 2D azimuth compass, 4-ch AmbiX FOA active intensity DOA, and binaural stereo rendering. Clicking **Counterexample A / B** auto-switches directly to Tab 6A / 6B | Published |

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
