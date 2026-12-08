# Quickstart: 15-Minute Zero-GPU Lab & Study Paths

🌐 [简体中文](../chapters/00a_quickstart.md) ｜ **English**

> Quickstart · Previous: [Overview & Navigation](00_overview.md) | Next: [Chapter 0 Math, Signal & Deep Learning Foundations](00_math-foundations.md) | [Appendix C Advanced Math Toolbox](21_appendix-advanced-math.md)

---

Right after finishing [Overview & Navigation](00_overview.md), spend 15 minutes before Chapter 0 to hear the core tensions of audio language models and run your first end-to-end CPU experiment. Newcomers rarely stall because the math is hard; they stall because they hit cross-disciplinary notation before ever hearing quantization distortion or feeling a one-second latency wall.

This guide skips heavy proofs and downloads zero model weights. It walks you through four immediate wins: zero-install browser demos, a five-minute pure-NumPy setup, a standalone 50-line speech lab, and a study track matched to your time budget.

---

## 1. Zero-Install Audition & 5-Minute Local Setup

Before opening a terminal, spend three minutes in the repository's zero-install, single-file browser labs. Each page synthesizes 16 kHz audio locally using pure client-side math and WebAudio, with no Python installation, no microphone permission, and autoplay strictly disabled (please lower your playback volume before pressing play).

1. **Lab 1 (Mel & RVQ Bitrate-Distortion)**: [Run Lab 1 online](https://nanless.github.io/omni-language-model-tutorial/assets/readme/lab/lab01_mel_rvq_codec.html?lang=en), or open [`lab01_mel_rvq_codec.html`](../assets/readme/lab/lab01_mel_rvq_codec.html) offline (click the in-page English toggle or append `?lang=en` in your browser bar). Step residual depth across $Q=1, 2, 4, 8$ as metallic noise fades; then enable **"Critical Counterexample: Mandarin Four-Tone Preset"** to hear pitch collapse.
2. **Lab 4 (Full-Duplex Barge-In & V2V Latency)**: [Run Lab 4 online](https://nanless.github.io/omni-language-model-tutorial/assets/readme/lab/lab04_duplex_latency_bargein.html?lang=en), or open [`lab04_duplex_latency_bargein.html`](../assets/readme/lab/lab04_duplex_latency_bargein.html) offline. Compare the 1150 ms cascade against the 320 ms native full-duplex path, click **"Barge In Now"** to trace rollback, and toggle **"Critical Counterexample: Cafe Noise & Backchannels"**. See all six labs in the [Browser Labs Index](../assets/readme/lab/README_EN.md).
3. **Four A/B failure-mode cases on the course homepage**: Open the [online showcase](https://nanless.github.io/omni-language-model-tutorial/site_en/#course-cases) or local [`site_en/index.html#course-cases`](../site_en/index.html#course-cases). Export gain is locked within each pair so four production failures stand out immediately:
   - **Case 01 (Ch. 3)**: 160 ms hard-cut chunk clicks (click ratio `57.38×`) vs. complementary Hann OLA crossfade (`3.06×`, `18.7×` lower).
   - **Case 02 (Ch. 9, headphones recommended)**: Stereo L = user, R = assistant; 320 ms backchannel `DUAL` hold vs. 150 ms barge-in yield.
   - **Case 03 (Ch. 12)**: Uniform full-INT4 vocoder metallic buzz (scale-invariant signal-to-distortion ratio, `SI-SDR 10.10 dB`) vs. INT8 + FP32 tail (`38.63 dB`).
   - **Case 04 (Ch. 18)**: Mandarin `/ma/` four-tone $f_0$ preservation vs. coarse quantization flattened to `192 Hz`.

Once you clone the repository, five top-level folders show where everything lives:

| Folder | What Lives Inside | Typical Use |
|---|---|---|
| `chapters/` & `chapters_en/` | 25 bilingual chapters (incl. `Ch. 10a`), overview, and Appendices A–C | Primary reading and formula lookup |
| `codes/chapters/` | 35 pure-NumPy kernels, 331 exercises, 88 reports, 102 WAVs, 8 handbooks & 247-repo lockfile | Verifying examples, running labs, listening, checking GPU recipes |
| `assets/readme/lab/` | Six zero-install standalone bilingual browser labs | Instant listening walkthroughs or classroom demos |
| `figures/` & `figures_en/` | 2 × 143 high-resolution Chinese and English numbered PNG figures | Inspecting curves and architecture details up close |
| `scripts/` & `tests/` | Style linter, site/PDF builders, and cross-platform regression tests | Checking setup health or verifying edits |

Next, set up the zero-GPU local Python environment. The root `requirements.txt` pins only six lightweight packages (`numpy`, `matplotlib`, `Markdown`, `pypdf`, `pillow`, and `fonttools`) and usually finishes in under thirty seconds. On **macOS or Linux**, confirm `python3 --version` is `3.12+` (substitute `python3.13` if older) in the repository root, then run:

```bash
python3 -m venv .venv
.venv/bin/python -m pip install --upgrade pip
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m codes.chapters.ch00.chapter00_exercises
```

In **Windows PowerShell**, run the matching four commands from the repository root:

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m codes.chapters.ch00.chapter00_exercises
```

The final command runs all 16 zero-GPU foundational math exercises in Chapter 0 (`E00-01` through `E00-16`) in under half a second, exiting with code `0` and printing deterministic verification values. If your first setup hits a snag, consult the four-row troubleshooting table below:

| Common Symptom | Likely Cause | One-Step Fix |
|---|---|---|
| `python3: command not found` | Python `3.12+` is not installed, or the binary is named `py` / `python` on Windows | Check `python --version` (`3.12+`) or invoke the explicit interpreter path |
| `No module named 'codes'` | Command was launched from a subfolder (`chapters/` or `codes/`) or omitted `-m` | `cd` back to the repository root containing `requirements.txt` and keep `-m` |
| Slow or timed-out `pip` downloads | Transient congestion on the default PyPI index | Retry or pass a nearby PyPI mirror via `-i <mirror_url>` |
| Missing `numpy` after installation | Terminal invoked the global system `python` instead of `.venv` | Always invoke `.venv/bin/python` (`.\.venv\Scripts\python.exe` on Windows) |

Once the Chapter 0 check passes, run your first end-to-end speech experiment below.

---

## 2. Your First 15-Minute Omni Speech Lab (End-to-End Pure NumPy)

In roughly 50 lines of standalone pure NumPy—with zero repository imports—you can build a miniature speech tokenization and turn-taking workbench from scratch. The script walks through the four physical pillars of this book in one run: **waveform sampling → Log-Mel compression → multi-stage RVQ quantization → end-to-end response latency budgeting**.

Trace the signal flow and rate-reduction stages first so every printed number matches your mental model:

```text
  16 kHz Synthetic Vowel Waveform (40,960 samples, 2.56 s; f0 + /a/->/i/->/u/->/e/)
        |
        v  25 ms Hann window (N_fft=400), 10 ms hop (H=160), 40-band HTK Mel filterbank
  100 Hz Log-Mel Spectrogram (40 x 254 frames) -----> 100 Hz fidelity reference ref
        |
        v  2x temporal average pooling (pool=2 -> 20 ms token hop)
   50 Hz Acoustic Frames (127 frames x 40 dims, zero-mean centered)
        |
        v  Q = 1, 2, 4, 8 Residual Vector Quantization stages (K = 2^3 = 8 centroids)
  Multi-Stage Token Stream ----> Bitrate (kbps), 100 Hz Mel SNR (dB), staircase delay (ms)
        |
        v  End-to-End Time-to-First-Audio (TTFA) Turn-Taking Budget
  Cascaded Pipeline (1150 ms)  vs.  Native Full-Duplex Dual-Stream (320 ms, 3.59x faster)
```

Before executing the script, work through three quick pencil-and-paper predictions:

1. **Nyquist frequency and frame hop**: At sampling rate $f_s = 16000\ \mathrm{Hz}$, the highest alias-free frequency is the Nyquist limit $f_{\mathrm{Nyq}} = f_s / 2 = 8000\ \mathrm{Hz}$. An STFT hop of $H = 160$ samples equals $160 / 16000 = 10\ \mathrm{ms}$ ($100\ \mathrm{Hz}$); pooling by $2\times$ yields a token frame rate of $f_r = 50\ \mathrm{Hz}$ (`f_tok` in the script, $20\ \mathrm{ms}$ per token).
2. **RVQ bitrate, staircase delay, and PCM baseline**: Each codebook holds $V_q = 2^b = 2^3 = 8$ centroids (printed as `K=8`, requiring $\log_2 V_q = 3\ \mathrm{bits}$). Stacking $Q$ residual stages with unit inter-codebook offset $\Delta = 1$ frame gives theoretical bitrate and full-staircase delay-pattern wait time:

$$
R = f_r \cdot Q \cdot \log_2 V_q = 50 \times Q \times 3 = 150\,Q\ \mathrm{bps}, \qquad
L_{\mathrm{delay}} = \frac{Q - 1}{f_r}.
$$

Evaluating $Q \in \{1, 2, 4, 8\}$ predicts bitrates of **$0.15$, $0.30$, $0.60$, and $1.20\ \mathrm{kbps}$** with staircase delays of **$0.0$, $20.0$, $60.0$, and $140.0\ \mathrm{ms}$**. Compared to uncompressed $16$-bit PCM at $16\ \mathrm{kHz}$ ($256\ \mathrm{kbps}$, theoretical full-scale SQNR $6.0206 \times 16 + 1.7609 \approx 98.09\ \mathrm{dB}$), $1.20\ \mathrm{kbps}$ achieves over $200\times$ bitrate compression.

3. **Cascaded vs. native full-duplex time-to-first-audio (TTFA) budget**: A half-duplex cascade waits serially through endpointing ($300\ \mathrm{ms}$), ASR finalization ($200\ \mathrm{ms}$), LLM first token ($350\ \mathrm{ms}$), TTS first packet ($220\ \mathrm{ms}$), and network buffering ($80\ \mathrm{ms}$), totaling $1150\ \mathrm{ms}$. A native full-duplex model advances causal codec frames ($80\ \mathrm{ms}$), dual-stream stepping ($100\ \mathrm{ms}$), causal vocoding ($60\ \mathrm{ms}$), and network buffering ($80\ \mathrm{ms}$), totaling $320\ \mathrm{ms}$:

$$
\frac{L_{\mathrm{cascade}}}{L_{\mathrm{duplex}}} = \frac{300 + 200 + 350 + 220 + 80}{80 + 100 + 60 + 80} = \frac{1150}{320} \approx 3.59\times.
$$

Save the complete standalone script below as `first_omni_lab.py` and run `.venv/bin/python first_omni_lab.py` from the repository root (in Windows PowerShell, use `.\.venv\Scripts\python.exe first_omni_lab.py`):

```python
import numpy as np

fs, dur, n_fft, hop, n_mels = 16000, 2.56, 400, 160, 40
pool, bits, q_max, vad_eot = 2, 3, 8, 300.0
rng = np.random.default_rng(2026)

# 1. Deterministic 16 kHz voiced vowel trajectory (/a/ -> /i/ -> /u/ -> /e/)
n = int(round(fs * dur))
t = np.arange(n, dtype=np.float64) / fs
f0 = 135.0 + 35.0 * np.sin(2 * np.pi * 0.75 * t) + 12.0 * np.cos(2 * np.pi * 1.9 * t)
phase = 2 * np.pi * np.cumsum(f0) / fs
f1, f2, f3 = [np.interp(t, [0, 0.85, 1.71, dur], v) for v in (
    [730, 270, 300, 530], [1090, 2290, 870, 1840], [2440, 3010, 2240, 2480])]
wav = sum((1 / (1 + ((h * f0 - f1) / 85) ** 2) + 1 / (1 + ((h * f0 - f2) / 115) ** 2)
           + 1 / (1 + ((h * f0 - f3) / 175) ** 2)) / (h ** 0.7) * np.sin(h * phase) for h in range(1, 28))
wav += 0.025 * np.std(wav) * rng.standard_normal(n)
wav = 0.7 * wav / (np.max(np.abs(wav)) + 1e-12)

# 2. 100 Hz Log-Mel spectrogram -> temporal pooling to f_tok = (fs / hop) / pool
win = 0.5 - 0.5 * np.cos(2 * np.pi * np.arange(n_fft) / n_fft)
n_frames = 1 + (n - n_fft) // hop
frames = np.lib.stride_tricks.sliding_window_view(wav, n_fft)[::hop][:n_frames] * win
power = np.abs(np.fft.rfft(frames, n=n_fft, axis=1).T) ** 2
mel_pts = np.linspace(0.0, 2595.0 * np.log10(1.0 + fs / 1400.0), n_mels + 2)
hz_pts, freqs = 700.0 * (10.0 ** (mel_pts / 2595.0) - 1.0), np.linspace(0.0, fs / 2.0, n_fft // 2 + 1)
fb = np.maximum(0.0, np.minimum(
    (freqs[None, :] - hz_pts[:-2, None]) / np.maximum(hz_pts[1:-1, None] - hz_pts[:-2, None], 1e-12),
    (hz_pts[2:, None] - freqs[None, :]) / np.maximum(hz_pts[2:, None] - hz_pts[1:-1, None], 1e-12)))
log_mel = np.log(np.maximum(fb @ power, 1e-10))
f_tok, t_tok = (fs / hop) / pool, n_frames // pool
ref = log_mel[:, : t_tok * pool]
ref -= ref.mean(axis=1, keepdims=True)
x = ref.reshape(n_mels, t_tok, pool).mean(axis=2).T

# 3. Deterministic multi-stage RVQ (Q = 1..q_max, codebook size K = 2**bits)
k_size, sig_pow = 1 << bits, float(np.mean(ref ** 2))
residual, recon = x.copy(), np.zeros_like(x)
print(f"Waveform: {n} samples ({dur:.2f} s @ {fs} Hz) | Token rate: {f_tok:.1f} Hz ({t_tok} frames, K={k_size})")
for q in range(1, q_max + 1):
    cb = residual[rng.choice(t_tok, size=k_size, replace=False)].copy()
    for _ in range(12):
        idx = np.argmin(np.sum((residual[:, None, :] - cb[None, :, :]) ** 2, axis=-1), axis=-1)
        for c in range(k_size):
            if np.any(idx == c): cb[c] = residual[idx == c].mean(axis=0)
    q_vec = cb[np.argmin(np.sum((residual[:, None, :] - cb[None, :, :]) ** 2, axis=-1), axis=-1)]
    recon += q_vec; residual -= q_vec
    if q in (1, 2, 4, 8) or q == q_max:
        snr = 10.0 * np.log10(sig_pow / max(float(np.mean((ref - np.repeat(recon.T, pool, axis=1)) ** 2)), 1e-12))
        print(f"  Q={q} | bitrate={f_tok * q * bits / 1000.0:5.2f} kbps | 100 Hz Mel SNR={snr:5.2f} dB | delay={(q - 1) * 1000 / f_tok:5.1f} ms")

# 4. Turn-taking TTFA latency budget: Cascaded vs Native Full-Duplex
cascaded_ms, duplex_ms = vad_eot + 200.0 + 350.0 + 220.0 + 80.0, 80.0 + 100.0 + 60.0 + 80.0
print(f"TTFA | Cascaded={cascaded_ms:.0f} ms | Full-Duplex={duplex_ms:.0f} ms | Speedup={cascaded_ms / duplex_ms:.2f}x")
```

With the fixed seed (`seed=2026`) and default settings above, the script prints the exact verified output below:

```text
Waveform: 40960 samples (2.56 s @ 16000 Hz) | Token rate: 50.0 Hz (127 frames, K=8)
  Q=1 | bitrate= 0.15 kbps | 100 Hz Mel SNR= 6.86 dB | delay=  0.0 ms
  Q=2 | bitrate= 0.30 kbps | 100 Hz Mel SNR= 8.99 dB | delay= 20.0 ms
  Q=4 | bitrate= 0.60 kbps | 100 Hz Mel SNR=12.22 dB | delay= 60.0 ms
  Q=8 | bitrate= 1.20 kbps | 100 Hz Mel SNR=15.19 dB | delay=140.0 ms
TTFA | Cascaded=1150 ms | Full-Duplex=320 ms | Speedup=3.59x
```

> **Parameter Reconciliation Note**: The standalone `first_omni_lab.py` script above runs at `50 Hz / Q=8` (`pool=2, bits=3`, `0.15–1.20 kbps`, SNR `6.86–15.19 dB`) to highlight deep staircase delay growth and stays byte-locked for CI determinism. By contrast, `codes/chapters/ch00/quickstart_demo.py` (the source of Figure 0) runs at `25 Hz / Q=4` (`pool=4, bits=2`, `50–200 bps`, SNR `3.35–9.43 dB`) on the same synthetic waveform and `1150 ms / 320 ms` latency budget.

If `sliding_window_view`, HTK Mel filterbanks, or residual quantization are new to you, these four rows explain each block cleanly:

| Code Block | Role | Beginner Reading Tip |
|---|---|---|
| Block 1 (`f0 / f1..f3 / wav`) | Synthesizes a 16 kHz voiced four-vowel formant trajectory | Modulates 27 harmonics with three smoothly moving vocal-tract resonances plus light aspiration noise |
| Block 2 (`frames / fb / ref, x`) | Computes a 100 Hz Log-Mel spectrogram and pools to 50 Hz | Applies a periodic Hann window, takes `rfft` power, and multiplies by 40 triangular Mel bands; keeps `ref` so SNR always scores against the same 100 Hz target |
| Block 3 (`cb / residual / recon`) | Fits sequential residual codebooks and logs SNR & delay | Each stage clusters only the remaining `residual` via $k$-means, sums `recon`, and upsamples back to 100 Hz with `np.repeat` |
| Block 4 (`cascaded_ms / duplex_ms`) | Tallies cascaded vs. native full-duplex TTFA budgets | Contrasts serial waiting across VAD/ASR/LLM/TTS against causal dual-stream stepping |

Keep three physical takeaways from these six lines of output:

1. **Three-stage rate convergence anchors every audio LM**: The same $2.56\ \mathrm{s}$ utterance shrinks from $40960$ samples at $16\ \mathrm{kHz}$ to $254$ frames at $100\ \mathrm{Hz}$ and $127$ pooled tokens at $50\ \mathrm{Hz}$. Every step down slashes quadratic Transformer attention cost, while coarsening temporal detail.
2. **RVQ raises fidelity with diminishing marginal gains and growing delay**: Moving from $Q=1$ to $Q=2$ adds `+2.13 dB`, $Q=2 \to 4$ averages `+1.62 dB`/stage, and $Q=4 \to 8$ averages only `+0.74 dB`/stage—while full staircase delay climbs from `0.0 ms` to `140.0 ms`. Separating semantic content into stage 1 and acoustic detail into later stages is the core topic of [Chapter 3](03_neural-codecs-tokenizers.md) and [Chapter 4](04_multistream-omni-architectures.md).
3. **Serial waiting—not single-step compute—builds the half-duplex wall**: Even with an identical `80 ms` network buffer, the cascaded VAD hangover alone (`300 ms`) nearly equals the entire native full-duplex budget (`320 ms`).

### Change One Line: Four Verified Intuition Experiments

Starting from the original script each time, change **one parameter** on line 4 and re-run to verify four system laws directly on your machine:

| One-Line Edit (from Original Script) | Verified Output | System Principle Revealed (Chapter Link) |
|---|---|---|
| Change `q_max = 8` to `q_max = 1` | Bitrate drops $8\times$ (`1.20` → `0.15 kbps`) and delay drops to `0.0 ms`, but 100 Hz Mel SNR falls `-8.33 dB` (`15.19` → `6.86 dB`) | Single-stage VQ maximizes compression and removes staircase delay, but strips timbre and pitch detail ([Ch. 3 §3.2](03_neural-codecs-tokenizers.md#sec-3-2)) |
| Change `pool = 2` to `pool = 8` (`50.0 Hz` → `12.5 Hz`) | Frame count drops from `127` to `31`, $Q=8$ bitrate drops $4\times$ (`1.20` → `0.30 kbps`), 100 Hz Mel SNR drops `-2.13 dB` (`15.19` → `13.06 dB`), and staircase delay rises $4\times$ (`140.0` → `560.0 ms`) | Ultra-low frame rates slash backbone context length, but 80 ms frames make full staircase delay prohibitive, motivating $\Delta=1$ or Depth Transformers ([Ch. 4 §4.1](04_multistream-omni-architectures.md#sec-4-1)) |
| Change `bits = 3` to `bits = 2` ($V_q = 8 \to 4$) | At $Q=8$, bitrate falls by one-third (`1.20` → `0.80 kbps`) and 100 Hz Mel SNR drops `-2.98 dB` (`15.19` → `12.21 dB`); at $Q=1$, SNR drops from `6.86` to `3.71 dB` | Removing one bit per stage halves codebook capacity $V_q = 2^b$, sharply coarsening stage-1 acoustic clustering ([Ch. 0 §0.3](00_math-foundations.md#sec-0-3), [Ch. 3 §3.1](03_neural-codecs-tokenizers.md#sec-3-1)) |
| Change `vad_eot = 300.0` to `vad_eot = 700.0` | Cascaded TTFA rises `+400 ms` (`1150` → `1550 ms`) while full-duplex remains `320 ms`, widening speedup from `3.59×` to `4.84×` | Conservative silence hangover reduces premature cutoffs but locks conversations behind a sluggish pause, motivating semantic EOT ([Ch. 9 §9.2](09_full-duplex-dialogue.md#sec-9-2), [Ch. 10 §10.2](10_voice-agent-engineering.md#sec-10-2)) |

---

## 3. Time-Budget Study Paths & Smoke-Test Reading Guide

Core prerequisites progress strictly linearly inside [Chapter 0](00_math-foundations.md) (**Gate 1A → 1B → 2a → 2b**, zero forward jumps). Specialized **Gate 3** tools (audio RL, discrete diffusion, FOA acoustics, Hessian quantization) live in [Appendix C](21_appendix-advanced-math.md)—skip them on your first pass and consult on demand.

| Study Track | Time Budget | Exact Reading Path | What You Gain |
|---|---|---|---|
| **Fast 1-Weekend Track (Track A)** | ~6–8 hours (1 weekend) | This guide → [Ch. 0 Gate 1A](00_math-foundations.md#sec-0-1) → [Chapter 1](01_problem-definition.md) → [Chapters 9–10](09_full-duplex-dialogue.md) → [Ch. 10a §10a.2](10a_data-engineering-and-multimodal-pretraining.md) → [Chapter 13](13_evaluation-benchmarks-selection.md) | Clear mental model of rate mismatch, six paradigms, full-duplex latency, unit economics, and evaluation red lines |
| **Core Engineer Spine (Track B)** | ~6 weeks core spine | [Gate 1A](00_math-foundations.md#sec-0-1) → [Ch. 1](01_problem-definition.md) → [Gate 1B](00_math-foundations.md#sec-0-2) → [Ch. 2](02_acoustic-frontends-ssl.md) → [Gate 2a](00_math-foundations.md#sec-0-3) → [Ch. 3](03_neural-codecs-tokenizers.md) → [Gate 2b](00_math-foundations.md#sec-0-4) → [Chapters 4–10, 10a, 11–13](04_multistream-omni-architectures.md) + [Ch. 18 §18.1](18_multilingual-clinical-bioacoustics.md#sec-18-1) + [HB-07 Capstone](../codes/chapters/ch00/research_en/07_capstone_voice_agent_and_omni_sft.md) | End-to-end command of codecs, omni backbones, data curation, full-duplex barge-in, tonal speech, quantization, and serving |
| **Deep Full-Book Research Track (Track D)** | Extended study & reproduction | Core Track + [Appendix C Gate 3](21_appendix-advanced-math.md) + [Extension Chapters 14–18](14_spatial-array-enhancement-bridge.md) + [8 Layer-2 GPU Handbooks](../codes/chapters/ch00/research_en/README.md) & [247-repo lockfile](../codes/chapters/ch00/SOURCES.lock.json) | Mastery of mic-array bridging, continuous & diffusion LMs, watermarking, embodied AV, tonal/clinical speech, and GPU recipes |

See Section 3 of [Overview & Navigation](00_overview.md) for the complete Tracks A–D canonical route reference (including dual-background fast tracks). Inspect plots and anchor calculations before algebra; look up unfamiliar symbols in [Appendix A](19_appendix-symbols-math.md), and consult [Appendix B §20.3](20_appendix-guide.md#sec-20-3) for fault triage. Learners finishing Part III who are ready to ship a live sub-400 ms WebRTC Voice Agent and bilingual Omni LoRA can jump directly into [HB-07 Capstone Workshop](../codes/chapters/ch00/research_en/07_capstone_voice_agent_and_omni_sft.md).

### Audio Listening Safety & Smoke-Test Reading Guide

> **Scope & Listening Safety Note**: Lower your device volume before opening any of the 102 companion `.wav` clips—pure tones, clicks, and buzz counterexamples sound louder than speech. Each A/B pair locks export gain to isolate one physical mechanism; headphones are recommended for stereo full-duplex (Case 02) and binaural FOA (Lab 6 Panel B).

Copy any command below from the repository root to verify the starter demo, Chapter 0 exercises, unit tests, strict style lint, or portable CI (replace `.venv/bin/python` with `.\.venv\Scripts\python.exe` in Windows PowerShell):

```bash
.venv/bin/python -m codes.chapters.ch00.quickstart_demo
.venv/bin/python -m codes.chapters.ch00.chapter00_exercises
.venv/bin/python -m unittest discover -s tests -v
.venv/bin/python scripts/style_lint.py --strict
.venv/bin/python scripts/run_portable_ci.py
```

On your first run, check these landmarks to confirm a healthy local workbench:

- **`quickstart_demo` (Figure 0 source)**: Prints `40960` waveform samples, `shape=(40, 254)` Log-Mel pooled to 25 Hz `shape=(63, 40)`, $Q=1\text{–}4$ ($V_q = 4$, 50–200 bps) Mel SNR climbing `3.35` → `9.43 dB`, and cascaded `1150 ms` vs. full-duplex `320 ms` (`3.59×`).
- **`chapter00_exercises` (16 zero-GPU problems)**: Verify `E00-01` (`49.9257 / 98.0905 dB`), `E00-04` STFT error `6.66e-16`, `E00-10` RoPE error `4.44e-16`, `E00-13` exact CTC prob `0.8`, and `E00-16` KV cache `147456` bytes.
- **`run_portable_ci.py` (portable CI gate)**: Chains chapter anchors, language bars, strict ZH/EN style lint, all chapter experiment scripts, audio manifest `--check`, unit tests, and ZH/EN quality gates; each stage prints `<<< [Stage] OK`, ending with `ALL PORTABLE CI GATES PASSED`.

Full entry points for all 25 chapters, 331 exercises, 102 shipped WAV clips (+ 16 planned real-anchor specs), and 6 interactive browser labs live in the [Exercises, Audio & Labs Manual](../codes/chapters/ch00/research_en/05_exercises_audio_and_labs.md), with all 8 source handbooks indexed in [HB-00](../codes/chapters/ch00/research_en/README.md). Your workbench is ready—continue into [Chapter 0 Gate 1A](00_math-foundations.md#sec-0-1) or [Chapter 1](01_problem-definition.md).

---

> 📄 Page Info: 0 figures | Previous: [Overview & Navigation](00_overview.md) | Next: [Chapter 0 Math, Signal & Deep Learning Foundations](00_math-foundations.md)
