# Quickstart: 15-Minute Zero-GPU Lab & Study Paths

🌐 [简体中文](../chapters/00a_quickstart.md) ｜ **English**

Before diving into long derivations or configuring a GPU cluster, spend 15 minutes listening to the core trade-offs of audio language models and running your first end-to-end experiment on a standard laptop CPU. None of the steps below require a dedicated GPU or external foundation-model weights.

---

## 1. Minutes 0–3: Zero-Install Interactive Browser Labs

Without installing Python, open the following two offline single-file HTML labs directly in your browser (please lower your playback volume before pressing play):

1. **[Lab 1: Mel Spectrogram & RVQ Bitrate-Distortion Lab](../assets/readme/lab/lab01_mel_rvq_codec.html)**. Increase the residual codebook depth step by step from $Q=1$ to $Q=2$, $Q=4$, and $Q=8$, watching the reconstruction SNR climb while the metallic quantization noise recedes. Then enable the **"Critical Counterexample: Mandarin Four-Tone Preset"** at the bottom to hear how ultra-low-bitrate quantization flattens fundamental frequency ($F_0$) contours and distorts lexical tones.
2. **[Lab 4: Full-Duplex Barge-In & V2V Latency Waterfall Lab](../assets/readme/lab/lab04_duplex_latency_bargein.html)**. Compare the wait time of a 1150 ms cascaded voice assistant against a 320 ms native full-duplex system, click **"Barge In Now"** to inspect response switching, and turn on **"Critical Counterexample: Cafe Noise & Backchannels"** to observe why silence-only endpointing misclassifies natural listener affirmations.

---

## 2. Minutes 3–8: Setting Up the Zero-GPU Local Virtual Environment

Open a terminal in the repository root directory containing `requirements.txt`. Run `python3 --version` first to confirm Python 3.12 or newer (if the system default is older, substitute an installed `python3.13` binary).

**macOS / Linux commands:**

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m codes.chapters.ch00.quickstart_demo
```

**Windows PowerShell commands:**

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m codes.chapters.ch00.quickstart_demo
```

The base `requirements.txt` installs only six lightweight packages—`numpy`, `matplotlib`, `Markdown`, `pypdf`, `pillow`, and `fonttools`—and typically finishes in under thirty seconds. If you encounter an issue during setup, consult the quick troubleshooting table below:

| Common Symptom | Likely Cause | Suggested Fix |
|---|---|---|
| `python3: command not found` | Python 3.12+ is not installed or missing from `PATH` | Invoke the explicit interpreter path, or install Python 3.13 and retry |
| `No module named 'codes'` | Command was not run from the repository root or omitted `-m` | Change to the root directory containing `requirements.txt` and pass `-m` |
| `pip install` download timeout | Transient network congestion on the default package index | Retry or configure a nearby mirror index for `pip` |
| Import error despite prior installation | Terminal invoked the global system `python` instead of `.venv` | Explicitly call `.venv/bin/python` (or `.\.venv\Scripts\python.exe` on Windows) |

---

## 3. Minutes 8–15: Running and Reading Your First End-to-End Experiment

Before inspecting the terminal output, work through two quick pencil-and-paper estimates so you know what numbers to expect:

- **Estimate 1 (bitrate arithmetic)**: If an audio stream is compressed to 25 frames/s and each codebook stage has $K=4$ centroids (requiring $\log_2 4 = 2$ bits per stage), stacking $Q=4$ stages should yield a total bitrate of $25 \times 2 \times 4 = 200\ \mathrm{bps}$.
- **Estimate 2 (latency ratio)**: If a cascaded pipeline spends 300, 200, 350, 220, and 80 ms across its five stages while a native full-duplex system spends 80, 100, 60, and 80 ms, their end-to-end latency ratio should be close to $1150 / 320 \approx 3.59\times$.

Running `.venv/bin/python -m codes.chapters.ch00.quickstart_demo` produces the deterministic fixed-seed (`seed=2026`) result summarized below (labels shown in English):

```text
=== 15-Minute Zero-GPU Quickstart Experiment (seed=2026) ===
1. 16 kHz vowel waveform: 40960 samples (2.56 s)
2. 100 Hz Log-Mel spectrogram: shape=(40, 254) -> 4x downsampled 25 Hz frames: shape=(63, 40)
3. 25 Hz multi-stage RVQ (K=4, 50 bps per stage):
   Q=1: bitrate =  50.0 bps | Mel reconstruction SNR =  3.35 dB
   Q=2: bitrate = 100.0 bps | Mel reconstruction SNR =  6.32 dB
   Q=3: bitrate = 150.0 bps | Mel reconstruction SNR =  7.98 dB
   Q=4: bitrate = 200.0 bps | Mel reconstruction SNR =  9.43 dB
4. Voice-to-Voice (V2V) end-to-end latency comparison:
   Cascaded pipeline (VAD+ASR+LLM+TTS+Network): 1150 ms
   Native full-duplex (Codec+Dual-Stream+Causal Vocoder+Network): 320 ms (3.59x faster)
```

These four items capture the core tensions of the entire book. Items 1 and 2 illustrate rate convergence from a 16,000 Hz waveform to a 100 Hz Log-Mel spectrogram and then to 25 Hz frames.

Item 3 shows how residual vector quantization (RVQ) improves reconstruction SNR from 3.35 dB to 9.43 dB as stages accumulate, while per-stage gains narrow from +2.97 dB down to +1.45 dB. Item 4 highlights the structural latency gap between serial cascaded stages and causal dual-stream execution.

Next, run the 16 zero-GPU foundational math exercises from Chapter 0 together with the automated unit-test suite to verify that your local workbench is healthy:

```bash
.venv/bin/python -m codes.chapters.ch00.chapter00_exercises
.venv/bin/python -m unittest discover -s tests -v
```

### Change One Line: Four Quick Exploration Tasks

If you have a few spare minutes, modify one parameter at a time in a temporary copy of `quickstart_demo.py` to test your intuition:

| Parameter Change | Expected Observation | Deep-Dive Chapter |
|---|---|---|
| Change `k=4` to `k=8` (3 bits per stage) | Bitrate rises to 75 bps per stage; reconstruction SNR improves sharply at the same depth, with a larger vocabulary | Chapter 3 |
| Change `hop_length=160` to `320` (20 ms hop) | Mel frame rate halves to 50 Hz, coarsening temporal resolution | Chapter 2 |
| Increase cascaded `VAD_EOT` from 300 to 700 ms | Total latency jumps to 1550 ms, illustrating why endpointing often dominates the critical path | Chapters 9–10 |
| Set `duration_s` to 10.0 s and count 25 Hz frames | Just 10 seconds produces 250 frames; extrapolate the context pressure for a 1-hour recording | Chapters 4 & 12 |

---

## 4. Next-Step Study Paths & One-Page Quick Reference

Choose the track below that best fits your background and goals:

- **Track A (Weekend Architecture & Decision Overview, 6–8 hours)**: Finish this guide → Chapter 0 Gate 1A → Chapter 1 (six paradigms) → Chapters 9–10 (full-duplex experience, latency budgets, per-minute cost) → Chapter 13 (evaluation red lines and selection tree).
- **Track B (Core Algorithm & Voice Agent Engineer, 6-week main track)**: Progress sequentially through Gate 1A → Chapter 1 → Gate 1B → Chapter 2 → Gate 2a → Chapter 3 → Gate 2b → Chapters 4–13 (skip advanced optional subsections and Appendix C on your first pass).
- **Track C (Frontier Researcher & Full-Book Study)**: Build on Track B by consulting Appendix C (Gate 3 math toolbox) on demand, reading the five frontier extensions in Chapters 14–18, and running real GPU recipes from the [Layer-2 Source Code & GPU Reproduction Handbooks](../codes/chapters/ch00/research_en/README.md).

Whenever you need to double-check notation conventions or the complete document index, return to the [Overview & Navigation](00_overview.md).
