# Quickstart: 15-Minute Zero-GPU Lab & Study Paths

🌐 [简体中文](../chapters/00a_quickstart.md) ｜ **English**

> **Prerequisites & Reading Guide**: Previous: [Overview & Navigation](00_overview.md) | Next: [Chapter 0: Just-in-Time Signal, Information & Attention Foundations](00_math-foundations.md) | [Appendix C: Gate 3 Advanced Math Toolbox](23_appendix-advanced-math.md). This guide downloads no model weights and skips lengthy proofs. Within 15 minutes, you will complete three concrete steps: hear codec distortion and full-duplex latency without installing anything, run your first pure-NumPy speech lab on a standard laptop CPU with an optional `.wav` export, and pick the study track that fits your background.

| Chapter Highlights | Core Topics | Figures / Interactive | Companion Labs / Exercises |
|---|---|---|---|
| Auditory intuition, rate cliff & local setup ([§1](#sec-1)) | Browser auditioning, 6,000× length gap, sarcasm intent loss & `.venv` setup | Overview vector diagram, micro-simulator | `Lab 1`, `Lab 4`, `E01-02`, `E01-11` |
| 15-minute pure-NumPy first lab ([§2](#sec-2)) | Four-vowel waveform → Log-Mel → RVQ compression → latency budget & 4 sweeps | Fig. 165 | `omni_lab.py run quickstart`, `first_omni_lab.py` |
| Study tracks & workbench self-check ([§3](#sec-3)) | Track A–D selection, listening safety notice & 4 health-check commands | — | `E00-01`–`E00-08` |

---

<a name="sec-1"></a>

## 1. Hear the Core Tension First, Then Set Up Locally in 5 Minutes

Beginners exploring speech language models rarely stall because the equations are too deep. More often, they hit a wall of cross-disciplinary jargon before ever hearing quantization artifacts or a sluggish conversational pause with their own ears. The pipeline diagram below lays out the book's central thread up front: how raw sound is compressed step by step into discrete tokens that a language model can read and write, and then spoken back with low latency.

![How Sound Becomes LLM Tokens and Speaks Back: 00a Quickstart Overview Pipeline](../figures_en/svg/svg_00a_wave_to_token.svg)

- **How to read**: Follow the five cards from left to right across the acoustic front-end domain (Chapters 0 and 2), the codec and backbone domain (Chapters 3 and 6), and the real-time interaction domain (Chapter 9). The bottom bar marks the exact checkpoints observed in this quickstart lab.
- **Numbers to watch**: Track the rate drop along the bottom of the cards: `256 kbps` raw audio passes through `100 → 12.5 Hz` downsampling and `>200×` discrete compression before entering the unified backbone. On the far right, compare `1,150 ms` half-duplex cascading against `320 ms` native full-duplex first-audio response. The former acts like a walkie-talkie (listen, then think, then speak), while the latter behaves like a phone call (listen and speak simultaneously).
- **What it proves**: Speech language models do not feed raw microphone samples directly into a text Transformer. Instead, they rely on an acoustic front-end and neural codec to shorten the sequence, followed by end-to-end dual-stream processing to eliminate serial waiting.

The discrete tokens produced at the model's output are just integer IDs that human ears cannot hear directly. A **vocoder** or the decoder side of a neural codec must convert those discrete tokens or spectral features back into continuous, playable waveform amplitudes before sound comes out of your headphones (see [Chapter 3](03_neural-codecs-tokenizers.md) and [Chapter 5](05_tts-speech-generation.md)).

### Step 1: Build Auditory Intuition First (3 Minutes, No Python Needed)

Before typing a single terminal command, open the embedded codec micro-simulator below, or launch the full-screen browser labs and the four homepage failure contrasts. Every demo synthesizes 16 kHz audio locally inside your browser, asks for no microphone permission, and disables autoplay by default. Please lower your headphone or speaker volume before pressing play.

<div class="sim-embed-card" data-sim-src="../assets/readme/lab/lab01_mel_rvq_codec.html?lang=en&embed=1" data-sim-title="RVQ/FSQ Speech Codec Live Simulator">
  <div class="sim-embed-bar">
    <div class="sim-embed-info">Interactive Micro-Simulator: RVQ (Residual Vector Quantization) / FSQ (Finite Scalar Quantization) Speech Codec · Lab 1<span class="sim-embed-sub">Drag codebook depth Q (1 → 8) and toggle the Mandarin four-tone counterexample to hear low-bitrate noise fade and pitch collapse</span></div>
    <div class="sim-embed-actions">
      <button type="button" class="sim-activate-btn" aria-expanded="false">Expand Interactive Simulator</button>
      <a href="../assets/readme/lab/lab01_mel_rvq_codec.html?lang=en">Open in New Window</a>
    </div>
  </div>
  <div class="sim-embed-stage"></div>
</div>

1. **Lab 1 (Bitrate & Tonal Distortion)**: [Open Lab 1 online](https://nanless.github.io/omni-language-model-tutorial/assets/readme/lab/lab01_mel_rvq_codec.html?lang=en) or double-click [`lab01_mel_rvq_codec.html`](../assets/readme/lab/lab01_mel_rvq_codec.html?lang=en) offline. Step the residual codebook depth from $Q=1$ up to $2, 4, 8$ to hear muffled quantization noise recede, then enable the **Mandarin Four-Tone** counterexample to hear how ultra-low bitrates flatten pitch (fundamental frequency $f_0$) and blur tones together.
2. **Lab 4 (Full-Duplex Barge-In & Latency Waterfall)**: [Open Lab 4 online](https://nanless.github.io/omni-language-model-tutorial/assets/readme/lab/lab04_duplex_latency_bargein.html?lang=en) or double-click [`lab04_duplex_latency_bargein.html`](../assets/readme/lab/lab04_duplex_latency_bargein.html?lang=en) offline. First listen to the `1,150 ms` walkie-talkie silence of a cascaded pipeline, then switch to `320 ms` native full-duplex and click **Barge In Now**, and finally enable the **Cafe Noise & Backchannels** counterexample. All 14 offline interactive tools (6 full labs + 8 chapter micro-simulators) are indexed in the [Interactive Tools Index](../assets/readme/lab/README_EN.md).
3. **4 Featured A/B Failure Contrasts on the Homepage**: Open the [online failure showcase](https://nanless.github.io/omni-language-model-tutorial/site_en/#course-cases) or local [`site_en/index.html#course-cases`](../site_en/index.html#course-cases) to audition four production defects at matched gain:
   - **Case 01 (Chapter 3)**: Concatenating 16 kHz real English female speech (`en_female_clean.wav`) in hard `0.16 s` chunks with odd-chunk phase inversion produces sharp boundary clicks (click ratio `94.71`). Blending seams with `16 ms` complementary Hann overlap-add (Hann OLA) drops it to `3.48` (`27.2×` lower).
   - **Case 02 (Chapter 9, headphones recommended)**: Your voice is in the left ear and the assistant is in the right ear. Compare a soft `320 ms` backchannel ("uh-huh"), where the system stays in `DUAL` state (user and assistant streaming in parallel) and finishes smoothly, against a genuine interruption where the assistant yields within `150 ms`.
   - **Case 03 (Chapter 14)**: On the same 16 kHz real English female speech (`en_female_clean.wav`) vocoder test clip, compare waveform fidelity SI-SDR (higher dB means closer to the reference) between full-INT4 and mixed-precision quantization (inner INT8 plus waveform-adjacent FP32 tail): full-INT4 falls to `7.43 dB` with high-frequency metallic buzz, whereas mixed precision climbs to `34.72 dB`—a `+27.29 dB` gain that makes coarse quantization distortion immediate to the ear.
   - **Case 04 (Chapter 3 §3.3.4)**: Using `/ma/` vocal-tract formants extracted from a real Mandarin four-tone recording (`zh_four_tones.wav`), flattening the fundamental frequency of all four tones to a single level of `192 Hz` lets you hear directly which acoustic cue separates tones 1–4 ("mother", "hemp", "horse", "scold").

### Two Deterministic Numbers: Why Speech Cannot Be Handled Like Plain Text

Readers transitioning from text LLMs usually raise two immediate questions: why not feed raw microphone samples directly into a Transformer (the standard attention backbone), or simply transcribe speech with a zero-error automatic speech recognizer (ASR) and hand the text to a large language model (LLM)? Two concrete ledgers define the physical boundary.

**Ledger 1: The `6,000×` sequence-length cliff in one minute of everyday speech.** Normal conversation produces roughly `240` text tokens per minute (`~4 tok/s`, carrying a semantic rate of `~48–60 bps`). Across representation tiers, the sequence length $N$ and quadratic $O(N^2)$ full-attention cost of that same 60-second mono clip diverge sharply:

| Representation Tier for 60 s of Spoken Audio | Raw Bitrate / Frame Rate | 60 s Discrete Units $N$ | Length Ratio vs. Text | Full-Attention $N^2$ Cost |
|---|---|---:|---:|---:|
| **24 kHz 16-bit raw waveform** (16 kHz is `256 kbps` / `960,000` samples) | `384 kbps` (`24,000` samples/s) | `1,440,000` | `6,000.0×` | `36,000,000×` (`16,000,000×` at 16 kHz) |
| **100 Hz Log-Mel spectrogram** (10 ms hop) | `100` frames/s | `6,000` | `25.0×` | `625×` |
| **50 Hz SSL encoder features** (Whisper / HuBERT tier) | `50` frames/s | `3,000` | `12.5×` | `156.25×` |
| **12.5 Hz neural codec steps** (Mimi; 8 flattened layers give `6,000`) | `12.5` steps/s (`1.65 kbps` tier) | `750` | `3.125×` | `9.77×` |
| **Spoken text transcript baseline** | `~48–60 bps` (`4 tok/s`) | `240` | `1.0×` | `1.0×` |

Passing one minute of raw waveform straight into standard self-attention expands the attention matrix by **16 million to 36 million times** compared to text of the same duration. That quadratic explosion is the direct physical reason [Chapters 2–3](02_acoustic-frontends-ssl.md) compress audio down to `50 Hz` and `12.5 Hz`.

**Ledger 2: Even with `0%` word error rate (WER), a text-only bottleneck destroys `81.13%` of intent information.** Imagine a coworker sighing during overtime and saying, "Oh, that's just wonderful." Suppose literal wording $W \in \{0, 1\}$ (`0` negative, `1` positive) is balanced 50/50, and speakers use an ironic tone with probability $p_{\mathrm{irony}} = 25\%$. Let the prosody flag be $S \in \{0, 1\}$, and express true speaker intent with XOR (modulo-2 addition $\oplus$, returning `0` when equal and `1` when different) as $Y = W \oplus S$, so $S=1$ flips intent. Even with an exact transcript ($\hat{W} = W$), text alone cannot separate sincere praise from a sarcastic sigh:

| Literal Wording $W$ & Prosody $S$ | Probability | `0%` WER Transcript $\hat{W}$ | True Intent $Y = W \oplus S$ | Best Text-Only Guess $\hat{Y}$ |
|---|---:|---|---:|---|
| Complaint $W=0$ + Sincere $S=0$ | `0.375` | `"That's awful"` | `0` (truly upset) | `0` (correct) |
| Complaint $W=0$ + Playful teasing $S=1$ | `0.125` | `"That's awful"` | `1` (playful praise) | `0` (prosody lost, guaranteed error) |
| Praise $W=1$ + Sincere $S=0$ | `0.375` | `"That's wonderful"` | `1` (truly pleased) | `1` (correct) |
| Praise $W=1$ + Sarcasm $S=1$ | `0.125` | `"That's wonderful"` | `0` (sarcastic complaint) | `1` (prosody lost, guaranteed error) |

No matter how large the downstream text LLM is, its theoretical accuracy ceiling from text alone is locked at `0.375 + 0.375 = 75.0%`. Denote the full raw speech signal by $X$; mutual information $I(Y; X)$ measures how much uncertainty about true intent is resolved by the observed signal (`1 bit` maximum for balanced binary intent). Full speech carries $I(Y; X) = 1.0000\ \mathrm{bit}$, whereas the error-free transcript retains only $I(Y; \hat{W}) = 0.1887\ \mathrm{bit}$, permanently losing `81.13%`.

When the irony rate rises to `50%`, text-only mutual information collapses to `0.0000 bit` (`50.0%` accuracy). Under noisy channels with audio decision error rate $\varepsilon_a=0.10$ and text decision error rate $\varepsilon_w=0.05$, native audio still preserves `0.6010 bit`—`3.97×` the `0.1515 bit` kept by text. After completing the environment setup below, reproduce all of these numbers in one line (see [Chapter 1 §1.2 and §1.4.3](01_problem-definition.md#sec-1-2) for the full derivation):

```bash
.venv/bin/python -m codes.chapters.ch01.chapter01_experiments --exercise E01-02,E01-11 --trace --lang en
```

### Step 2: Set Up Your Pure-NumPy Zero-GPU Environment in 5 Minutes

Only five top-level directories in the repository matter day to day: `chapters/` and `chapters_en/` (26 bilingual main chapters), `codes/chapters/` (36 pure-NumPy kernels, 338 exercises, 112 deterministic contrast WAV clips, and 8 handbooks), `assets/readme/lab/` (14 offline interactive tools: 6 full labs + 8 chapter micro-simulators), `figures/` and `figures_en/` (169 bilingual numbered figures + 39 pairs of chapter teaching SVGs under `svg/`), plus `scripts/` and `tests/` (build and verification utilities). Root `pyproject.toml` and `requirements.txt` depend only on six lightweight packages—`numpy`, `matplotlib`, `Markdown`, `pypdf`, `pillow`, and `fonttools`—requiring neither PyTorch nor CUDA.

From the repository root, confirm your Python version is `3.12` or newer, then run the setup commands below. On Windows PowerShell, replace the first command with `py -3.13 -m venv .venv` and replace `.venv/bin/python` with `.\.venv\Scripts\python.exe`:

```bash
python3 -m venv .venv && .venv/bin/python -m pip install --upgrade pip && .venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m codes.chapters.ch00.chapter00_exercises --lang en
```

The second command executes all 8 zero-GPU exercises in Chapter 0 (`E00-01`–`E00-08`) and exits with status `0`. If you hit an error, check the troubleshooting table below:

| Common Symptom | Likely Cause | One-Step Fix |
|---|---|---|
| `python3: command not found` | Python 3.12+ is not installed, or Windows uses a different binary name | Check `python --version >= 3.12` or invoke `py -3.13` |
| `No module named 'codes'` | Running outside the repository root, or omitted `-m` | `cd` back to the root directory containing `requirements.txt` and keep `-m` |
| Slow or timed-out `pip install` | Temporary PyPI index congestion | Retry or append a mirror such as `-i https://pypi.tuna.tsinghua.edu.cn/simple` |
| Installed `numpy` not found | Shell called the system global `python` binary | Explicitly run `.venv/bin/python` (`.\.venv\Scripts\python.exe` on Windows) |

---

<a name="sec-2"></a>

## 2. Your First 15-Minute Speech Lab: Waveform, Log-Mel, RVQ & Full-Duplex Latency

This section connects four physical links of a speech language model in one pure-NumPy script: **four-vowel waveform synthesis → Mel time-frequency compression → multi-stage residual vector quantization (RVQ) → end-to-end first-audio latency budgeting**. Start with plain-English definitions of the core terms used immediately below:

- **Waveform, Harmonics & Formants**: **PCM** refers to uncompressed raw digital waveform samples, and the **Nyquist frequency** is half the sampling rate, above which aliasing distorts the signal. Vocal-fold vibration sets the base pitch called the fundamental frequency $f_0$, whose integer multiples are harmonics. Your vocal tract amplifies specific frequency bands into energy peaks called **formants** ($F_1, F_2, F_3$), which distinguish vowels such as `/a/`, `/i/`, `/u/`, and `/e/`.
- **Time-Frequency Framing & Downsampling**: **STFT** (short-time Fourier transform) slices audio into short overlapping segments for frequency analysis, where segment duration is the **window length** and the spacing between consecutive starts is the **hop stride**. **Log-Mel** merges frequency bins on a logarithmic scale matching human sensitivity to low frequencies and coarser resolution at high frequencies, while **pooling** averages adjacent frames to lower the frame rate.
- **RVQ & Units**: **Residual Vector Quantization (RVQ)** stacks multiple stages of **VQ** (vector quantization, which uses $k$-means clustering to map similar speech frames to finite codebook IDs). Stage 1 captures the coarse outline, and each later stage quantizes only the leftover error from previous stages. Bitrate is measured in **bps / kbps** (bits or kilobits per second), while **SNR / dB** measures signal-to-noise ratio in decibels, where higher values match the reference more closely.
- **Causality & Time-to-First-Audio (TTFA)**: In signal processing, **causal** means using only present and past frames without peeking at future audio. **TTFA** is the elapsed time in milliseconds from the end of a user's utterance until the assistant's first syllable plays in the headphones.

![Figure 165: 15-minute quickstart lab signal flow from vowel waveform through Log-Mel, downsampling, and RVQ compression to full-duplex TTFA comparison](../figures_en/fig165_concept_quickstart_lab_pipeline.png)

- **How to read**: Follow steps 1 through 5 in order, and watch the dashed green line at the bottom—the fixed 100 Hz reference `ref` from step 2 feeds into step 4 so reconstruction SNR is scored on one consistent yardstick across different pooling factors and RVQ depths.
- **Numbers to watch**: `40,960` waveform samples (`2.56 s`) → `40×254` Log-Mel frames → `2×` pooling into `127` frames (`20 ms/frame`) → `Q=1..8` stepped bitrates from `0.15` to `1.20 kbps` → far-right comparison of `320 ms` versus `1,150 ms` (`3.59×`).
- **What it proves**: One zero-dependency script ties Chapter 2 acoustic front-ends, Chapter 3 bitrate compression, and Chapter 9 full-duplex latency budgets into a single reproducible pipeline.

### Two 30-Second Arithmetic Cards Before Running the Script

**Arithmetic Card 1: RVQ Bitrate and Nominal Output Step**. At sampling rate $f_s = 16000\ \mathrm{Hz}$, the Nyquist frequency is $f_s/2 = 8000\ \mathrm{Hz}$. An STFT window of `400` samples (`25 ms`) and hop of `160` samples (`10 ms`) produce a `100 Hz` Mel spectrogram, which `2×` pooling reduces to `50 Hz` token frames. With fixed codebooks, all residual stages operate within the same frame, while downstream autoregressive scheduling is covered separately in Chapter 6:

$$
R = f_r \cdot Q \cdot \log_2 V_q = 50 \times Q \times 3 = 150\,Q\ \mathrm{bps}, \qquad
L_{\mathrm{buf}} = \frac{1}{f_r}.
$$

> **Symbol Key**: Here $R$ denotes total bitrate (in `bps`), $f_r$ denotes the token frame rate (`50 Hz` by default in this lab), $Q$ denotes the number of residual quantization stages (integers `1..8`), $V_q$ denotes the codebook size per stage (`8` here, so each index takes $\log_2 8 = 3\ \mathrm{bit}$), and $L_{\mathrm{buf}}$ denotes the nominal time step between adjacent token frames (in `s` or `ms`). In the code and tables below, codebook size is written as $K = V_q$ and output frame rate as `f_tok` $= f_r$.

<!-- callout-sep -->

> **30-Second Verification**: Plugging $Q \in \{1, 2, 4, 8\}$ into the formula yields bitrates of **`0.15`, `0.30`, `0.60`, and `1.20 kbps`**, achieving over `200×` compression relative to `16 kHz / 16-bit` raw PCM (`256 kbps`, where a full-scale sine wave has a theoretical 16-bit quantization ceiling of $6.0206 \times 16 + 1.7609 \approx 98.09\ \mathrm{dB}$). The nominal step $L_{\mathrm{buf}} = 1/50 = 20.0\ \mathrm{ms}$ does not depend on $Q$. Boundary check: unpadded valid STFT over `40,960` samples yields $1 + \lfloor (40{,}960 - 400)/160 \rfloor = 254$ frames, and forming the first pooled group requires `400 + (pool - 1) × 160` samples—so `2×` pooling gives `127` frames with a first group of `560` samples (`35 ms`), while `8×` pooling gives `31` frames with a first group of `1,520` samples (`95 ms`) and an `80 ms` step thereafter.

**Arithmetic Card 2: Half-Duplex Cascaded vs. Native Full-Duplex TTFA Ratio**:

$$
\frac{L_{\mathrm{cascade}}}{L_{\mathrm{duplex}}} = \frac{300 + 200 + 350 + 220 + 80}{80 + 100 + 60 + 80} = \frac{1150}{320} \approx 3.59\times.
$$

> **Symbol Key**: Here $L_{\mathrm{cascade}}$ denotes total first-audio latency for a traditional half-duplex cascade (in `ms`), summing silence endpointing `300`, ASR finalization `200`, LLM first token `350`, TTS first packet `220`, and network buffering `80` in series; $L_{\mathrm{duplex}}$ denotes total first-audio latency for native full-duplex (in `ms`), summing causal codec framing `80`, dual-stream backbone `100`, causal vocoding `60`, and network buffering `80`.

<!-- callout-sep -->

> **30-Second Verification**: The cascade's silence wait alone (`300 ms`) nearly equals the entire native full-duplex pipeline (`320 ms`). Dividing the two gives `1150 / 320 ≈ 3.59×`, matching the terminal printout to the last digit.

### Run It in One Command (15-Line Skeleton + Complete Copyable Script)

Run the first command from the repository root to export the raw synthesized four-vowel waveform `first_vowel.wav` from step 1 and print all 8 RVQ stages scored in the Log-Mel domain. You can also run the second unified entry point `omni_lab.py run quickstart` (which invokes `quickstart_demo`) to reproduce the lighter `25 Hz / Q=1..4` configuration used in [Overview Figure 0](00_overview.md):

```bash
.venv/bin/python -m codes.chapters.ch00.first_omni_lab --save-wav
.venv/bin/python scripts/omni_lab.py run quickstart --lang en
```

The 16-line skeleton below shows how the four stages divide the work. To modify parameters in a standalone local file, expand the collapsible drawer underneath and copy the full 131-line script:

```py
# Core knobs: fs=16000, dur=2.56, n_fft=400, hop=160, pool=2, bits=3, q_max=8, vad_eot=300.0
# 1. Synthesize four-vowel waveform (/a/ -> /i/ -> /u/ -> /e/): 27 harmonics shaped by F1/F2/F3 formants
wav = synthesize_four_vowels(fs=16000, dur=2.56, f0_base=135.0, seed=2026)
if "--save-wav" in sys.argv: write_pcm16_wav("first_vowel.wav", wav, fs=16000)

# 2. Extract 100 Hz Log-Mel (40 triangular bands, 254 frames), keep zero-mean ref as yardstick, pool to 50 Hz
ref = log_mel_100hz(wav, n_fft=400, hop=160, n_mels=40)             # shape: (40, 254)
f_tok = (fs / hop) / pool                                           # 50.0 Hz
t_tok = ref.shape[1] // pool                                        # t_tok=127 when pool=2
x = ref[:, :t_tok * pool].reshape(40, t_tok, pool).mean(axis=2).T   # shape: (t_tok, 40)

# 3. Fit Q=1..8 residual codebooks (K=2**bits=8), accumulate reconstruction, upsample to 100 Hz for SNR
residual, recon = x.copy(), np.zeros_like(x)
for q in range(1, q_max + 1):
    q_vec = fit_kmeans_and_quantize(residual, k_size=2**bits, iters=12)
    recon += q_vec; residual -= q_vec
    print_stage_snr(ref, np.repeat(recon.T, pool, axis=1), q, bitrate_kbps=f_tok * q * bits / 1000)

# 4. Sum 5-stage serial cascade (1150 ms) vs 4-stage native full-duplex (320 ms) TTFA for 3.59x speedup
print_ttfa_budget(cascaded_ms=vad_eot + 850.0, duplex_ms=320.0)
```

<details>
<summary>Reference Script: Complete Zero-Dependency Pure-NumPy Lab Script (131 lines; click to expand and copy; standalone execution accepts only --save-wav)</summary>

```python
import sys
import wave
import numpy as np

if any(arg != "--save-wav" for arg in sys.argv[1:]):
    raise SystemExit("Only --save-wav is supported. Edit pool in the script or use the module CLI.")

# --- Core experiment parameters (edit one at a time to test!) ---
fs = 16000          # Audio sampling rate (Hz): 16,000 samples per second
dur = 2.56          # Utterance duration (seconds) -> 40,960 samples
n_fft = 400         # STFT analysis window: 400 samples = 25 ms
hop = 160           # STFT hop stride: 160 samples = 10 ms (100 Hz Mel rate)
n_mels = 40         # Number of triangular Mel frequency bands
pool = 2            # Temporal pooling factor: 100 Hz / 2 = 50 Hz token rate
bits = 3            # Bits per codebook stage: K = 2**3 = 8 centroids
q_max = 8           # Number of residual vector quantization (RVQ) stages
vad_eot = 300.0     # Cascaded silence-hangover wait time (ms)

rng = np.random.default_rng(2026)

# 1. Synthesize a 16 kHz four-vowel waveform (/a/ -> /i/ -> /u/ -> /e/)
n = int(round(fs * dur))
t = np.arange(n, dtype=np.float64) / fs

# Smooth pitch (fundamental frequency f0) contour and cumulative phase
f0 = 135.0 + 35.0 * np.sin(2.0 * np.pi * 0.75 * t) + 12.0 * np.cos(2.0 * np.pi * 1.9 * t)
phase = 2.0 * np.pi * np.cumsum(f0) / fs

# Vocal-tract formant trajectories (F1, F2, F3 in Hz) across four vowels
anchor_t = [0.0, 0.85, 1.71, dur]
f1 = np.interp(t, anchor_t, [730.0, 270.0, 300.0, 530.0])
f2 = np.interp(t, anchor_t, [1090.0, 2290.0, 870.0, 1840.0])
f3 = np.interp(t, anchor_t, [2440.0, 3010.0, 2240.0, 2480.0])

wav = np.zeros(n, dtype=np.float64)
for h in range(1, 28):
    harm_hz = h * f0
    formant_env = (
        1.0 / (1.0 + ((harm_hz - f1) / 85.0) ** 2)
        + 1.0 / (1.0 + ((harm_hz - f2) / 115.0) ** 2)
        + 1.0 / (1.0 + ((harm_hz - f3) / 175.0) ** 2)
    )
    wav += (formant_env / (h ** 0.7)) * np.sin(h * phase)

# Add subtle breath noise and normalize peak amplitude to 0.7
wav += 0.025 * np.std(wav) * rng.standard_normal(n)
wav = 0.7 * wav / (np.max(np.abs(wav)) + 1e-12)

# Optional: pass `--save-wav` to export a playable 16-bit mono WAV file
if "--save-wav" in sys.argv:
    pcm16 = np.clip(np.round(wav * 32767.0), -32768, 32767).astype("<i2")
    with wave.open("first_vowel.wav", "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(fs)
        wf.writeframes(pcm16.tobytes())
    print("Saved playable audio: first_vowel.wav (16 kHz mono PCM16)")

# 2. Compute 100 Hz Log-Mel spectrogram, then pool to f_tok = (fs / hop) / pool
win = 0.5 - 0.5 * np.cos(2.0 * np.pi * np.arange(n_fft) / n_fft)
n_frames = 1 + (n - n_fft) // hop
frames = np.empty((n_frames, n_fft), dtype=np.float64)
for i in range(n_frames):
    start = i * hop
    frames[i] = wav[start : start + n_fft] * win

power = np.abs(np.fft.rfft(frames, n=n_fft, axis=1).T) ** 2

# Build 40-band HTK triangular Mel filterbank (0 Hz .. Nyquist fs/2)
max_mel = 2595.0 * np.log10(1.0 + (fs / 2.0) / 700.0)
mel_pts = np.linspace(0.0, max_mel, n_mels + 2)
hz_pts = 700.0 * (10.0 ** (mel_pts / 2595.0) - 1.0)
freqs = np.linspace(0.0, fs / 2.0, n_fft // 2 + 1)

fb = np.zeros((n_mels, freqs.size), dtype=np.float64)
for m in range(n_mels):
    left_hz, center_hz, right_hz = hz_pts[m], hz_pts[m + 1], hz_pts[m + 2]
    rising = (freqs - left_hz) / max(center_hz - left_hz, 1e-12)
    falling = (right_hz - freqs) / max(right_hz - center_hz, 1e-12)
    fb[m] = np.maximum(0.0, np.minimum(rising, falling))

log_mel = np.log(np.maximum(fb @ power, 1e-10))
f_tok = (fs / hop) / pool
t_tok = n_frames // pool

# Keep 100 Hz zero-mean Log-Mel as a fixed fidelity reference (`ref`)
ref = log_mel[:, : t_tok * pool].copy()
ref -= ref.mean(axis=1, keepdims=True)
x = ref.reshape(n_mels, t_tok, pool).mean(axis=2).T

# 3. Deterministic multi-stage RVQ (Q = 1..q_max, codebook size K = 2**bits)
k_size = 2 ** bits
sig_pow = float(np.mean(ref ** 2))
residual = x.copy()
recon = np.zeros_like(x)

print(f"Waveform: {n} samples ({dur:.2f} s @ {fs} Hz) | Token rate: {f_tok:.1f} Hz ({t_tok} frames, K={k_size})")
first_group_samples = n_fft + (pool - 1) * hop
print(f"First group: {first_group_samples} samples ({1000 * first_group_samples / fs:.1f} ms of audio)")
for q in range(1, q_max + 1):
    # Initialize stage-q centroids from random frames of the current residual
    init_idx = rng.choice(t_tok, size=k_size, replace=False)
    cb = residual[init_idx].copy()

    # Run 12 deterministic k-means iterations on the residual frames
    for _ in range(12):
        sq_dist = np.sum((residual[:, None, :] - cb[None, :, :]) ** 2, axis=-1)
        nearest = np.argmin(sq_dist, axis=-1)
        for c in range(k_size):
            members = residual[nearest == c]
            if members.size > 0:
                cb[c] = members.mean(axis=0)

    # Quantize current residual, accumulate reconstruction, pass leftover onward
    final_dist = np.sum((residual[:, None, :] - cb[None, :, :]) ** 2, axis=-1)
    q_vec = cb[np.argmin(final_dist, axis=-1)]
    recon += q_vec
    residual -= q_vec

    if q in (1, 2, 4, 8) or q == q_max:
        upsampled = np.repeat(recon.T, pool, axis=1)
        err_pow = max(float(np.mean((ref - upsampled) ** 2)), 1e-12)
        snr = 10.0 * np.log10(sig_pow / err_pow)
        bitrate_kbps = f_tok * q * bits / 1000.0
        frame_buf_ms = 1000.0 / f_tok
        print(f"  Q={q} | bitrate={bitrate_kbps:5.2f} kbps | 100 Hz Mel SNR={snr:5.2f} dB | frame_buf={frame_buf_ms:4.1f} ms")

# 4. Turn-taking TTFA latency budget: Cascaded vs Native Full-Duplex
cascaded_ms = vad_eot + 200.0 + 350.0 + 220.0 + 80.0
duplex_ms = 80.0 + 100.0 + 60.0 + 80.0
print(f"TTFA | Cascaded={cascaded_ms:.0f} ms | Full-Duplex={duplex_ms:.0f} ms | Speedup={cascaded_ms / duplex_ms:.2f}x")
```

</details>

Under the default seed (`2026`), your terminal prints the exact lines below. The companion `omni_lab.py run quickstart` (`quickstart_demo`) uses a lighter `25 Hz / Q=4 / bits=2` setting (`50–200 bps`) scored on 25 Hz frames, so its SNR spans `3.35 dB → 9.43 dB`; this script evaluates all 8 stages uniformly against the 100 Hz Mel reference `ref`:

```text
Waveform: 40960 samples (2.56 s @ 16000 Hz) | Token rate: 50.0 Hz (127 frames, K=8)
First group: 560 samples (35.0 ms of audio)
  Q=1 | bitrate= 0.15 kbps | 100 Hz Mel SNR= 6.86 dB | frame_buf=20.0 ms
  Q=2 | bitrate= 0.30 kbps | 100 Hz Mel SNR= 8.99 dB | frame_buf=20.0 ms
  Q=4 | bitrate= 0.60 kbps | 100 Hz Mel SNR=12.22 dB | frame_buf=20.0 ms
  Q=8 | bitrate= 1.20 kbps | 100 Hz Mel SNR=15.19 dB | frame_buf=20.0 ms
TTFA | Cascaded=1150 ms | Full-Duplex=320 ms | Speedup=3.59x
```

> **Listening Comparison**: Keep the boundary clear first—the exported `first_vowel.wav` is the raw synthesized waveform from step 1, whereas step 4 in Figure 165 (block 3 of the script) computes SNR strictly in the Log-Mel domain without running a vocoder back to audio. To hear how reducing RVQ depth muffles timbre, drag $Q$ inside the `Lab 1` simulator in §1 or open [`lab01_mel_rvq_codec.html`](../assets/readme/lab/lab01_mel_rvq_codec.html?lang=en).
>
> Lower your volume and play `first_vowel.wav` along the timeline to follow three formant glides: from `0.00 → 0.85 s`, an open `/a/` glides into a bright `/i/` as $F_1$ drops from `730 Hz` to `270 Hz` and $F_2$ climbs from `1090 Hz` to `2290 Hz`; from `0.85 → 1.71 s`, it settles into a rounded `/u/` ($F_2$ falls to `870 Hz`); from `1.71 → 2.56 s`, it rises into `/e/` ($F_1 / F_2$ at `530 / 1840 Hz`), all riding on a pitch contour $f_0$ undulating around `135 Hz`. Three takeaways follow from the printout: pooling `254 → 127` frames cuts full-attention entries to $(127/254)^2 = 1/4$; RVQ gains diminish per stage (`+2.13 dB` from $Q=1 \to 2$, `+1.62 dB`/stage across $Q=2 \to 4$, and `+0.74 dB`/stage across $Q=4 \to 8$) while the nominal step stays fixed at `20.0 ms`; and serial waiting, rather than single-step compute, drives cascaded latency.

### Change One Parameter Line: Four Hands-On Breakdown Mini-Labs

Append each CLI flag below to `.venv/bin/python -m codes.chapters.ch00.first_omni_lab` (or edit the corresponding parameter at the top of the standalone script) to observe four hard engineering trade-offs directly:

| Mini-Lab | CLI Flag (or Top Parameter Edit) | Observed Measurement Shift | Underlying Principle & Deep-Dive Section |
|---|---|---|---|
| **Lab A: Keep 1 Codebook Stage** | `--q-max 1` (`q_max = 1`) | Bitrate drops 8× (`1.20 → 0.15 kbps`), SNR plunges `-8.33 dB` (`15.19 → 6.86 dB`), step stays `20.0 ms` | Single-stage VQ saves the most bits but strips timbre and tonal contour ([Ch. 3 §3.2](03_neural-codecs-tokenizers.md#sec-3-2)) |
| **Lab B: Squeeze to 12.5 Hz** | `--pool 8` (`pool = 8`) | Frames fall `127 → 31`, bitrate drops 4× (`0.30 kbps`), SNR dips only `-2.13 dB` (`15.19 → 13.06 dB`), first group rises to `95.0 ms` and step to `80.0 ms` | Low frame rates slash sequence compute but stretch input accumulation windows ([Ch. 6 §6.1](06_multistream-omni-architectures.md#sec-6-1)) |
| **Lab C: Drop 1 Bit Per Stage** | `--bits 2` (`bits = 2`) | Codebook capacity halves ($K=8 \to 4$), `Q=8` bitrate falls to `0.80 kbps` and SNR drops `-2.98 dB` (`15.19 → 12.21 dB`), while `Q=1` falls to `3.71 dB` | Losing one bit halves available centroids, sharpening coarse quantization grit ([Ch. 3 §3.1](03_neural-codecs-tokenizers.md#sec-3-1)) |
| **Lab D: Conservative Silence Wait** | `--vad-eot 700` (`vad_eot = 700.0`) | Cascaded TTFA grows `+400 ms` (`1,150 → 1,550 ms`), full-duplex holds at `320 ms`, speedup widens to `4.84×` | Extending silence hangover avoids false cutoffs yet stalls dialogue, motivating semantic EOT ([Ch. 9 §9.2](09_full-duplex-dialogue.md#sec-9-2)) |

---

<a name="sec-3"></a>

## 3. Pick Your Study Track & Verify Your Local Workbench

Prerequisite math across the book is staged into three on-demand tiers. Essential **Gates 1A → 1B** run linearly inside [Chapter 0](00_math-foundations.md) with four long proofs tucked into collapsible drawers. Backbone-specific **Gates 2a → 2b** are derived just in time across Chapters 3–6 (indexed in [§0.3.1](00_math-foundations.md#sec-0-3-1)), while frontier **Gate 3** proofs live in [Appendix C](23_appendix-advanced-math.md) and can be skipped on your first pass. Choose one of the four site-wide tracks below (week-by-week schedules and dual-background skip tables live in [Overview Section 3](00_overview.md#sec-3)):

| Study Track | Time Budget | Recommended Starting Spine | Outcome Upon Completion |
|---|---|---|---|
| **Track A · Weekend Sprint & Engineering Selection** | `6–8 hours` | Gate 1A (~45-min intuition pass) → Ch. 1, 9–10, §11.2, §14.2–14.3, Ch. 15 | Master six paradigms, latency/cost math & selection red lines |
| **Track B · Zero-Background Core Spine** | `~6 weeks` | Gates 1A→2b linearly through Ch. 0–16 (highlighting §3.3.4 lexical tones, §4.2.5 code-switching & §4.3 simultaneous translation) → HB-07 | Reproduce core algorithms and ship a real-time Voice Agent |
| **Track C · DSP / LLM Targeted Fast-Track** | `2–4 weeks` | Skip familiar sections via [Overview Section 3](00_overview.md#sec-3) to target blind spots | Close cross-disciplinary acoustic or LLM gaps quickly |
| **Track D · Frontier Research & Full-Stack Reproduction** | `10–14 weeks` | Track B + Appendix C Gate 3 + Ch. 17–20 + all 8 handbooks | Derive frontier methods and run multi-GPU source reproductions |

While reading, inspect each figure and small hand-worked example before stepping through algebra. Look up unfamiliar symbols in [Appendix A](21_appendix-symbols-math.md), diagnose latency spikes, clicks, or fidelity drops with [Appendix B §22.3 Triage Tree](22_appendix-guide.md#sec-22-3), and turn directly to [HB-07 End-to-End Capstone](../codes/chapters/ch00/research_en/07_capstone_voice_agent_and_omni_sft.md) when ready to build a sub-400 ms WebRTC Voice Agent and omni fine-tuning pipeline.

### Audio Listening Safety & Four Local Workbench Health Checks

> **Listening Safety Notice**: Always lower playback volume before playing any of the book's 139 bundled WAV clips, as pure tones, clicks, and quantization artifacts sound noticeably louder than speech. Headphones are recommended for stereo full-duplex clips in Chapter 9 and 3D spatial soundfields in Chapter 18.

Run the four commands below from the repository root to verify your local zero-GPU environment (on Windows PowerShell, replace `.venv/bin/python` with `.\.venv\Scripts\python.exe`). For smooth browser audio seeking and embedded micro-simulators without `file://` limits, also run `.venv/bin/python scripts/serve_site.py` to launch the local HTTP 206 preview server at `http://127.0.0.1:8877/site_en/index.html`:

```bash
.venv/bin/python -m codes.chapters.ch00.first_omni_lab --save-wav
.venv/bin/python scripts/omni_lab.py run quickstart --lang en
.venv/bin/python -m codes.chapters.ch00.chapter00_exercises --lang en
.venv/bin/python -m unittest discover -s tests -v
```

Confirm four signature readings before moving on: `first_omni_lab` prints `50.0 Hz / 127` frames and a `35.0 ms` first group by default (or `12.5 Hz / 31` frames and `95.0 ms` with `--pool 8`); `omni_lab.py run quickstart` (`quickstart_demo`) prints `shape=(63, 40)` and `3.35 → 9.43 dB`; `chapter00_exercises` exits with code `0`, reporting `65.0184 / 137.2656 dB` for wide-dynamic-range SNR in `E00-01` plus STFT and RoPE (Rotary Position Embedding) errors below $10^{-13}$; and `unittest` finishes with `OK`. Full script usage lives in [`scripts/README_EN.md`](../scripts/README_EN.md), the index of all 338 exercises and 139 bundled WAV clips lives in [HB-05](../codes/chapters/ch00/research_en/05_exercises_audio_and_labs.md), and all 8 source handbooks are indexed in [HB-00](../codes/chapters/ch00/research_en/README.md).

### 15-Minute Readiness Check

- You have heard chunk-seam clicks, flattened four tones, vocoder quantization distortion, and cascaded pauses firsthand, and locked in the `6,000×` rate cliff and `81.13%` sarcasm intent loss.
- Your `.venv` ran `chapter00_exercises` and `first_omni_lab` cleanly, and you listened to your exported `first_vowel.wav`.
- You edited `q_max`, `pool`, `bits`, and `vad_eot` yourself to verify the hard trade-offs among bitrate, fidelity, frame rate, and latency.
- You chose **Track A, B, C, or D** and are ready to step into [Chapter 0 Gate 1A](00_math-foundations.md#sec-0-1) or [Chapter 1](01_problem-definition.md).

---

> Page Info: 2 figures (overview vector diagram + Fig. 165) | Previous: [Overview & Navigation](00_overview.md) | Next: [Chapter 0: Just-in-Time Signal, Information & Attention Foundations](00_math-foundations.md)
