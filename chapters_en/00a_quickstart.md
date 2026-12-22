# Quickstart: 15-Minute Zero-GPU Lab & Study Paths

🌐 [简体中文](../chapters/00a_quickstart.md) ｜ **English**

> Quickstart · Previous: [Overview & Navigation](00_overview.md) | Next: [Chapter 0 Just-in-Time Signal, Information & Attention Foundations](00_math-foundations.md) | [Appendix C Advanced Math Toolbox](23_appendix-advanced-math.md)

---

Right after reading [Overview & Navigation](00_overview.md), take 15 minutes before Chapter 0 to hear the core tensions of speech language models and run your first end-to-end CPU experiment. Newcomers rarely stall because the math is hard; they stall because they hit cross-disciplinary symbols before ever hearing quantization artifacts or seeing the 6,000× rate cliff and zero-WER sarcasm collapse with their own eyes.

This guide skips heavy proofs and downloads zero model weights. It walks you through four quick wins: zero-install browser auditioning, two eye-opening quantitative hooks, a 5-minute pure-NumPy setup with a standalone speech lab (including an option to export a playable `.wav` file), and choosing your study track.

### Chapter Highlights Quick Index (Highlights → Equations / Figures / Experiments)

| Chapter Highlight | Equations | Figures | Experiments / Exercises |
|---|---|---|---|
| Zero-Install Ear Intuition + Rate & Irony Hooks ([§1](#sec-1)) | — (Zero-theorem quickstart) | — (Browser synth) | `Lab 1`, `Lab 4`, `E01-02`, `E01-11` |
| 5-Minute Pure-NumPy Local Setup ([§1](#sec-1)) | — | — | `pyproject.toml` |
| 15-Minute First Lab: Waveform→Mel→RVQ→Latency ([§2](#sec-2)) | — | Fig. 165 | `first_omni_lab.py --save-wav` |
| Track Selection & Chapter 0 Testbench Check ([§3](#sec-3)) | — | — | `E00-01`–`E00-08` |

---

<a name="sec-1"></a>

## 1. Zero-Install Audition & 5-Minute Local Setup

### Step 1: Build Auditory Intuition First (3 Minutes, No Python Needed)

Before opening a terminal, try two zero-install single-file browser labs and the four A/B homepage contrasts. Everything synthesizes 16 kHz audio locally in your browser without microphone access and with autoplay disabled (please lower your playback volume first):

1. **Lab 1 (Compression & Distortion)**: [Open Lab 1 online](https://nanless.github.io/omni-language-model-tutorial/assets/readme/lab/lab01_mel_rvq_codec.html?lang=en), or open [`lab01_mel_rvq_codec.html`](../assets/readme/lab/lab01_mel_rvq_codec.html?lang=en) offline. Step codebook depth across $Q=1, 2, 4, 8$ and hear metallic quantization noise fade away; then enable the **"Mandarin Four-Tone"** counterexample to hear pitch ($f_0$) collapse.
2. **Lab 4 (Full-Duplex Barge-In & Latency)**: [Open Lab 4 online](https://nanless.github.io/omni-language-model-tutorial/assets/readme/lab/lab04_duplex_latency_bargein.html?lang=en), or open [`lab04_duplex_latency_bargein.html`](../assets/readme/lab/lab04_duplex_latency_bargein.html?lang=en) offline. Feel the 1,150 ms walkie-talkie wait of a classic cascade, switch to 320 ms native full-duplex, click **"Barge In Now"**, and test the **"Cafe Noise & Backchannels"** toggle. All six labs live in the [Browser Labs Index](../assets/readme/lab/README_EN.md).
3. **4 Featured A/B Failure Contrasts**: Open the [online showcase](https://nanless.github.io/omni-language-model-tutorial/site_en/#course-cases) or local [`site_en/index.html#course-cases`](../site_en/index.html#course-cases). Export gain is locked equally inside every pair so four production failures stand out immediately:
   - **Case 01 (Ch. 3)**: Gluing 0.16 s streaming chunks end-to-end produces sharp seam pops (click ratio measures boundary spikes: `57.38`); blending seams with a complementary crossfade (Hann OLA, where adjacent window weights sum to 1) lowers clicks to `3.06` (`18.7×` smoother).
   - **Case 02 (Ch. 9, headphones recommended)**: Left ear = you, right ear = assistant. Hear a polite 320 ms "uh-huh" stay smoothly in `DUAL` mode without stopping, versus a real barge-in where the assistant yields within `150 ms`.
   - **Case 03 (Ch. 14)**: This vocoder simulation changes both internal and tail precision. On the same five syllables (Snake coefficient 5), SI-SDR rises from 10.10 dB at 4/4 bits to 38.63 dB at 8/32 bits. Higher is closer to the reference after gain alignment. With 4-bit internals, compare 4/4 to 4/32 (14.62 dB). With 8-bit internals, compare 8/4 (12.33 dB) to 8/32. The tail includes several operations, so the two audition clips alone cannot isolate the final layer.
   - **Case 04 (Ch. 3 §3.3.4)**: Listen for the missing pitch cue. The simulation keeps the vowel formants of Mandarin `/ma/` while setting the fundamental frequency of all four tones to `192 Hz`.

### Two Eye-Opening Numbers First: Why Speech Is Not Just "Faster Text"

Readers arriving from pure-text LLMs almost always ask two natural questions: (1) *"If Transformers handle token sequences, why not feed raw microphone numbers directly into the LLM?"* and (2) *"Even if raw waveforms are too long, why isn't an accurate `ASR → LLM → TTS` text pipeline good enough?"* Two zero-theorem ledgers make the physical barrier unmistakable:

**Hook 1: The `6,000×` sequence-length cliff in one minute of everyday speech.** Normal conversation produces roughly `240` text tokens per minute (`~4 tok/s`, carrying only `~48–60 bps` of lexical content). Yet that exact same 60-second mono clip expands dramatically across representation tiers—and blows up quadratically under $O(N^2)$ full self-attention:

| Representation of 60 s Spoken Audio | Raw Bitrate / Frame Rate | 60 s Sequence Units $N$ | Ratio vs. Text Length | Full $N^2$ Attention Cost Ratio |
|---|---|---:|---:|---:|
| **24 kHz 16-bit raw PCM** (16 kHz is `256 kbps` / `960,000` samples) | `384 kbps` (`24,000` samples/s) | `1,440,000` | `6,000.0×` | `36,000,000×` (`16,000,000×` at 16 kHz) |
| **100 Hz Log-Mel spectrogram** (10 ms hop) | `100` frames/s | `6,000` | `25.0×` | `625×` |
| **50 Hz SSL encoder features** (Whisper / HuBERT tier) | `50` frames/s | `3,000` | `12.5×` | `156.25×` |
| **12.5 Hz neural codec steps** (Mimi; 8 RVQ streams flatten to `6,000`) | `12.5` steps/s (`1.65 kbps` tier) | `750` | `3.125×` | `9.77×` |
| **Spoken text transcript baseline** | `~48–60 bps` (`4 tok/s`) | `240` | `1.0×` | `1.0×` |

Feeding one minute of raw audio straight into standard self-attention inflates the attention matrix by **16 million to 36 million times** relative to text—which is why [Chapters 2–3](02_acoustic-frontends-ssl.md) must compress waveforms down to `50 Hz` and `12.5 Hz` tokens first.

**Hook 2: Even at `0%` Word Error Rate (WER), a text choke point erases `81.13%` of speaker intent under sarcasm.** Picture a tired teammate sighing flatly at 6 PM: *"Oh, that's just wonderful."* Suppose literal wording $W \in \{0:\text{negative},\ 1:\text{positive}\}$ is balanced ($P(W=1)=0.5$), while speakers use an ironic tone $p_{\mathrm{irony}} = 25\%$ of the time ($S=1$ flips true intent via XOR: $Y = W \oplus S$). Even if your ASR achieves **perfect `0%` WER** ($\hat{W} = W$) before passing text to the LLM:

| Literal Wording $W$ & Prosody $S$ | Probability | `0%` WER Transcript $\hat{W}$ | True Speaker Intent $Y = W \oplus S$ | Optimal Text-Only Guess $\hat{Y}$ |
|---|---:|---|---:|---|
| Literal complaint $W=0$ + Sincere $S=0$ | `0.375` | `"That's awful"` | `0` (truly upset) | `0` (correct) |
| Literal complaint $W=0$ + Playful irony $S=1$ | `0.125` | `"That's awful"` | `1` (teasing praise) | `0` (**blind prosody miss**) |
| Literal praise $W=1$ + Sincere $S=0$ | `0.375` | `"That's wonderful"` | `1` (truly pleased) | `1` (correct) |
| Literal praise $W=1$ + Flat sarcasm $S=1$ | `0.125` | `"That's wonderful"` | `0` (sarcastic complaint) | `1` (**blind prosody miss**) |

Because sincere praise and flat sarcasm produce the exact same transcript `"That's wonderful"`, no text-only LLM—regardless of parameter count—can ever beat **`0.375 + 0.375 = 75.0%` Bayes accuracy**! In information-theoretic terms, full speech carries $I(Y; X) = 1.0000\ \mathrm{bit}$ about intent, whereas the `0%` WER transcript retains only $I(Y; \hat{W}) = 0.1887\ \mathrm{bit}$—**permanently destroying `81.13%` of intent information** at the text bottleneck. At $p_{\mathrm{irony}} = 50\%$, text mutual information hits `0.0000 bit` (`50.0%` coin-flip accuracy); even over a noisy channel with $\varepsilon_a=0.10, \varepsilon_w=0.05$, native audio keeps `0.6010 bit` vs. `0.1515 bit` for text (**`3.97×`** more signal). Right after the 5-minute `.venv` setup in Step 2 below, verify every single figure here with one command (derived in [Ch. 1 §1.2 & §1.4.3](01_problem-definition.md#sec-1-2)):

```bash
.venv/bin/python -m codes.chapters.ch01.chapter01_experiments --exercise E01-02,E01-11 --trace --lang en
```

### Step 2: Know the 5 Top Folders & Install Zero-GPU Python in 5 Minutes

After cloning the repository, five top-level folders tell you where everything lives:

| Folder | What Lives Inside | Typical Use |
|---|---|---|
| `chapters/` & `chapters_en/` | 26 bilingual chapters, overview, and Appendices A–C | Primary reading and formula lookup |
| `codes/chapters/` | 36 pure-NumPy kernels, 338 exercises, 112 WAVs & 8 handbooks | Running labs, auditioning, checking GPU recipes |
| `assets/readme/lab/` | Six zero-install standalone bilingual browser labs | Instant visual/audio walkthroughs or demos |
| `figures/` & `figures_en/` | 2 × 169 high-resolution bilingual numbered PNG figures | Inspecting curves, knees & architectures up close |
| `scripts/` & `tests/` | Build scripts, style linter & automated unit tests | Verifying local setup health or edits |

Next, set up the lightweight Python environment. Root `pyproject.toml` and `requirements.txt` pin only six small packages (`numpy`, `matplotlib`, `Markdown`, `pypdf`, `pillow`, and `fonttools`)—no PyTorch and no CUDA—and usually install in under thirty seconds.

On **macOS or Linux**, confirm `python3 --version` is `3.12+` (substitute `python3.13` if older) in the repository root, then run:

```bash
python3 -m venv .venv
.venv/bin/python -m pip install --upgrade pip
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m codes.chapters.ch00.chapter00_exercises --lang en
```

In **Windows PowerShell**, run the matching four commands from the repository root:

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m codes.chapters.ch00.chapter00_exercises --lang en
```

The final command runs all 8 zero-GPU foundational math exercises in Chapter 0 (`E00-01` through `E00-08`), exiting with code `0`. If setup hits a snag, check these four common fixes:

| Common Symptom | Likely Cause | One-Step Fix |
|---|---|---|
| `python3: command not found` | Python `3.12+` missing, or binary named `py` / `python` on Windows | Check `python --version` (`3.12+`) or call explicit binary path |
| `No module named 'codes'` | Launched from `chapters/` or `codes/`, or omitted `-m` | `cd` back to the repo root with `requirements.txt` and keep `-m` |
| Slow or timed-out `pip` | Temporary congestion on the default PyPI index | Retry or specify a nearby mirror via `-i <mirror_url>` |
| Missing `numpy` after install | Shell invoked global `python` instead of `.venv` | Always run `.venv/bin/python` (`.\.venv\Scripts\python.exe` on Windows) |

Once Chapter 0 exercises pass, run your first end-to-end speech lab below.

---

<a name="sec-2"></a>

## 2. Your First 15-Minute Omni Speech Lab (End-to-End Pure NumPy)

With zero repository imports, the pure-NumPy script below builds a miniature speech tokenization and turn-taking workbench from scratch. One run connects all four physical pillars of this book: **waveform synthesis → Log-Mel compression → multi-stage RVQ → turn-taking latency budgeting**.

Before reading the code, ground three key terms in plain English:

- **Harmonics & Formants**: Vibrating vocal folds produce a fundamental pitch $f_0$ plus integer multiples ($2f_0, 3f_0, \dots$, called harmonics). Your mouth and tongue act like a resonant chamber that boosts a few narrow frequency peaks—these **formants** ($F_1, F_2, F_3$) tell human ears whether you are saying `/a/`, `/i/`, `/u/`, or `/e/`.
- **Residual Vector Quantization (RVQ) & $k$-Means**: To turn continuous speech frames into discrete token IDs, $k$-means groups similar frames around $K$ representative centroids (a codebook). Stage 1 captures the coarse outline, and each later stage quantizes only the leftover error ("residual") missed by earlier stages.
- **Time-to-First-Audio (TTFA)**: The milliseconds between the moment you finish speaking and the moment the assistant's first sound reaches your ear—deciding whether the call feels like a walkie-talkie or a live chat.

Trace the signal flow and rate-reduction stages first so every printed number makes immediate sense:

![Figure 165: 15-minute quickstart lab signal flow from vowel waveform through Log-Mel, downsampling, and RVQ compression to full-duplex TTFA comparison](../figures_en/fig165_concept_quickstart_lab_pipeline.png)

### Predict the Numbers by Hand Before Running

1. **Nyquist frequency and frame rate**: At sampling rate $f_s = 16000\ \mathrm{Hz}$, to preserve arbitrary phase keep the highest frequency strictly below the Nyquist limit $f_{\mathrm{Nyq}} = f_s / 2 = 8000\ \mathrm{Hz}$. An STFT hop of $H = 160$ samples equals $160 / 16000 = 10\ \mathrm{ms}$ ($100\ \mathrm{Hz}$); pooling by $2\times$ yields a token frame rate of $f_r = 50\ \mathrm{Hz}$ ($20\ \mathrm{ms}$ per token).
2. **RVQ bitrate, hop and PCM baseline**. Each codebook has $V_q=8$ entries, so an index takes 3 bits. With fixed codebooks, RVQ stages process residuals within the same frame without waiting for another frame. Frame rate sets the token hop $L_{\mathrm{buf}}$. Chapter 6 covers the separate generation schedule.

    $$
    R = f_r \cdot Q \cdot \log_2 V_q = 50 \times Q \times 3 = 150\,Q\ \mathrm{bps}, \qquad
    L_{\mathrm{buf}} = \frac{1}{f_r}.
    $$

    For $Q \in \{1, 2, 4, 8\}$, bitrates should equal **$0.15$, $0.30$, $0.60$, and $1.20\ \mathrm{kbps}$**, while the nominal token hop at $50\ \mathrm{Hz}$ stays a constant **$20.0\ \mathrm{ms}$** regardless of $Q$. Compared to raw $16$-bit PCM at $16\ \mathrm{kHz}$ ($256\ \mathrm{kbps}$, theoretical full-scale SQNR $\approx 98.09\ \mathrm{dB}$), $1.20\ \mathrm{kbps}$ represents over $200\times$ compression.

    With no padding, the first group of $P$ frames spans $400+(P-1)\times160$ samples. At 16 kHz, groups of two and eight require 560 and 1520 samples (35 and 95 ms), while later groups advance by 20 or 80 ms (`frame_buf_ms`). Across all $40{,}960$ samples, unpadded valid STFT yields $1 + \lfloor (40{,}960 - 400)/160 \rfloor = 254$ frames (2 fewer than nominal 256), giving $254 / 2 = 127$ pooled tokens. Because centering and codebook fitting run offline, neither interval measures time to the first audible reply.

3. **Cascaded vs. native full-duplex TTFA budget**: A classic cascade waits serially across silence endpointing ($300\ \mathrm{ms}$), ASR finalization ($200\ \mathrm{ms}$), LLM first token ($350\ \mathrm{ms}$), TTS first packet ($220\ \mathrm{ms}$), and network buffering ($80\ \mathrm{ms}$), totaling $1150\ \mathrm{ms}$. For the first packet, add causal codec frames ($80\ \mathrm{ms}$), dual-stream stepping ($100\ \mathrm{ms}$), causal vocoding ($60\ \mathrm{ms}$), and network buffering ($80\ \mathrm{ms}$) for $320\ \mathrm{ms}$:

$$
\frac{L_{\mathrm{cascade}}}{L_{\mathrm{duplex}}} = \frac{300 + 200 + 350 + 220 + 80}{80 + 100 + 60 + 80} = \frac{1150}{320} \approx 3.59\times.
$$

### Complete Readable Teaching Script (Pass `--save-wav` to Hear Your Vowel!)

Run `.venv/bin/python -m codes.chapters.ch00.first_omni_lab --save-wav` at the repository root to export `first_vowel.wav` at 16 kHz. Append `--pool 8` for Experiment B. Save the standalone script below in a separate working directory. It accepts only `--save-wav`. Edit parameters at the top, for example by changing `pool = 2` to `pool = 8`.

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

With the default parameters and fixed seed (`2026`), your terminal prints the exact verified output below:

```text
Waveform: 40960 samples (2.56 s @ 16000 Hz) | Token rate: 50.0 Hz (127 frames, K=8)
First group: 560 samples (35.0 ms of audio)
  Q=1 | bitrate= 0.15 kbps | 100 Hz Mel SNR= 6.86 dB | frame_buf=20.0 ms
  Q=2 | bitrate= 0.30 kbps | 100 Hz Mel SNR= 8.99 dB | frame_buf=20.0 ms
  Q=4 | bitrate= 0.60 kbps | 100 Hz Mel SNR=12.22 dB | frame_buf=20.0 ms
  Q=8 | bitrate= 1.20 kbps | 100 Hz Mel SNR=15.19 dB | frame_buf=20.0 ms
TTFA | Cascaded=1150 ms | Full-Duplex=320 ms | Speedup=3.59x
```

If you passed `--save-wav` and open `first_vowel.wav` (lower your volume first), listen along the timeline to hear three transitions matching the code line for line:

- **0.00 s → 0.85 s (`/a/` gliding into `/i/`)**: The first formant $F_1$ drops from `730 Hz` to `270 Hz` while $F_2$ rises from `1090 Hz` to `2290 Hz`, shifting the open vowel "ah" smoothly into a bright "ee".
- **0.85 s → 1.71 s (`/i/` gliding into `/u/`)**: $F_2$ sweeps down to `870 Hz`, darkening the timbre into a rounded "oo".
- **1.71 s → 2.56 s (`/u/` gliding into `/e/`)**: Both $F_1$ and $F_2$ lift toward `530 / 1840 Hz`, while the underlying pitch $f_0$ gently rises and falls around `135 Hz` like natural spoken intonation.

Because one audio stream packs **pitch intonation, vowel formants, and breath texture** together, every neural codec in Chapters 2–3 must shrink frame rates aggressively without washing out these perceptual cues.

> **Why Do the Two Starter Scripts Report Different SNR Numbers?**
>
> You may notice that the repo's quick check `codes/chapters/ch00/quickstart_demo.py` (which draws [Overview Figure 0](00_overview.md)) prints `3.35 → 9.43 dB`, whereas `first_omni_lab.py` above prints `6.86 → 15.19 dB`. Both share the same four-vowel idea and `1150 ms / 320 ms` latency budget, with two intentional teaching settings: `quickstart_demo.py` runs a lighter **`25 Hz / Q=4 / bits=2`** configuration (`50–200 bps`, scored on 25 Hz pooled frames) for Figure 0, while this lab expands to **`50 Hz / Q=8 / bits=3`** (`0.15–1.20 kbps`, upsampled back to a fixed 100 Hz reference) so you can watch 8-stage in-frame residual refinement clearly.

These four rows summarize what each block of the script does:

| Code Block | Role | Beginner Reading Tip |
|---|---|---|
| Block 1 (`f0 / f1..f3 / wav`) | Synthesizes a 16 kHz four-vowel waveform | Shapes 27 harmonics with 3 moving formants + breath noise; pass `--save-wav` to listen |
| Block 2 (`frames / fb / ref, x`) | Computes 100 Hz Log-Mel and pools to 50 Hz | Windows 25 ms slices, runs `rfft`, applies 40 Mel bands; keeps `ref` as fixed target |
| Block 3 (`cb / residual / recon`) | Fits 8 residual codebooks and logs SNR | Runs $k$-means on leftover `residual`, sums `recon`, scores on 100 Hz `ref` |
| Block 4 (`cascaded_ms / duplex_ms`) | Sums cascaded vs. native full-duplex TTFA | Contrasts 5 serial waits vs. 4 causal dual-stream stages (`3.59×` faster); downstream diagonal scheduling without a depth head adds cross-frame lag only during generation (Chapter 6) |

Take away three core physical intuitions from these seven lines of output:

1. **Attention and hop size**. The 40960 samples yield 254 Mel frames and then 127 tokens. Holding all else fixed reduces the full attention matrix to $(127/254)^2=1/4$ as many entries and doubles the hop from 10 to 20 ms.
2. **Pure RVQ encoding adds zero cross-frame delay with diminishing SNR returns**: Jumping from $Q=1 \to 2$ gains `+2.13 dB`, $Q=2 \to 4$ averages `+1.62 dB`/stage, and $Q=4 \to 8$ averages only `+0.74 dB`/stage—while stacking all 8 residual stages inside the same frame keeps the token hop fixed at `20.0 ms`. Routing semantic content into stage 1 while avoiding cross-frame scheduling lag during downstream generation is the heart of [Chapter 3](03_neural-codecs-tokenizers.md) and [Chapter 6](06_multistream-omni-architectures.md).
3. **Serial waiting—not single-step compute—builds the half-duplex wall**: Even with an identical `80 ms` network buffer, the cascaded silence wait alone (`300 ms`) nearly equals the entire native full-duplex budget (`320 ms`).

### Change One Line: Four Verified Intuition Experiments

Starting from your original `first_omni_lab.py` each time, edit **one parameter line** at the top of the file and re-run to verify four fundamental system laws firsthand:

#### Experiment A: Keep Only One Codebook Stage (`q_max = 8` → `q_max = 1`)

- **What you see**: Bitrate drops 8× (`1.20` → `0.15 kbps`), the nominal token hop stays `20.0 ms`, yet 100 Hz Mel SNR plunges `-8.33 dB` (`15.19` → `6.86 dB`).
- **Why it matters**: Single-stage VQ maximizes compression, but strips speaker timbre and tonal pitch detail (see [Ch. 3 §3.2](03_neural-codecs-tokenizers.md#sec-3-2)).

#### Experiment B: Squeeze to Ultra-Low 12.5 Hz (`pool = 2` → `pool = 8`)

- **What you see**: Frame count falls from `127` to `31`, $Q=8$ bitrate drops 4× (`1.20` → `0.30 kbps`), SNR dips only `-2.13 dB` (`15.19` → `13.06 dB`), while the nominal token hop quadruples (`20.0` → `80.0 ms`).
- **Interpretation**. The input hop is 80 ms, but the first group requires 95 ms of audio. The TTFA budget assumes a separate `Codec 80 ms`. See [§6.1](06_multistream-omni-architectures.md#sec-6-1) for scheduling across codebooks during generation.

#### Experiment C: Drop One Bit Per Stage (`bits = 3` → `bits = 2`)

- **What you see**: Codebook size halves from $K=8$ to $K=4$; at $Q=8$, bitrate drops one-third (`1.20` → `0.80 kbps`) and SNR falls `-2.98 dB` (`15.19` → `12.21 dB`); at $Q=1$, SNR drops from `6.86` to `3.71 dB`.
- **Why it matters**: Removing a single bit halves available centroids $V_q = 2^b$, sharply coarsening stage-1 semantic clustering (see [Ch. 3 §3.1](03_neural-codecs-tokenizers.md#sec-3-1)).

#### Experiment D: Lengthen Silence Hangover (`vad_eot = 300.0` → `vad_eot = 700.0`)

- **What you see**: Cascaded TTFA jumps `+400 ms` (`1150` → `1550 ms`) while full-duplex holds at `320 ms`, widening the speedup to `4.84×`.
- **Why it matters**: Waiting longer avoids cutting users off mid-thought but turns chat sluggish—directly motivating semantic endpoint prediction in [Chapter 9](09_full-duplex-dialogue.md#sec-9-2).

---

<a name="sec-3"></a>

## 3. Pick Your Study Track & Verify Your Workbench

Core prerequisites follow three tiers: **Gate 1A → 1B** progress strictly linearly inside [Chapter 0](00_math-foundations.md) with zero forward jumps (and four collapsible proof drawers), while **Gate 2a → 2b** are derived just in time in Chapters 3–6 (indexed in [Ch. 0 §0.3.1](00_math-foundations.md#sec-0-3-1)). Specialized **Gate 3** proofs live in [Appendix C](23_appendix-advanced-math.md)—skip them on your first pass and consult on demand.

Pick one of the four canonical site-wide tracks (**Tracks A–D**) below; detailed week-by-week sequences and dual-background fast-tracks live in [Section 3 of Overview & Navigation](00_overview.md#sec-3):

| Study Track | Time Budget | Recommended Starting Spine | What You Will Build |
|---|---|---|---|
| **Track A · Weekend Architecture Sprint** | `6–8 hours` | Gate 1A (~45-min intuition pass) → Ch. 1, 9–10, §11.2, Ch. 15 | Six paradigms, latency/cost math & red lines |
| **Track B · Core Algorithms & Voice Agent Spine** | `~6 weeks` | Gates 1A–2b → Ch. 0–16 + §3.3.4 + §4.2.5 + §4.3 + HB-07 | Full core mastery & a live Voice Agent |
| **Track C · DSP & LLM Background Fast-Track** | `2–4 weeks` | Skip familiar basics via [Overview §3](00_overview.md#sec-3) | Close acoustic or LLM blind spots fast |
| **Track D · Frontier Research & Capstone Deployment** | `10–14 weeks` | Track B + App. C Gate 3 + Ch. 17–20 + 8 HBs | Gate 3 proofs, frontiers & GPU runs |

Keep three helpful habits as you read: inspect plots and small hand-worked examples before algebra, look up unfamiliar symbols in [Appendix A](21_appendix-symbols-math.md), and debug live latency, clicks, or quantization drops via [Appendix B §22.3](22_appendix-guide.md#sec-22-3). When ready to deploy a live sub-400 ms WebRTC Voice Agent and bilingual Omni LoRA, continue straight into [HB-07 Capstone Workshop](../codes/chapters/ch00/research_en/07_capstone_voice_agent_and_omni_sft.md).

### Audio Listening Safety & Quick Workbench Check

> **Listening Safety Notice**: Lower your playback volume before opening any of the 112 companion `.wav` clips—pure tones, clicks, and buzzing counterexamples sound louder than speech. Headphones are recommended for stereo full-duplex (Ch. 9) and binaural spatial clips (Ch. 18).

Run these four commands from the repository root anytime to confirm your local zero-GPU workbench is healthy (substitute `.\.venv\Scripts\python.exe` on Windows PowerShell):

```bash
.venv/bin/python -m codes.chapters.ch00.first_omni_lab --save-wav
# This supplementary demo uses Chinese labels. Read the shapes, bps and SNR columns.
.venv/bin/python -m codes.chapters.ch00.quickstart_demo
.venv/bin/python -m codes.chapters.ch00.chapter00_exercises --lang en
.venv/bin/python -m unittest discover -s tests -v
```

Check four quick landmarks on your first run:

- **`first_omni_lab`** prints 127 frames at 50 Hz and a 35 ms first group. Add `--pool 8` for 31 frames at 12.5 Hz and a 95 ms first group.
- **`quickstart_demo` (Figure 0 source)**: Prints `40960` waveform samples, 25 Hz frames `shape=(63, 40)`, $Q=1\text{–}4$ Mel SNR rising `3.35` → `9.43 dB`, and cascaded `1150 ms` vs. full-duplex `320 ms` (`3.59×`).
- **`chapter00_exercises` (8 Chapter 0 problems)**: Exits with code `0`, prints `65.0184 / 137.2656 dB` for `E00-01`, and confirms double-precision STFT and RoPE reconstruction errors below $10^{-13}$.
- **`unittest` (cross-chapter test suite)**: Ends with `OK`, confirming all 36 pure-NumPy teaching kernels and cross-chapter checks pass. For full site/PDF rebuilds or repository automation commands, see [`scripts/README_EN.md`](../scripts/README_EN.md).

Indexes for all 338 exercises, 112 WAV clips, and 6 browser labs live in [HB-05 Exercises & Audio Manual](../codes/chapters/ch00/research_en/05_exercises_audio_and_labs.md), and all 8 source handbooks are indexed in [HB-00](../codes/chapters/ch00/research_en/README.md).

### 15-Minute Readiness Check Before Chapter 0

- **Auditory & quantitative hooks locked in**: You have heard chunk-seam clicks, flattened Mandarin tones, INT4 vocoder buzz, and the cascaded pause, and seen the `6,000×` 60-second rate cliff plus the `81.13%` zero-WER sarcasm intent loss.
- **Zero-GPU workbench verified**: `.venv` passed `chapter00_exercises` and ran `first_omni_lab.py` (optionally exporting `first_vowel.wav`).
- **Four system trade-offs tested**: Editing `q_max`, `pool`, `bits`, and `vad_eot` showed how bitrate, fidelity, frame rate, and conversational latency push against one another.
- **Study track selected**: You know whether you are taking **Track A, B, C, or D**, and you know you can skip [Appendix C](23_appendix-advanced-math.md) on your first pass.

Your zero-GPU workbench is ready—continue into [Chapter 0 Gate 1A](00_math-foundations.md#sec-0-1) or [Chapter 1](01_problem-definition.md)!

---

> 📄 Page Info: 1 figure (Fig. 165) | Previous: [Overview & Navigation](00_overview.md) | Next: [Chapter 0 Just-in-Time Signal, Information & Attention Foundations](00_math-foundations.md)
