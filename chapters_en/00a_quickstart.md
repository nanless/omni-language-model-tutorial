# Quickstart: Hear Sound Collapse & Run Your First Zero-GPU Lab in 10 Minutes

🌐 [简体中文](../chapters/00a_quickstart.md) ｜ **English**

> **Reading Pace**: 15 min close reading · 5 min listening · 10 min micro-toys & lab
>
> **Skip-to-Audio-Delta (for LLM Engineers)**: Already set with Python virtual environments and Transformer sequence math? Run `omni_lab.py doctor` and `toy 01 / 02` in Section 1 to train your ears, skim the `6,000×` length cliff and the four parameter sweeps in `first_omni_lab`, and jump straight into [Chapter 1](01_problem-definition.md).

Beginners rarely stall on speech language models because the math is impenetrable. They stall because they hit a wall of acoustic acronyms before ever hearing what a broken waveform actually sounds like. This quickstart downloads zero checkpoints and skips long proofs to get three concrete wins in ten minutes: a verified zero-GPU environment, firsthand listening to aliasing and metallic quantization on a 3.20-second cafe clip via `toy 01 / 02`, and your first end-to-end pure-NumPy speech lab with four live knob sweeps.

---

<a name="sec-1"></a>

## 1. Hear Sound Break First, Then Set Up Zero-GPU Tooling in 3 Minutes

Turning everyday speech into tokens a language model can understand—and speak back without awkward pauses—crosses five stages: waveform sampling, time-frequency feature extraction, discrete compression, multimodal backbone reasoning, and waveform synthesis.

![How Sound Becomes LLM Tokens and Speaks Back: 00a Quickstart Overview Pipeline](../figures_en/svg/svg_00a_wave_to_token.svg)

Follow the pipeline above from left to right. First, acoustic front-ends and neural codecs squeeze `256 kbps` raw audio down to a `12.5 Hz` discrete token stream. Next, native full-duplex processing drops the serial text handoff, pulling first-audio response from `1,150 ms` down to `320 ms`. Because a language model emits integer token IDs rather than air pressure, a **vocoder** (or neural codec decoder) sits at the right edge to turn those discrete codes back into playable sound waves (see [Chapter 3](03_neural-codecs-tokenizers.md) and [Chapter 5](05_tts-speech-generation.md)).

### Step 1: Audition the 3.20-Second Cafe Hero Clip & Browser Counterexamples

One canonical test utterance anchors the entire course: a **3.20-second cafe order** (`16 kHz` mono PCM16, exported at matched `-18 dBFS` group gain). Its English Hero Clip says: *"Please cancel order forty-two... wait, actually send it to the third-floor cafe."* In just over three seconds, that single sentence packs crisp sibilants, spoken digits, and a mid-sentence self-correction.

> **Auditory Contrasts** (lower your headphone or speaker volume before pressing play):
>
> - **Clean English Hero Clip (`3.20 s`)**: [hero_en_cafe_clean_3200ms.wav](../assets/audio/v2/hero/hero_en_cafe_clean_3200ms.wav) — listen for the crisp `/s/` sibilants in *"cancel"* and *"send"*, the spoken digits *"forty-two"*, and the mid-sentence pause.
> - **Light Cafe Noise Mix (`+10 dB` SNR)**: [hero_cafe_mix_snr10db.wav](../assets/audio/v2/hero/hero_cafe_mix_snr10db.wav) — background restaurant chatter becomes audible while the main voice stays clear.
> - **Heavy Cafe Noise Mix (`+5 dB` SNR)**: [hero_cafe_mix_snr5db.wav](../assets/audio/v2/hero/hero_cafe_mix_snr5db.wav) — linearly mixed with public-domain restaurant ambience at matched gain; notice how background babble starts masking high-frequency consonants.

Next, before installing anything, expand the embedded **Lab 1 Codec Simulator** right below. Drag codebook depth $Q$ from `1` up to `2, 4, 8` to hear harsh metallic quantization fade away, then toggle the **Mandarin Four-Tone** counterexample to hear ultra-low bitrates flatten lexical pitch into robotic monotone.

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

To hear conversational dead air and four more production failure modes right away, open [Lab 4 (Full-Duplex Barge-In & 1,150 ms vs. 320 ms Latency)](../assets/readme/lab/lab04_duplex_latency_bargein.html?lang=en) and the homepage [4 Featured A/B Failure Contrasts](../site_en/index.html#course-play) (all 14 offline browser tools are indexed in [`assets/readme/lab/README_EN.md`](../assets/readme/lab/README_EN.md)):

| Homepage Failure Contrast | Where to Listen | Broken Sound vs. Fixed Sound | Theory Chapter |
|---|---|---|---|
| **Clip 1 · Hard-Cut Chunk Clicks** | Every `0.16 s` chunk seam | Sharp rhythmic *"tick, tick"* pops at boundaries (`16 ms` Hann OLA cuts jump amplitude `27.2×`) | [Ch. 3 §3.5.3](03_neural-codecs-tokenizers.md#sec-3-5-3) |
| **Clip 2 · Backchannel vs. Barge-In** | Headphones: left-ear user *"uh-huh"* vs. real cut-in | Good system holds dual stream on *"uh-huh"* and yields in `150 ms` on barge-in; bad system stutters on every *"uh-huh"* | [Ch. 9](09_full-duplex-dialogue.md) |
| **Clip 3 · Coarse Vocoder Quantization** | Vowel tails and sibilants | Full `INT4` adds constant high-frequency metallic buzz (mixed precision recovers `+27.3 dB`) | [Ch. 14](14_streaming-serving-edge.md) |
| **Clip 4 · Flattened Lexical Tones** | Four consecutive `/ma/` syllables | Pitch contour collapses to a flat line, blurring four distinct Mandarin words into one robotic syllable | [Ch. 3 §3.3.4](03_neural-codecs-tokenizers.md#sec-3-3-4) |

> **Three Recurring Acronyms in Plain English**:
>
> - **FSQ (Finite Scalar Quantization)** skips learned lookup tables and rounds each feature axis directly onto a fixed tick-mark grid, preventing dead codes by design.
> - **OLA (Overlap-Add)** leaves a brief cross-fade zone at each audio chunk seam—fading the outgoing chunk down while fading the incoming chunk up—to erase hard-cut clicks.
> - **INT4 (4-bit integer quantization)** packs 16-bit floating-point weights into just 16 coarse integer levels to save VRAM, though applying it blindly to sensitive vocoder layers introduces high-frequency electrical buzz.

### Step 2: Build `.venv` in 3 Minutes & Run `omni-lab doctor` + `toy 01 / 02`

Only five top-level folders matter day to day: `chapters_en/` (26 English main chapters; Chinese in `chapters/`), `exercises_en/` (standalone workbooks), `codes/` (pure-NumPy kernels and `HB-00`–`HB-07` in `codes/chapters/`, and 14 standalone audible micro-toys in `codes/toys/`), `assets/audio/v2/` and `assets/readme/lab/` (Audio Pack v2 and 14 browser labs), plus `scripts/` (`omni_lab.py` and the local preview server).

For zero-GPU learning, micro-toys, and all 338 pure-NumPy exercises, `pip install -e .` installs only the lightweight core dependency (`numpy>=1.26` from `pyproject.toml`). Add root `requirements.txt` (`numpy`, `matplotlib`, `Markdown`, `pypdf`, `pillow`, `fonttools`) only when regenerating figures, building the static site, or exporting PDFs—no PyTorch and no GPU drivers are needed. From the repository root, check that Python is `3.10+` (`3.12+` recommended) and run the commands below (on Windows PowerShell, use `py -3.12 -m venv .venv` and `.\.venv\Scripts\python.exe`):

```bash
python3 -m venv .venv && .venv/bin/python -m pip install --upgrade pip && .venv/bin/python -m pip install -e .
# Optional full zero-GPU publishing stack (figures, static site, PDF):
# .venv/bin/python -m pip install -r requirements.txt
.venv/bin/python scripts/omni_lab.py doctor
.venv/bin/python scripts/omni_lab.py toy 01
.venv/bin/python scripts/omni_lab.py toy 02
```

In seconds, those three `omni_lab.py` commands verify your setup and turn abstract signal-processing bugs into audible A/B clips:

| Command | Input & Role | Measured Output You Will See & Hear |
|---|---|---|
| `omni_lab.py doctor` | 10-second check of Python, NumPy, audio playback, 18 masters, Audio Pack v2, and 14 micro-toys | Every line prints `[PASS]`, confirming `hero_v2` and `14/14` micro-toys ready in under `0.5 s` |
| `omni_lab.py toy 01` | Demonstrates **undersampling aliasing** and **STFT window smearing** on the 3.20 s cafe Hero Clip | Naive `4×` decimation plunges to **`-1.6 dB`** SNR (folded metallic artifacts); under matched sparse truncation, `32 ms` hits the sweet spot at **`+12.5 dB`**, `4 ms` drops to **`+7.0 dB`** (frequency blur), and `128 ms` drops to **`+10.2 dB`** (transient smearing raises gap leakage by `28%`); an unpruned `25 ms` WOLA window reconstructs cleanly at **`+101.6 dB`** |
| `omni_lab.py toy 02` | Demonstrates **single-stage RVQ grit** and **hard-cut clicks vs. 50% WOLA** on the same 3.20 s Hero Clip | `RVQ Q=1` scores just **`4.6 dB`** (harsh metallic noise); `Q=4` climbs to **`9.8 dB`** (clear speech); `160 ms` hard chunks average a **`0.1038`** seam jump (audible clicks), while `50%` overlap `sqrt(Hann)` WOLA cuts seam jumps **`4.4×`** to **`0.0234`** (SNR **`+9.7 dB`**) |

Every micro-toy exports matched `-18 dBFS` shared-gain `.wav` clips—never individually peak-normalized—so your ears compare distortion honestly. Save the outputs to fixed folders, or pass `--in your_voice.wav` with a 3-second recording of your own voice to hear it break in real time:

```bash
.venv/bin/python scripts/omni_lab.py toy 01 --out /tmp/toy01
.venv/bin/python scripts/omni_lab.py toy 02 --out /tmp/toy02 --in your_voice.wav
```

Put on headphones and listen through `/tmp/toy01` and `/tmp/toy02` for four unmistakable signatures. In `toy 01`, naive `4×` decimation bends sharp high-frequency sibilants into bizarre low-frequency metallic chirps, while the `128 ms` window blurs crisp consonants into an underwater echo. In `toy 02`, `RVQ Q=1` coats the voice in harsh tinny grit, and `160 ms` hard chunking injects a steady *"tick, tick"* click at every seam. Those four artifacts map directly to Chapters 0, 2, 3, and 14. If any setup command fails, check this quick table:

| Common Symptom | Likely Cause | One-Step Fix |
|---|---|---|
| `python3: command not found` | Python 3.10+ (3.12+ recommended) missing, or Windows uses a different command name | Verify `python --version >= 3.10` (`3.12+` recommended) or run `py -3.12` |
| `No module named 'codes'` | Executed outside the repository root, or `-m` was omitted | `cd` back to the folder containing `requirements.txt` and keep `-m` |
| Slow or timed-out `pip install` | Temporary PyPI index congestion | Retry or append a mirror such as `-i https://pypi.tuna.tsinghua.edu.cn/simple` |
| Cannot import installed `numpy` | Shell invoked the global system `python` | Explicitly call `.venv/bin/python` (`.\.venv\Scripts\python.exe` on Windows) |

### Two Back-of-the-Envelope Ledgers: Why Speech Isn't Just Text

Before opening a single equation, anchor two numbers in your head. Together they explain why we can neither feed raw waveforms into a standard Transformer nor solve spoken AI with a perfect speech recognizer.

**Ledger 1: The `6,000×` length cliff for one minute of speech.** One minute of casual conversation yields roughly `240` text tokens (`4 tok/s`). Look at how sequence length $N$ and quadratic $O(N^2)$ self-attention cost explode across five acoustic representations of that exact same 60-second mono recording:

| Representation of 60 s Spoken Audio | Frame Rate / Bitrate | 60 s Units $N$ | Length vs. Text | Attention $N^2$ Cost |
|---|---|---:|---:|---:|
| **24 kHz 16-bit raw waveform** (16 kHz is `256 kbps`) | `384 kbps` (`24,000` samples/s) | `1,440,000` | `6,000.0×` | `36,000,000×` |
| **100 Hz Log-Mel spectrogram** (`10 ms` hop) | `100` frames/s | `6,000` | `25.0×` | `625×` |
| **50 Hz SSL encoder features** (Whisper / HuBERT tier) | `50` frames/s | `3,000` | `12.5×` | `156.25×` |
| **12.5 Hz neural codec steps** (Mimi; 8 flattened streams give `6,000`) | `12.5` steps/s (`1.1–1.65 kbps`) | `750` | `3.125×` | `9.77×` |
| **Spoken text transcript baseline** | `~48–60 bps` (`4 tok/s`) | `240` | `1.0×` | `1.0×` |

Feeding raw waveforms into full self-attention blows up compute by tens of millions of times. Compressing time down toward `50 Hz` and `12.5 Hz` is the entire motivation behind [Chapters 2–3](02_acoustic-frontends-ssl.md).

**Ledger 2: Even with `0%` transcription error, text alone caps sarcasm accuracy at `75%`.** Suppose speakers utter literal praise and literal complaints equally often, and use an ironic tone `25%` of the time to flip the meaning. Even an error-free ASR collapses four distinct real situations into two identical transcripts:

| Literal Wording & Spoken Tone | Probability | `0%` WER Transcript | True Intent | Best Text-Only Guess |
|---|---:|---|---|---|
| Complaint + sincere tone | `37.5%` | `"That's awful"` | Truly upset | Guess literal upset (right) |
| Complaint + playful irony | `12.5%` | `"That's awful"` | Playful praise | Tone is gone; guess upset (always wrong) |
| Praise + sincere tone | `37.5%` | `"That's wonderful"` | Truly pleased | Guess literal pleased (right) |
| Praise + sarcastic sigh | `12.5%` | `"That's wonderful"` | Sarcastic complaint | Tone is gone; guess pleased (always wrong) |

No matter how huge the downstream LLM is, identical text forces it to bet on the majority literal meaning. It misses every single sarcastic utterance, locking accuracy at `37.5% + 37.5% = 75%`. In information-theoretic terms, stripping prosody at the ASR bottleneck destroys **`81.13%`** of the intent information forever (we hear the real clips and prove the exact Shannon bound in [Chapter 1 §1.4.3](01_problem-definition.md#sec-1-4-3)).

---

<a name="sec-2"></a>

## 2. Your First Pure-NumPy Lab: Vowels, Mel Spectrograms, RVQ & Latency

Now that your ears have heard aliasing and quantization grit in `toy 01 / 02`, spend ten minutes running the repository's first full end-to-end pure-NumPy mini-pipeline. One compact script links **four-vowel waveform synthesis → 100 Hz Log-Mel features → temporal pooling → 8-stage RVQ compression → end-to-end TTFA latency budgeting**.

Five acoustic terms appear below, each with a plain-English meaning. Uncompressed raw digital pressure samples are called **PCM**. Vocal-fold vibration sets the pitch, or **fundamental frequency** $f_0$, while your vocal tract amplifies resonant frequency peaks called **formants** ($F_1, F_2, F_3$) that distinguish `/a/`, `/i/`, `/u/`, and `/e/`. The **STFT** (short-time Fourier transform) slices audio into short segments of duration **window length**, advancing by **hop stride** each step. A **Log-Mel** spectrogram merges frequency bins on a logarithmic perceptual scale (fine at low pitch, coarse at high pitch). Finally, **RVQ** stacks quantizers so Stage 1 grabs the rough shape and each extra stage fits only what earlier stages missed.

![Figure 165: 15-minute quickstart lab signal flow from vowel waveform through Log-Mel, downsampling, and RVQ compression to full-duplex TTFA comparison](../figures_en/fig165_concept_quickstart_lab_pipeline.png)

Figure 165 traces all five stages in one view. A `40,960`-sample waveform (`2.56 s @ 16 kHz`) becomes a `40 × 254` `100 Hz` Log-Mel spectrogram—kept as a fixed reference yardstick `ref`—pools `2×` down to `127` frames at `50 Hz`, quantizes through `Q = 1..8` RVQ stages, and compares `320 ms` native full-duplex latency against the `1,150 ms` serial cascade.

### Two Quick Formulas Before You Press Run

First, compute **discrete bitrate and nominal frame step**. At `16 kHz`, a `400`-sample (`25 ms`) window and `160`-sample (`10 ms`) hop yield `100 Hz` Mel frames; `2×` pooling gives a `50 Hz` token rate. With $V_q = 8$ codebook entries per stage ($\log_2 8 = 3\ \mathrm{bits}$ each):

$$
R = f_r \cdot Q \cdot \log_2 V_q = 50 \times Q \times 3 = 150\,Q\ \mathrm{bps}, \qquad
L_{\mathrm{buf}} = \frac{1}{f_r}.
$$

Here $R$ is total bitrate (`bps`), $f_r$ is token frame rate (`50 Hz` by default), $Q$ is RVQ depth (`1..8`), $V_q$ is per-stage codebook size (`8`), and $L_{\mathrm{buf}}$ is the nominal step between consecutive token frames (`20 ms`). Plugging $Q = 1, 2, 4, 8$ gives **`0.15`, `0.30`, `0.60`, and `1.20 kbps`**—over `200×` smaller than `256 kbps` raw PCM.

Try a quick **10-second industrial division check**. The `12.5 Hz` streaming codec in Section 1 (such as 8-stage Mimi with `2,048` entries, or `11 bits` per stage) runs at $12.5\ \mathrm{Hz} \times 8 \times 11\ \mathrm{bits} = \mathbf{1{,}100\ \mathrm{bps}}$ (`1.1 kbps`). Dividing standard `16 kHz × 16-bit = 256,000 bps` raw PCM by `1,100 bps` gives a compression ratio of $256{,}000 / 1{,}100 \approx \mathbf{233\times}$ (and **`349×`** relative to `24 kHz × 16-bit = 384,000 bps`). That two-hundred-fold compression is what makes raw speech affordable inside a language model.

It also pays to lock down the **unpadded valid frame count** $1 + \lfloor (N - N_{\mathrm{win}}) / H \rfloor$. Picture a tiny 10-sample ruler ($N=10$, window width $4$, hop $2$). Frame 1 occupies the first `4` slots, leaving `6` slots to slide right `6 / 2 = 3` more times for `4` frames total:

```text
Sample index:  0  1  2  3  4  5  6  7  8  9
Frame 1:     [0..3]
Frame 2:           [2..5]
Frame 3:                 [4..7]
Frame 4:                       [6..9]   -> 1 + (10 - 4) / 2 = 4 frames
```

Apply that exact count to `40,960` samples (`400`-sample window, `160`-sample hop) and you get `254` Mel frames. Pooling `2×` yields `127` frames with a `400 + 160 = 560`-sample (`35 ms`) first group; pooling `8×` needs `400 + 7 × 160 = 1,520` samples (`95 ms`) to emit its very first frame.

Second, check the **cascade-to-full-duplex latency ratio**:

$$
\frac{L_{\mathrm{cascade}}}{L_{\mathrm{duplex}}} = \frac{300 + 200 + 350 + 220 + 80}{80 + 100 + 60 + 80} = \frac{1150}{320} \approx 3.59\times.
$$

Here $L_{\mathrm{cascade}}$ sums five serial waits (VAD/EOT `300`, ASR `200`, LLM first token `350`, TTS first packet `220`, network `80 ms`), while $L_{\mathrm{duplex}}$ sums four concurrent causal stages (encoding `80`, dual-stream backbone `100`, causal vocoding `60`, network `80 ms`). The cascade's silence wait alone (`300 ms`) nearly equals the entire full-duplex round trip (`320 ms`).

### Run Both Commands & Sweep Four Knobs Yourself

Run these two commands from the repository root. The first exports `first_vowel.wav` and prints `Q = 1, 2, 4, 8` bitrates and Mel SNRs; the second reproduces the lighter `25 Hz / Q = 1..4` configuration from Overview Figure 0:

```bash
.venv/bin/python -m codes.chapters.ch00.first_omni_lab --save-wav
.venv/bin/python scripts/omni_lab.py run quickstart --lang en
```

The complete source lives in [`codes/chapters/ch00/first_omni_lab.py`](../codes/chapters/ch00/first_omni_lab.py). You can copy and run the 14 lines below directly from the repository root to reproduce every metric:

```python
from pathlib import Path
from codes.chapters.ch00.first_omni_lab import run_first_omni_lab

# 1. Run four-vowel synthesis -> 100 Hz Log-Mel -> 50 Hz pooling -> Q=1..8 RVQ -> TTFA budget
res = run_first_omni_lab(
    fs=16000, dur=2.56, n_fft=400, hop=160, pool=2,
    bits=3, q_max=8, vad_eot=300.0,
    save_wav_path=Path("first_vowel.wav"), quiet=True,
)
# 2. Print token rate, Q=1/2/4/8 bitrates and Mel SNR, plus the 3.59x full-duplex speedup
print(f"Token rate: {res['token_rate_hz']:.1f} Hz ({res['token_frames']} frames, first group {res['first_group_ms']:.1f} ms)")
for st in res["stages"]:
    if st["q"] in (1, 2, 4, 8):
        print(f"Q={st['q']}: {st['bitrate_kbps']:.2f} kbps | Mel SNR={st['mel_snr_db']:.2f} dB")
print(f"TTFA speedup: {res['speedup_x']:.2f}x ({res['cascaded_ms']:.0f} ms vs {res['duplex_ms']:.0f} ms)")
```

With default settings, three patterns jump off the screen. Pooling to `50 Hz / 127` frames (`35.0 ms` first group) shrinks the global self-attention matrix to `1/4` of its `100 Hz` size. RVQ gains taper off stage by stage—`6.86 dB` at `Q=1`, `8.99 dB` at `Q=2` (`+2.13 dB`), `12.22 dB` at `Q=4`, and `15.19 dB` at `Q=8`—while the nominal frame step stays locked at `20.0 ms`. Finally, full-duplex beats the cascade by exactly `3.59×`. Lower your volume and play `first_vowel.wav` to hear the formant glide across `/a/ → /i/ → /u/ → /e/` (to hear how RVQ depth changes vocal clarity directly, use Lab 1 above or replay `toy 02`).

Now append each of the four flags below to `.venv/bin/python -m codes.chapters.ch00.first_omni_lab` and watch four core system trade-offs happen live:

| Mini-Lab | CLI Flag | Observed Shift | Underlying Trade-Off & Home Chapter |
|---|---|---|---|
| **Lab A · Single Codebook** | `--q-max 1` | Bitrate drops `8×` (`1.20 → 0.15 kbps`), SNR plunges `-8.33 dB` (`15.19 → 6.86 dB`), step stays `20 ms` | One stage saves maximal bits but strips timbre and pitch contour ([Ch. 3 §3.2](03_neural-codecs-tokenizers.md#sec-3-2)) |
| **Lab B · Squeeze to 12.5 Hz** | `--pool 8` | Frames drop `127 → 31`, bitrate drops `4×` (`0.30 kbps`), SNR dips `-2.13 dB` (`13.06 dB`), first group stretches to `95 ms` (`80 ms` step) | Ultra-low frame rates free backbone compute at the cost of longer frame accumulation ([Ch. 6 §6.1](06_multistream-omni-architectures.md#sec-6-1)) |
| **Lab C · Drop 1 Bit/Stage** | `--bits 2` | Codebook size halves ($V_q = 8 \to 4$), `Q=8` SNR falls `-2.98 dB` (`12.21 dB`), `Q=1` drops to `3.71 dB` | Removing one bit halves centroid density and sharpens coarse quantization grit ([Ch. 3 §3.1](03_neural-codecs-tokenizers.md#sec-3-1)) |
| **Lab D · Conservative Hangover** | `--vad-eot 700` | Cascade TTFA swells to `1,550 ms`, full-duplex stays `320 ms`, speedup widens to `4.84×` | Longer silence hangovers prevent premature cutoffs yet stall conversation, forcing semantic EOT ([Ch. 9 §9.2](09_full-duplex-dialogue.md#sec-9-2)) |

---

<a name="sec-3"></a>

## 3. Workbench Verification & Choosing Your Starting Gate

To scrub every bundled WAV file smoothly and run all 17 interactive browser tools (6 integrated labs + 11 chapter micro-simulators) locally, launch the HTTP `206` preview server from the repository root and visit `http://127.0.0.1:8877/site_en/index.html`:

```bash
.venv/bin/python scripts/serve_site.py
```

Before moving into Chapter 0, run these four checks to confirm a clean workbench (see [Overview Section 3](00_overview.md#sec-3) for study tracks and [`HB-05`](../codes/chapters/ch00/research_en/05_exercises_audio_and_labs.md#sec-2) for the complete exercise and audio index):

```bash
.venv/bin/python scripts/omni_lab.py doctor
.venv/bin/python scripts/omni_lab.py toy 01
.venv/bin/python scripts/omni_lab.py toy 02
.venv/bin/python -m codes.chapters.ch00.chapter00_exercises --lang en
```

Confirm four green lights before turning the page:

- `omni_lab.py doctor` reports `[PASS]` across the board, and you have heard the 3.20-second cafe Hero Clip alongside its `+5 dB` noise mix.
- `toy 01` and `toy 02` exported matched-gain WAV clips, and your ears can tell apart aliasing foldback, `128 ms` window smearing, `RVQ Q=1` metallic grit, and `160 ms` chunk clicks.
- `first_omni_lab` and all four flag sweeps ran cleanly, you heard `first_vowel.wav`, and the link among frame rate, codebook depth, and latency is concrete.
- `chapter00_exercises` exited with status `0`, verifying your zero-GPU NumPy environment.

Through `toy 01`, `toy 02`, and `first_omni_lab`, your ears have already met high-frequency foldback, transient smearing, and coarse quantization grit firsthand. [Chapter 0](00_math-foundations.md) turns those exact listening observations into a compact mathematical toolkit—using tiny integer checks to lock down sampling, quantization, STFT, causal convolutions, attention, and RoPE. Finish just the first half (Gate 1A, zero complex numbers and zero backprop), and you are ready to step straight into the field map of [Chapter 1](01_problem-definition.md).

---

> Previous: [Overview & Course Syllabus](00_overview.md) | Next: [Chapter 0: Just-in-Time Signal, Information & Sequence Attention Foundations](00_math-foundations.md)
