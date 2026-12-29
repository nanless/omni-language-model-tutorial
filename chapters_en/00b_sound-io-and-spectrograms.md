# Sound Physics, Audio I/O Conventions, Spectrogram Reading, and Six Common Failure Checks

🌐 [简体中文](../chapters/00b_sound-io-and-spectrograms.md) ｜ **English**

> **Reading Pace**: 25 min close reading · 10 min listening (`12` real-source clips) · 10 min interactive check
>
> **Zero-Complex-Math Promise & Skip-to-Delta**: This chapter uses zero complex exponentials and zero Fourier integrals. Every concept rests on physical intuition, clean Python array habits, and visual spectrogram cues, with formal derivations waiting on demand in `Vol.1 Ch02`. If you already handle routine audio I/O and spectrogram inspection, jump straight to Section 4's twelve real-source listening contrasts and Section 6's six-point failure checklist.

Half of the bugs that ruin speech-AI prototypes never happen inside the neural network at all. They happen in the ten lines of code that read a `.wav` or `.ogg` file off disk, reshape its channel axis, resample its clock, or scale its amplitude. Feeding `48 kHz` audio into a `16 kHz` model turns speech into slow-motion distortion; handing an `(N, C)` array to a `(C, N)` loader silently scrambles stereo channels; leaving `int16` unscaled blows activations into `NaN`.

This chapter builds three habits you can use immediately: first, understand sampling rate, bit depth, `dBFS`, `SNR`, and `(N, C)` vs. `(C, N)` arrays without confusion; second, train your ears on twelve gain-matched real-source contrasts; third, recognize four visual fingerprints on any speech spectrogram and keep a one-page six-point checklist beside your editor.

---

<a name="sec-1"></a>

## 1. Sampling Rate, Bit Depth, and Hard Clipping

Sound begins as rapid air-pressure fluctuations moving a microphone diaphragm. A microphone turns that continuous pressure wave into voltage, and an Analog-to-Digital Converter (`ADC`) freezes it into numbers along two axes: **time** (how many snapshots per second we record, the **sampling rate** $f_s$) and **amplitude** (how many discrete vertical levels represent each height, the **bit depth** $B_{\mathrm{bit}}$).

### Sampling Rate and the Nyquist Limit

The sampling rate $f_s$ (in hertz, `Hz`) sets the highest sound frequency a recording can capture cleanly. Just as filming a fast-spinning ceiling fan at too low a frame rate makes the blades appear to spin backward, sampling high-frequency sound too sparsely folds that energy into false low-pitched metallic tones called **aliasing**. The Nyquist ceiling $f_{\mathrm{Nyq}}$ and maximum safe input frequency $f_{\max}$ obey one simple rule:

$$
f_{\mathrm{Nyq}} = \frac{f_s}{2}, \qquad f_{\max} < f_{\mathrm{Nyq}}. \tag{0b-1}
$$

Here, $f_s$ is the sampling rate (`Hz`), $f_{\mathrm{Nyq}}$ is the highest frequency representable without ambiguity (`Hz`), and $f_{\max}$ is the highest frequency remaining in the audio after anti-aliasing low-pass filtering. Four standard sampling rates cover almost every speech and audio system. Telephony at `8 kHz` caps at `4 kHz` (words stay intelligible, yet crisp `/s/` sounds feel dull), while `16 kHz` is the workhorse standard for speech recognition (`8 kHz` ceiling preserves crisp sibilants). Higher rates of `24 kHz` power modern neural codecs and speech synthesis, and `48 kHz` carries live real-time calls, music, and studio ambience (`Vol.1 Ch02` covers resampling and hardware clock drift in depth).

![Figure 1: Sampling rate, Nyquist ceiling, and high-frequency aliasing foldback](../figures_en/fig01_ch00_sampling_aliasing.png)

Always downsample using a proper anti-aliasing resampler (`scipy.signal.resample_poly`, `soxr`, or `torchaudio.functional.resample`), never plain Python slicing like `x[::3]`. Remember also that upsampling `8 kHz` telephone speech to `16 kHz` never restores missing high frequencies—it only leaves an empty black void above `4 kHz`.

### Bit Depth, Quantization Noise, and Hard Clipping

While sampling rate governs horizontal time resolution, **bit depth** $B_{\mathrm{bit}}$ governs vertical amplitude resolution. Standard `16-bit` signed integers (`int16`) divide voltage into $2^{16} = 65{,}536$ steps from `-32,768` to `+32,767`; dividing by `32768.0` maps them into `[-1.0, +1.0]` floats for neural models. Each extra bit lowers ideal uniform quantization noise by about `6.02 dB`:

$$
\mathrm{SQNR}_{\max} \approx 6.02\,B_{\mathrm{bit}} + 1.76\ \mathrm{dB}. \tag{0b-2}
$$

Here, $\mathrm{SQNR}_{\max}$ is the theoretical full-scale signal-to-quantization-noise ceiling (`dB`), and $B_{\mathrm{bit}}$ is the bit depth per sample (`16` bits gives `~98.1 dB`, whereas `6` bits plunges to `~37.9 dB` with obvious grainy hiss). Even at `16-bit` precision, human speech still clips easily because sudden plosives like `/p/`, `/t/`, and `/k/` spike `9–15 dB` above average sentence loudness (high **crest factor**). Pushing recording gain too high slices those peaks flat against `+1.0` or `-1.0`, creating harsh crackling **hard clipping**.

![Quantization step noise and hard-clipping flat tops](../figures_en/svg/svg_ch00_quant_clipping.svg)

As shown above, too few bits add grainy sandpaper hiss during quiet tails, while excessive gain flattens wave peaks and sprays harsh noise across the spectrum. Leaving generous headroom during recording prevents both defects.

---

<a name="sec-2"></a>

## 2. Audio I/O Conventions and the Shape Trap

Major Python audio libraries disagree on three basics: **axis order** (`(N, C)` vs. `(C, N)`), **numeric scaling** (`int16` vs. `[-1.0, 1.0]` float), and **silent resampling**. Mixing two libraries without explicit checks is the fastest way to break a pipeline without raising a single Python exception.

| Python Library / Function | Default Returned Shape | Default Dtype and Range | Silent Pitfall to Catch | Recommended Normalization Rule |
|---|---|---|---|---|
| `wave` (Python stdlib) + NumPy | Interleaved `1D` bytes -> `(N, C)` | `int16` (`-32768..32767`) | Forgetting `.reshape(-1, ch)` scrambles stereo timing | Cast to `float32`, divide by `32768.0`, then average channels |
| `scipy.io.wavfile.read` | `(N,)` mono, `(N, C)` multi-channel | Native dtype (often `int16`) | Summing two `int16` channels before casting overflows | Cast to `float32` in `[-1, 1]` before mixing |
| `soundfile.read` | `(N,)` or `(N, C)` (`always_2d=True`) | `float64` in `[-1.0, 1.0]` | Does not resample `48 kHz` files automatically | Request `dtype="float32"` and assert expected `sr` |
| `torchaudio.load` | Always `(C, N)` (channels first!) | `float32` in `[-1.0, 1.0]` | Transposed relative to `soundfile`; easy silent swap | Annotate axis order and transpose explicitly via `.T` |

Watch out for one classic stereo bug: calling `.reshape(2, 48000)` on a `(48000, 2)` interleaved array does **not** separate left and right channels—it jams alternating left-right samples at `2x` speed into each half with zero Python error! Always use `.T` (or `.swapaxes(0, 1)`).

In zero-GPU learning, Python's built-in `wave` module plus `numpy` builds a clean defensive loader that checks bit width, prevents `int16` overflow, downmixes safely, and prints peak, loudness, and clipping rate:

```python
import wave
import numpy as np

def load_wav_checked(path: str) -> tuple[np.ndarray, int]:
    with wave.open(path, "rb") as wf:
        sr, ch, sw = wf.getframerate(), wf.getnchannels(), wf.getsampwidth()
        raw = wf.readframes(wf.getnframes())
    if sw != 2:
        raise ValueError(f"Expected 16-bit PCM (sampwidth=2), got sampwidth={sw}")
    x = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
    if ch > 1:
        x = x.reshape(-1, ch).mean(axis=1)  # Cast to float32 before averaging channels
    peak = float(np.max(np.abs(x))) if x.size else 0.0
    rms = float(np.sqrt(np.mean(x ** 2))) if x.size else 0.0
    dbfs = 20.0 * np.log10(max(rms, 1e-12))
    clip_pct = 100.0 * float(np.mean(np.abs(x) >= 0.999)) if x.size else 0.0
    print(f"sr={sr}Hz, dur={len(x)/sr:.2f}s, ch={ch}->1, peak={peak:.3f}, RMS={dbfs:.1f} dBFS, clip={clip_pct:.2f}%")
    return x, sr
```

Printing that one-line health summary at the entry of every preprocessing script catches over half of mysterious accuracy drops immediately. Note also that if left and right stereo channels are inverted in phase, naive averaging cancels the voice out—whenever downmixing drops energy by more than `6 dB`, keep a single clean channel instead of boosting volume.

![Figure 140: Cross-library audio and feature tensor axis bridge](../figures_en/fig140_concept_tensor_axis_bridge.png)

Two more invisible defects sneak into raw recordings: **DC offset** (the whole waveform sits slightly above or below `0.0`, burning a bright `0 Hz` line and causing edit clicks—fix it with `x = x - np.mean(x)`) and **long leading/trailing silence** (wasting sequence budget and triggering silence hallucinations). Check stereo correlation, DC offset, and silence percentage with this quick 12-line helper:

```python
def extra_io_health(x_stereo_or_mono: np.ndarray, sr: int) -> None:
    if x_stereo_or_mono.ndim == 2 and x_stereo_or_mono.shape[1] == 2:
        l_ch, r_ch = x_stereo_or_mono[:, 0], x_stereo_or_mono[:, 1]
        corr = float(np.corrcoef(l_ch, r_ch)[0, 1]) if np.std(l_ch) > 1e-8 and np.std(r_ch) > 1e-8 else 0.0
        print(f"stereo corr={corr:+.2f} (check phase inversion if below -0.5)")
        x = 0.5 * (l_ch + r_ch)
    else:
        x = x_stereo_or_mono.reshape(-1)
    dc = float(np.mean(x))
    frame_len = max(1, int(0.02 * sr))
    n_fr = len(x) // frame_len
    fr_rms = np.sqrt(np.mean(x[: n_fr * frame_len].reshape(n_fr, frame_len) ** 2, axis=1))
    sil_pct = 100.0 * float(np.mean(fr_rms < 10.0 ** (-45.0 / 20.0)))
    print(f"dc_offset={dc:+.4f}, silence(<-45 dBFS)={sil_pct:.1f}%")
```

Whenever `abs(dc_offset) > 0.01`, subtract the mean first; whenever `stereo corr < -0.5`, pick one channel rather than summing; whenever silence exceeds `40%`, trim long dead margins before feeding downstream models.

---

<a name="sec-3"></a>

## 3. `dBFS` and `SNR` Loudness Intuition: Why Audio Comparisons Need Shared Gain

The health check above printed `RMS = -18.0 dBFS`. Beginners often wonder why digital loudness is negative—and whether `-12 dBFS` is louder or quieter than `-24 dBFS`.

**`dBFS` (decibels relative to full scale)** sets the maximum unclipped digital amplitude (`1.0` in normalized float) to `0 dBFS`. Because every safe sample stays below `1.0`, its logarithm is negative: numbers closer to `0` are louder, and more negative numbers are quieter. Root-mean-square amplitude $x_{\mathrm{rms}}$ and effective loudness $L_{\mathrm{dBFS}}$ are:

$$
x_{\mathrm{rms}} = \sqrt{\frac{1}{N}\sum_{n=0}^{N-1} x[n]^2}, \qquad
L_{\mathrm{dBFS}} = 20 \log_{10}\!\bigl(\max(x_{\mathrm{rms}}, 10^{-12})\bigr). \tag{0b-3}
$$

Here, $x[n]$ is the $n$-th normalized sample in `[-1, +1]`, $N$ is the total sample count, $x_{\mathrm{rms}}$ is root-mean-square amplitude, and $L_{\mathrm{dBFS}}$ is effective digital loudness (`dBFS`). Three anchor points cover daily work: **`-18 dBFS`** is the comfortable speech working target (loud and clear with `18 dB` headroom for sudden plosives); dropping **`6 dB`** halves linear amplitude; and levels below **`-45 dBFS`** generally represent background room silence.

Our second loudness scale is **Signal-to-Noise Ratio (`SNR`)**, measuring how many times stronger the desired clean speech $s[n]$ is than background noise or reconstruction error $v[n]$:

$$
\mathrm{SNR}_{\mathrm{dB}} = 10 \log_{10}\!\left(\frac{\sum_{n=0}^{N-1} s[n]^2}{\sum_{n=0}^{N-1} v[n]^2}\right). \tag{0b-4}
$$

Here, $s[n]$ is the clean target signal, $v[n]$ is the noise or distortion error ($\hat{s}[n] - s[n]$), and $\mathrm{SNR}_{\mathrm{dB}}$ is expressed in decibels (`dB`). Notice the factor of `10` on squared power versus `20` on amplitude. Map five everyday values straight to your ears:

| SNR Tier | Speech-to-Noise Power Ratio | Real-World Feel | Impact on Speech Models |
|---|---:|---|---|
| **`+20 dB` and above** | `100x` speech power | Quiet indoor close microphone | Almost zero noise degradation |
| **`+10 dB`** | `10x` speech power | Light cafe or air-conditioner hum (`00a` `+10 dB` mix) | Fully intelligible; subtle breathiness masked |
| **`+5 dB`** | `3.16x` speech power | Busy restaurant or subway (`00a` `+5 dB` mix) | Crisp high consonants fade; error rates rise clearly |
| **`0 dB`** | `1 : 1` equal power | Competing talkers or wind noise | Recognition degrades heavily without front-end enhancement |
| **`< 0 dB`** (negative) | Noise exceeds speech | Severe aliasing (`toy 01` `-1.6 dB`) or heavy masking | Noticeable artifacts, dropped words, or total failure |

> **Fair Comparison Rule — Shared Group Export Gain**: When comparing clean vs. degraded audio or Model A vs. Model B, compute one single scaling gain from the reference clip (targeting roughly `-18 dBFS` while capping peaks safely) and apply that exact multiplier to every clip in the group. Peak-normalizing each file separately makes noisy or clipped versions sound artificially louder and misleads human listeners.

---

<a name="sec-4"></a>

## 4. Twelve Real-Source Listening Contrasts

Theory only sticks once your ears recognize every artifact in two seconds. Our repository bundles **twelve gain-matched real-source contrasts (`rb_t0_01` through `rb_t0_12`, shared export gain `0.955112`)** under `assets/audio/real_bench/part1/`, derived from verified Public Domain LibriVox recordings and a CC BY 3.0 Mandarin four-tone clip.

Try a ten-minute blind drill: **hide the right column first**, lower your volume, play `rb_t0_01` through `rb_t0_12` in order, and jot down which clips sound muffled, harsh, gritty, blurry, or tonal—then compare your notes against the verified table below.

| Clip ID and Audio Link | Duration | Exact Acoustic Condition | Listening Cue |
|---|---:|---|---|
| [`rb_t0_01.ogg`](../assets/audio/real_bench/part1/rb_t0_01.ogg) | `3.77 s` | **Baseline `16 kHz` clean Mandarin female speech** (LibriVox, Public Domain) | Clean anchor: crisp sibilants, natural breath, and clear tone movement |
| [`rb_t0_02.ogg`](../assets/audio/real_bench/part1/rb_t0_02.ogg) | `3.77 s` | **`8 kHz` anti-aliased bandlimited speech** (telephone bandwidth) | Clean roll-off above `4 kHz`: warm/dull like a landline, zero metallic chirps |
| [`rb_t0_03.ogg`](../assets/audio/real_bench/part1/rb_t0_03.ogg) | `3.77 s` | **Naive `4x` decimation aliasing** (no anti-aliasing filter) | Compare with `rb_t0_02`: adds harsh, foreign metallic chirps folded downward |
| [`rb_t0_04.ogg`](../assets/audio/real_bench/part1/rb_t0_04.ogg) | `3.77 s` | **`6-bit` uniform quantization noise** (`64` amplitude steps) | Audible sandpaper hiss riding underneath quiet syllables and tails |
| [`rb_t0_05.ogg`](../assets/audio/real_bench/part1/rb_t0_05.ogg) | `3.77 s` | **`8 ms` narrow-window reconstruction** | Crisp consonant attacks, slightly rough vowels (sharp time, coarse pitch) |
| [`rb_t0_06.ogg`](../assets/audio/real_bench/part1/rb_t0_06.ogg) | `3.77 s` | **`64 ms` wide-window reconstruction** | Smooth harmonics, softened fast consonants with faint pre-echo smear |
| [`rb_t0_07.ogg`](../assets/audio/real_bench/part1/rb_t0_07.ogg) | `3.77 s` | **`16`-band coarse Mel bottleneck reconstruction** | Hollow, muffled voice—`16` bands are far too coarse for clear vowel formants |
| [`rb_t0_08.ogg`](../assets/audio/real_bench/part1/rb_t0_08.ogg) | `3.77 s` | **ADC hard-clipping distortion** | Aggressive crackling rasp whenever loud vowels and plosives hit `0 dBFS` |
| [`rb_t0_09.ogg`](../assets/audio/real_bench/part1/rb_t0_09.ogg) | `5.37 s` | **Leading/trailing silence floor and speech onset boundary** | Distinct quiet room floor before onset and after release (endpointing cue) |
| [`rb_t0_10.ogg`](../assets/audio/real_bench/part1/rb_t0_10.ogg) | `4.13 s` | **Fast speaking rate English reading** (LibriVox, Public Domain) | Dense rapid syllables with brief gaps, stressing short-time resolution |
| [`rb_t0_11.ogg`](../assets/audio/real_bench/part1/rb_t0_11.ogg) | `4.59 s` | **Slow speaking rate English reading** (LibriVox, Public Domain) | Long vowel holds and generous pauses, exposing premature silence cutoffs |
| [`rb_t0_12.ogg`](../assets/audio/real_bench/part1/rb_t0_12.ogg) | `4.45 s` | **Mandarin four tones (`mā, má, mǎ, mà`) pitch contour** (CC BY 3.0) | High-level, rising, dipping, and steep falling pitch trajectories |

**Four Focused A/B Listening Drills**

1. **Clean Bandlimiting vs. Aliasing (`rb_t0_01 -> 02 -> 03`)**: `rb_t0_02` merely loses sparkle above `4 kHz`, whereas `rb_t0_03` injects harsh metallic chirps—training your ear to spot missing anti-alias filters in one second.
2. **Quantization Hiss vs. Hard Clipping (`rb_t0_01 -> 04 -> 08`)**: Quantization hiss (`rb_t0_04`) stands out during **quiet** tails, whereas hard clipping (`rb_t0_08`) explodes during **loud** peaks.
3. **Window Width and Mel Bands (`rb_t0_05 -> 06 -> 07`)**: Toggle between `8 ms` (`05`) and `64 ms` (`06`) to feel the time-frequency seesaw directly, then hear why `16` Mel bands (`07`) sound hollow compared with `80–128` bands.
4. **Speaking Pace and Lexical Tone (`rb_t0_09 -> 10 -> 11 -> 12`)**: Compare rapid speech (`10`) against slow pausing speech (`11`) to feel why fixed-millisecond silence thresholds fail across speakers.

---

<a name="sec-5"></a>

## 5. Spectrogram Reading and Four Visual Fingerprints

A raw waveform plot only tells you *when* someone spoke and *how loud* they were. A **spectrogram** unfolds that `1D` wave into a `2D` heat map: **time runs left to right**, **frequency runs bottom to top**, and **brightness shows energy strength**.

You need zero complex integrals to understand why speech systems default to a **`25 ms` window** and **`10 ms` hop** (`400` and `160` samples at `16 kHz`). Human vocal folds vibrate roughly `85–300` times per second (`3.3–11.8 ms` per cycle): a `25 ms` window captures `2–7` full cycles (clear pitch lines) without blurring syllables, while a `10 ms` hop (`100` frames/second) catches rapid `/p, t, k/` bursts smoothly. Shorter windows blur pitch; wider windows smear sudden attacks.

![Figure 2: Time-frequency window trade-off and Log-Mel spectrogram view](../figures_en/fig02_ch00_stft_cola_mel.png)

Learn four visual fingerprints and you can read almost any speech spectrogram in ten seconds:

1. **Fingerprint 1 — Stacked horizontal stripes and bright thick bands (vowels, pitch, and tone)**: Voiced vowels create evenly spaced parallel horizontal lines (bottom line is $f_0$, harmonics sit above it), brightened along two or three wandering vocal-tract formant ribbons. On `rb_t0_12.ogg`, those stripes trace flat, rising, dipping, and falling tones; if they collapse into a rigid horizontal line, pitch was over-compressed.
2. **Fingerprint 2 — Upper-frequency cloud patches at `4–8 kHz` (fricatives and sibilants)**: Sounds like `/s/`, `/sh/`, and `/f/` create random wideband noise clouds in the upper half with no horizontal stripes. If everything above `4 kHz` is pitch black, your audio was squeezed into `8 kHz` telephone bandwidth.
3. **Fingerprint 3 — Razor-thin full-height vertical lines (plosives and claps)**: Sudden bursts like `/p, t, k/` fire energy across every frequency in a few milliseconds. If those crisp needles blur sideways into soft fog, your analysis window is too wide (such as `128 ms`).
4. **Fingerprint 4 — Unnatural ruler-straight lines (four classic pipeline failures)**: Natural voices never draw rigid geometric lines. Watch for a knife-flat black ceiling at `4 kHz` (upsampled `8 kHz` audio), full-height crackling spikes during loud vowels (hard clipping), a rigid horizontal bar at `50/60 Hz` and multiples (power-line hum), or a blazing line glued to `0 Hz` (unremoved DC offset).

### Interactive Check: Sim-01 and `toy 01 --break`

Expand **Sim-01 (`tab=a`)** below to lower the sampling rate, watch high-frequency tones fold backward across the Nyquist line, and switch tabs to compare narrow versus wide windows:

<div class="sim-embed-card" data-sim-src="../assets/readme/lab/sim01_math_sampling_stft_rope.html?embed=1&tab=a&lang=en" data-sim-title="Sim-01: Sampling Aliasing and Window Trade-Off">
  <div class="sim-embed-bar">
    <div class="sim-embed-info">Interactive Micro-Simulator: Sampling Aliasing and Window Trade-Off · Sim-01<span class="sim-embed-sub">Drag frequency past f_s/2 to see aliasing foldback, then compare 4 ms vs. 32 ms vs. 128 ms windows</span></div>
    <div class="sim-embed-actions">
      <button type="button" class="sim-activate-btn" aria-expanded="false">Expand Interactive Simulator</button>
      <a href="../assets/readme/lab/sim01_math_sampling_stft_rope.html?tab=a&lang=en">Open in New Window</a>
    </div>
  </div>
  <div class="sim-embed-stage"></div>
</div>

Then trigger the exact same failures from your terminal on the 3.20-second cafe clip:

```bash
.venv/bin/python scripts/omni_lab.py toy 01 --break
```

Terminal output confirms every visual clue quantitatively: naive `4x` decimation crashes to **`-1.6 dB`** SNR; under matched sparse pruning, `32 ms` hits **`+12.5 dB`**, `4 ms` drops to **`+7.0 dB`** (`250 Hz` coarse frequency bins), and `128 ms` leaks transient energy into silent gaps (`gap RMS = 0.0164`, SNR **`+10.2 dB`**), while unpruned `25 ms` overlap reconstruction reaches **`+101.6 dB`**.

---

<a name="sec-6"></a>

## 6. One-Page Reference: Six Common Audio Failure Checks

Before retraining a model or blaming a checkpoint when audio accuracy suddenly drops, spend 30 seconds running your files through these six checks:

| Failure Mode | What You Hear | Waveform / Spectrogram Clue | 10-Second Check | Standard Fix |
|---|---|---|---|---|
| **1. Sample-rate mismatch** | Chipmunk speed-up or slow-motion deep voice | Entire spectrogram stretches vertically; duration scales | Compare file `sr` against model expectation (`16` or `24 kHz`) | Resample properly with anti-aliasing; never rewrite only the header |
| **2. Naive decimation aliasing** | Muffled highs plus harsh metallic chirps (`rb_t0_03`) | Missing highs with inverted downward diagonal stripes | Inspect code for `x[::k]` or bare subsampling | Replace with filtered polyphase resampling (`resample_poly`) |
| **3. Amplitude scaling or hard clipping** | Crackling peaks (`rb_t0_08`), `NaN` scores, or dead silence | Flat-top peaks `>= 0.999`, values `> 1.0`, or RMS `< -60 dBFS` | Check `dtype`, `max(abs(x))`, and `RMS dBFS` | Divide `int16` once by `32768.0`; target `-18 dBFS` RMS and peak `<= 0.85` |
| **4. Shape or phase trap** | Tiny `2`-frame noise burst, `2x` glitch, or hollow mono mix | Duration shrinks to milliseconds, or mono sum drops `> 6 dB` | Print `x.shape` (`(N, C)` vs. `(C, N)`) and audition each channel | Transpose explicitly with `.T`, never `.reshape()`; keep one channel if inverted |
| **5. DC offset or long silence** | Faint edit clicks, silence hallucinations, or dead-flat line | Bright `0 Hz` bottom line or multi-second flat margins (`rb_t0_09`) | Check `abs(mean(x)) > 1e-3` and low-RMS silence share | Subtract mean (`x -= x.mean()`); trim long dead margins |
| **6. Window, feature, or seam mismatch** | Blurry attacks, rhythmic *"tick, tick"* seams, or watery highs | Smeared vertical bursts, periodic seam needles, or empty Mel bins | Verify `25 ms / 10 ms` framing, Mel config (`Vol.1 Ch02`), and seam jump | Match upstream front-end settings and use `50%` overlapping cross-fade smoothing |

**Runnable 18-Line Pre-Flight Audit Script**

Keep this pure-NumPy checker handy whenever you ingest a new dataset or debug a flaky voice endpoint:

```python
import wave, numpy as np

def audit_wav_six_checks(path: str, expected_sr: int = 16000) -> dict[str, object]:
    with wave.open(path, "rb") as wf:
        sr, ch, sw = wf.getframerate(), wf.getnchannels(), wf.getsampwidth()
        raw = np.frombuffer(wf.readframes(wf.getnframes()), dtype=np.int16)
    wav_cn = raw.reshape(-1, ch).T.astype(np.float32) / 32768.0
    x = wav_cn.mean(axis=0)
    rms = float(np.sqrt(np.mean(x ** 2)))
    rms_dbfs = 20.0 * np.log10(max(rms, 1e-12))
    peak, dc = float(np.max(np.abs(x))), float(np.abs(np.mean(x)))
    clip_cnt = int(np.sum(np.abs(x) >= 0.999))
    spec = np.abs(np.fft.rfft(x * np.hanning(len(x)))) ** 2
    freqs = np.fft.rfftfreq(len(x), 1.0 / sr)
    hf_ratio = float(spec[freqs >= 4000].sum() / max(spec.sum(), 1e-12))
    max_step = float(np.max(np.abs(np.diff(x)))) if len(x) > 1 else 0.0
    return {
        "sr_ok": sr == expected_sr, "shape_cn": wav_cn.shape, "rms_dbfs": round(rms_dbfs, 2),
        "peak": round(peak, 3), "clip_cnt": clip_cnt, "dc_offset": round(dc, 5),
        "hf_above_4k_ratio": round(hf_ratio, 4), "max_sample_jump": round(max_step, 4),
    }
```

Run `audit_wav_six_checks("assets/audio/v2/hero/hero_zh_cafe_clean_3200ms.wav")` to verify every flag in milliseconds (`sr_ok=True`, `rms_dbfs=-18.38`, `peak=0.683`, `clip_cnt=0`, healthy energy above `4 kHz`). If `hf_above_4k_ratio` suddenly plunges near `0.0001`, someone fed you upsampled `8 kHz` telephone audio.

You can now read, audit, hear, and inspect raw sound cleanly. One final bridge remains in Vol.0: how do we connect continuous sound to a Large Language Model without exploding memory or stripping away spoken tone? Turn to [00c Interfacing Audio with LLMs](00c_audio-llm-interfaces-metrics.md).

---

> Previous: [00a Quickstart: Zero-GPU Setup, First Prototype, and Five Hardware VRAM Tiers](00a_quickstart.md) | Next: [00c Interfacing Audio with LLMs, Metrics, and 20-Question Index](00c_audio-llm-interfaces-metrics.md)
