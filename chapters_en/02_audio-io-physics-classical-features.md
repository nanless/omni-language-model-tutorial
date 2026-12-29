# Chapter 2 · Digital Audio Containers, Hardware Clock Drift, and Classical Acoustic Features

🌐 [简体中文](../chapters/02_audio-io-physics-classical-features.md) ｜ **English**

> **Reading Pace**: 55 min close reading · 4 min listening · 20 min interactive micro-simulator and `G01–G05` kernel verification
>
> **Skip-to-Audio-Delta (for LLM Engineers)**: Already comfortable with Softmax, KL divergence, and 1D causal convolutions? Skim §2.6 and concentrate on **the PCM `32768.0` divisor and container delays (§2.1), dual-oscillator `62.5 ppm` clock drift and ASRC (§2.2), the symmetric Hann window counterexample breaking squared COLA (§2.3), and the `16 kHz / 400 / 128-Mel` dead bands plus the `G.711` channel black hole (§2.4)**. Twenty-five minutes is enough to eliminate the most common silent front-end failures in production voice pipelines.

Nearly every engineer who ships a speech foundation model to production hits the same puzzling pattern: *"razor-sharp offline, sudden collapse online."* The exact same ASR or omni-modal model scores under `2%` word error rate on clean studio WAV benchmarks. Yet the moment it meets live telephony audio, a desktop USB conference mic, or a third-party audio stream, errors spike, echo cancellation collapses after three minutes, and crisp fricatives smear into bubbly mush. Almost always, the root cause does not sit inside the multi-billion-parameter Transformer—it hides upstream in **digital packaging, hardware capture, and classical acoustic feature extraction**.

This chapter follows a sound wave chronologically from the microphone diaphragm into neural network tensors across five sequential stages. First, we audit digital sampling, `int16` PCM scaling, container delays, and resampling libraries. Second, we dissect five hardware capture pathologies culminating in dual-oscillator clock drift (`G03`). Third, we derive the Short-Time Fourier Transform (STFT) and weighted overlap-add squared COLA (`G01`), then diagnose `128-Mel` (HTK vs. Slaney) dead bands and the `G.711` narrowband black hole (`G02`). Fourth, an optional `[Foundational Acoustics Elective]` covers source–filter cepstrum, LPC, orthogonal DCT-II MFCC (`G05`), and YIN pitch estimation (`G04`). Finally, numerically stable Softmax, asymmetric KL divergence, and 1D causal dilated receptive fields bridge cleanly into neural encoders. All five core algorithms ship with offline pure-NumPy kernels under [`codes/kernels/g01..g05_*.py`](../codes/kernels/README.md).

---

<a name="sec-2-1"></a>

## 2.1 Digital Audio Containers, Codec Delays, and Resampling Engineering

Before any neural network executes, sound passes through four front-end steps: time discretization (sampling), amplitude discretization (quantization), byte-stream packaging (containers and codecs), and sample-rate conversion (resampling). Tiny bugs at any step—such as dividing `int16` by the wrong constant, skipping a hardcoded 44-byte WAV header, ignoring MP3 encoder delay, or downsampling with array slicing—inject irreversible distortion into every downstream layer.

<a name="sec-2-1-1"></a>

### 2.1.1 Sampling Theorem, Nyquist Aliasing Foldback, and Gibbs Overshoot

A microphone diaphragm outputs a continuous voltage $x(t)$. An analog-to-digital converter (ADC) records instantaneous snapshots every sampling period $T_s = 1 / f_s$, producing the discrete sequence $x[n] = x(n T_s)$. Because sinusoids repeat every $2\pi$, any two frequencies separated by $f_s$ advance by an exact full turn between samples and yield identical numbers. Consequently, any frequency component above the folding (Nyquist) frequency $f_{\mathrm{nyq}} = f_s / 2$ folds irreversibly back into the low-frequency band as a phantom tone—a distortion called **aliasing**:

$$
\begin{aligned}
f_s &> 2 f_{\max}, \\
f_{\mathrm{alias}}(f)
&= \left\lvert f - f_s \cdot
   \operatorname{round}\!\left(\frac{f}{f_s}\right) \right\rvert
\end{aligned}
\tag{2-1}
$$

Here $f_s$ is the sampling rate (`Hz`), $f_{\max}$ is the highest frequency present in the continuous signal, $f$ is the true frequency of a sinusoidal component, $\operatorname{round}(\cdot)$ rounds to the nearest integer, and $f_{\mathrm{alias}}(f) \in [0, f_s / 2]$ is the apparent aliased frequency. The inequality must be strict: a sine wave sitting exactly at $f = f_s / 2$ satisfies $\sin(\pi n) = 0$ and can vanish completely at the sample instants.

> **Quick Hand Arithmetic (Narrowband Telephony Foldback)**: Suppose $f_s = 8\ \mathrm{kHz}$ (Nyquist limit `4 kHz`) and you sample a crisp `6.5 kHz` fricative component without an anti-aliasing low-pass filter. Computing $6.5 / 8 = 0.8125$ rounds to `1`, so Equation `(2-1)` gives $f_{\mathrm{alias}} = \lvert 6.5 - 8 \times 1 \rvert = \mathbf{1.5\ \mathrm{kHz}}$. High-frequency sibilance folds permanently into a harsh `1.5 kHz` phantom tone that no downstream neural network can unwrap back to `6.5 kHz`.

Downsampling must therefore always be preceded by an anti-aliasing low-pass filter removing energy above the new Nyquist limit. Yet that filter cannot cut off like an infinitely sharp vertical "brick wall" in frequency. A vertical frequency cutoff corresponds in time to convolving with a slowly decaying $\operatorname{sinc}$ kernel (we hand-compute discrete convolution in §2.2.1), which rings around sharp plosive edges (`/p/, /t/, /k/`) with a persistent **`8.95%`** overshoot—the **Gibbs phenomenon**, governed by $\operatorname{Si}(\pi)/\pi - 1/2 \approx 0.0895$. Practical resamplers leave a smooth transition band across $0.45 f_s \to 0.50 f_s$ to balance low ringing against strong stopband attenuation.

![Figure 1: Nyquist undersampling time-domain aliasing foldback and uniform PCM bit-depth SQNR scaling](../figures_en/fig01_ch00_sampling_aliasing.png)

The left panel of Figure 1 illustrates how a high-frequency wave and its lower-frequency alias intersect at every undersampled instant, while the right panel previews the `6 dB` per bit SQNR law derived next. Lower your volume and compare the clean `16 kHz` sweep [ch00_alias_clean_16k.wav](../codes/chapters/ch00/audio/ch00_alias_clean_16k.wav) (`400 → 3,600 Hz` steady rise) against the `4 kHz` undersampled foldback [ch00_alias_folded_4k.wav](../codes/chapters/ch00/audio/ch00_alias_folded_4k.wav) (reversing pitch downward at `1.0 s` after hitting the `2,000 Hz` folding wall), or run `.venv/bin/python scripts/omni_lab.py toy 01` to hear raw `4×` decimation artifacts on natural speech.

<a name="sec-2-1-2"></a>

### 2.1.2 Uniform PCM Quantization, the Asymmetric `32768.0` Divisor, and Two's-Complement Wrap-Around

After sampling in time, each continuous voltage in $[-A_{\max}, +A_{\max}]$ is rounded onto a uniform $B_{\mathrm{bit}}$-bit integer grid (PCM). When the signal avoids clipping and quantization error spreads uniformly over $[-\Delta_{\mathrm{pcm}}/2, +\Delta_{\mathrm{pcm}}/2]$ with step $\Delta_{\mathrm{pcm}} = 2 A_{\max} / 2^{B_{\mathrm{bit}}}$, error variance is $\sigma_e^2 = \Delta_{\mathrm{pcm}}^2 / 12$. For a full-scale sinusoid of power $P_s = A_{\max}^2 / 2$, the theoretical Signal-to-Quantization-Noise Ratio (SQNR) climbs by roughly `6 dB` for every added bit:

$$
\begin{aligned}
\mathrm{SQNR}_{\mathrm{dB}}
&= 10\log_{10}\!\left(\frac{P_s}{\sigma_e^2}\right)
 = 10\log_{10}\!\left(\frac{3}{2}\right) + B_{\mathrm{bit}} \cdot 10\log_{10}(4) \\
&\approx 6.02\,B_{\mathrm{bit}} + 1.76
\end{aligned}
\tag{2-2}
$$

Here $B_{\mathrm{bit}}$ is uniform PCM bit depth (`bit`), $P_s$ is full-scale sinusoidal power, $\sigma_e^2$ is quantization noise variance, and $\mathrm{SQNR}_{\mathrm{dB}}$ is the ratio in decibels. Because natural speech exhibits a high **crest factor** ($\mathrm{CF}_{\mathrm{dB}} = 20\log_{10}(A_{\mathrm{peak}} / A_{\mathrm{rms}})$) of `12–18 dB` compared to `3 dB` for a sine wave, real `16-bit` speech achieves `9–15 dB` less dynamic range than the `98.1 dB` theoretical ceiling. Compare `16-bit` speech at `85.0 dB` ([ch00_pcm_16bit.wav](../codes/chapters/ch00/audio/ch00_pcm_16bit.wav)) against heavily quantized `4-bit` speech at `13.7 dB` ([ch00_pcm_4bit_quant.wav](../codes/chapters/ch00/audio/ch00_pcm_4bit_quant.wav)).

Audio engineering also relies constantly on decibels. Since acoustic power scales with squared amplitude ($P \propto A^2$) and $\log_{10}(A^2) = 2\log_{10} A$, power ratios take a factor of `10` while amplitude ratios take `20`:

$$
\mathrm{SNR}_{\mathrm{dB}}
= 10\log_{10}\!\left(\frac{P_{\mathrm{signal}}}{P_{\mathrm{noise}}}\right)
= 20\log_{10}\!\left(\frac{A_{\mathrm{rms,sig}}}{A_{\mathrm{rms,noise}}}\right)
\tag{2-3}
$$

Here $P_{\mathrm{signal}}$ and $P_{\mathrm{noise}}$ are mean signal and noise powers, $A_{\mathrm{rms,sig}}$ and $A_{\mathrm{rms,noise}}$ are root-mean-square amplitudes, and $\mathrm{SNR}_{\mathrm{dB}}$ is signal-to-noise ratio in decibels. Keep three mental anchors handy: `2×` power is about `+3 dB`, `10×` is `+10 dB`, and `100×` is `+20 dB`. Always average SNR in the linear domain before converting back to decibels.

When writing data loaders, converting **signed 16-bit integers (`int16`) to floats** hides two classic integer-arithmetic traps:

- **Asymmetric divisor `32768.0`**: Two's-complement `int16` spans the **asymmetric range `[-32768, +32767]`** because zero occupies one non-negative slot. Standard normalization is `x_float = x_int16.astype(np.float32) / 32768.0`, which maps cleanly into `[-1.0, +0.99996948]` inside `[-1.0, +1.0]` while preserving exact zero. Dividing by `32767.0` turns `-32768` into **`-32768 / 32767 = -1.0000305`**, exceeding `[-1, 1]` and triggering silent clipping or writer errors downstream. Converting back to `int16` requires `np.clip(x, -1.0, 1.0)` followed by rounding and clamping into `[-32768, 32767]` rather than bare multiplication by `32768.0`.
- **Two's-complement wrap-around**: Adding two `int16` tracks or applying even a tiny DC offset directly in integer arithmetic invites catastrophic overflow. At positive full scale `+32767` (`0111_1111_1111_1111`), adding just `1` without saturation flips the bit pattern to `1000_0000_0000_0000`—which is **`-32768`**! A smooth crest suffers an instant vertical jump of **`65,535`** (`2.0` full scale), blasting an earsplitting broadband crackle. Always mix, gain-scale, and filter in `float32`/`float64`, then explicitly clip only at final `int16` export.

<a name="sec-2-1-3"></a>

### 2.1.3 Container Parsing Pitfalls and the Audio Codec Delay Ledger

Audio on disk or over networks rarely arrives as bare PCM; it travels inside containers and compressed codecs. Knowing their byte layout and algorithmic delay prevents two recurring production bugs: reading file headers as loud static, and breaking word-level alignment or echo-reference sync by failing to subtract codec framing delay.

- **WAV `RIFF / LIST / JUNK` header trap**: Standard WAV files consist of `RIFF` chunks, each prefixed by a `4`-byte tag (FourCC) and a `4`-byte little-endian length. Many quick scripts skip a hardcoded `44` bytes to read PCM, which works only on bare `RIFF + fmt  + data` files. Audio editors and FFmpeg routinely insert optional **`LIST` (`INFO` tags), `JUNK` (alignment padding), `bext`, or `fact`** chunks between `fmt ` and `data`, pushing headers to `78`, `128`, or thousands of bytes. Skipping `44` bytes feeds ASCII metadata straight in as full-scale PCM noise and shifts every timestamp forward. Always parse chunk tags cleanly via `wave` or `soundfile` until locating the true `data` chunk.
- **FLAC lossless compression**: Uses Linear Predictive Coding (LPC, §2.5.1) plus Rice entropy coding to shrink speech WAVs to `35%–55%` bit-exact, making it ideal for offline training archives. Its default block length (often `4,096` samples, or `256 ms` at `16 kHz`) makes it unsuitable for ultra-low-latency streaming.
- **Opus (RFC 6716)**: The de facto real-time transport codec for WebRTC and Voice Agents, uniting speech coder SILK with general audio coder CELT. Supporting `2.5 / 5 / 10 / 20 / 40 / 60 ms` frames, standard calls use `20 ms` frames plus `2.5–6.5 ms` lookahead for **`22.5–26.5 ms`** total algorithmic delay and crisp wideband speech at `16–32 kbps`.
- **MP3 (MPEG-1 Layer III)**: Uses a 32-band polyphase filterbank and MDCT, introducing **`25–50 ms`** of framing and encoder padding delay (typically `576–1,152` leading samples, or `13–26 ms` at `44.1 kHz`, plus decoder overlap-add). Mixing MP3 and WAV in forced-alignment or barge-in corpora without stripping `LAME/Xing` encoder delay shifts boundary labels systematically by `2–5` frames.
- **G.711 (ITU-T μ-law / A-law)**: Legacy PSTN and call-center SIP encoding fixed at **`8 kHz`, `8-bit` companded log-PCM (`64 kbps`)**, bandlimited by analog filters to **`300–3,400 Hz`**. Sample-by-sample coding keeps algorithmic delay at one sample (**`0.125 ms`**), but strips both sibilants above `3,400 Hz` and deep fundamentals below `300 Hz`—creating a massive channel black hole inside `16 kHz` Mel front-ends (§2.4).

| Audio Format | Compression Type | Typical Rate and Bitrate | Algorithmic Delay | Live Streaming Fit | Top Production Risk |
|---|---|---|---|---|---|
| **WAV (PCM)** | Uncompressed | Any; `16 kHz / 16-bit = 256 kbps` | `0 ms` (per sample) | Local / LAN | Hardcoded `44 B` skip reads `LIST/JUNK` as PCM |
| **FLAC** | Bit-exact lossless | Any; `~90–140 kbps` (16k) | Block-level (`100–256 ms`) | Offline archive only | Unsuitable for low-latency duplex streaming |
| **Opus** | Lossy (SILK + CELT) | `8–48 kHz`; `16–64 kbps` | **`22.5–26.5 ms`** (`20 ms` frame) | **WebRTC standard** | Occasional metallic artifacts in noise at low bitrates |
| **MP3** | Lossy (MDCT) | `16–48 kHz`; `64–320 kbps` | **`25–50 ms`** (with padding) | Poor for live chat | Leading padding shifts frame-level timestamps |
| **G.711** | Log-companded lossy | Fixed `8 kHz`; `64 kbps` | **`0.125 ms`** (1 sample) | Legacy telephony / SIP | `300–3,400 Hz` band breaks 16k Mel front-ends |

<a name="sec-2-1-4"></a>

### 2.1.4 Resampling Library Selection and Pitfall Matrix

When capture hardware delivers `48 kHz` or SIP trunks deliver `8 kHz` while the model expects `16 kHz` or `24 kHz`, resampler filter quality directly sets both the aliasing noise floor and runtime speed:

| Resampling Library and API | Core Algorithm and Default Quality | Phase and Anti-Aliasing | Streaming State | Engineering Pitfalls and Recommendations |
|---|---|---|---|---|
| **`soxr` (`soxr.resample`)** | SIMD polyphase low-pass (default `HQ`, optional `VHQ`) | Linear phase, `> 120 dB` stopband attenuation | Supports stateful `ResampleStream` | Fastest C/SIMD precision; reuse `ResampleStream` across live chunks to avoid seam clicks |
| **`scipy.signal.resample_poly`** | Rational integer polyphase FIR (Kaiser `beta=5.0`) | Linear phase, no periodic edge ringing | Offline batch (stateless) | Far safer than FFT-based `scipy.signal.resample` (which rings at edges); awkward ratios like `44.1 → 16 kHz` (`160/441`) need long filters |
| **`torchaudio.functional.resample`** | Native PyTorch `sinc` interpolation (`lowpass_filter_width=6`) | Supports GPU batching and autograd | No cross-chunk filter state | Default `width=6` has a wide transition band; raise to `16–64` or use `soxr` for high-frequency data prep |
| **`librosa.resample` / `resampy`** | Modern `librosa` defaults to `soxr_hq`; legacy used `kaiser_best` | High-precision anti-aliasing | Offline whole-utterance | Legacy `kaiser_fast` runs several times slower than `soxr`; never replace resampling with `wav[::3]` slicing |

---

<a name="sec-2-2"></a>

## 2.2 Five Physical Hardware Pathologies and Dual-Oscillator Clock Drift (`G03`)

Clean container parsing and resampling solve only the software half of capture. Studio benchmarks are recorded on calibrated interfaces inside sound-treated booths, whereas real users speak into laptop mics, budget USB headsets, OS audio effects, and hard-walled rooms. Five physical hardware pathologies reshape the waveform before it ever reaches the model.

![Figure 2-1: Five physical hardware capture pathologies and dual-oscillator sampling-rate offset mechanism](../figures_en/svg/svg_v3_v1_01_hardware_pathologies.svg)

Figure 2-1 links all five distortion sources across the capture-to-AEC chain. The first four—OS automatic gain pumping, ADC hard clipping, DC bias, and indoor multipath room reverberation—distort single-channel waveforms directly, while the fifth—independent playback and capture quartz crystals causing Sampling Rate Offset (SRO)—quietly slides the echo path right out of an adaptive filter's window within minutes.

<a name="sec-2-2-1"></a>

### 2.2.1 First Four Pathologies: AGC Pumping, Hard-Clipping Odd Harmonics, DC High-Pass, and 4-Tap RIR Convolution

**Pathology 1: OS Automatic Gain Control (AGC) Pumping**. During silent pauses, default Windows, macOS, or browser WebRTC AGC assumes the user is whispering and cranks noise-floor gain up by `20–30 dB`, turning air-conditioning hum and typing into a roar. The instant the user speaks, AGC lags, clips the first syllable briefly, then slams gain downward. This rhythmic background swell—**gain pumping**—wrecks short-time energy statistics, triggers false wakes in energy VADs, and tricks emotion classifiers into misreading noise swells as tense breathing. Disable OS-level `autoGainControl` ahead of speech LLMs and use controlled slow loudness normalization instead.

**Pathology 2: Preamp Hard Clipping and Odd-Harmonic Generation**. When a close-talking plosive pushes voltage past ADC full scale $\pm 1.0$, waveform crests shear flat (right panel of Figure 168). Clipping sounds harsh and pollutes high-frequency consonant bands because symmetric saturation is an **odd nonlinear function**, $g(-u) = -g(u)$, splitting a pure tone into infinite **odd harmonics** ($3f, 5f, 7f, \dots$). Applying a simple cubic soft clipper $g(u) = u - \frac{1}{3}u^3$ with the identity $\sin^3\theta = \frac{3}{4}\sin\theta - \frac{1}{4}\sin(3\theta)$ makes the distortion energy explicit:

$$
\begin{aligned}
g(A\sin\omega t)
&= A\sin\omega t - \frac{A^3}{3}\left(\frac{3}{4}\sin\omega t - \frac{1}{4}\sin 3\omega t\right) \\
&= \left(A - \frac{A^3}{4}\right)\sin\omega t + \frac{A^3}{12}\sin 3\omega t
\end{aligned}
\tag{2-4}
$$

Here $A$ is input sinusoid amplitude, $\omega = 2\pi f$ is angular frequency, and $g(\cdot)$ is the symmetric saturation curve. At $A = 1$, the fundamental shrinks to `0.75` while a spurious third harmonic appears at $3f$ with amplitude $1/12 \approx 0.0833$ (`-19.1 dB` below the fundamental). Pushing into square-wave hard clipping yields odd harmonics decaying slowly as $4 / [\pi (2k - 1)]$, spraying a clipped `300 Hz` male fundamental across `900, 1,500, 2,100, and 2,700 Hz` right over real vowel formants.

![Figure 168: Uniform PCM quantization steps, sawtooth error bounds, and overload hard clipping](../figures_en/svg/svg_ch00_quant_clipping.svg)

Figure 168 contrasts bounded quantization sawtooth error against hard-clipped plateaus: quantization noise stays uniform and predictable, whereas sharp clipping corners spawn chains of odd harmonics.

**Pathology 3: DC Offset and First-Order High-Pass DC Blocker**. Budget bias circuits or power-supply leakage add a nonzero constant offset $c$ (say `+0.08`) across the entire waveform. Inaudible to human ears, a DC offset plants a huge spike at STFT bin $k = 0$ that leaks through window mainlobes toward `100 Hz` while skewing zero-crossing rates. Production front-ends remove it before framing via a tiny first-order IIR DC-blocking filter:

$$
y[n] = x[n] - x[n-1] + \alpha_{\mathrm{dc}}\, y[n-1]
\tag{2-5}
$$

Here $x[n]$ is the biased input, $y[n]$ is the DC-removed output, and $\alpha_{\mathrm{dc}} \in [0.99, 0.999]$ is the pole decay factor. Checking the constant input $x[n] \equiv c$ gives $x[n] - x[n-1] = 0$, driving steady-state output exactly to $y[\infty] = 0$. Its `-3 dB` cutoff frequency is $f_c \approx \frac{(1 - \alpha_{\mathrm{dc}}) f_s}{2\pi}$, which at `16 kHz` with $\alpha_{\mathrm{dc}} = 0.995$ sits at just **`12.7 Hz`**—eliminating DC and infrasound without touching even a `60 Hz` bass fundamental.

**Pathology 4: Room Impulse Response (RIR) and 4-Tap Convolution (Establishing "Taps")**. Inside a room, sound reaches the microphone directly and via delayed reflections off desks, ceilings, and walls. The complete direct-plus-reflection sequence recorded from an ideal handclap is the **Room Impulse Response (RIR)** $h[m]$, and the reverberant microphone signal is the **linear discrete convolution** of dry speech $x[n]$ with $h[m]$:

$$
y[n] = (x * h)[n] = \sum_{m=0}^{M-1} h[m]\, x[n - m]
\tag{2-6}
$$

Here $x[n]$ is dry speech, $h[m]$ is the length-$M$ finite impulse response, and $y[n]$ is the reverberant observation. Each delayed, weighted coefficient $h[m]$ ($m = 0, \dots, M-1$) is called a **tap**—picture a pipe with $M$ spigots tapping older samples from $m$ ticks ago, scaling each by reflection weight $h[m]$, and summing them into the current output.

> **Quick Hand Arithmetic (Step-by-Step 4-Tap RIR Convolution)**: Take a short dry pulse $x = [4, 1, 0, 0]$ and a 3-path room response padded to 4 taps, $h = [1,\; 0.5,\; 0.25]$ (equivalently $[1,\; 0.5,\; 0.25,\; 0]$: direct path $h[0] = 1$, 1-step desk reflection $h[1] = 0.5$, 2-step wall reflection $h[2] = 0.25$). Applying Equation `(2-6)` with zero out-of-bounds values yields:
>
> - $n = 0$: $y[0] = h[0]x[0] = 1 \times 4 = \mathbf{4.0}$;
> - $n = 1$: $y[1] = h[0]x[1] + h[1]x[0] = 1 \times 1 + 0.5 \times 4 = \mathbf{3.0}$;
> - $n = 2$: $y[2] = h[0]x[2] + h[1]x[1] + h[2]x[0] = 0 + 0.5 \times 1 + 0.25 \times 4 = \mathbf{1.5}$;
> - $n = 3$: $y[3] = h[2]x[1] = 0.25 \times 1 = \mathbf{0.25}$;
> - $n \ge 4$: $y[n] = \mathbf{0}$.
>
> The physics of reverberation jumps off the page: a crisp two-tick transient `[4, 1]` smears into `[4.0, 3.0, 1.5, 0.25]`, spilling early energy into subsequent syllables. Real conference rooms with `RT60` of `300–800 ms` span `4,800–12,800` taps at `16 kHz`.

<a name="sec-2-2-2"></a>

### 2.2.2 Pathology 5 (`G03`): Dual-Oscillator Clock Drift (SRO) and Linear ASRC Compensation

Once "taps" mean discrete time-delay slots, the stealthiest hardware bug in real-time voice systems becomes crystal clear: **dual-oscillator Sampling Rate Offset (SRO)**. On an ordinary laptop or smart speaker, loudspeaker playback (DAC) and an external USB microphone (ADC) often run on two separate quartz crystals. Even when both are rated at `48,000 Hz`, crystal tolerances and thermal drift routinely leave a `±20–100 ppm` mismatch.

Even a tiny `3`-sample-per-second mismatch accumulates linearly into an enormous timing offset over a continuous call:

$$
\begin{aligned}
\varepsilon_{\mathrm{sro}} &= \frac{f_{s,\mathrm{act}} - f_{s,\mathrm{nom}}}{f_{s,\mathrm{nom}}},
\qquad \mathrm{SRO}_{\mathrm{ppm}} = 10^6\,\varepsilon_{\mathrm{sro}}, \\
\Delta N(D) &= (f_{s,\mathrm{act}} - f_{s,\mathrm{nom}})\,D,
\qquad \Delta t(D) = \frac{\Delta N(D)}{f_{s,\mathrm{nom}}},
\qquad \Delta L_{\mathrm{tap}}(D) = \Delta t(D)\cdot f_{s,\mathrm{aec}}
\end{aligned}
\tag{2-7}
$$

Here $f_{s,\mathrm{nom}}$ is the nominal reference rate (e.g., speaker `48,000 Hz`), $f_{s,\mathrm{act}}$ is the actual capture crystal rate, $\varepsilon_{\mathrm{sro}}$ is dimensionless fractional offset, $\mathrm{SRO}_{\mathrm{ppm}}$ is parts-per-million drift, $D$ is call duration (`s`), $\Delta N(D)$ and $\Delta t(D)$ are cumulative sample and time drift, $f_{s,\mathrm{aec}}$ is the downstream AEC rate, and $\Delta L_{\mathrm{tap}}(D)$ is the corresponding shift in AEC filter taps.

> **Quick Hand Arithmetic (3-Minute Collapse at `48,000 Hz` vs. `48,003 Hz`)**: Suppose the speaker runs at `48,000 Hz` and a USB mic runs at `48,003 Hz`.
>
> - **Relative drift**: $\varepsilon_{\mathrm{sro}} = 3 / 48{,}000 = 6.25 \times 10^{-5}$, or **`62.5 ppm`** (well inside consumer crystal tolerances);
> - **Drift after 3 minutes ($D = 180\ \mathrm{s}$)**: $\Delta N = 3 \times 180 = \mathbf{540}$ samples, or $\Delta t = 540 / 48{,}000 = 0.01125\ \mathrm{s} = \mathbf{11.25\ \mathrm{ms}}$;
> - **Tap shift after downsampling to `16 kHz`**: $\Delta L_{\mathrm{tap}} = 0.01125 \times 16{,}000 = \mathbf{180}$ taps!
>
> Many lightweight on-device acoustic echo cancellers (AEC) budget only **`128` taps** (`8.0 ms` at `16 kHz`). During the first second, echo cancellation works cleanly; by minute three, the true echo peak has slid `180` taps—**completely outside the `128`-tap adaptive window**. No weight update can catch it, and a full-duplex voice agent suddenly hears its own voice and interrupts itself endlessly.

The standard remedy is **Asynchronous Sample Rate Conversion (ASRC)**, resampling the drifted capture stream onto the nominal grid $t_n = n / f_{s,\mathrm{nom}}$ using the online drift estimate $\varepsilon_{\mathrm{sro}}$. The lightest real-time form is **piecewise-linear ASRC**:

$$
\begin{aligned}
u_n &= (1 + \varepsilon_{\mathrm{sro}})\, n + u_0, \qquad k_0 = \lfloor u_n \rfloor, \qquad \alpha_n = u_n - k_0, \\
\hat{x}[n] &= (1 - \alpha_n)\, x_{\mathrm{drift}}[k_0] + \alpha_n\, x_{\mathrm{drift}}[k_0 + 1]
\end{aligned}
\tag{2-8}
$$

Here $u_0$ is the accumulated sample offset at block start, $u_n$ is the fractional sample coordinate in the drifted stream, $k_0$ and $\alpha_n \in [0, 1)$ are integer index and linear weight, and $\hat{x}[n]$ is the aligned output. Wideband music pipelines can substitute Lagrange or polyphase `sinc` interpolation to reduce high-frequency droop.

Running [`codes/kernels/g03_sro_clock_drift.py`](../codes/kernels/g03_sro_clock_drift.py) (`simulate_sro_drift` and `linear_asrc_compensate`) verifies this exact ledger: at `48,000 vs. 48,003 Hz` (`62.5 ppm`), three minutes produces exactly `540.0` samples (`11.25 ms`, `180.0` taps at `16 kHz`). On a `2,048`-sample multi-tone echo probe taken at `10 s` (just `30` samples of drift), **uncompensated Echo Return Loss Enhancement (ERLE) collapses to `-4.29 dB`** (worse than no cancellation), whereas Equation `(2-8)` linear ASRC restores **ERLE to `+58.18 dB`**—recovering **`+62.47 dB`** in one step.

---

<a name="sec-2-3"></a>

## 2.3 Short-Time Fourier Transform and Weighted Overlap-Add Squared COLA (`G01`)

Even after clean unpacking, resampling, and hardware cleanup, raw 1D waveforms remain poorly suited to language models: single voltage samples hide pitch, formants, and fricatives while stretching across hundreds of thousands of points. Turning 1D waveforms into a 2D time–frequency map showing *which frequencies carry how much energy and phase at each millisecond* is the job of the **Short-Time Fourier Transform (STFT)**.

<a name="sec-2-3-1"></a>

### 2.3.1 Complex Phasors, 4-Point DFT Hand Check, and Gabor Uncertainty

Why does Fourier analysis require complex numbers instead of a plain cosine ruler? Measure a pure sine wave with a cosine ruler alone and positive and negative halves cancel identically to `0`—shifting a wave by a quarter cycle would blind a single ruler. Think of a complex number $a + b\mathrm{j}$ as a 2D arrow (phasor): the real part $a$ comes from a cosine ruler, and the imaginary part $b$ comes from a negative-sine ruler. Euler's formula $e^{-\mathrm{j}\theta} = \cos\theta - \mathrm{j}\sin\theta$ deploys both orthogonal rulers at once, so shifting a wave in time leaves arrow length (magnitude) unchanged while rotating arrow angle (phase) cleanly.

Because speech switches timbre every few tens of milliseconds, we multiply the waveform by a smooth window $w[m]$ of length $N_{\mathrm{win}}$ and slide it by hop size $H$, computing a DFT on each frame to form the **STFT**. Common practice zero-pads a `400`-sample (`25 ms` at `16 kHz`) window with `112` zeros to $N_{\mathrm{fft}} = 512$ ($2^9$) for fast radix-2 FFTs. Throughout this book, spectrograms use `(F, L)` axis order (frequency bins by frames), with $\ell$ reserved for STFT frame indices:

$$
\begin{aligned}
X[k, \ell]
&= \sum_{m=0}^{N_{\mathrm{win}}-1}
   x[\ell H + m]\, w[m]\,
   e^{-\mathrm{j}\frac{2\pi}{N_{\mathrm{fft}}} k m}, \\
k &= 0, 1, \dots, N_{\mathrm{fft}} - 1
\end{aligned}
\tag{2-9}
$$

Here $x[n]$ is the real waveform, $w[m]$ is the length-$N_{\mathrm{win}}$ window (typically periodic Hann), $H$ is hop stride, $N_{\mathrm{fft}} \ge N_{\mathrm{win}}$ is FFT size, $k$ is bin index (physical frequency $f_k = k f_s / N_{\mathrm{fft}}$), $\ell$ is frame index, $\mathrm{j} = \sqrt{-1}$, and $X[k, \ell]$ is the complex spectrum. Conjugate symmetry of real signals lets us store only $F = N_{\mathrm{fft}} / 2 + 1$ one-sided bins (`257` for $N_{\mathrm{fft}} = 512$).

> **Quick Hand Arithmetic (4-Point Complex DFT and Shift Invariance)**: Set $N_{\mathrm{fft}} = 4$ with base twiddle factor $W_4 = e^{-\mathrm{j}\pi/2} = -\mathrm{j}$ (powers cycle through `1, -j, -1, j`). Compare cosine $x = [1, 0, -1, 0]^\top$ against quarter-cycle shifted sine $x_{\mathrm{shift}} = [0, 1, 0, -1]^\top$:
>
> - $k = 0$ (basis `[1, 1, 1, 1]`): both dot products equal **`0`**;
> - $k = 1$ (basis `[1, -j, -1, j]`): $x$ gives $1 + 0 + 1 + 0 = \mathbf{2}$, while $x_{\mathrm{shift}}$ gives $0 - \mathrm{j} + 0 - \mathrm{j} = \mathbf{-2\mathrm{j}}$;
> - $k = 2$ (basis `[1, -1, 1, -1]`): both equal **`0`**;
> - $k = 3$ (basis `[1, j, -1, -j]`): yields `2` and `+2j`, exact complex conjugates of $k = 1$.
>
> Three properties appear immediately: time shift preserves magnitude ($\lvert 2 \rvert = \lvert -2\mathrm{j} \rvert = 2$), phase rotates by $-\pi/2$ to record the quarter-cycle shift, and $k = 3$ is redundant. Check standard frame counts too: for `10 s` at `16 kHz` (`160,000` samples), $N_{\mathrm{fft}} = 512$, and $H = 160$, unpadded `center=False` gives $\lfloor(160{,}000 - 512)/160\rfloor + 1 = \mathbf{997}$ frames, while half-window padded `center=True` gives $\lfloor 160{,}000 / 160 \rfloor + 1 = \mathbf{1{,}001}$ frames.

Window duration $N_{\mathrm{win}}$ obeys the **Gabor time–frequency uncertainty principle** $\Delta t \cdot \Delta f \ge 1 / (4\pi)$: sharper time resolution inevitably blurs frequency resolution. A `5 ms` window pinpoints `/p/, /t/` bursts cleanly yet leaves a coarse `200 Hz` grid unable to resolve `120 Hz` vocal harmonics; a `64 ms` window sharpens frequency spacing to `15.6 Hz` yet smears rapid consonant transitions. ASR front-ends therefore settle on `25 ms` windows with `10 ms` hops (`100 Hz`), while neural vocoders combine short, medium, and long windows in multi-resolution STFT losses. Replacing a hard rectangular window with a smooth Hann taper also suppresses first-sidelobe spectral leakage from `-13.3 dB` down to `-31.5 dB`.

![Figure 89: Gabor time-frequency uncertainty tiling across short, standard, and long windows](../figures_en/fig89_concept_stft_uncertainty.png)

Figure 89 illustrates this conservation law with equal-area time–frequency tiles: stretching resolution along one axis necessarily widens the other.

<a name="sec-2-3-2"></a>

### 2.3.2 Weighted Overlap-Add Squared COLA, Zero-Skip $\cos^2\theta$ Proof, and Symmetric-Window Counterexample

After modifying a complex spectrum $\hat{X}[k, \ell]$ during enhancement, separation, or vocoding, the Inverse STFT (ISTFT) rebuilds a time-domain waveform. Plain overlap-add (OLA) leaves audible clicks whenever spectral edits create discontinuities at frame edges. Modern libraries (`torch.istft`, Librosa) therefore use **Weighted Overlap-Add (WOLA)**: multiply by $w[m]$ on analysis, then multiply by a synthesis window $w[m]$ again after the inverse FFT to taper frame boundaries smoothly back to zero. The total weight accumulated at sample $n$ becomes the **squared-window sum** $W_2[n]$:

$$
W_2[n] = \sum_{\ell} w^2[n - \ell H]
\begin{cases}
> 0, & \mathrm{NOLA}, \\
= C\;(C > 0), & \mathrm{COLA}
\end{cases}
\tag{2-10}
$$

Here $w[\cdot]$ is the shared analysis/synthesis window, $H$ is hop stride, and $W_2[n]$ is the cumulative squared-window envelope. Whenever $W_2[n] > 0$ everywhere (**Nonzero Overlap-Add, NOLA**), dividing pointwise by $W_2[n]$ achieves exact machine-precision reconstruction; when $W_2[n]$ equals a strict constant $C$ (**Squared Constant Overlap-Add, COLA**), even normalization vanishes and noise gain stays perfectly uniform across frames.

Let us prove with zero skipped steps that the **periodic (DFT-even) Hann window** satisfies strict squared COLA at 75% overlap ($H = N / 4$). Define $w[m] = \frac{1}{2}(1 - \cos\phi_m)$ with angle $\phi_m = \frac{2\pi m}{N}$ (notice the denominator is strictly **$N$**, not $N - 1$). Squaring and applying $\cos^2\theta = \frac{1 + \cos(2\theta)}{2}$ expands $w^2[m]$ into three exact harmonics:

$$
\begin{aligned}
w^2[m]
&= \frac{1}{4}\left(1 - 2\cos\phi_m + \cos^2\phi_m\right) \\
&= \frac{1}{4}\left(1 - 2\cos\phi_m + \frac{1 + \cos(2\phi_m)}{2}\right) \\
&= \frac{3}{8} - \frac{1}{2}\cos\phi_m + \frac{1}{8}\cos(2\phi_m)
\end{aligned}
\tag{2-11}
$$

Here $\phi_m = 2\pi m / N$ is the circular phase of sample $m$ inside the periodic window. Equation `(2-11)` splits the squared window into a DC term $3/8$, a fundamental cosine $-\frac{1}{2}\cos\phi_m$, and a second-harmonic cosine $+\frac{1}{8}\cos(2\phi_m)$.

> **Quick Hand Arithmetic ($N = 4$ Periodic Hann: 50% NOLA vs. 75% Strict COLA)**: At $N = 4$ ($\phi_m = 0, \pi/2, \pi, 3\pi/2$), the periodic Hann window is $w = [0,\; 0.5,\; 1,\; 0.5]$ and $w^2 = [0,\; 0.25,\; 1,\; 0.25]$.
>
> - **50% overlap ($H = 2$, frames shifted by $\pi$)**: The fundamental cosines cancel out of phase, but the second-harmonic cosines shift by $2\pi$ and double in phase! Summing adjacent columns yields `1.0 + 0 = 1.0` and `0.25 + 0.25 = 0.5`, oscillating as $W_2[n] = 0.75 + 0.25\cos(\pi n)$ between **`0.5` and `1.0`** (ripple `0.5`). This satisfies **NOLA** only, **not squared COLA** (only linear OLA with `power = 1` sums to `1.0` everywhere).
> - **75% overlap ($H = 1$, four frames spaced by $\pi/2$)**: The four fundamental phases span four orthogonal unit-circle points summing to `0`, and the four second-harmonic phases space by $\pi$ in opposing pairs summing to `0`. Every sample therefore sums to $4 \times \frac{3}{8} = \mathbf{1.5}$ (`0 + 0.25 + 1 + 0.25 = 1.5`)—strict, zero-ripple squared COLA.

**Code-Verified Symmetric-Window Counterexample (`N = 16, H = 4`)**: Several libraries (`numpy.hanning(N)`, `scipy.signal.windows.hann(N, sym=True)`) default to a **symmetric** window with denominator **`N - 1`**, placing zeros at both endpoints and breaking exact circular rotational symmetry.

Running `run_demo()` in [`codes/kernels/g01_stft_cola_ola.py`](../codes/kernels/g01_stft_cola_ola.py) verifies this directly: at 75% overlap (**`N = 16, H = 4`**), the periodic window (`periodic=True`) holds steady-state $W_2[n]$ locked at **`1.500000`** (ripple $< 10^{-12}$, `2 ulp`). Switching to a symmetric window (`periodic=False`) causes steady-state $W_2[n]$ to oscillate between **`1.4026`** (exact `1.402627`) and **`1.4099`** (exact `1.409873`), leaving a nonzero ripple of **`0.007246`** that violates strict COLA (at `N = 4, H = 1`, the symmetric mean drops further to `1.125`). With the periodic window, `g01` WOLA round-trip reconstruction at both `N = 16, H = 4` and `N = 256, H = 64` keeps max absolute error at float64 machine precision ($< 10^{-12}$, `2 ulp`).

Lower your volume first and compare the bundled `16 kHz` clean Mandarin female reference against its Hann-window STFT-to-iSTFT COLA reconstruction under shared export gain `0.6` to verify click-free round-trip transparency:

| Bundled Audio Track (`16 kHz` WAV, Shared Gain `0.6`) | Duration | RMS / Peak (dBFS) | Listening Focus |
|---|---:|---:|---|
| [ch02_vowel_clean.wav](../codes/chapters/ch02/audio/ch02_vowel_clean.wav) | `2.02 s` | `-22.71` / `-6.60` | Clean real Mandarin female speech anchor (`zh_female_clean.wav`) |
| [ch02_stft_cola_recon.wav](../codes/chapters/ch02/audio/ch02_stft_cola_recon.wav) | `2.02 s` | `-22.71` / `-6.60` | Hann-window STFT-to-iSTFT reconstruction, bit-identical and click-free |

<details>
<summary>Proof (T3 Poisson Summation): Necessary and Sufficient Frequency Condition for Squared COLA</summary>

Treat the squared window $g[m] = w^2[m]$ as a finite-support sequence on $\{0, \dots, N-1\}$ with $N$-point DFT $G[r] = \sum_{m=0}^{N-1} g[m]\,e^{-\mathrm{j}2\pi r m / N}$. When $H$ divides $N$ with overlap factor $K = N / H \in \mathbb{Z}_{>0}$, applying discrete Poisson summation to $W_2[n] = \sum_{\ell \in \mathbb{Z}} g[n - \ell H]$ yields:

$$
W_2[n] = \frac{1}{H} \sum_{p=0}^{H-1} G[p K]\, e^{\mathrm{j}\frac{2\pi}{H} p n}
$$

Thus $W_2[n]$ equals a nonzero constant $C = G[0] / H$ for all integers $n$ **if and only if** $G[p K] = 0$ for every $p \in \{1, \dots, H-1\}$. For a periodic Hann window, $w^2[m] = \frac{3}{8} - \frac{1}{2}\cos(2\pi m/N) + \frac{1}{8}\cos(4\pi m/N)$ has nonzero DFT bins strictly at $r \in \{0, \pm 1, \pm 2\} \pmod N$. At 50% overlap ($K = 2$), $p = 1$ lands directly on the nonzero bin $G[2] = N/16 \ne 0$, creating ripple. At 75% overlap ($K = 4$), every multiple $pK$ is divisible by `4` and misses $\{\pm 1, \pm 2\}$ cleanly, guaranteeing $W_2[n] \equiv \frac{3N / 8}{N / 4} = 1.5$.

</details>

---

<a name="sec-2-4"></a>

## 2.4 128-Mel Dead-Band Diagnostics and the `G.711` Channel Black Hole (`G02`)

Human hearing is nonlinear in both frequency and loudness: we resolve `100 → 200 Hz` as a full octave yet barely separate `4,000 → 4,100 Hz`, and perceived loudness grows roughly logarithmically. A **Log-Mel Spectrogram** warps linear frequency onto the Mel scale, multiplies power spectra $\lvert X[k, \ell] \rvert^2$ by a triangular filterbank matrix $\mathbf{W}_{\mathrm{mel}} \in \mathbb{R}^{B_{\mathrm{mel}} \times F}$ (dense at low frequencies, wide at high frequencies), and applies a logarithm.

<a name="sec-2-4-1"></a>

### 2.4.1 Dual Irreversibility and HTK versus Slaney Scale Definitions

Remember one physical fact about Log-Mel features: they are a **doubly irreversible one-way street**. Squaring magnitude $\lvert X[k, \ell] \rvert^2$ discards all phase, and multiplying by a wide matrix $\mathbf{W}_{\mathrm{mel}}$ collapses hundreds of FFT bins into `80` or `128` channels—an underdetermined system. For a tiny $2 \times 5$ matrix $\mathbf{W}_{\mathrm{mel}} = \begin{bmatrix} 0 & 1 & 0 & 0 & 0 \\ 0 & 0 & 1 & 1 & 0 \end{bmatrix}$, a normal power slice $\mathbf{p} = [0, 3, 5, 5, 2]^\top$ and one corrupted by a loud `99` whistle $\mathbf{p}' = [0, 3, 2, 8, 99]^\top$ produce the exact same output **`[3, 10]`**. Recovering audio from Mel features therefore requires a neural vocoder (Vol.2 Ch.12 / Vol.3 Ch.17) to hallucinate plausible phase and fine spectrum. Also remember: Mel projection compresses frequency only, leaving frame rate $f_s / H$ untouched.

Lower your volume first and compare two bundled Mel pseudo-inverse reconstructions exported at shared gain `0.6`: the 40-band HTK Mel pseudo-inverse with Griffin-Lim phase recovery ([ch02_mel_40bin_inv.wav](../codes/chapters/ch02/audio/ch02_mel_40bin_inv.wav)) preserves core vowel structure and intelligibility, whereas the coarse 8-band counterexample ([ch02_mel_8bin_coarse.wav](../codes/chapters/ch02/audio/ch02_mel_8bin_coarse.wav)) severely smears formants and harmonics across overly wide bands.

![Figure 2: Periodic Hann squared NOLA vs. 75% COLA envelope, 40-channel HTK Mel filterbank, and log-Mel spectrogram](../figures_en/fig02_ch00_stft_cola_mel.png)

Figure 2 connects the squared-COLA envelope to triangular Mel filters, where low-frequency triangles are razor thin and high-frequency triangles grow broad. Audio toolkits diverge on two details—the frequency-to-Mel warp and triangle height normalization—splitting into two incompatible conventions: **HTK** and **Slaney** (Auditory Toolbox / Librosa / Whisper):

$$
\begin{aligned}
m_{\mathrm{htk}}(f) &= 2595\,\log_{10}\!\left(1 + \frac{f}{700}\right), \\
m_{\mathrm{slaney}}(f) &=
\begin{cases}
\dfrac{3 f}{200}, & f < 1000\ \mathrm{Hz}, \\[6pt]
15 + \dfrac{27}{\ln 6.4}\ln\!\left(\dfrac{f}{1000}\right), & f \ge 1000\ \mathrm{Hz}
\end{cases}
\end{aligned}
\tag{2-12}
$$

Here $f \ge 0$ is physical frequency (`Hz`), $m_{\mathrm{htk}}(f)$ is the all-logarithmic HTK Mel scale, and $m_{\mathrm{slaney}}(f)$ is piecewise—strictly linear at `200/3 Hz/Mel` below `1,000 Hz` (`15.0 Mel`) and logarithmic with step $\ln(6.4)/27$ above `1,000 Hz`.

Placing $B_{\mathrm{mel}} + 2$ equally spaced Mel knots and inverting them to physical frequencies $f_0 < f_1 < \dots < f_{B_{\mathrm{mel}}+1}$ defines each triangle over $(f_m, f_{m+2})$, rising linearly to $f_{m+1}$ and falling back to zero. The two scales also normalize triangle peaks differently:

$$
H_m(f) = \gamma_m \cdot \max\!\left(0,\; \min\!\left(\frac{f - f_m}{f_{m+1} - f_m},\; \frac{f_{m+2} - f}{f_{m+2} - f_{m+1}}\right)\right),
\qquad
\gamma_m =
\begin{cases}
1, & \mathrm{HTK}, \\[4pt]
\dfrac{2}{f_{m+2} - f_m}, & \mathrm{Slaney}
\end{cases}
\tag{2-13}
$$

Here $f_m, f_{m+1}, f_{m+2}$ are the left edge, center, and right edge of filter $m$, $\gamma_m$ is the normalization gain, and $H_m(f)$ is the filter weight. Slaney's factor $\gamma_m = 2 / (f_{m+2} - f_m)$ cancels the triangle base width $(f_{m+2} - f_m)/2$, normalizing every filter's continuous area to **`1.0`**.

<a name="sec-2-4-2"></a>

### 2.4.2 45-Second Dead-Band Intuition and `16 kHz / 400 / 128-Mel` Diagnostics

Scaling front-ends up to `128` Mel channels (as in Whisper-large-v3 and Qwen-Audio) exposes a subtle trap called a **dead band**—an all-zero filterbank row that feeds a permanently constant dead channel into the neural network.

> **45-Second Mental Check (Why $\Delta f = 100\ \mathrm{Hz}$ Triggers a Dead Band)**: Set $f_s = 1{,}600\ \mathrm{Hz}$ and $N_{\mathrm{fft}} = 16$, so FFT bins sit every $\Delta f = f_s / N_{\mathrm{fft}} = \mathbf{100\ \mathrm{Hz}}$ (`0, 100, 200, ... Hz`). Now place a narrow low-frequency triangle with left foot at `15 Hz`, peak at `50 Hz`, and right foot at `85 Hz` (total width `70 Hz < 100 Hz`). Evaluating it on the discrete FFT grid gives `0` at `0 Hz`, `0` at `100 Hz`, and `0` everywhere else! Whenever a low Mel band becomes narrower than $\Delta f$ and slips between two adjacent FFT bins, that channel goes completely blind.

Applying [`codes/kernels/g02_mel_filterbank_diag.py`](../codes/kernels/g02_mel_filterbank_diag.py) (`diagnose_mel_filterbank`) to the real production configuration **`16 kHz / N_fft = 400 / 128-Mel`** gives exact diagnostics:

| Filterbank Setup (`16 kHz, 128-Mel`) | Bin Spacing $\Delta f$ | Band-0 Full Width | Dead-Band Count and Indices | Top/Bottom Octile Area Tilt | Measured White-Noise Quartile Tilt |
|---|---:|---:|---|---:|---:|
| **HTK (`N_fft = 400`, unit peak)** | `40.0 Hz` | **`27.89 Hz`** | **`4`: `[0, 3, 6, 13]`** | **`+9.59 dB` (`9.09×`)** | `+8.24 dB` |
| **Slaney (`N_fft = 400`, equal area)** | `40.0 Hz` | **`46.77 Hz`** | **`0` (`[]`)** | **`0.00 dB` (`1.00×`)** | `+0.05 dB` |
| **HTK (`N_fft = 1024`, zero-padded)** | `15.625 Hz` | `27.89 Hz` | **`0` (`[]`)** | `+9.59 dB` (tilt persists) | `+9.28 dB` |

Two engineering lessons stand out immediately. First, at `N_fft = 400` ($\Delta f = 40\ \mathrm{Hz}$), HTK's logarithmic low end squeezes Band 0 down to **`27.89 Hz < 40 Hz`**, knocking out **`4` dead bands at `[0, 3, 6, 13]`**; Slaney's linear low end widens Band 0 to **`46.77 Hz > 40 Hz`**, achieving **`0` dead bands**.

Second, even zero-padding HTK to `N_fft = 1024` eliminates dead bands without fixing spectral tilt: unit-peak weights ($\gamma_m = 1$) ignore widening high-frequency bases, leaving a **`9.09×` (`+9.5868 dB`, about `+9.59 dB`)** continuous area ratio between top and bottom octiles and imposing a `+8.24 dB` to `+9.28 dB` high-frequency tilt on flat white noise. Slaney equal-area normalization zeros out continuous tilt to **`0.00 dB`**, explaining why Whisper and modern pipelines lock both training and C++/ONNX inference strictly to Slaney Mel filters.

![Figure 9: HTK versus Slaney Mel frequency warp comparison and 40-band equal-peak versus equal-area white-noise gain tilt](../figures_en/fig09_ch02_htk_vs_slaney_mel.png)

Figure 9 quantifies both conventions on a 40-band Mel filterbank: the left panel marks Slaney's `1.0 kHz` linear-to-log breakpoint, while the right panel shows that mixing equal-peak HTK with equal-area Slaney injects a `10.76 dB` high-frequency white-noise gain tilt at Band 39 (`10.86 dB` vs. `0.10 dB`).

<a name="sec-2-4-3"></a>

### 2.4.3 Applying `G02`: The `G.711` Telephony Channel Black Hole Inside `16 kHz / 80-Mel`

Using `g02`'s exact knot calculator, we can quantify the notorious call-center degradation bug: what happens when `8 kHz` narrowband **`G.711`** audio (`300–3,400 Hz` passband) is upsampled to `16 kHz` and fed into a wideband `80-Mel` model?

- **Slaney `80-Mel` black hole (`32.5%` minimum)**: Under typical ASR high-pass cutoffs (`f_min = 50–80 Hz`), **`26 / 80` (`32.5%`)** filters have zero overlap with `[300, 3400] Hz` (left edge $\ge 3{,}400\ \mathrm{Hz}$ or right edge $\le 300\ \mathrm{Hz}$). With `f_min = 0 Hz` over `0–8 kHz` at `N_fft = 400`, zero-energy channels rise to `28 / 80` (`35.0%`), and out-of-band center channels reach `30 / 80` (`37.5%`: `8` below `300 Hz` and `22` above `3,400 Hz`).
- **HTK `80-Mel` black hole (up to `43.8%`)**: Because HTK packs low bands tighter and stretches high bands wider, **`35 / 80` (`43.75%`, roughly `43.8%`)** channels have centers outside `[300, 3400] Hz` (`11` below `300 Hz` and `24` above `3,400 Hz`, with `34 / 80` strictly zero-energy at `N_fft = 400`).

In short, an unadapted wideband `80-Mel` model receiving telephony audio loses **`32.5%` (Slaney `26/80`) to `43.8%` (HTK `35/80`)** of its input rows to a flat noise-floor black hole! Conv kernels trigger false edge responses along the `3.4 kHz` cliff while sibilants `/s/, /f/, /θ/` vanish. Production systems handle this either by injecting `G.711` bandlimiting into `15%–25%` of training data or by deploying a dedicated `8 kHz` telephony front-end.

Experiment interactively in **Sim-01** below to vary sample rate, STFT window length, and Mel scale while inspecting dead bands, bin spacing, and spectral tilt live:

<div class="sim-embed-card" data-sim-src="../assets/readme/lab/sim01_math_sampling_stft_rope.html?embed=1&amp;tab=mel_rf&amp;lang=en" data-sim-title="Sim-01 Math and Acoustics Kernel Lab: Aliasing, STFT Windows, Mel Dead Bands, and Receptive Fields">
  <div class="sim-embed-bar">
    <div class="sim-embed-info">
      Micro-Simulator: Sim-01 Acoustic Kernel Lab — Aliasing, STFT Windows, Mel Filterbanks, and Receptive Fields
      <span class="sim-embed-sub">Load on demand · Vary sample rate, STFT window (4 ms to 64 ms), and Mel settings to verify Equations 2-1, 2-9, and 2-12 interactively</span>
    </div>
    <div class="sim-embed-actions">
      <button type="button" class="sim-activate-btn" aria-expanded="false">Expand Interactive Micro-Simulator</button>
      <a href="../assets/readme/lab/sim01_math_sampling_stft_rope.html?tab=mel_rf&amp;lang=en" target="_blank" rel="noopener">Open in New Window</a>
    </div>
  </div>
  <div class="sim-embed-stage"></div>
</div>

---

<a name="sec-2-5"></a>

## 2.5 `[Foundational Acoustics Elective]` Source–Filter Cepstrum, LPC, Orthogonal MFCC (`G05`), and YIN Pitch Estimation (`G04`)

Although modern end-to-end models typically ingest `80/128-Mel` spectrograms or raw waveforms, three classical speech-science tools—**cepstrum and Linear Predictive Coding (LPC), orthogonal MFCCs, and YIN pitch ($f_0$) estimation**—remain vital in edge VADs, neural vocoder excitation modeling (LPCNet, SPARC), low-bitrate tonal evaluation, and sarcasm prosody diagnostics. This elective section pairs directly with kernels `G05` and `G04`.

<a name="sec-2-5-1"></a>

### 2.5.1 Source–Filter Model, Real Cepstrum, Levinson–Durbin LPC, and Orthogonal DCT-II MFCC (`G05`)

Human vowel production follows the **source–filter model**: airflow drives the vocal folds at fundamental frequency $f_0$, producing a periodic pulse-train excitation $e[n]$ (pitch), which then passes through the vocal tract resonance filter $h_{\mathrm{vt}}[n]$ (vowel identity and timbre). Time-domain convolution becomes frequency-domain multiplication: $X(e^{\mathrm{j}\omega}) = E(e^{\mathrm{j}\omega}) \cdot H_{\mathrm{vt}}(e^{\mathrm{j}\omega})$.

**Homomorphic Deconvolution via the Real Cepstrum**: Taking log magnitude converts multiplication into addition, $\ln\lvert X \rvert = \ln\lvert E \rvert + \ln\lvert H_{\mathrm{vt}} \rvert$. Applying an inverse DFT moves into the time-like **quefrency** domain $q$:

$$
c[q] = \frac{1}{N_{\mathrm{fft}}} \sum_{k=0}^{N_{\mathrm{fft}}-1}
       \ln\!\left(\max\!\left(\lvert X[k] \rvert,\, \varepsilon\right)\right)
       e^{\mathrm{j}\frac{2\pi}{N_{\mathrm{fft}}} k q}
\tag{2-14}
$$

Here $\lvert X[k] \rvert$ is the frame magnitude spectrum, $\varepsilon > 0$ prevents log underflow, $q$ is quefrency sample index, and $c[q]$ is the real cepstrum. Smooth vocal-tract formants $\ln\lvert H_{\mathrm{vt}} \rvert$ cluster at low quefrency ($q < 20$), whereas dense harmonic combs $\ln\lvert E \rvert$ spike sharply at pitch period $q_0 = f_s / f_0$. Running `real_cepstrum` in [`codes/kernels/g05_cepstrum_lpc_mfcc.py`](../codes/kernels/g05_cepstrum_lpc_mfcc.py) on a `16 kHz / 160 Hz` vocal-tract-filtered pulse train locks the pitch peak cleanly at $q_0 = 16{,}000 / 160 = \mathbf{100}$ samples.

**All-Pole Linear Prediction (LPC) and Levinson–Durbin Recursion**: Predicting the current sample from $p$ past samples, $\hat{x}[n] = -\sum_{k=1}^{p} a_k x[n - k]$, to minimize residual energy models the vocal tract as an all-pole filter $H(z) = 1 / (1 + \sum_{k=1}^{p} a_k z^{-k})$. Zeroing the gradient produces the symmetric Toeplitz **Yule–Walker equations** in terms of short-time autocorrelation $r[m] = \sum_n x[n] x[n+m]$:

$$
\sum_{k=1}^{p} a_k\, r\!\left[\lvert m - k \rvert\right] = -r[m], \qquad m = 1, 2, \dots, p
\tag{2-15}
$$

Here $a_1, \dots, a_p$ are predictor coefficients ($a_0 = 1$) and $r[m]$ is lag-$m$ autocorrelation. Exploiting Toeplitz symmetry, **Levinson–Durbin recursion** avoids $O(p^3)$ matrix inversion and solves in $O(p^2)$ for reflection (PARCOR) coefficients $k_m$, filter weights, and monotonically shrinking residual energy $E_m = E_{m-1}(1 - k_m^2)$.

> **Quick Hand Arithmetic (First-Order AR Check)**: Given autocorrelation $r = [4, 2]$ ($r[0] = 4, r[1] = 2$) at order $p = 1$, Equation `(2-15)` yields $a_1 \cdot 4 = -2$, so $k_1 = a_1 = \mathbf{-0.5}$ and minimum residual energy $E_1 = r[0](1 - k_1^2) = 4 \times (1 - 0.25) = \mathbf{3.0}$. Calling `levinson_durbin([4.0, 2.0], order=1)` in `g05_cepstrum_lpc_mfcc.py` matches identically; positive-definite autocorrelation guarantees $\lvert k_m \rvert < 1$, keeping all filter poles safely inside the unit circle for stable synthesis.

**Orthogonal DCT-II MFCC**: Applying an **orthogonal Type-II Discrete Cosine Transform (DCT-II)** to an $M$-band log-Mel frame $M_{\mathrm{mel}}[b, \ell]$ and retaining the first `13` low-quefrency terms yields classical **MFCCs**. Always include the piecewise orthonormal scaling factor $\alpha_c$:

$$
\mathrm{MFCC}[c, \ell] = \alpha_c \sum_{b=0}^{M-1} M_{\mathrm{mel}}[b, \ell]\,\cos\!\left(\frac{\pi c (2b + 1)}{2M}\right),
\qquad
\alpha_c =
\begin{cases}
\sqrt{\dfrac{1}{M}}, & c = 0, \\[8pt]
\sqrt{\dfrac{2}{M}}, & c = 1, \dots, C - 1
\end{cases}
\tag{2-16}
$$

Here $M$ is Mel channel count (typically `40`), $C \le M$ is kept cepstral order (typically `13`), $b$ indexes Mel bands, $c$ indexes cepstral coefficients, and $\alpha_c$ enforces row orthonormality. Omitting the special $c = 0$ factor $\sqrt{1/M}$ or $\sqrt{2/M}$ breaks $\mathbf{D}\mathbf{D}^\top = \mathbf{I}_C$ and skews total-energy scaling against higher dimensions. Calling `ortho_dct2_matrix(13, 40)` in `g05_cepstrum_lpc_mfcc.py` confirms $\max\lvert \mathbf{D}\mathbf{D}^\top - \mathbf{I}_{13} \rvert < 10^{-12}$ (float64 machine precision, `5 ulp`).

This also explains why deep neural networks favor `80/128-Mel` over `13`-D MFCCs: DCT-II originally decorrelated features for diagonal-covariance GMMs, but mixing all bands into global cosines destroys local frequency translation equivariance needed by 2D convolutions and drops fine high-frequency cues—though orthogonal MFCCs remain crisp and efficient for ultra-lightweight edge models.

<a name="sec-2-5-2"></a>

### 2.5.2 YIN Pitch ($f_0$) Estimation and the Cumulative Mean Normalized Difference Function (`G04`)

Mandarin lexical tones (*mā, má, mǎ, mà*), Chapter 1's sarcasm contrast (`303 Hz` vs. `139 Hz`), and TTS prosody evaluation all rely on accurate fundamental frequency $f_0$. Across this book, continuous flow-matching time is reserved for $\tau \in [0, 1]$, so discrete sample lag in pitch search is denoted **$k_{\mathrm{lag}}$** to prevent symbol collision.

Naive autocorrelation peak picking fails in two ways: zero lag is always maximal (letting small-lag ridges hide the true period), and harmonics or subharmonics trigger octave jumps (`150 Hz` misreported as `300 Hz` or `75 Hz`). The YIN algorithm (de Cheveigné and Kawahara, 2002) fixes both with two clean algebraic steps. First, replace autocorrelation with squared difference $d[k_{\mathrm{lag}}]$ (zero at any exact period $P$), then divide each $k_{\mathrm{lag}} \ge 1$ by its running mean to form the **Cumulative Mean Normalized Difference Function (CMNDF)** $d'[k_{\mathrm{lag}}]$:

$$
\begin{aligned}
d[k_{\mathrm{lag}}] &= \sum_{j=0}^{W-1} \left(x[j] - x[j + k_{\mathrm{lag}}]\right)^2, \\
d'[k_{\mathrm{lag}}] &=
\begin{cases}
1, & k_{\mathrm{lag}} = 0, \\[6pt]
\dfrac{d[k_{\mathrm{lag}}]}{\dfrac{1}{k_{\mathrm{lag}}} \sum_{u=1}^{k_{\mathrm{lag}}} d[u]}, & k_{\mathrm{lag}} \ge 1
\end{cases}
\end{aligned}
\tag{2-17}
$$

Here $W$ is the integration window ($W + k_{\max} \le L$), $k_{\mathrm{lag}} \in \{0, 1, \dots, k_{\max}\}$ is discrete sample lag, $d[k_{\mathrm{lag}}]$ is difference energy, and $d'[k_{\mathrm{lag}}]$ is the dimensionless CMNDF. Defining $d'[0] = 1$ blocks the zero-lag dip permanently; before reaching the first true period $P$, $d'[k_{\mathrm{lag}}]$ hovers near `1`, then plunges into a deep trough right at $k_{\mathrm{lag}} = P$.

> **Quick Hand Arithmetic (Period-`4` Square Wave)**: Take period-$4$ square wave $x = [1, 1, -1, -1, 1, 1, -1, -1, \dots]$ with window $W = 4$:
>
> - $k_{\mathrm{lag}} = 0$: $d[0] = 0$, so by definition $d'[0] = \mathbf{1.0}$;
> - $k_{\mathrm{lag}} = 1$: `2` of `4` terms flip sign, so $d[1] = 0 + 4 + 0 + 4 = 8$, running mean `8`, giving $d'[1] = \mathbf{1.0}$;
> - $k_{\mathrm{lag}} = 2$: half-period shift flips all `4` signs, so $d[2] = 16$, running mean `(8 + 16)/2 = 12`, giving $d'[2] = \mathbf{1.333}$;
> - $k_{\mathrm{lag}} = 3$: symmetric to lag `1`, $d[3] = 8$, running mean `10.67`, giving $d'[3] = \mathbf{0.75}$;
> - $k_{\mathrm{lag}} = 4$: exact period match gives $d[4] = \mathbf{0}$ and $d'[4] = \mathbf{0.0}$—exposing $P = 4$ cleanly!

When searching in code for the first local minimum below an absolute threshold (commonly `0.10`), always guard the valley walk with a **bounded loop `while k_lag + 1 <= k_max and cmndf[k_lag + 1] < cmndf[k_lag]`** so unvoiced frames or edge truncation never index out of bounds. To beat 1-sample pitch quantization (`2.5 Hz` per sample near `200 Hz` at `16 kHz`), fit a three-point parabola across $(y_{-1}, y_0, y_{+1}) = (d'[k_{\mathrm{lag}}-1], d'[k_{\mathrm{lag}}], d'[k_{\mathrm{lag}}+1])$ for sub-sample offset $\delta$:

$$
\delta = \frac{1}{2}\cdot\frac{y_{-1} - y_{+1}}{y_{-1} - 2 y_0 + y_{+1}},
\qquad
\hat{f}_0 = \frac{f_s}{k_{\mathrm{lag}} + \delta}
\tag{2-18}
$$

Here $\delta \in [-0.5, 0.5]$ is the sub-sample shift and $\hat{f}_0$ is estimated pitch (`Hz`). Running [`codes/kernels/g04_pitch_yin_cmndf.py`](../codes/kernels/g04_pitch_yin_cmndf.py) (`yin_cmndf` and `estimate_f0_yin`) confirms $d[4] = 0.0$ and $d'[4] = 0.0$ on the square wave, and recovers **`125.0047 Hz`** (`0.0047 Hz` error) and **`200.0130 Hz`** (`0.0130 Hz` error) on 4-harmonic voiced frames—two orders of magnitude tighter than a `0.5 Hz` threshold. Run `.venv/bin/python scripts/omni_lab.py toy 03` to hear how coarse pitch quantization flattens Mandarin four-tone contours.

---

<a name="sec-2-6"></a>

## 2.6 Bridging Classical Acoustic Front-Ends to Neural Networks: Numerical Stability and Causal Convolutions

By §2.5 we have purified raw sound into clean Mel or cepstral frames. As these tensors cross from classical signal processing into neural audio encoders, discrete codebooks, and omni-modal LLMs, two universal mathematical building blocks must be locked down on the spot: **half-precision stable Softmax and asymmetric KL divergence**, and **1D causal dilated convolutional receptive fields**.

<a name="sec-2-6-1"></a>

### 2.6.1 Half-Precision Stable Softmax, Gibbs' Inequality, and Asymmetric KL Divergence

Unnormalized output logits $\mathbf{z} \in \mathbb{R}^V$ can take arbitrary signs before temperature-scaled Softmax maps them to probabilities. In `float16`, the largest representable number is `65,504`, so $\ln 65{,}504 \approx \mathbf{11.09}$—a logit of just `12` overflows $e^{12} \approx 162{,}755$ to `Inf` and poisons the network with `NaN`. Subtracting the maximum logit $m = \max_j z_j$ leaves Softmax mathematically identical while capping the largest exponent at $e^0 = 1$:

$$
\begin{aligned}
p_i
&= \frac{e^{(z_i - m) / T_{\mathrm{temp}}}}
        {\sum_{j=1}^{V} e^{(z_j - m) / T_{\mathrm{temp}}}}, \\
\operatorname{LSE}(\mathbf{z})
&= m + \ln\!\left(\sum_{j=1}^{V} e^{z_j - m}\right),
\qquad \ln p_i = z_i - \operatorname{LSE}(\mathbf{z})
\end{aligned}
\tag{2-19}
$$

Here $\mathbf{z} \in \mathbb{R}^V$ is the logit vector, $m = \max_j z_j$ is its maximum entry, $T_{\mathrm{temp}} > 0$ is sampling temperature (low sharpens, high flattens), $p_i \in (0, 1]$ is normalized probability, and $\operatorname{LSE}(\mathbf{z})$ is Log-Sum-Exp (written for $T_{\mathrm{temp}} = 1$) preventing both overflow and $\ln(0)$ underflow. Compare $\mathbf{z} = [2, 2, 0]^\top$ against shifted $\mathbf{z}' = [102, 102, 100]^\top$: naive $e^{102}$ overflows immediately in `float16` and `float32`, whereas max-shifted logits become $[0, 0, -2]^\top$ and yield `[0.47, 0.47, 0.06]` cleanly. Across `152,000`-token omni vocabularies, summing `152,000` terms near `1` can still overflow `float16` (`65,504`), so always upcast denominator reductions and cross-entropy to `float32`.

To compare predicted distribution $\mathbf{q}$ against target distribution $\mathbf{p}$, we use **KL divergence** (rule of thumb: **in $D_{\mathrm{KL}}(\mathbf{A} \parallel \mathbf{B})$, the left distribution sets the averaging weights**):

$$
D_{\mathrm{KL}}(\mathbf{p} \parallel \mathbf{q})
= \sum_{i} p_i \ln\frac{p_i}{q_i}
= H(\mathbf{p}, \mathbf{q}) - H(\mathbf{p}) \ge 0
\tag{2-20}
$$

Here $H(\mathbf{p}) = -\sum_i p_i \ln p_i$ is entropy, $H(\mathbf{p}, \mathbf{q}) = -\sum_i p_i \ln q_i$ is cross-entropy, and non-negativity follows from Gibbs' inequality (zero iff $\mathbf{p} = \mathbf{q}$).

Swapping left and right yields reverse KL $D_{\mathrm{KL}}(\mathbf{q} \parallel \mathbf{p})$ with opposite behavior. Suppose a phrase has two equally natural prosodic readings forming bimodal target $\mathbf{p} = [0.49, 0.02, 0.49]^\top$, and compare broad bridge $\mathbf{q}_{\mathrm{broad}} = [0.34, 0.32, 0.34]^\top$ against mode-seeking $\mathbf{q}_{\mathrm{mode}} = [0.96, 0.02, 0.02]^\top$. Under **forward KL (supervised SFT)**, $\mathbf{q}_{\mathrm{mode}}$ pays a steep penalty for missing the right peak (`1.24` vs. `0.30`), so SFT averages over modes and risks blurred prosody. Under **reverse KL (RL regularization)**, $\mathbf{q}_{\mathrm{broad}}$ pays heavily for placing `0.32` mass in the low-density valley (`0.64` vs. `0.58`), driving the model to commit crisply to one mode.

<details>
<summary>Proof: Gibbs' Inequality D_KL(p ‖ q) ≥ 0 via Tangent-Line Bound</summary>

For any $u > 0$, concavity of $\ln u$ implies it lies strictly below its tangent line at $u = 1$, i.e., $\ln u \le u - 1$ (with equality iff $u = 1$). Let $S = \{i : p_i > 0\}$ and substitute $u_i = q_i / p_i$:

$$
-D_{\mathrm{KL}}(\mathbf{p} \parallel \mathbf{q}) = \sum_{i \in S} p_i \ln\frac{q_i}{p_i} \le \sum_{i \in S} p_i \left(\frac{q_i}{p_i} - 1\right) = \sum_{i \in S} q_i - \sum_{i \in S} p_i \le 1 - 1 = 0
$$

Multiplying by $-1$ proves $D_{\mathrm{KL}}(\mathbf{p} \parallel \mathbf{q}) \ge 0$, with equality iff $q_i = p_i$ for every $i \in S$.

</details>

![Figure 169: Cosine scores to numerically stable Softmax and asymmetric forward versus reverse KL divergence](../figures_en/svg/svg_ch00_softmax_kl.svg)

Figure 169 connects cosine scoring, temperature Softmax, and asymmetric KL on one visual guide, highlighting mode-covering forward KL versus mode-seeking reverse KL on the right.

<a name="sec-2-6-2"></a>

### 2.6.2 1D Causal Dilated Convolution Receptive Fields and the Mimi SEANet Ledger

Compressing `100 Hz` Mel spectrograms or `24 kHz` waveforms down to `12.5–50 Hz` tokens relies primarily on **1D causal dilated convolutions**. Because future audio has not arrived yet during streaming, layer $l$ (kernel width $k_l$, stride $s_l$, dilation $d_l$) pads **$(k_l - 1) d_l$ zeros strictly on the left** and `0` on the right. Adjacent inputs to layer $l$ already span cumulative stride $S_{l-1}$ raw samples, giving exact recursive receptive field $R_l$:

$$
p_l^{\mathrm{left}} = (k_l - 1) d_l, \qquad
S_l = S_{l-1}\, s_l, \qquad
R_l = R_{l-1} + (k_l - 1) d_l\, S_{l-1} \qquad (S_0 = R_0 = 1)
\tag{2-21}
$$

Here $l$ indexes layers, $p_l^{\mathrm{left}}$ is causal left padding (equivalently each layer's ring-buffer cache length during streaming), $S_l$ is cumulative downsampling stride (output rate $f_s / S_l$), and $R_l$ is historical receptive field in raw input samples (physical span $R_l / f_s$).

> **Quick Hand Arithmetic (3-Layer Dilated Stack, `wav2vec 2.0`, and `Mimi SEANet`)**:
>
> - **3-layer dilated stack ($k = 3, s = 1, d = [1, 2, 4]$)**: With unit stride, Equation `(2-21)` expands receptive field as $1 \to 3 \to 7 \to \mathbf{15}$ samples. Symmetric `padding="same"` peeks `+7` samples into the future and cracks chunk boundaries during live streaming; pure left padding `[2, 4, 8]` keeps the full `15`-sample span with zero future leakage.
> - **wav2vec 2.0 7-layer front-end (`16 kHz`, $d = 1$, strides `5, 2, 2, 2, 2, 2, 2`, kernels `10, 3, 3, 3, 3, 2, 2`)**: Total stride is $S_7 = 5 \times 2^6 = \mathbf{320}$ (**`50 Hz`**), and receptive field is $R_7 = 1 + 9 + 10 + 20 + 40 + 80 + 80 + 160 = \mathbf{400}$ samples (**`25 ms`**).
> - **Mimi `24 kHz` SEANet encoder**: The first 9 layers accumulate stride $S_9 = 4 \times 5 \times 6 \times 8 = 960$ (`25 Hz`, receptive field `2,360` samples). Layer 10's modest `(k = 3, s = 1)` tail conv multiplies by $S_9 = 960$ to add `1,920` samples (`80 ms`), expanding pure convolutional history to **`4,280` samples (`178.3 ms`)** before Layer 11's final `2×` downsample brings total stride to $S_{\mathrm{tot}} = 1{,}920$ (**`12.5 Hz`**).

![Figure 145: 3-layer dilated 1D convolution receptive field comparing symmetric same-padding leakage vs. causal left padding](../figures_en/fig145_concept_conv1d_causal_padding.png)

![Figure 3: Multi-stage convolutional receptive field and stride scaling across seven audio front-ends](../figures_en/fig03_ch00_conv_rf_scaling.png)

Figures 145 and 3 highlight a crucial streaming distinction: **historical receptive field is not streaming wait latency**. Strictly causal convolutions look backward using tiny ring buffers, so Mimi's `178.3 ms` history adds zero future wait; minimum framing latency is governed solely by total stride: $1{,}920 / 24{,}000 = \mathbf{80\ \mathrm{ms}}$. Lower your volume first and compare the bundled shared-gain (`0.6`) temporal stride pair—`50 Hz` (`20 ms` hop) block-average reconstruction ([ch02_stride_50hz.wav](../codes/chapters/ch02/audio/ch02_stride_50hz.wav)) versus the coarse `12.5 Hz` (`80 ms` hop) counterexample ([ch02_stride_12hz.wav](../codes/chapters/ch02/audio/ch02_stride_12hz.wav))—to hear how wide temporal strides smear consonant onsets and transients. Downstream causal scaled dot-product attention, GQA reuse, and 1D/3D RoPE / TMRoPE are detailed in [Appendix A](38_appendix-symbols-math.md) and Vol.2 Ch.12–13.

![Figure 90: Causal self-attention masking, grouped-query attention (GQA), and incremental KV-cache reuse](../figures_en/fig90_concept_causal_gqa.png)

Figure 90 previews the decoder primitives downstream of the causal convolutional stem: a lower-triangular causal mask blocks future frames on the left, grouped-query sharing compresses KV memory by `4×` (eight query heads sharing two KV groups) in the middle, and incremental KV-cache reuse cuts per-step decoding from $O(t^2)$ to $O(t)$ on the right.

---

<a name="sec-2-7"></a>

## 2.7 Chapter Summary, Toolchain Map, and Core Exercises

<a name="sec-2-7-1"></a>

### 2.7.1 Five Kernels, Micro-Toys, and Production Incident Map

We have traced sound across its entire pre-neural journey: digital packaging, hardware pathologies, STFT squared COLA, Mel dead bands and telephony black holes, classical cepstrum/pitch, and causal convolutions. Use the map below to jump straight to the matching diagnostic tool during production triage:

| Teaching Asset Path | Core Mechanism | Reproducible Numeric Anchors | Production Bug Diagnosed |
|---|---|---|---|
| [`g01_stft_cola_ola.py`](../codes/kernels/g01_stft_cola_ola.py) | Periodic vs. symmetric Hann squared COLA and WOLA ISTFT | `N=16, H=4` periodic flat `1.5` vs. symmetric ripple `1.4026–1.4099`; reconstruction error $< 10^{-12}$ (`2 ulp`) | Vocoder / enhancer periodic hum and frame gain ripple |
| [`g02_mel_filterbank_diag.py`](../codes/kernels/g02_mel_filterbank_diag.py) | `128-Mel` HTK/Slaney dead bands and `G.711` black hole | `16k/400/128-Mel` HTK `4` dead bands `[0,3,6,13]` and `+9.59 dB` tilt; `G.711` loses `32.5%–43.8%` | Train/serve Mel mismatch and telephony ASR collapse |
| [`g03_sro_clock_drift.py`](../codes/kernels/g03_sro_clock_drift.py) | Dual-crystal `62.5 ppm` drift and linear ASRC | `48,000 vs 48,003 Hz` drifts `540` samples in 3 min (`11.25 ms` / `180` taps); ASRC restores `+62.47 dB` ERLE | USB mic + speaker AEC losing lock after minutes |
| [`g04_pitch_yin_cmndf.py`](../codes/kernels/g04_pitch_yin_cmndf.py) | YIN pitch $f_0$ and bounded CMNDF trough search | `125 Hz` error `0.0047 Hz`, `200 Hz` error `0.0130 Hz` (lag denoted $k_{\mathrm{lag}}$) | Tonal octave jumps and unvoiced loop overruns |
| [`g05_cepstrum_lpc_mfcc.py`](../codes/kernels/g05_cepstrum_lpc_mfcc.py) | Real cepstrum, Levinson–Durbin LPC, orthogonal MFCC | AR(1) `r=[4,2]` gives `a1=-0.5, E1=3.0`; `13×40` DCT-II orthogonality error $< 10^{-12}$ (`5 ulp`) | Classical feature scale drift and unstable all-pole filters |
| `omni_lab.py toy 01 / 03` | Aliasing foldback, window uncertainty, Mandarin tone flattening | `4×` raw decimation artifacts; flattened $f_0$ loses lexical tones | Slicing-based downsampling and low-bitrate tonal collapse |

![Figure 88: Nine-volume hardcover learning roadmap and Thinker-First main track](../figures_en/fig88_concept_gate_roadmap.png)

Figure 88 places this acoustic front-end chapter within the nine-volume layout and charts three reader tracks—foundational learners, algorithm researchers, and real-time voice engineers—into perception, the Thinker backbone, duplex systems, and hands-on workshops.

<a id="sec-2-7-2"></a>
<a name="sec-2-7-2"></a>

### 2.7.2 Core Chapter Exercises (Quick Problem Overview)

Verify any kernel directly from the repository root via `.venv/bin/python -c "from codes.kernels import g01_stft_cola_ola as g; print(g.run_demo())"` (swapping `g01..g05`), and run the micro-toys via `.venv/bin/python scripts/omni_lab.py toy 01` and `toy 03`. Work through these six core exercises first (complete step-by-step solutions appear in the companion exercise workbook):

<a id="q-e02-01"></a>

1. **Core Problem 1 (PCM Asymmetric Divisor, Wrap-Around, and WAV Parsing)**: Given `int16` samples `-32768` and `+32767`, compute the out-of-range float produced by dividing `-32768` by `32767.0`, quantify the two's-complement wrap-around jump when adding `1` to `+32767` without saturation, and explain why skipping a hardcoded `44` bytes on a WAV containing `LIST/JUNK` chunks produces leading noise.

<a id="q-e02-02"></a>

2. **Core Problem 2 (4-Tap RIR Convolution and DC Blocker)**: Compute the linear convolution of dry pulse $x = [4, 1, 0, 0]$ with room response $h = [1,\; 0.5,\; 0.25]$ step by step via Equation `(2-6)`; then verify the steady-state DC response and `-3 dB` cutoff frequency of Equation `(2-5)` at `16 kHz` with $\alpha_{\mathrm{dc}} = 0.995$.

<a id="q-e02-03"></a>

3. **Core Problem 3 (`G03` Dual-Oscillator Clock Drift and ASRC)**: A speaker runs at `48,000 Hz` and a mic runs at `48,003 Hz`. Use Equation `(2-7)` to compute drift in `ppm`, cumulative samples and milliseconds after `3 min`, and equivalent taps at `16 kHz`; explain why a `128`-tap AEC loses lock and run `codes/kernels/g03_sro_clock_drift.py` to reproduce the ERLE recovery.

<a id="q-e02-04"></a>

4. **Core Problem 4 (`G01` Squared COLA Proof and Symmetric Counterexample)**: Using $\cos^2\theta = \frac{1 + \cos(2\theta)}{2}$, derive the squared-window sum for $N = 4$ periodic Hann at 50% ($H = 2$) and 75% ($H = 1$) overlap; then run `codes/kernels/g01_stft_cola_ola.py` at `N = 16, H = 4` to compare periodic versus symmetric ripple and WOLA round-trip error.

<a id="q-e02-05"></a>

5. **Core Problem 5 (`G02` `128-Mel` Dead Bands and `G.711` Black Hole)**: Using $\Delta f = f_s / N_{\mathrm{fft}}$, explain why `16 kHz / N_fft = 400 / 128-Mel` HTK creates four dead bands `[0, 3, 6, 13]` and `+9.59 dB` area tilt while Slaney has `0` dead bands; then run `codes/kernels/g02_mel_filterbank_diag.py` to verify the disabled channel fractions for `G.711` (`300–3,400 Hz`) entering `16 kHz / 80-Mel` (Slaney vs. HTK).

<a id="q-e02-06"></a>

6. **Core Problem 6 (`G04`/`G05` Elective Synthesis and Causal Receptive Field)**: Solve Levinson–Durbin by hand for $r = [4, 2]$ ($a_1, k_1, E_1$), write the orthonormal DCT-II factor $\alpha_c$ and check `13 × 40` orthonormality, hand-compute YIN $d[k_{\mathrm{lag}}]$ and CMNDF $d'[k_{\mathrm{lag}}]$ on a period-`4` square wave, and verify `wav2vec 2.0`'s stride `320` and `400`-sample receptive field via Equation `(2-21)`.

---

## References and Further Reading

1. **Cooley, J. W., & Tukey, J. W.** (1965). *An Algorithm for the Machine Calculation of Complex Fourier Series*. Mathematics of Computation, 19(90), 297–301.
2. **Harris, F. J.** (1978). *On the Use of Windows for Harmonic Analysis with the Discrete Fourier Transform*. Proceedings of the IEEE, 66(1), 51–83.
3. **Griffin, D. W., & Lim, J. S.** (1984). *Signal Estimation from Modified Short-Time Fourier Transform*. IEEE Transactions on Acoustics, Speech, and Signal Processing, 32(2), 236–243.
4. **Davis, S. B., & Mermelstein, P.** (1980). *Comparison of Parametric Representations for Monosyllabic Word Recognition in Continuously Spoken Sentences*. IEEE Transactions on ASSP, 28(4), 357–366.
5. **Slaney, M.** (1998). *Auditory Toolbox: A MATLAB Toolbox for Auditory Modeling Work* (Version 2). Interval Research Corporation Technical Report 1998-010.
6. **de Cheveigné, A., & Kawahara, H.** (2002). *YIN, a fundamental frequency estimator for speech and music*. The Journal of the Acoustical Society of America, 111(4), 1917–1930.
7. **Makhoul, J.** (1975). *Linear Prediction: A Tutorial Review*. Proceedings of the IEEE, 63(4), 561–580.
8. **ITU-T Recommendation G.711** (1988). *Pulse Code Modulation (PCM) of Voice Frequencies*. International Telecommunication Union.
9. **Valin, J.-M., Vos, K., & Terriberry, T.** (2012). *Definition of the Opus Audio Codec*. IETF RFC 6716.
10. **Radford, A., Kim, J. W., Xu, T., et al.** (2022). *Robust Speech Recognition via Large-Scale Weak Supervision* (Whisper). `arXiv:2212.04356`.
11. **Baevski, A., Zhou, H., Mohamed, A., & Auli, M.** (2020). *wav2vec 2.0: A Framework for Self-Supervised Learning of Speech Representations*. `arXiv:2006.11477`.
12. **Défossez, A., Mazaré, L., Orsini, M., et al.** (2024). *Moshi: a speech-text foundation model for real-time dialogue* (Mimi SEANet). `arXiv:2410.00037`.
