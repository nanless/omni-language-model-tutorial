# Companion Solutions · Chapter 2 · Digital Audio Containers, Hardware Clock Drift, and Classical Acoustic Features

🌐 [简体中文](../exercises/ex02_audio-io-physics-classical-features.md) ｜ **English**

> This standalone companion workbook (Volume VII) collects all **12** registered zero-GPU exercises (`E02-01`–`E02-12`) for [Chapter 2 · Digital Audio Containers, Hardware Clock Drift, and Classical Acoustic Features](../chapters_en/02_audio-io-physics-classical-features.md). It covers paper-and-pencil derivations and deterministic numerical verifications across §2.1–§2.6 and the chapter-end core exercises. All numbered equations use the dedicated solution namespace `S2-k` so they never collide with chapter equation numbers.
>
> - **Back to main chapter**: [Chapter 2 · Digital Audio Containers, Hardware Clock Drift, and Classical Acoustic Features](../chapters_en/02_audio-io-physics-classical-features.md)
> - **Batch verification command**: `python3 scripts/omni_lab.py run <cli_spec_id> --trace` (`E02-01`, `E02-02`, and `E02-05` also include student fill-in-the-blank checks via `omni_lab.py check <id> --lang en`)

## Core Equations and Exercise Quick Reference

These 12 exercises trace five computational threads: PCM quantization and container framing, dual-crystal clock drift, STFT/WOLA reconstruction, Mel filterbank diagnostics, and classical cepstral, LPC, pitch, and convolutional receptive-field math. We start with the two reference relations that govern quantization SNR and cumulative dual-crystal drift across multiple problems:

$$
\mathrm{SQNR}_{\mathrm{eff}} = 6.0206\,B_{\mathrm{bit}} + 4.7712 - \mathrm{CF}_{\mathrm{dB}}, \qquad
\Delta N_{\mathrm{drift}} = \frac{\Delta f_s}{f_{s,0}}\, f_{s,0}\, T_{\mathrm{call}} = \mathrm{SRO}_{\mathrm{ppm}} \times 10^{-6}\, f_{s,0}\, T_{\mathrm{call}}
\tag{S2-1}
$$

Here, $B_{\mathrm{bit}}$ denotes the uniform PCM bit depth, $\mathrm{CF}_{\mathrm{dB}}$ denotes the speech crest factor in $\mathrm{dB}$, $\Delta f_s = f_{s,\mathrm{mic}} - f_{s,\mathrm{spk}}$ is the capture-versus-playback sample-rate offset, $\mathrm{SRO}_{\mathrm{ppm}}$ is the relative clock skew in parts per million, and $T_{\mathrm{call}}$ is the call duration in seconds.

| Exercise | Tier and Type | Core Topic | CLI Replay ID | Student Check |
|---|---|---|---|---|
| [`E02-01`](#e02-01) | `T1` Warm-up · Hand calc | 12/24-bit PCM effective SQNR and dB scaling | `E00-01` | `omni_lab.py check E00-01 --lang en` |
| [`E02-02`](#e02-02) | `T2` Derivation · Lab | Periodic Hann 60% overlap NOLA vs. zero-overlap failure | `E00-04` | `omni_lab.py check E00-04 --lang en` |
| [`E02-03`](#e02-03) | `T1` Warm-up · Budget | 128-Mel spectral compression and frame-rate conservation | `E00-05` | — |
| [`E02-04`](#e02-04) | `T2` Derivation · Recurrence | DAC 44.1 kHz 5-stage stride frame rate and receptive field | `E00-06` | — |
| [`E02-05`](#e02-05) | `T1` Warm-up · Diagnostics | 128-Mel HTK/Slaney empty-bin trap and 1024-FFT fix | `E02-01` | `omni_lab.py check E02-01 --lang en` |
| [`E02-06`](#e02-06) | `T1` Warm-up · Lab | Hann-window STFT WOLA reconstruction and frequency grid | `E02-02` | — |
| [`E02-07`](#e02-07) | `T1` Warm-up · Budget | WAV/RIFF 44 B PCM container and bitrate accounting | `V3-E02-07` | — |
| [`E02-08`](#e02-08) | `T2` Derivation · Budget | Opus vs. MP3 framing and algorithmic lookahead delay | `V3-E02-08` | — |
| [`E02-09`](#e02-09) | `T2` Derivation · Lab | Dual-crystal 62.5 ppm SRO drift and linear ASRC recovery | `V3-E02-09` | — |
| [`E02-10`](#e02-10) | `T3` Lab · Derivation | STFT/ISTFT and periodic vs. symmetric Hann squared COLA | `V3-E02-10` | — |
| [`E02-11`](#e02-11) | `T3` Lab · Diagnostics | 128-Mel dead bins and G.711 narrowband channel loss | `V3-E02-11` | — |
| [`E02-12`](#e02-12) | `T3` Lab · Derivation | YIN CMNDF pitch, AR(1) LPC, and orthogonal DCT-II | `V3-E02-12` | — |

### Chapter-End Thought Exercises ↔ Companion CLI Solutions

| Chapter Prompt | Core Topic in Main Text | Matching CLI Solution | Coverage Note |
|---|---|---|---|
| [`q-e02-01`](../chapters_en/02_audio-io-physics-classical-features.md#q-e02-01) | PCM asymmetric divisor, two's-complement wrap-around, and WAV chunk parsing | [`E02-07`](#e02-07) | See end notes for `-32768/32767` overflow and wrap-around math |
| [`q-e02-02`](../chapters_en/02_audio-io-physics-classical-features.md#q-e02-02) | 4-tap RIR convolution and DC-blocking high-pass filter | End notes below | Standalone from CLI; step-by-step arithmetic and cutoff given below |
| [`q-e02-03`](../chapters_en/02_audio-io-physics-classical-features.md#q-e02-03) | `G03` dual-crystal clock drift and ASRC compensation | [`E02-09`](#e02-09) | Identical parameters (`62.5 ppm / 540 samples / +62.47 dB`) |
| [`q-e02-04`](../chapters_en/02_audio-io-physics-classical-features.md#q-e02-04) | `G01` squared COLA proof and symmetric-window counterexample | [`E02-10`](#e02-10) | Identical parameters (`N=4` and `N=16, H=4`) |
| [`q-e02-05`](../chapters_en/02_audio-io-physics-classical-features.md#q-e02-05) | `G02` `128-Mel` dead bins and `G.711` channel black hole | [`E02-05`](#e02-05), [`E02-11`](#e02-11) | End notes add the two-sided `300–3,400 Hz` passband count |
| [`q-e02-06`](../chapters_en/02_audio-io-physics-classical-features.md#q-e02-06) | `G04/G05` synthesis and `wav2vec 2.0` receptive field | [`E02-12`](#e02-12) | End notes add `13 × 40` DCT-II $\alpha_c$ and `wav2vec 2.0` field |

---

<a id="e02-01"></a>

### E02-01: Wide-Dynamic-Range 12/24-Bit PCM Effective SQNR and Decibel Scaling

- **Type / Difficulty**: Paper derivation and numerical verification (`T1` Warm-up)
- **Replay command**: `python3 scripts/omni_lab.py run E00-01 --trace` | **Student check**: `python3 scripts/omni_lab.py check E00-01 --lang en`

**Problem**: Assume natural speech has a crest factor of $\mathrm{CF}_{\mathrm{dB}} = 12.0\ \mathrm{dB}$. Compute the full-scale sine theoretical SQNR and the effective speech SQNR for `12-bit` and `24-bit` uniform PCM, and compare the decibel gain of a `4×` power increase versus a `4×` amplitude increase.

$$
\mathrm{SQNR}_{\mathrm{sine}} = 20\log_{10} 2 \cdot B_{\mathrm{bit}} + 10\log_{10}\!\left(\frac{3}{2}\right) \approx 6.0206\,B_{\mathrm{bit}} + 1.7609
\tag{S2-2}
$$

Here, $B_{\mathrm{bit}}$ denotes the quantization bit depth, and the constant $1.7609\ \mathrm{dB}$ comes from the $3/2$ ratio between sine power and uniform noise variance.

<details><summary>Show reference solution and numerical check</summary>

1. **Full-scale sine versus real-speech SQNR**: Uniform quantization uses step size $\Delta_q = 2 / 2^{B_{\mathrm{bit}}}$ and quantization noise variance $\sigma_q^2 = \Delta_q^2 / 12$. A full-scale sinusoid has mean-square power $1/2$, corresponding to a crest factor of $10\log_{10} 2 \approx 3.0103\ \mathrm{dB}$, which yields Eq. `(S2-2)`. Subtracting the crest-factor gap $\Delta_{\mathrm{CF}} = 12.0 - 3.0103 = 8.9897\ \mathrm{dB}$ from the sine ceiling reproduces Eq. `(S2-1)`.
2. **Numerical evaluation and CLI check**:
    - `12-bit`: full-scale sine `74.0081 dB`, effective speech `65.0184 dB`.
    - `24-bit`: full-scale sine `146.2553 dB`, effective speech `137.2656 dB` (an extra `12 bits` adds exactly `72.2472 dB`).
    - **Decibel conversion**: scaling power by `4×` yields $10\log_{10} 4 = +6.0206\ \mathrm{dB}$; scaling amplitude by `4×` increases power by `16×`, yielding $20\log_{10} 4 = +12.0412\ \mathrm{dB}$.

</details>

> **Common pitfall**: Real speech contains quiet pauses and sharp plosives that push its crest factor near `12 dB`. Blindly citing `6.02 B + 1.76 dB` overstates usable dynamic range by almost `9 dB`; always keep power ratios (`10 log10`) separate from amplitude ratios (`20 log10`).

---

<a id="e02-02"></a>

### E02-02: Periodic Hann WOLA at 60% Overlap (NOLA) vs. Zero-Overlap Failure

- **Type / Difficulty**: Signal analysis and numerical verification (`T2` Derivation)
- **Replay command**: `python3 scripts/omni_lab.py run E00-04 --trace` | **Student check**: `python3 scripts/omni_lab.py check E00-04 --lang en`

**Problem**: At $f_s = 16{,}000\ \mathrm{Hz}$, construct a `1,680`-sample test waveform $x[n] = \sin(2\pi\cdot 440 n/f_s) + 0.5\cos(2\pi\cdot 1{,}000 n/f_s)$ using a `400`-sample periodic Hann window and `400`-point FFT. Compare hop $H = 160$ (`9` frames, 60% overlap) against $H = 400$ (first `1,600` samples, zero overlap) by measuring the minimum squared-window sum and maximum absolute reconstruction error after discarding the first and last `400` boundary samples.

$$
W_2[n] = \sum_{m} w^2[n - mH] > 0, \qquad w_{\mathrm{Hann}}[k] = \frac{1}{2}\!\left(1 - \cos\frac{2\pi k}{N}\right)
\tag{S2-3}
$$

Here, $w[k]$ denotes the periodic Hann window of length $N = 400$, $H$ is the frame hop, and $m$ runs over all frame indices covering sample $n$.

<details><summary>Show reference solution and numerical check</summary>

1. **NOLA condition for WOLA inversion**: Weighted overlap-add divides each reconstructed sample $n$ by the accumulated squared-window envelope $W_2[n]$ in Eq. `(S2-3)`. Exact interior reconstruction only requires the nonzero overlap-add (NOLA) condition $W_2[n] > 0$, not a strictly flat constant envelope.
2. **Numerical verification**:
    - **60% overlap ($H = 160$)**: the complex spectrum has shape `(201, 9)`. Across the interior $400 \le n < 1{,}280$, $W_2[n]$ stays inside `[0.856762746, 1.018237254]`, bounded safely away from zero, and the maximum absolute reconstruction error is $< 10^{-12}$ (at the `float64` machine-precision floor).
    - **Zero overlap ($H = 400$)**: because $w_{\mathrm{Hann}}[0] = 0$, every frame boundary $n = 400k$ is covered by a single zero weight, forcing $W_2[400k] = 0$. Each `400`-sample block spans exactly `11` cycles of `440 Hz` sine and `25` cycles of `1,000 Hz` cosine, so $x[400k] = 0.5$ at every boundary; inversion zeroes those points, giving a maximum error of exactly `0.5`.

</details>

> **Common pitfall**: Do not mistake flat COLA for the sole prerequisite of exact WOLA inversion. Any strictly positive squared-window sum (NOLA) recovers the waveform to `float64` precision once normalized point-by-point, whereas zero overlap with a periodic Hann window punches irrecoverable zeroes at every frame edge.

---

<a id="e02-03"></a>

### E02-03: 128-Dim Log-Mel Spectral Compression Ratio and Frame-Rate Conservation

- **Type / Difficulty**: Dimensional accounting (`T1` Warm-up)
- **Replay command**: `python3 scripts/omni_lab.py run E00-05 --trace`

**Problem**: Project the `1,680`-sample `16 kHz` power spectrogram from `E02-02` ($N_{\mathrm{fft}} = 400, H = 160$) through a `128`-channel Mel filterbank matrix $\mathbf{W}_{\mathrm{mel}} \in \mathbb{R}^{128 \times F}$. Find the output matrix shape, per-frame frequency compression ratio, and output temporal frame rate.

<details><summary>Show reference solution and numerical check</summary>

1. **Frequency bins and frame count**: A real-valued `400`-point FFT produces $F = N_{\mathrm{fft}}/2 + 1 = 201$ non-negative frequency bins. Without padding, the frame count is $L = (1{,}680 - 400)/160 + 1 = 9$.
2. **Matrix projection and conservation**: Left-multiplying by $\mathbf{W}_{\mathrm{mel}} \in \mathbb{R}^{128 \times 201}$ compresses only the frequency axis from `201` down to `128` while leaving the time axis untouched. The output shape is `(128, 9)`, the spectral compression ratio is $201 / 128 \approx 1.5703\times$, and the frame rate stays strictly conserved at $16{,}000 / 160 = 100.0\ \mathrm{Hz}$ (`10.0 ms` hop).

</details>

> **Common pitfall**: Mel projection is a purely spectral linear compression and never lowers the temporal frame rate. Reducing time resolution requires downstream strided convolutions, frame stacking, or pooling.

---

<a id="e02-04"></a>

### E02-04: DAC 44.1 kHz Five-Stage Strided Backbone Frame Rate and Receptive Field

- **Type / Difficulty**: Convolutional recurrence derivation (`T2` Derivation)
- **Replay command**: `python3 scripts/omni_lab.py run E00-06 --trace`

**Problem**: Consider the five-stage causal 1D convolutional encoder of `DAC 44.1 kHz` with `(kernel, stride)` pairs `[(7, 1), (4, 2), (8, 4), (16, 8), (16, 8)]` and unit dilation $d_l = 1$ at every layer. Compute the total cumulative stride $S_5$, latent frame rate in `Hz`, and five-stage receptive field $R_5$ in both samples and milliseconds.

$$
R_l = R_{l-1} + (k_l - 1)\,d_l\,S_{l-1}, \qquad S_l = S_{l-1}\,s_l
\tag{S2-4}
$$

Here, $k_l$, $s_l$, and $d_l$ denote the kernel width, stride, and dilation of layer $l$, while $S_{l-1}$ is the cumulative stride entering that layer.

<details><summary>Show reference solution and numerical check</summary>

1. **Joint receptive-field and stride recurrence**: Starting from $R_0 = 1$ and $S_0 = 1$, propagate each layer via Eq. `(S2-4)`.
2. **Stage-by-stage trace**:
    - Layer 1 `(7, 1)`: $R_1 = 1 + 6\times 1 = 7$, $S_1 = 1$.
    - Layer 2 `(4, 2)`: $R_2 = 7 + 3\times 1 = 10$, $S_2 = 2$.
    - Layer 3 `(8, 4)`: $R_3 = 10 + 7\times 2 = 24$, $S_3 = 8$.
    - Layer 4 `(16, 8)`: $R_4 = 24 + 15\times 8 = 144$, $S_4 = 64$.
    - Layer 5 `(16, 8)`: $R_5 = 144 + 15\times 64 = 1{,}104$ samples, $S_5 = 512$.
3. **Physical conversion**: The latent frame rate is $44{,}100 / 512 = 86.1328\ \mathrm{Hz}$, and the receptive-field span is $1{,}104 / 44{,}100 = 25.0340\ \mathrm{ms}$.

</details>

> **Common pitfall**: Always multiply $(k_l - 1)d_l$ by the incoming stride $S_{l-1}$, not the post-layer stride $S_l$. Using $S_l$ inflates the receptive field by a factor of $s_l$ at every downsampling stage.

---

<a id="e02-05"></a>

### E02-05: 128-Channel HTK/Slaney Mel Empty-Bin Trap (`N_fft=256/400/512`) and `N_fft=1024` Fix

- **Type / Difficulty**: Spectral diagnostics (`T1` Warm-up)
- **Replay command**: `python3 scripts/omni_lab.py run E02-01 --trace` | **Student check**: `python3 scripts/omni_lab.py check E02-01 --lang en`

**Problem**: Set $B_{\mathrm{mel}} = 128$, $f_s = 16\ \mathrm{kHz}$, and passband `[0, 8,000] Hz`. Compute the full base width $W_0 = f_2 - f_0$ of triangular filter 0 under HTK and Slaney scales; determine the number of all-zero empty bands for $N_{\mathrm{fft}} \in \{256, 400, 512, 1024\}$; and compare the top-quarter to bottom-quarter mean energy ratio on flat white noise at `N_fft = 1024`.

<details><summary>Show reference solution and numerical check</summary>

1. **Empty-band criterion**: Triangular filter $b$ has open support $(f_b, f_{b+2})$. It collapses to an all-zero channel if and only if no integer DFT bin $k$ satisfies $f_b < k\Delta f < f_{b+2}$, where $\Delta f = f_s / N_{\mathrm{fft}}$.
2. **Base-width verification**:
    - HTK starts with a first step of `13.8088 Hz`, yielding a filter-0 base width of $W_{\mathrm{HTK},0} = 27.8901\ \mathrm{Hz}$.
    - Slaney maintains a constant linear step of `23.3828 Hz` below `1 kHz`, yielding a filter-0 base width of $W_{\mathrm{Slaney},0} = 46.7655\ \mathrm{Hz}$.
3. **Sweep across `N_fft`**: For $\Delta f \in \{62.5, 40.0, 31.25, 15.625\}\ \mathrm{Hz}$, HTK yields `14 / 4 / 1 / 0` dead bands, whereas Slaney yields `13 / 0 / 0 / 0`. Zero-padding to `N_fft = 1024` clears every empty band on both scales. On flat white noise, equal-area Slaney normalization produces a top-to-bottom quarter ratio of `1.001×`, while unnormalized HTK tilts high-frequency energy by `6.525×`.

</details>

> **Common pitfall**: The widely used `16 kHz / N_fft=400 / 128-Mel` front end sits right inside the HTK dead-band zone (`4` all-zero channels). Production pipelines should explicitly lock Slaney scaling or zero-pad to `N_fft = 512` or `1024`.

---

<a id="e02-06"></a>

### E02-06: Hann-Window STFT WOLA Exact Reconstruction and Frequency-Resolution Grid

- **Type / Difficulty**: Experimental verification (`T1` Warm-up)
- **Replay command**: `python3 scripts/omni_lab.py run E02-02 --trace`

**Problem**: Generate an `80`-frame vowel trajectory (`13,040` samples) at `16 kHz` and run STFT plus WOLA inversion with a `400`-point periodic Hann window and hop $H = 160$. Determine the complex spectrogram shape, maximum interior reconstruction error over `[400, N-400)`, and frequency bin spacing $\Delta f$ for $N_{\mathrm{fft}} \in \{256, 512, 1024\}$.

<details><summary>Show reference solution and numerical check</summary>

1. **Shape and reconstruction accuracy**: The single-sided spectrum contains $400/2 + 1 = 201$ bins and $(13{,}040 - 400)/160 + 1 = 80$ frames, giving shape `(201, 80)`. Dividing interior samples by $W_2[n]$ yields a maximum absolute error $< 10^{-12}$ (at the `float64` rounding floor).
2. **Frequency grid**: From $\Delta f = f_s / N_{\mathrm{fft}}$, `N_fft = 256`, `512`, and `1024` give bin spacings of `62.50 Hz`, `31.25 Hz`, and `15.625 Hz` (printed as `15.62 Hz` when rounded to two decimals).

</details>

> **Common pitfall**: Increasing $N_{\mathrm{fft}}$ via zero padding interpolates a finer DFT sampling grid and eliminates empty Mel bands, but it never narrows the physical main-lobe width set by the analysis window length.

---

<a id="e02-07"></a>

### E02-07: WAV/RIFF 44-Byte PCM Container and Bitrate/Duration Accounting

- **Type / Difficulty**: Engineering budget (`T1` Warm-up)
- **Replay command**: `python3 scripts/omni_lab.py run V3-E02-07 --trace`

**Problem**: Compare standard ASR PCM (`16 kHz / 16-bit / mono`) against studio-master PCM (`48 kHz / 24-bit / stereo`) in uncompressed bitrate, total bytes for a `10 s` canonical `44 B`-header WAV file, bitrate multiple, and header overhead fraction for the ASR profile.

$$
R_{\mathrm{pcm}} = f_s \cdot B_{\mathrm{bit}} \cdot C, \qquad S_{\mathrm{wav}} = 44 + f_s \cdot \frac{B_{\mathrm{bit}}}{8} \cdot C \cdot T_{\mathrm{dur}}
\tag{S2-5}
$$

Here, $f_s$ denotes the sample rate in `Hz`, $B_{\mathrm{bit}}$ is bits per sample, $C$ is the channel count, $T_{\mathrm{dur}}$ is duration in seconds, and `44` is the canonical minimal RIFF/WAV header size in bytes.

<details><summary>Show reference solution and numerical check</summary>

1. **Uncompressed PCM bitrate and container size**: Substitute each profile's sample rate, bit depth, channel count, and `10 s` duration into Eq. `(S2-5)`.
2. **Exact numerical check**:
    - ASR profile (`16 kHz / 16-bit / 1 ch`): bitrate `256,000 bps` (`256 kbps`), `10 s` payload `320,000 B`, total WAV size `320,044 B`, header share `0.013748%`.
    - Studio profile (`48 kHz / 24-bit / 2 ch`): bitrate `2,304,000 bps` (`2,304 kbps`), `10 s` payload `2,880,000 B`, total WAV size `2,880,044 B`.
    - **Bitrate ratio**: $(48/16)\times(24/16)\times(2/1) = 3 \times 1.5 \times 2 = 9.0\times$.

</details>

> **Common pitfall**: Never hard-skip `44` bytes in production WAV readers. Files carrying `LIST`, `JUNK`, or `bext` metadata chunks have headers longer than `44 B`; skipping a fixed offset reads ASCII metadata as PCM amplitudes and injects a burst of leading white noise. Always walk chunk headers until locating `data`.

---

<a id="e02-08"></a>

### E02-08: Opus vs. MP3 Framing and Algorithmic Lookahead Latency Budget

- **Type / Difficulty**: Streaming latency derivation (`T2` Derivation)
- **Replay command**: `python3 scripts/omni_lab.py run V3-E02-08 --trace`

**Problem**: A real-time voice link budgets less than `25 ms` for one-way codec algorithmic latency. Compare standard `Opus` (`20 ms` frame plus `2.5 ms` lookahead) against `MP3 Layer-III` (`1,152` samples per frame at `44.1 kHz` plus a minimum `576`-sample MDCT encoder delay), and compute the latency ratio.

$$
D_{\mathrm{algo}} = T_{\mathrm{frame}} + T_{\mathrm{lookahead}} = \frac{N_{\mathrm{frame}} + N_{\mathrm{enc}}}{f_s} \times 1000\ \mathrm{ms}
\tag{S2-6}
$$

Here, $N_{\mathrm{frame}}$ denotes samples per frame, $N_{\mathrm{enc}}$ denotes the filterbank and MDCT lookahead in samples, and $f_s$ is the sampling rate.

<details><summary>Show reference solution and numerical check</summary>

1. **Algorithmic delay decomposition**: Minimum one-way encoding delay equals one frame accumulation window plus inherent encoder lookahead, as given by Eq. `(S2-6)`.
2. **Numerical comparison and CLI check**:
    - **Opus**: $20.0 + 2.5 = 22.5\ \mathrm{ms}$, comfortably inside the `< 25 ms` interactive budget.
    - **MP3 Layer-III**: frame duration $1{,}152 / 44{,}100 = 26.1224\ \mathrm{ms}$ plus MDCT delay $576 / 44{,}100 = 13.0612\ \mathrm{ms}$ gives `39.1837 ms` minimum algorithmic delay (excluding bit reservoir and decoder buffering).
    - **Ratio**: MP3 incurs $39.1837 / 22.5 = 1.7415\times$ the algorithmic latency of Opus.

</details>

> **Common pitfall**: MP3's `1,152`-sample frame and MDCT delay break interactive latency budgets before network transit even begins, and encoder padding shifts start/end boundaries. Use Opus rather than MP3 for full-duplex speech transport.

---

<a id="e02-09"></a>

### E02-09: Dual-Crystal Sample-Rate Offset (`62.5 ppm`) and Linear ASRC Recovery

- **Type / Difficulty**: Hardware physics derivation and simulation (`T2` Derivation)
- **Replay command**: `python3 scripts/omni_lab.py run V3-E02-09 --trace`

**Problem**: A loudspeaker oscillator runs at a nominal `48,000 Hz`, while a USB microphone oscillator runs at `48,003 Hz`. Using Eq. `(S2-1)`, compute the relative frequency skew in `ppm`, the accumulated `48 kHz` sample and millisecond drift after `3 min`, and the equivalent tap shift in a `16 kHz` `128`-tap AEC filter; then verify ERLE before and after linear ASRC synchronization.

<details><summary>Show reference solution and numerical check</summary>

1. **Skew and cumulative drift**:
    - Relative skew: $\mathrm{SRO} = (48{,}003 - 48{,}000) / 48{,}000 \times 10^6 = 62.5\ \mathrm{ppm}$.
    - After `3 min` (`180 s`), `48 kHz` drift accumulates to $3 \times 180 = 540.0$ samples, or $540 / 48{,}000 = 11.25\ \mathrm{ms}$.
    - Downsampled to `16 kHz` for echo cancellation, this equals $540 / 3 = 180.0$ taps—exceeding the entire `128`-tap linear AEC impulse-response window so the primary echo peak slides off the filter and causes total unlock.
2. **ASRC recovery (kernel `g03_sro_clock_drift.py`)**: Without drift compensation, `ERLE = -4.2906 dB` (the adaptive filter diverges and amplifies residual echo). Adding linear asynchronous sample-rate conversion (ASRC) restores ERLE to `58.1768 dB`, delivering a net recovery gain of `+62.4675 dB`.

</details>

> **Common pitfall**: Even when both capture and playback advertise `48 kHz`, two independent crystals drifting by a few dozen `ppm` will break linear AEC within minutes. Always estimate SRO and apply ASRC before feeding the echo canceller.

---

<a id="e02-10"></a>

### E02-10: STFT/ISTFT and Periodic vs. Symmetric Hann Squared-COLA Check

- **Type / Difficulty**: Analytical derivation and kernel experiment (`T3` Lab)
- **Replay command**: `python3 scripts/omni_lab.py run V3-E02-10 --trace`

**Problem**: Compare the squared-window overlap envelope of a periodic Hann window at $(N=4, H=1)$ (75% overlap) versus $(N=4, H=2)$ (50% overlap). Next, compare steady-state ripple between periodic and symmetric Hann windows at $(N=16, H=4)$, and verify STFT/ISTFT reconstruction on a `512`-sample two-tone signal with $N_{\mathrm{fft}}=128, H=32$.

$$
w^2[k] = \frac{3}{8} - \frac{1}{2}\cos\!\left(\frac{2\pi k}{N}\right) + \frac{1}{8}\cos\!\left(\frac{4\pi k}{N}\right)
\tag{S2-7}
$$

Here, $k \in \{0,\dots,N-1\}$ indexes window samples, $3/8$ is the DC floor, and the second harmonic has spatial frequency $2/N$.

<details><summary>Show reference solution and numerical check</summary>

1. **Power-reduction identity**: Expanding the square of the periodic Hann window $w[k] = \frac{1}{2}(1 - \cos(2\pi k/N))$ via $\cos^2\theta = \frac{1 + \cos 2\theta}{2}$ yields Eq. `(S2-7)`. At $N=4, H=1$, four shifted copies cancel both first and second cosine harmonics identically, yielding a flat squared sum of $4 \times \frac{3}{8} = 1.5$ (strict squared COLA, ripple `0.0`). At $N=4, H=2$, only two frames overlap, so the second harmonic adds in phase and oscillates between `0.5` and `1.0` (ripple `0.5`, failing squared COLA).
2. **Periodic vs. symmetric comparison (kernel `g01_stft_cola_ola.py`)**:
    - At `N=16, H=4`, the periodic window achieves `0.0` steady-state squared ripple, while the symmetric window (denominator `N-1=15`) duplicates zero endpoints and leaks `0.007246` residual ripple.
    - On the `512`-sample test signal with `N_fft=128, H=32` and a periodic Hann window, STFT/ISTFT maximum absolute reconstruction error is $< 10^{-12}$ (at `float64` machine precision).

</details>

> **Common pitfall**: PyTorch and SciPy distinguish `periodic=True` (the right default for spectral analysis and COLA synthesis) from `periodic=False` (symmetric). Dropping a symmetric window into WOLA introduces subtle periodic amplitude modulation.

---

<a id="e02-11"></a>

### E02-11: 128-Mel HTK vs. Slaney Dead Bins and G.711 Narrowband Loss Diagnostics

- **Type / Difficulty**: Spectral diagnostics lab (`T3` Lab)
- **Replay command**: `python3 scripts/omni_lab.py run V3-E02-11 --trace`

**Problem**: Run `g02_mel_filterbank_diag.py` to reproduce the exact HTK versus Slaney dead-band indices and high-frequency area tilt at `16 kHz / N_fft=400 / 128-Mel`. Then compute how many channels—and what percentage—go dark when narrowband `G.711` telephony speech (upper cutoff `> 3,400 Hz`) enters a `16 kHz / 80-Mel` front end under Slaney and HTK scaling.

<details><summary>Show reference solution and numerical check</summary>

1. **128-Mel dead bins and area tilt**: At `16 kHz, N_fft=400` ($\Delta f = 40\ \mathrm{Hz}$), HTK produces `4` exact dead bins at indices `[0, 3, 6, 13]` and an unnormalized top-to-bottom octile area tilt of `+9.5868 dB`. Slaney produces `0` dead bins.
2. **Single-sided G.711 upper-cutoff loss**: Comparing each `80-Mel` center frequency against `3,400 Hz`:
    - **Slaney 80-Mel**: `22` channels sit above `3,400 Hz`, losing `27.5%` of the representation.
    - **HTK 80-Mel**: `24` channels sit above `3,400 Hz`, losing `30.0%` of the representation.

</details>

> **Common pitfall**: Simply upsampling narrowband telephone audio to `16 kHz` before feeding a wideband `80-Mel` encoder leaves nearly a third of top Mel bands permanently dark, severely degrading unvoiced fricative recognition unless narrowband augmentation or band masking is used during training.

---

<a id="e02-12"></a>

### E02-12: YIN CMNDF Pitch Estimation, AR(1) LPC, and Orthogonal DCT-II Verification

- **Type / Difficulty**: Classical acoustic algorithm verification (`T3` Lab)
- **Replay command**: `python3 scripts/omni_lab.py run V3-E02-12 --trace`

**Problem**: (1) Evaluate the YIN cumulative mean normalized difference function (CMNDF) on a period-`4` square wave and a `125 Hz` synthetic voiced signal, checking the zero valley and frequency error; (2) apply Levinson–Durbin recursion by hand to first-order autocorrelation $r = [4.0, 2.0]$ to find $a_1, k_1, E_1$; (3) verify the orthogonality error of a `13 × 13` orthonormal DCT-II matrix.

$$
d'[k_{\mathrm{lag}}] = \begin{cases} 1, & k_{\mathrm{lag}} = 0 \\ \dfrac{d[k_{\mathrm{lag}}]}{\frac{1}{k_{\mathrm{lag}}}\sum_{j=1}^{k_{\mathrm{lag}}} d[j]}, & k_{\mathrm{lag}} > 0 \end{cases}, \qquad
k_1 = -\frac{r[1]}{r[0]}, \quad a_1 = k_1, \quad E_1 = r[0](1 - k_1^2)
\tag{S2-8}
$$

Here, $d[k_{\mathrm{lag}}]$ denotes the squared difference function at lag $k_{\mathrm{lag}}$, $r[0]$ and $r[1]$ are zero-lag and lag-1 autocorrelations, $k_1$ is the first reflection coefficient, and $E_1$ is the residual prediction energy.

<details><summary>Show reference solution and numerical check</summary>

1. **YIN CMNDF and AR(1) Levinson–Durbin evaluation**: Apply Eq. `(S2-8)` to locate the CMNDF zero valley and compute the first-order linear-prediction parameters.
2. **Exact numerical check**:
    - **YIN pitch**: the period-`4` square wave drops to exactly `cmndf = 0.0` at $k_{\mathrm{lag}} = 4$; the `125 Hz` voiced signal estimates `125.004741 Hz`, an absolute error of just `0.004741 Hz`.
    - **AR(1) LPC**: substituting $r = [4, 2]$ yields $k_1 = -2/4 = -0.5$, $a_1 = -0.5$, and $E_1 = 4(1 - 0.25) = 3.0$.
    - **Orthonormal DCT-II**: $\max |\mathbf{D}\mathbf{D}^\top - \mathbf{I}_{13}| < 10^{-12}$, reaching the double-precision `float64` orthogonality limit.

</details>

> **Common pitfall**: YIN normalizes by the cumulative mean rather than taking the raw difference minimum specifically to prevent spurious zero-lag dips and octave errors. For orthonormal DCT-II, remember that row 0 scales by $\sqrt{1/N}$ while rows $c \ge 1$ scale by $\sqrt{2/N}$; omitting that factor breaks orthogonality.

---

## Chapter-End Thought-Exercise Notes

This section supplies paper-and-pencil derivations and parameter reconciliations for chapter-end prompts in [Chapter 2 §2.7.2](../chapters_en/02_audio-io-physics-classical-features.md#sec-2-7-2) that either stand outside the CLI suite or use extended boundary conventions.

- **[`q-e02-01`](../chapters_en/02_audio-io-physics-classical-features.md#q-e02-01) (PCM Asymmetric Divisor, Two's-Complement Wrap-Around, and WAV Chunk Parsing)**:
  <details><summary>Show supplementary notes and arithmetic</summary>

  1. **Asymmetric divisor overflow**: Signed `int16` spans `[-32768, +32767]`. Dividing by `32767.0` maps negative full scale to `-32768 / 32767.0 = -1.00003052`, breaching `[-1.0, 1.0]` and tripping downstream codec or audio-API assertions. Always normalize by `32768.0`.
  2. **Two's-complement wrap-around**: Without saturation clamping, `+32767 + 1` wraps straight to `-32768`, creating a single-sample jump of `65,535` (`2.0` full scale) and a harsh broadband click.
  3. **WAV chunk parsing**: WAV files with `LIST`, `JUNK`, or `bext` metadata exceed `44` bytes before PCM starts. Skipping a fixed `44 B` feeds ASCII header text into the audio buffer as loud leading noise; always walk chunk size fields until reaching `data`.

  </details>

- **[`q-e02-02`](../chapters_en/02_audio-io-physics-classical-features.md#q-e02-02) (4-Tap RIR Convolution and DC-Blocking High-Pass Filter)**:
  <details><summary>Show supplementary notes and arithmetic</summary>

  1. **Step-by-step linear convolution**: Convolving dry pulse $x = [4, 1, 0, 0]$ with $h = [1, 0.5, 0.25]$ via $y[n] = \sum_{m=0}^{2} h[m]x[n-m]$ yields `y[0] = 4`, `y[1] = 1 + 0.5 × 4 = 3.0`, `y[2] = 0 + 0.5 × 1 + 0.25 × 4 = 1.5`, `y[3] = 0.25 × 1 = 0.25`, and `0` thereafter, giving `[4.0, 3.0, 1.5, 0.25, 0.0, 0.0]`.
  2. **DC-blocker check**: Driving $y[n] = x[n] - x[n-1] + \alpha_{\mathrm{dc}} y[n-1]$ with constant bias $x[n] \equiv c$ zeroes the difference term, and pole $|\alpha_{\mathrm{dc}}| = 0.995 < 1$ decays steady-state output exponentially to `0`. Its `-3 dB` cutoff is $f_c \approx (1 - \alpha_{\mathrm{dc}})f_s / (2\pi) = 0.005 \times 16{,}000 / (2\pi) \approx 12.73\ \mathrm{Hz}$, well below the `60 Hz` male pitch floor.

  </details>

- **[`q-e02-05`](../chapters_en/02_audio-io-physics-classical-features.md#q-e02-05) (Two-Sided `300–3,400 Hz` G.711 Passband Black-Hole Convention)**:
  <details><summary>Show supplementary notes and arithmetic</summary>

  `E02-11` counts only upper-band cutoff above `3,400 Hz` (Slaney `22/80 = 27.5%`, HTK `24/80 = 30.0%`). Under the full two-sided telephony passband `300–3,400 Hz` inside `0–8 kHz`, channels whose center frequencies fall outside the passband total `30/80 = 37.5%` for Slaney (`8` below `300 Hz` plus `22` above `3,400 Hz`, or `26/80 = 32.5%` when `f_min = 50–80 Hz`) and `35/80 = 43.75%` for HTK (`11` below `300 Hz` plus `24` above `3,400 Hz`).

  </details>

- **[`q-e02-06`](../chapters_en/02_audio-io-physics-classical-features.md#q-e02-06) (`13 × 40` DCT-II Normalization $\alpha_c$ and `wav2vec 2.0` Seven-Layer Receptive Field)**:
  <details><summary>Show supplementary notes and arithmetic</summary>

  1. **Orthonormal DCT-II factors**: Row 0 (DC) takes $\alpha_0 = \sqrt{1/N}$ and rows $c \ge 1$ take $\alpha_c = \sqrt{2/N}$ (with $N = 40$), guaranteeing $\mathbf{D}\mathbf{D}^\top = \mathbf{I}_{13}$ for the truncated `13 × 40` matrix.
  2. **`wav2vec 2.0` seven-layer front end**: With kernels `(10, 3, 3, 3, 3, 2, 2)`, strides `(5, 2, 2, 2, 2, 2, 2)`, and unit dilations $d_l = 1$, total stride is $S_7 = 5 \times 2^6 = 320$ (`16 kHz / 320 = 50 Hz`). Incoming strides are `1, 5, 10, 20, 40, 80, 160`, so Eq. `(S2-4)` yields $R_7 = 1 + 9\times 1 + 2\times(5 + 10 + 20 + 40) + 1\times(80 + 160) = 1 + 9 + 150 + 240 = 400$ samples (exactly `25.0 ms`).

  </details>
