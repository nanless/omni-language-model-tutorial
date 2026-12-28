# Companion Workbook · Chapter 9 · Speaker Intelligence, Cocktail-Party Speech Separation, and Audio-Visual Lip-Reading

🌐 [简体中文](../exercises/ex09_speaker-diarization-tse-avsr.md) ｜ **English**

> This standalone solutions workbook (Volume VII) accompanies [Chapter 9 · Speaker Intelligence, Cocktail-Party Speech Separation, and Audio-Visual Lip-Reading](../chapters_en/09_speaker-diarization-tse-avsr.md). It covers all **12 zero-GPU exercises** (`E09-01`–`E09-12`), with every numerical result verified offline in pure NumPy against repository specimens.

## Quick Reference for All 12 Exercises

| Exercise | Tier | CLI Spec ID | Core Concept |
| :---: | :---: | :--- | :--- |
| [`E09-01`](#e09-01) | T4 | `E04-15` | Speaker cosine verification, AAM-Softmax, and EER/minDCF |
| [`E09-02`](#e09-02) | T4 | `E04-16` | Two-speaker PIT permutation-invariant loss vs. fixed order |
| [`E09-03`](#e09-03) | T4 | `E04-17` | Three-way DER decomposition and `16.67%` clustering floor |
| [`E09-04`](#e09-04) | T4 | `E04-18` | SOT onset serialization and `cpWER` vs. `tcpWER` audit |
| [`E09-05`](#e09-05) | T3 | `E21-02` | Log-Mel silence underflow and gradient explosion |
| [`E09-06`](#e09-06) | T3 | `E21-03` | HTK versus Slaney Mel-filterbank mismatch drift |
| [`E09-07`](#e09-07) | T3 | `E20-04` | Dry-cough transient vs. expiratory-wheeze harmonic probe |
| [`E09-08`](#e09-08) | T2 | `E20-08` | High-frequency Nyquist aliasing and Mel bandwidth broadening |
| [`E09-09`](#e09-09) | T2 | `V3-E09-09` | `G16` EER vs. minDCF, AS-Norm, and AAM-Softmax check |
| [`E09-10`](#e09-10) | T3 | `V3-E09-10` | `G17` 7-class Powerset, Hungarian cpWER, and overlap DER |
| [`E09-11`](#e09-11) | T3 | `V3-E09-11` | PSE enrolled-voiceprint cosine gating and SIR gain |
| [`E09-12`](#e09-12) | T4 | `V3-E09-12` | `Whisper-Flamingo` zero-init gate and YAML specimen check |

### Bidirectional Map: End-of-Chapter Questions and Workbook CLI Solutions

| Chapter Question | Mapped CLI Solution | Coverage and Notes |
| :---: | :---: | :--- |
| [`q-e09-01`](../chapters_en/09_speaker-diarization-tse-avsr.md#q-e09-01) | [`E09-01`](#e09-01) / [`E09-09`](#e09-09) | Same topic with `30° / 75°` binary angles; see notes below |
| [`q-e09-02`](../chapters_en/09_speaker-diarization-tse-avsr.md#q-e09-02) | [`E09-09`](#e09-09) | Exact match for Top-2 `AS-Norm` and enrollment caching |
| [`q-e09-03`](../chapters_en/09_speaker-diarization-tse-avsr.md#q-e09-03) | [`E09-09`](#e09-09) | Exact match for `DCF = 1.25` at `EER = 25%` and `minDCF = 0.25` |
| [`q-e09-04`](../chapters_en/09_speaker-diarization-tse-avsr.md#q-e09-04) | [`E09-10`](#e09-10) | Covers 7-class Powerset; `7×3` matrix and row decoding below |
| [`q-e09-05`](../chapters_en/09_speaker-diarization-tse-avsr.md#q-e09-05) | [`E09-03`](#e09-03) / [`E09-04`](#e09-04) / [`E09-10`](#e09-10) | Covers `cpWER / tcpWER / DER`; `DER = 150%` example below |
| [`q-e09-06`](../chapters_en/09_speaker-diarization-tse-avsr.md#q-e09-06) | [`E09-03`](#e09-03) (related) | Standalone AOSC exclusive purity score and $O(1)$ memory |
| [`q-e09-07`](../chapters_en/09_speaker-diarization-tse-avsr.md#q-e09-07) | [`E09-11`](#e09-11) (related) | Standalone identity FiLM and silence-aware negative loss |
| [`q-e09-08`](../chapters_en/09_speaker-diarization-tse-avsr.md#q-e09-08) | [`E09-12`](#e09-12) | Covers zero-init gate gradient; three-client checklist below |

---

<a id="e09-01"></a>

### E09-01: Speaker Cosine Verification, AAM-Softmax Angular Margin, and EER/minDCF

**Type**: T4 System · Exact Algorithm | **CLI**: `python3 scripts/omni_lab.py run E04-15 --trace`

**Problem**: Three unit-circle prototypes lie at `0° / 75° / 180°` and a class-0 embedding lies at `35°` ($s = 16.0$). (1) Compute self-cosine, loss at $m = 0$ and $m = 0.2\ \mathrm{rad}$, and net loss increment. (2) On seed `515` (`200` genuine / `400` impostor, $P_{\mathrm{tgt}} = 0.01$), verify `EER`, threshold $\eta^*$, and normalized `minDCF`.

$$
\mathcal{L}_{\mathrm{AAM}} = -\ln\frac{\exp\left(s\cos(\theta_y + m)\right)}{\exp\left(s\cos(\theta_y + m)\right) + \sum_{j \ne y}\exp(s\cos\theta_j)} \tag{S9-1}
$$

Here, $\theta_y$ denotes the angle (in radians) between the sample and its ground-truth prototype, $m \ge 0$ is the angular margin, $s > 0$ is the logit scale, and $\theta_j$ is the angle to impostor prototype $j$.

<details><summary>Worked Solution and Numerical Verification</summary>

Self-cosine is $\cos 35^\circ = \mathbf{0.819152}$ with zero-margin loss **`0.355948`**. Adding $m = 0.2\ \mathrm{rad}$ (`11.459°`) drops the target logit to `11.0219` below the impostor logit `12.2567`, raising loss to **`1.490109`** (net increment **`+1.134160`**). Sweeping seed `515` gives **`EER = 2.5%`** ($\eta^* = 0.5069$) and normalized **`minDCF = 0.29`**.

</details>

**Common Pitfall**: Angular margin $m$ is expressed in radians. When $\theta_y + m > \pi$, $\cos(\theta_y + m)$ reverses monotonicity, so implementations must add a monotonic linear tail guard to prevent gradient inversion.

---

<a id="e09-02"></a>

### E09-02: Two-Speaker PIT Permutation-Invariant Loss Versus Fixed-Order Collapse

**Type**: T4 System · Exact Algorithm | **CLI**: `python3 scripts/omni_lab.py run E04-16 --trace` | **Stub Check**: `python3 scripts/omni_lab.py check E04-16 --lang en`

**Problem**: In an 8-frame two-talker clip where speaker 0 is active on frames `0–4` and speaker 1 on `3–7` (overlap on `3, 4`), a network outputs accurate probabilities (`0.92 / 0.08`) with swapped channels. Compute fixed-order BCE versus PIT loss and their difference.

$$
\mathcal{L}_{\mathrm{PIT}} = \min_{\pi \in \mathfrak{S}_S}\frac{1}{ST}\sum_{s=1}^{S}\sum_{t=1}^{T}\mathrm{BCE}\left(\hat{y}_{\pi(s),t},\,y_{s,t}\right) \tag{S9-2}
$$

Here, $\mathfrak{S}_S$ denotes the symmetric group of all permutations over $S$ speakers, while $\hat{y}_{\pi(s),t}$ and $y_{s,t}$ represent permuted predictions and ground-truth labels.

<details><summary>Worked Solution and Numerical Verification</summary>

Fixed-order evaluation disagrees on 12 of 16 cells, inflating BCE to **`1.915142`**. PIT selects permutation `[1, 0]`, aligning every cell and dropping loss to $-\ln 0.92 = \mathbf{0.083382}$—a gap of **`1.831760`**.

</details>

**Common Pitfall**: Training multi-talker diarization with fixed slot order instead of PIT, Powerset, or arrival-order targets forces symmetric predictions to collapse toward `0.5`.

---

<a id="e09-03"></a>

### E09-03: Three-Way DER Decomposition and Single-Speaker Clustering Overlap Floor

**Type**: T4 System · Exact Algorithm | **CLI**: `python3 scripts/omni_lab.py run E04-17 --trace`

**Problem**: Across `100` frames where speaker 0 speaks on `0–59` and speaker 1 on `40–99` (`20` overlap frames), compare ideal single-speaker clustering against channel-swapped Powerset EEND across all three error terms and total `DER`.

$$
\mathrm{DER} = \frac{D_{\mathrm{miss}} + D_{\mathrm{fa}} + D_{\mathrm{conf}}}{D_{\mathrm{ref}}} \tag{S9-3}
$$

Here, $D_{\mathrm{miss}}$, $D_{\mathrm{fa}}$, and $D_{\mathrm{conf}}$ denote missed speech, false alarm, and speaker confusion durations, and $D_{\mathrm{ref}}$ is the sum of active durations across all reference speakers.

<details><summary>Worked Solution and Numerical Verification</summary>

Total reference speaker time is $D_{\mathrm{ref}} = 60 + 60 = \mathbf{120}$ frames. Ideal single-speaker clustering inevitably misses one speaker across all `20` overlap frames, yielding miss rate $20 / 120 = \mathbf{16.67\%}$, zero false alarm, zero confusion, and an unbreakable **`16.67%`** DER floor. Powerset EEND reaches `DER = 0.0%` after optimal mapping.

</details>

**Common Pitfall**: The DER denominator sums active speaking time over all speakers (`120` frames) rather than wall-clock audio length (`100` frames); do not miscalculate the floor as `20%`.

---

<a id="e09-04"></a>

### E09-04: SOT Onset Serialization and `cpWER` Versus `tcpWER` Collar Audit

**Type**: T4 System · Exact Algorithm | **CLI**: `python3 scripts/omni_lab.py run E04-18 --trace`

**Problem**: (1) Serialize `(2.1 s, B, "sure okay")`, `(0.5 s, A, "hello please start")`, and `(4.0 s, A, "thanks")` in SOT onset order. (2) Reference A says `"yes"` at `1.0 s` and `"done"` at `25.0 s`, while B says `"start now"` at `10.0 / 11.0 s`; hypothesis S1 emits `"yes"` / `"done"` at `24.5 / 25.5 s` and S2 emits `"start now"` at `10.1 / 11.2 s`. Compare `cpWER` against `tcpWER` at collar $\Delta = 5.0\ \mathrm{s}$.

<details><summary>Worked Solution and Numerical Verification</summary>

Onset-sorted SOT yields **`"hello please start <sc> sure okay <sc> thanks <eos>"`**. Because `cpWER` ignores timestamps, it reports a misleading **`0.0%`**. Under a `5.0 s` collar, `tcpWER` rejects `"yes"` drifted by `23.5 s` (`1` deletion + `1` insertion), exposing the true **`50.0%`** error over 4 reference words.

</details>

**Common Pitfall**: Reporting `cpWER` alone on long meetings hides tens-of-seconds timestamp drift; always pair it with time-constrained `tcpWER`.

---

<a id="e09-05"></a>

### E09-05: Log-Mel Silence Zero Underflow and Gradient Explosion

**Type**: T3 Experiment · Numerical Probe | **CLI**: `python3 scripts/omni_lab.py run E21-02 --trace`

**Problem**: For Mel energies $\mathbf{E} = [1.0, 0.25, 10^{-4}, 0.0]$, compare $\ln E$, $\ln(E + 10^{-12})$, and $\ln\max(E, 10^{-5})$ on silence log-value, derivative at $E = 0$, and $L_2$ CMVN drift on the first 3 voiced frames.

$$
\frac{\mathrm{d}}{\mathrm{d}E}\ln(E + \varepsilon)\Big|_{E=0} = \frac{1}{\varepsilon}, \qquad \frac{\mathrm{d}}{\mathrm{d}E}\ln\max(E, \varepsilon_c)\Big|_{E < \varepsilon_c} = 0 \tag{S9-4}
$$

Here, $E$ denotes Mel-band energy, $\varepsilon = 10^{-12}$ is an additive floor constant, and $\varepsilon_c = 10^{-5}$ is a lower clamping threshold.

<details><summary>Worked Solution and Numerical Verification</summary>

Raw $\ln 0 = -\infty$. Additive `1e-12` puts silence at **`-27.6310 nats`** with derivative exploding to **`1.0e12`**, pulling active-speech CMVN off by **`L2 = 0.825242`**. Lower clamping `max(E, 1e-5)` bounds silence at **`-11.5129 nats`**, shrinks dynamic range by `~2.4×`, and gives exact **`0.0`** dead-zone gradient.

</details>

**Common Pitfall**: Making an additive epsilon tiny creates sharper gradient spikes on digital silence and skews utterance-level CMVN; acoustic front ends should use lower clamping instead.

---

<a id="e09-06"></a>

### E09-06: HTK Versus Slaney Mel-Filterbank Mismatch Drift

**Type**: T3 Experiment · Numerical Probe | **CLI**: `python3 scripts/omni_lab.py run E21-03 --trace`

**Problem**: At `16 kHz / 512 FFT / 80-Mel`, compare HTK against area-normalized Slaney log-Mel spectra on a three-formant voiced frame (`700 / 1,200 / 2,500 Hz`, $f_0 = 140\ \mathrm{Hz}$) by band-center shift, $F_1$ peak index, and full-spectrum MAE.

<details><summary>Worked Solution and Numerical Verification</summary>

Band 10 center shifts from **`285.65 Hz`** (HTK) to **`409.63 Hz`** (Slaney), peaking at a **`262.15 Hz`** center mismatch at band 63. The `700 Hz` $F_1$ peak slides from band **21** to band **18**, and adding Slaney area normalization drives full-spectrum MAE up to **`3.4452 nats`**.

</details>

**Common Pitfall**: Matching a pretrained speaker or ASR front end requires pinning `htk` scale and `norm="slaney"` in addition to `n_mels` and `n_fft`.

---

<a id="e09-07"></a>

### E09-07: Dry-Cough Transient Versus Expiratory-Wheeze Narrowband Harmonic Probe

**Type**: T3 Experiment · Acoustic Probe | **CLI**: `python3 scripts/omni_lab.py run E20-04 --trace`

**Problem**: On `16 kHz` synthesized dry-cough and expiratory-wheeze waveforms exported with shared gain `0.9171`, measure excess kurtosis $\kappa_{\mathrm{ex}}$, crest factor, spectral flatness, and narrowband peak-to-median ratio (`dB`).

<details><summary>Worked Solution and Numerical Verification</summary>

Dry cough exhibits a sharp broadband burst: $\kappa_{\mathrm{ex}} = \mathbf{33.247}$, crest factor **`13.298`**, spectral flatness **`0.4535`**, and peak-to-median ratio `18.066 dB`. Expiratory wheeze forms a sustained `~450 Hz` narrowband oscillation: $\kappa_{\mathrm{ex}} = \mathbf{-0.452}$, crest factor `2.442`, spectral flatness **`0.0001`**, and peak-to-median ratio **`75.659 dB`**.

</details>

**Common Pitfall**: Diagnostic listening pairs must share one explicit export gain; per-file peak normalization destroys true loudness contrasts.

---

<a id="e09-08"></a>

### E09-08: High-Frequency Nyquist Aliasing and 80-Mel Bandwidth Broadening Theorem

**Type**: T2 Derivation · Exact Algorithm | **CLI**: `python3 scripts/omni_lab.py run E20-08 --trace`

**Problem**: (1) Compute local bandwidths of 80-bin HTK Mel (`0–8 kHz`) at `300 / 6,000 / 7,500 Hz`, the broadening ratio from `300 Hz` to `6 kHz`, and the `6 kHz` bandwidth of a `256`-bin `32 kHz` front end. (2) Compute aliased frequencies for `6.2 kHz @ 8 kHz` and `45 kHz @ 16 kHz`.

$$
\Delta f(f) \approx \frac{\ln 10}{2595}(700 + f)\Delta m, \qquad f_{\mathrm{alias}}(f; f_s) = \left|f - f_s\cdot\mathrm{round}\!\left(\frac{f}{f_s}\right)\right| \tag{S9-5}
$$

Here, $f$ denotes frequency (`Hz`), $\Delta m$ is the Mel step size, $f_s$ is sampling rate, and $f_{\mathrm{alias}}$ is the folded baseband artifact frequency.

<details><summary>Worked Solution and Numerical Verification</summary>

At 80 HTK Mel bins ($\Delta m \approx 35.06\ \mathrm{mel}$), local bandwidths are `31.11 / 208.44 / 255.11 Hz`, a **`6.70×`** broadening; upgrading to `256` bins at `32 kHz` tightens `6 kHz` resolution to **`82.70 Hz`**. Folded frequencies are $f_{\mathrm{alias}}(6200; 8000) = \mathbf{1{,}800.0\ \mathrm{Hz}}$ and $f_{\mathrm{alias}}(45000; 16000) = \mathbf{3{,}000.0\ \mathrm{Hz}}$.

</details>

**Common Pitfall**: Decimating without an anti-aliasing low-pass filter folds high-frequency energy directly into the sensitive `1.8–3.0 kHz` speech band, planting irreversible ghost harmonics.

---

<a id="e09-09"></a>

### E09-09: Speaker Verification `EER` vs. `minDCF` Divergence, `AS-Norm`, and `AAM-Softmax`

**Type**: T2 Derivation · Exact Algorithm | **CLI**: `python3 scripts/omni_lab.py run V3-E09-09 --trace`

**Problem**: Using `G16`, verify: (1) `EER`, `DCF@EER`, and optimal `minDCF` on 4 genuine scores `[0.4, 0.6, 0.8, 0.9]` and 4 impostors `[0.1, 0.2, 0.3, 0.5]` at $P_{\mathrm{tgt}} = 0.2, C_{\mathrm{miss}} = C_{\mathrm{fa}} = 1.0$; (2) Top-2 symmetric `AS-Norm` score and `AAM-Softmax` margin monotonicity.

$$
\mathrm{DCF}_{\mathrm{norm}}(\eta) = \frac{C_{\mathrm{miss}}P_{\mathrm{tgt}}P_{\mathrm{miss}}(\eta) + C_{\mathrm{fa}}(1-P_{\mathrm{tgt}})P_{\mathrm{fa}}(\eta)}{\min\left(C_{\mathrm{miss}}P_{\mathrm{tgt}},\,C_{\mathrm{fa}}(1-P_{\mathrm{tgt}})\right)}, \qquad s_{\mathrm{AS}} = \frac{1}{2}\left(\frac{s-\mu_e}{\sigma_e} + \frac{s-\mu_t}{\sigma_t}\right) \tag{S9-6}
$$

Here, $\eta$ denotes the decision threshold, $P_{\mathrm{miss}}$ and $P_{\mathrm{fa}}$ are miss and false-accept rates, and $(\mu_e, \sigma_e), (\mu_t, \sigma_t)$ denote Top-$K$ impostor cohort statistics at enrollment and test time.

<details><summary>Worked Solution and Numerical Verification</summary>

At `EER = 25.0%`, `dcf_at_eer = 1.25`—worse than rejecting every trial (`1.0`). Moving the threshold to **`0.55`** achieves zero false accepts and `0.25` miss rate, giving **`minDCF = 0.25`**. Top-2 `AS-Norm` evaluates identically to **`3.5`**, and adding angular margin strictly increases `AAM-Softmax` loss.

</details>

**Common Pitfall**: Deploying the `EER` threshold directly in low-prior access control yields `actDCF > 1.0` (worse than always rejecting); calibrate operating thresholds on an independent development set for true business costs.

---

<a id="e09-10"></a>

### E09-10: 7-Class Powerset Encoding, Hungarian `cpWER`, and Overlap `DER`

**Type**: T3 Experiment · Exact Algorithm | **CLI**: `python3 scripts/omni_lab.py run V3-E09-10 --trace`

**Problem**: Using `G17`, verify: (1) Powerset class count for $S = 3$ local speakers and maximum simultaneous overlap $K = 2$; (2) Hungarian `cpWER` on the swapped two-speaker example; and (3) three-way `DER` on the 4-second clip containing 1 second of overlap.

$$
C_{\mathrm{pow}}(S, K) = \sum_{r=0}^{K}\binom{S}{r} \tag{S9-7}
$$

Here, $S$ denotes maximum local window speakers, $K$ is maximum simultaneously active speakers, and $C_{\mathrm{pow}}$ is the mutually exclusive multiclass head cardinality.

<details><summary>Worked Solution and Numerical Verification</summary>

Powerset cardinality is $\binom{3}{0} + \binom{3}{1} + \binom{3}{2} = \mathbf{7}$ classes. Optimal Hungarian permutation leaves `1/4` word errors, giving **`cpWER = 0.25`**. Across the 4-second clip (`1.0 s` miss, `1.0 s` false alarm, `1.0 s` confusion), total **`DER = 3.0 / 4.0 = 0.75`**.

</details>

**Common Pitfall**: Never pool speaker embeddings over frames classified as two-speaker overlap by Powerset; blended frames corrupt downstream `VBx` clustering centroids.

---

<a id="e09-11"></a>

### E09-11: Personalized Speech Enhancement (PSE) Cosine Gating and SIR Gain

**Type**: T3 Experiment · Mechanism Simulation | **CLI**: `python3 scripts/omni_lab.py run V3-E09-11 --trace`

**Problem**: Pass unit-normalized target and interferer embeddings against enrollment vector `[0.8, 0.6, 0, 0]` through smooth sigmoid gate $\sigma(12(c - 0.45))$, computing cosines, retention gains, and single-frame `SIR Gain`.

$$
g(c) = \frac{1}{1 + \exp\left(-\kappa(c - \tau)\right)}, \qquad \Delta\mathrm{SIR}_{\mathrm{dB}} = 20\log_{10}\!\left(\frac{g(c_{\mathrm{tgt}})}{g(c_{\mathrm{int}})}\right) \tag{S9-8}
$$

Here, $c$ denotes speaker cosine similarity, $\tau = 0.45$ and $\kappa = 12.0$ are gate threshold and slope, $g(c)$ is amplitude retention, and $\Delta\mathrm{SIR}_{\mathrm{dB}}$ is signal-to-interference ratio gain.

<details><summary>Worked Solution and Numerical Verification</summary>

Target similarity is **`0.997552`** with gate retention **`0.998601`** (`> 95%`); interferer similarity is **`0.04`** with gate **`0.007246`**, delivering **`42.7856 dB`** of single-frame SIR improvement.

</details>

**Common Pitfall**: Training PSE purely with `SI-SDR` fails on target-silent segments where clean target energy vanishes; always add a silence-aware negative loss to suppress interferer bleed.

---

<a id="e09-12"></a>

### E09-12: AVSR `Whisper-Flamingo` Zero-Initialized Gate and YAML Specimen Check

**Type**: T4 System · Config and Gradient Audit | **CLI**: `python3 scripts/omni_lab.py run V3-E09-12 --trace`

**Problem**: Verify forward identity error and gradient of $\tanh(\alpha_g)$ at $\alpha_0 = 0.0$ in `Whisper-Flamingo`, and inspect [`20_whisper_flamingo_av_en_xlarge.yaml`](../assets/configs/specimens/20_whisper_flamingo_av_en_xlarge.yaml) for backbone identity and maximum audio length.

$$
\mathbf{h}_{\mathrm{out}} = \mathbf{h}_a + \tanh(\alpha_g)\,\mathbf{h}_v, \qquad \frac{\partial\tanh(\alpha_g)}{\partial\alpha_g}\Big|_{\alpha_g=0} = \mathrm{sech}^2(0) = 1.0 \tag{S9-9}
$$

Here, $\mathbf{h}_a$ and $\mathbf{h}_v$ denote audio and lip-motion visual hidden states, and $\alpha_g$ is the zero-initialized gating scalar.

<details><summary>Worked Solution and Numerical Verification</summary>

Since $\tanh(0) = \mathbf{0.0}$, maximum deviation from the pure-audio backbone is **`0.0`**, while $\mathrm{sech}^2(0) = \mathbf{1.0}$ keeps backward gradients fully open. The YAML specimen reports `yaml_backbone = large-v2` and `yaml_audio_max_length_samples = 240000` (`15.0 s` at `16 kHz`).

</details>

**Common Pitfall**: Using `sigmoid(0) = 0.5` injects untrained visual noise into the audio backbone at step 0, whereas $\alpha_g^2$ has zero derivative at the origin and freezes the visual branch.

---

## Supplementary Notes on End-of-Chapter Questions

<details>
<summary>Expand Supplementary Notes on Chapter 9 End-of-Chapter Questions</summary>

- **`q-e09-01` (`30° / 75°` Binary Hand Check and Linear Tail)**: Sample 0 has target angle $30^\circ$ (impostor $60^\circ$), giving zero-margin logits `(13.8564, 8.0000)` and loss `0.002857`; with $m = 0.2\ \mathrm{rad}$, target logit drops to `11.9908` and loss rises to `0.018315`. Sample 1 has target angle $15^\circ$ (impostor $75^\circ$), with losses `0.000012` and `0.000038`. Batch mean loss climbs from **`0.001435`** to **`0.009177`**. Once $\theta + m > \pi$, $\cos(\theta + m)$ increases with $\theta$, so omitting a monotonic linear tail pushes hard examples away from their true prototype.
- **`q-e09-02` (Step-by-Step Top-2 `AS-Norm`)**: Enrollment Top-2 scores `[0.00, 0.40]` give $\mu_e = 0.20, \sigma_e = 0.20, z_e = (0.80 - 0.20) / 0.20 = \mathbf{3.0}$. Test Top-2 scores `[0.30, 0.50]` give $\mu_t = 0.40, \sigma_t = 0.10, z_t = (0.80 - 0.40) / 0.10 = \mathbf{4.0}$. Symmetric score is $s_{\mathrm{AS}} = (3.0 + 4.0) / 2 = \mathbf{3.5}$. Caching $(\mu_e, \sigma_e)$ at enrollment removes cohort scans on the enrollment side during live verification.
- **`q-e09-04` (Powerset `7×3` Matrix and Row Decoding)**: The 7 rows correspond to `(), (0,), (1,), (2,), (0,1), (0,2), (1,2)` as a `7×3` binary indicator matrix. The peak at class 4 `(0,1)` (`0.76`) decodes to hard activity **`[1, 1, 0]`**; summing columns gives soft marginals `0.08 + 0.76 + 0.04 = 0.88` (speaker 0), `0.07 + 0.76 + 0.02 = 0.85` (speaker 1), and `0.02 + 0.04 + 0.02 = 0.08` (speaker 2). Because two speakers overlap, the pure single-talker mask is **`False`**; pooling this frame blends both voices and pulls `VBx` cluster centers toward a false midpoint.
- **`q-e09-05` (Minimal `DER = 150%` Counterexample)**: Because DER sums miss, false alarm, and confusion over total reference speaking time, take a `3 s` clip where speaker 0 speaks only on `[0, 2) s` ($D_{\mathrm{ref}} = 2\ \mathrm{s}$). If a system misses `[0, 2) s` entirely ($D_{\mathrm{miss}} = 2\ \mathrm{s}$) and triggers false speech on silent `[2, 3) s` ($D_{\mathrm{fa}} = 1\ \mathrm{s}$), total $\mathrm{DER} = (2 + 1 + 0) / 2 = \mathbf{150\%}$.
- **`q-e09-06` (AOSC Exclusive Purity Score)**: Using $u_t(0) = \ln p_{t,0} + \sum_{j \ne 0}\ln(1 - p_{t,j})$, pure solo frame A scores $\ln 0.92 + \ln 0.98 + 2\ln 0.99 \approx \mathbf{-0.1237}$, whereas overlapped frame B plunges to **`-2.2237`** due to $\ln(1 - 0.88) \approx -2.1203$. During `FIFO` overflow, AOSC evicts overlapped frames first and preserves per-speaker quota $m_s$ of pure frames, holding `FIFO + AOSC` memory constant at `31.04 s` ($O(1)$) while maintaining arrival order `spk-0`–`spk-3`.
- **`q-e09-07` (Identity FiLM and Silence-Aware Negative Loss)**: When the target is silent ($\mathbf{s} = \mathbf{0}$), `SI-SDR` projection and SNR are undefined and gradients collapse; silence-aware negative loss adds $\tau_{\mathrm{sil}}\|\mathbf{x}\|_2^2$ to stabilize the denominator and actively suppress residual interferer energy. FiLM modulates channels via $(\mathbf{1} + \boldsymbol{\gamma}) \odot \mathbf{H} + \boldsymbol{\beta}$ initialized at $\boldsymbol{\gamma}_0 = \boldsymbol{\beta}_0 = \mathbf{0}$ (exact identity) using one static enrollment vector with zero KV cache, whereas frame Cross-Attention requires maintaining cross-modal KV states and extra memory bandwidth inside block-causal UDiT.
- **`q-e09-08` (Three-Client Architecture and Compliance Checklist)**: For 6-person offline roundtable minutes, pick `Powerset EEND + VBx` or `DiariZen` audited with `tcpWER`. For high-noise in-car navigation, deploy low-latency causal enrolled-voiceprint PSE (block-causal UDiT with silence-aware negative loss). For an AI teaching tablet with a front camera, select zero-init gated AVSR (`Whisper-Flamingo`), falling back to streaming PSE when camera-less and auditing backbone and front-end licenses individually.

</details>
