# Companion Workbook · Chapter 10 · General Soundscapes, Sound Event Detection, Music Understanding, and LALM Evolution

🌐 [简体中文](../exercises/ex10_general-audio-sed-music-lalm.md) ｜ **English**

> This standalone solutions workbook (Volume VII) accompanies [Chapter 10 · General Soundscapes, Sound Event Detection, Music Understanding, and LALM Evolution](../chapters_en/10_general-audio-sed-music-lalm.md). It covers all **11 registered zero-GPU exercises** (`E10-01`–`E10-11`, spanning CLAP contrastive learning, SED metric decoupling, temporal order blindness, transient pulse-counting collapse, SER prosodic cues, CQT frequency grids, five LALM perception blind spots, CLAP reversal invariance, and four weakly supervised SED pooling operators). Every value is verified offline in pure NumPy.

## Quick Reference for All 11 Exercises

| Exercise | Tier | CLI Runner (`python3 scripts/omni_lab.py run ... --trace`) | Core Concept |
| :---: | :---: | :--- | :--- |
| [`E10-01`](#e10-01) | T1 | `E07-01` | CLAP symmetric InfoNCE and orthogonal degenerate limit |
| [`E10-02`](#e10-02) | T3 | `E07-02` | CLAP hypersphere tangent gradient and temperature sweep |
| [`E10-03`](#e10-03) | T3 | `E07-03` | Zero-shot 6-class audio retrieval and near-synonym margin |
| [`E10-04`](#e10-04) | T1 | `E07-04` | Clip-level mAP versus frame-level SED metric decoupling |
| [`E10-05`](#e10-05) | T3 | `E07-05` | Temporal order-blindness probe ($A\to B$ vs. $B\to A$) |
| [`E10-06`](#e10-06) | T1 | `E07-06` | Fast transient pulse counting collapse under heavy pooling |
| [`E10-07`](#e10-07) | T3 | `E07-07` | Prosodic feature extraction on three controlled SER tracks |
| [`E10-08`](#e10-08) | T1 | `V3-E10-08` | CQT logarithmic frequency grid and semitone resolution |
| [`E10-09`](#e10-09) | T2 | `V3-E10-09` | Five LALM perceptual blind-spot diagnostic checklist |
| [`E10-10`](#e10-10) | T2 | `V3-E10-10` | CLAP mean-pooling reversal blindness vs. position weights |
| [`E10-11`](#e10-11) | T3 | `V3-E10-11` | Four temporal pooling operators for weakly supervised SED |

### Bidirectional Map: End-of-Chapter Questions and Workbook CLI Solutions

| Chapter Question | Mapped CLI Solution | Coverage and Notes |
| :---: | :---: | :--- |
| [`q-e10-01`](../chapters_en/10_general-audio-sed-music-lalm.md#q-e10-01) | Standalone notes below | Hand calculation of `AST` patches and `PaSST` Patchout ratio |
| [`q-e10-02`](../chapters_en/10_general-audio-sed-music-lalm.md#q-e10-02) | [`E10-04`](#e10-04) / [`E10-11`](#e10-11) | Same topic with 4-frame gradient signs and `PSDS1 = 0` case |
| [`q-e10-03`](../chapters_en/10_general-audio-sed-music-lalm.md#q-e10-03) | [`E10-01`](#e10-01) / [`E10-05`](#e10-05) / [`E10-10`](#e10-10) | Covers CLAP temperature and reversal; $T = 1.0 / 0.1$ below |
| [`q-e10-04`](../chapters_en/10_general-audio-sed-music-lalm.md#q-e10-04) | [`E10-06`](#e10-06) / [`E10-08`](#e10-08) | Covers CQT and Nyquist floor; A2/A4 windows and `160 BPM` below |
| [`q-e10-05`](../chapters_en/10_general-audio-sed-music-lalm.md#q-e10-05) | [`E10-09`](#e10-09) (related) | Standalone `Qwen2-Audio` `30 s` and `use_mrope: false` triage |

---

<a id="e10-01"></a>

### E10-01: CLAP Symmetric InfoNCE by Hand and Orthogonal Degenerate Limit

**Type**: T1 Warm-Up · Exact Algorithm | **CLI**: `python3 scripts/omni_lab.py run E07-01 --trace` | **Stub Check**: `python3 scripts/omni_lab.py check E07-01 --lang en`

**Problem**: For batch size $B = 2$ with unit embeddings $\hat{\mathbf{a}}_1=(1,0)^\top, \hat{\mathbf{a}}_2=(0,1)^\top$, $\hat{\mathbf{t}}_1=(0.8,0.6)^\top, \hat{\mathbf{t}}_2=(0.6,0.8)^\top$, and $T_{\mathrm{temp}} = 0.5$, compute both directional losses, total loss, and batch mutual-information estimate $\ln B - \mathcal{L}_{\mathrm{CLAP}}$. Then find the loss for $B = 4$ strictly orthogonal pairs ($S_{ij} \equiv 0, T_{\mathrm{temp}} = 0.07$).

$$
\mathcal{L}_{\mathrm{CLAP}} = \frac{1}{2}\left(\mathcal{L}_{a\to t} + \mathcal{L}_{t\to a}\right), \qquad \mathcal{L}_{a\to t} = -\frac{1}{B}\sum_{i=1}^{B}\ln\frac{\exp(S_{ii}/T_{\mathrm{temp}})}{\sum_{j=1}^{B}\exp(S_{ij}/T_{\mathrm{temp}})} \tag{S10-1}
$$

Here, $S_{ij} = \hat{\mathbf{a}}_i^\top \hat{\mathbf{t}}_j$ denotes cosine similarity, $T_{\mathrm{temp}} > 0$ is the scaling temperature, and $B$ is batch size.

<details><summary>Worked Solution and Numerical Verification</summary>

For $B = 2$, $S_{11} = S_{22} = 0.8$ and $S_{12} = S_{21} = 0.6$, giving logit gap `0.4` after dividing by `0.5`. Thus $\mathcal{L}_{a\to t} = \mathcal{L}_{t\to a} = \mathcal{L}_{\mathrm{CLAP}} = \ln(1 + e^{-0.4}) \approx \mathbf{0.513015\ \mathrm{nats}}$, and MI estimate $\ln 2 - 0.513015 = \mathbf{0.180132\ \mathrm{nats}}$. At $B = 4$ strict orthogonality, loss is independent of temperature and equals $\ln 4 \approx \mathbf{1.386294\ \mathrm{nats}}$ (zero error).

</details>

**Common Pitfall**: Orthogonal pairs lock loss at constant $\ln B$ regardless of temperature, yet whenever positive margin exists, driving temperature too low collapses Softmax into hard one-hot saturation and kills gradients.

---

<a id="e10-02"></a>

### E10-02: CLAP Hypersphere Analytical Gradient Check and Temperature Sweep

**Type**: T3 Experiment · Numerical Check | **CLI**: `python3 scripts/omni_lab.py run E07-02 --trace`

**Problem**: On seed `2026` (`5×6` random batch, $T_{\mathrm{temp}} = 0.07$), verify tangent audio-embedding and temperature gradients via central finite differences ($\Delta = 10^{-6}$), then compare loss across $T_{\mathrm{temp}} \in \{0.02, 0.07, 0.50\}$ on an aligned `4×4` batch.

$$
\mathbf{g}_{\hat{\mathbf{a}},i}^{\mathrm{tan}} = \mathbf{g}_{\hat{\mathbf{a}},i} - \left(\mathbf{g}_{\hat{\mathbf{a}},i}^\top \hat{\mathbf{a}}_i\right)\hat{\mathbf{a}}_i \tag{S10-2}
$$

Here, $\mathbf{g}_{\hat{\mathbf{a}},i}$ denotes the ambient Euclidean gradient, and $\mathbf{g}_{\hat{\mathbf{a}},i}^{\mathrm{tan}}$ is the unit-hypersphere tangent gradient after stripping the radial component.

<details><summary>Worked Solution and Numerical Verification</summary>

Maximum error is **`1.62e-9`** on tangent audio gradients and **`3.75e-8`** on temperature gradient. Across the aligned batch, loss scales as $T_{\mathrm{temp}} = 0.02 \to \mathbf{0.000000}$, $0.07 \to \mathbf{0.000011}$, and $0.50 \to \mathbf{0.364548\ \mathrm{nats}}$, confirming the need for a lower clamp on learnable temperature.

</details>

**Common Pitfall**: Finite-difference gradient checks on unit vectors without re-normalizing onto the sphere leak radial components and create false mismatch alarms.

---

<a id="e10-03"></a>

### E10-03: Zero-Shot Six-Class Acoustic Retrieval and Near-Synonym Confusion Margin

**Type**: T3 Experiment · Mechanism Simulation | **CLI**: `python3 scripts/omni_lab.py run E07-03 --trace`

**Problem**: Construct 6 acoustic prototypes in $\mathbb{R}^{12}$ where siren overlaps alarm ($\mathbf{t}_6 = 0.85\mathbf{q}_6 + 0.35\mathbf{q}_1$), perturb audio with Gaussian noise ($\sigma = 0.18, T_{\mathrm{temp}} = 0.07$), and compute intrinsic siren–alarm cosine plus retrieval margins.

<details><summary>Worked Solution and Numerical Verification</summary>

Intrinsic cosine is $0.35 / \sqrt{0.85^2 + 0.35^2} = 0.35 / \sqrt{0.845} \approx \mathbf{0.3808}$. Even with noise, zero-shot Top-1 and bidirectional Recall@1 stay **`1.0000`** with mean margin **`0.6341`**, yet the minimum margin narrows to **`0.3608`** on the near-synonym pair (alarm vs. siren).

</details>

**Common Pitfall**: Perfect zero-shot Top-1 accuracy hides fragile decision boundaries; always stress-test narrow-margin near-synonym pairs under strong reverberation before release.

---

<a id="e10-04"></a>

### E10-04: Decoupling Between Clip-Level Audio Tagging mAP and Frame-Level SED

**Type**: T1 Warm-Up · Exact Algorithm | **CLI**: `python3 scripts/omni_lab.py run E07-04 --trace`

**Problem**: Six 40-frame clips contain active events on `[6,14), [18,28), [24,30), [4,10)` in the first four clips and none in the last two (event prediction `0.85`, background `0.12`, threshold `0.5`). Compare framewise predictions against broadcast clip-max predictions on clip `AP`, frame `F1`, and `IoU`.

$$
\mathrm{F1} = \frac{2\,\mathrm{TP}}{2\,\mathrm{TP} + \mathrm{FP} + \mathrm{FN}}, \qquad \mathrm{IoU} = \frac{\mathrm{TP}}{\mathrm{TP} + \mathrm{FP} + \mathrm{FN}} \tag{S10-3}
$$

Here, $\mathrm{TP}$, $\mathrm{FP}$, and $\mathrm{FN}$ denote frame-level true positives, false positives, and false negatives, excluding background true negatives.

<details><summary>Worked Solution and Numerical Verification</summary>

Ground truth spans `30` positive frames. Both systems score **`AP = 1.0000`** at the clip level. Framewise prediction hits `F1 = IoU = 1.0000`, whereas broadcasting clip max flags all `160` frames of the four positive clips (`TP=30, FP=130, FN=0`), collapsing frame metrics to **`F1 = 60/190 ≈ 0.3158`** and **`IoU = 30/160 = 0.1875`**.

</details>

**Common Pitfall**: High clip-level `mAP` only verifies presence somewhere in a recording; industrial alarms and strong-label SED require `PSDS1` or frame `IoU`.

---

<a id="e10-05"></a>

### E10-05: Temporal Order-Blindness Diagnosis ($A\to B$ Versus $B\to A$)

**Type**: T3 Experiment · Real-Audio Probe | **CLI**: `python3 scripts/omni_lab.py run E07-05 --trace`

**Problem**: Split `ch07_temporal_order_ab_vs_ba.wav` (`2.4 s, 16 kHz`) into male-then-female and female-then-male halves. Using STFT (`window = 400`, `hop = 160`), compare global mean-pooled cosine, order-preserving flattened cosine, and low-versus-high-band energy-centroid time offsets.

$$
\bar{\mathbf{x}}_{A\to B} = \frac{1}{T}\sum_{t=1}^{T}\mathbf{x}_t = \frac{1}{T}\sum_{t=1}^{T}\mathbf{x}_{\pi(t)} = \bar{\mathbf{x}}_{B\to A} \tag{S10-4}
$$

Here, $\mathbf{x}_t$ denotes the frame-$t$ spectral vector and $\pi$ represents any temporal permutation; commutativity of addition makes global mean pooling blind to chronological order.

<details><summary>Worked Solution and Numerical Verification</summary>

Global mean pooling reports cosine **`1.000000`**, while order-preserving flattened cosine drops to **`0.2757`**. The low-band (`350–1200 Hz`) minus high-band (`>= 2000 Hz`) temporal energy centroid shifts from **`-0.1063 s`** in the first half to **`-0.0154 s`** in the second, physically refuting equivalence.

</details>

**Common Pitfall**: Unweighted global pooling collapses an audio clip into a "bag of frames" that cannot tell "knock then bark" from "bark then knock."

---

<a id="e10-06"></a>

### E10-06: Fast Transient Pulse-Counting Collapse Under Low-Frame-Rate Pooling

**Type**: T1 Warm-Up · Exact Algorithm | **CLI**: `python3 scripts/omni_lab.py run E07-06 --trace`

**Problem**: A `100 Hz` envelope contains `5` Gaussian pulses spaced by $\Delta t = 110\ \mathrm{ms}$ (width `35 ms`). Mean-pool to `{100, 50, 12.5, 3} Hz`, count local maxima above `35%` of peak, and compute the Nyquist minimum frame rate.

$$
f_{r,\min} = \frac{2}{\Delta t} \tag{S10-5}
$$

Here, $\Delta t$ denotes inter-pulse spacing (`s`), and $f_{r,\min}$ represents the lowest frame rate (`Hz`) that keeps at least one peak and one trough per cycle.

<details><summary>Worked Solution and Numerical Verification</summary>

The Nyquist floor is $f_{r,\min} = 2 / 0.110 \approx \mathbf{18.18\ \mathrm{Hz}}$ (`55 ms` half-period). Across non-overlapping pooling strides `1, 2, 8, 33` frames (`10 / 20 / 80 / 330 ms`), detected pulse counts fall to **`5, 5, 2, 1`** (ground truth `5`); once stride exceeds `55 ms`, troughs are permanently averaged away.

</details>

**Common Pitfall**: When audio LLMs miscount fast knocks or rapid drum hits, the bottleneck is often front-end pooling dropping below the Nyquist floor rather than weak language reasoning.

---

<a id="e10-07"></a>

### E10-07: Acoustic Prosodic Feature Extraction on Three Controlled SER Tracks

**Type**: T3 Experiment · Real-Audio Probe | **CLI**: `python3 scripts/omni_lab.py run E07-07 --trace`

**Problem**: On the excited, calm, and hesitant real-voice SER tracks exported with shared gain (`0.55`), extract mean $\bar{f}_0$, speaking rate, pause ratio, spectral centroid, and $\mathrm{Jitter}_{\mathrm{rel}}$ (`window = 512`, `hop = 160`, active floor `-18 dB`).

<details><summary>Worked Solution and Numerical Verification</summary>

Excited track: $\bar{f}_0 = \mathbf{197.03\ \mathrm{Hz}}$, speaking rate **`5.83 Hz`**, spectral centroid **`685.3 Hz`**, pause ratio `0.114`. Calm track: `93.57 Hz / 2.92 Hz / 665.2 Hz / 0.342`. Hesitant track: `97.52 Hz`, pause ratio **`0.570`**, and $\mathrm{Jitter}_{\mathrm{rel}} = \mathbf{0.0607}$.

</details>

**Common Pitfall**: Normalizing each emotional clip independently to peak amplitude erases real vocal effort and loudness differences between excited and calm speech.

---

<a id="e10-08"></a>

### E10-08: Constant-Q Transform (CQT) Logarithmic Grid and Semitone Resolution

**Type**: T1 Warm-Up · Exact Algorithm | **CLI**: `python3 scripts/omni_lab.py run V3-E10-08 --trace`

**Problem**: Build a 7-octave CQT grid starting at `C1` ($f_{\min} = 32.7032\ \mathrm{Hz}$) with $b = 12$ semitones per octave, verifying total bins, top frequency, adjacent-semitone ratio precision, and quality factor $Q$.

$$
f_k = f_{\min}\cdot 2^{k/b}, \qquad Q = \frac{f_k}{\Delta f_k} = \frac{1}{2^{1/b} - 1} \tag{S10-6}
$$

Here, $k$ denotes frequency-bin index, $b = 12$ is bins per octave, and $Q$ is the constant ratio of center frequency to local bandwidth.

<details><summary>Worked Solution and Numerical Verification</summary>

The grid spans `n_bins = 84` bins from `32.7032 Hz` to **`3951.0664 Hz`**. Adjacent semitone ratio equals $2^{1/12} \approx \mathbf{1.059463}$ with maximum numerical deviation $< 10^{-12}$, and constant quality factor is $Q \approx \mathbf{16.8172}$. Longer bass windows resolve tight low semitones while shorter treble windows preserve sharp note onsets.

</details>

**Common Pitfall**: Fixed short-window STFT merges adjacent bass semitones into a single linear bin; harmonic and chord recognition requires variable-window logarithmic CQT.

---

<a id="e10-09"></a>

### E10-09: Diagnostic Checklist for Five LALM Perceptual Blind Spots

**Type**: T2 Derivation · Benchmark Audit | **CLI**: `python3 scripts/omni_lab.py run V3-E10-09 --trace`

**Problem**: Across temporal reversal, multi-source counting, spatial azimuth, tempo BPM, and micro-transient probes, subtract text-only blind-guess accuracy from audio-conditioned accuracy and flag any dimension scoring `< 10.0 pp` gain.

<details><summary>Worked Solution and Numerical Verification</summary>

Net audio-over-text gains are `temporal_reversal +1.0 pp`, `multi_source_count +19.0 pp`, `spatial_azimuth +6.0 pp`, `tempo_bpm +15.0 pp`, and `micro_transient +2.0 pp`. Exactly **`3`** dimensions trigger blind-spot alarms: `["temporal_reversal", "spatial_azimuth", "micro_transient"]`.

</details>

**Common Pitfall**: Reporting multiple-choice LALM accuracy without subtracting the audio-free text-prior baseline disguises true acoustic blind spots (`+1–2 pp` over guessing) as usable perception.

---

<a id="e10-10"></a>

### E10-10: Proof of CLAP Mean-Pooling Order Blindness Versus Position-Weighted Pooling

**Type**: T2 Derivation · Theory and Experiment | **CLI**: `python3 scripts/omni_lab.py run V3-E10-10 --trace`

**Problem**: On seed `1010`, concatenate 8 frames of event A (mean `+1.5`) and 8 frames of event B (mean `-1.2`) in forward and reversed order (`16` frames), comparing global mean pooling against linearly increasing position-weighted pooling (`0.1 → 1.0`).

$$
\mathbf{z}_{\mathrm{pos}} = \frac{\sum_{t=1}^{T} w_t\mathbf{h}_t}{\sum_{t=1}^{T} w_t}, \qquad w_t = 0.1 + 0.9\cdot\frac{t-1}{T-1} \tag{S10-7}
$$

Here, $\mathbf{h}_t$ denotes the frame-$t$ feature vector, $w_t$ is the monotonic position weight, and $\mathbf{z}_{\mathrm{pos}}$ is the order-sensitive pooled vector.

<details><summary>Worked Solution and Numerical Verification</summary>

Global mean pooling gives forward–reverse cosine identically **`1.0`** (`mean_pool_is_order_blind = True`). Linear position weighting drives forward–reverse cosine down to **`-0.960406`** (`pos_pool_distinguishes_order = True`), breaking permutation invariance with zero added parameters.

</details>

**Common Pitfall**: Even when an encoder includes positional embeddings, finishing with unweighted global mean pooling re-erases chronological order at the aggregation head.

---

<a id="e10-11"></a>

### E10-11: Comparison of Four Weakly Supervised SED Temporal Pooling Operators

**Type**: T3 Experiment · Exact Algorithm | **CLI**: `python3 scripts/omni_lab.py run V3-E10-11 --trace`

**Problem**: On a 10-frame weakly labeled clip with 1 active frame and 9 background frames ($\mathbf{p} = [0.9, 0.1, \dots, 0.1]$), compute clip outputs under `Mean`, `Exp-Softmax`, `Linear-Softmax`, and `Max` pooling and verify their strict ordering.

$$
\hat{y}_{\mathrm{mean}} = \frac{1}{T}\sum_{t=1}^{T} p_t, \qquad \hat{y}_{\mathrm{exp}} = \frac{\sum_{t=1}^{T} p_t e^{p_t}}{\sum_{t=1}^{T} e^{p_t}}, \qquad \hat{y}_{\mathrm{lin}} = \frac{\sum_{t=1}^{T} p_t^2}{\sum_{t=1}^{T} p_t}, \qquad \hat{y}_{\mathrm{max}} = \max_t p_t \tag{S10-8}
$$

Here, $p_t \in [0, 1]$ denotes the event probability at frame $t$ and $T = 10$ is frame count; `Linear-Softmax` weights each frame by its own probability to focus on high-confidence peaks while suppressing silence.

<details><summary>Worked Solution and Numerical Verification</summary>

| Operator | Formula Evaluation | Exact Output | Transient and Gradient Behavior |
| :--- | :--- | :---: | :--- |
| `Mean` | $(0.9 + 0.9) / 10$ | **`0.18`** | Short events heavily diluted by 9 silent frames |
| `Exp-Softmax` | $(0.9e^{0.9}+0.9e^{0.1})/(e^{0.9}+9e^{0.1})$ | **`0.258606`** | Exponential weight ratio is only $e^{0.8} \approx 2.23\times$ |
| `Linear-Softmax` | $(0.81 + 0.09) / (0.9 + 0.9) = 0.90 / 1.80$ | **`0.50`** | `9×` peak-to-floor weight ratio with smooth gradients |
| `Max` | $\max_t p_t$ | **`0.90`** | Gradients propagate only through the single peak frame |

All four satisfy strict ordering **`0.18 < 0.258606 < 0.50 < 0.90`** (`ordering_valid = True`), with `Linear-Softmax` equaling **`0.50`** exactly.

</details>

**Common Pitfall**: Because $e^{0.9}/e^{0.1} \approx 2.23$ is much smaller than $0.9 / 0.1 = 9$ on bounded $[0, 1]$ probabilities, unscaled `Exp-Softmax` (`0.2586`) focuses far less sharply on short events than `Linear-Softmax` (`0.50`).

---

## Supplementary Notes on End-of-Chapter Questions

<details>
<summary>Expand Supplementary Notes on Chapter 10 End-of-Chapter Questions</summary>

- **`q-e10-01` (`AST` Patch Count and `PaSST` Patchout)**: With $N_F = \lfloor(128 - 16) / 10\rfloor + 1 = 12$ and $N_T = \lfloor(1000 - 16) / 10\rfloor + 1 = 99$, total patches equal $N_{\mathrm{patch}} = 12 \times 99 = \mathbf{1{,}188}$. Dropping `4` full frequency rows and `33` full time columns keeps $\rho_{\mathrm{keep}} = (8/12) \times (66/99) = \mathbf{4/9 \approx 44.44\%}$, shrinking quadratic self-attention compute to $\rho_{\mathrm{keep}}^2 = 16 / 81 \approx \mathbf{19.75\%}$ (`~5.06×` speedup).
- **`q-e10-02` (Linear-Softmax Gradient Focusing and `PSDS1` Counterexample)**: For Group A `[0.5, 0.5, 0, 0]`, mean is `0.25`, Linear-Softmax is **`0.50`**, and derivatives $(2p_k - \hat{y}) / S_1$ are **`[+0.50, +0.50, -0.50, -0.50]`**. For Group B `[0.8, 0.2, 0, 0]`, mean stays `0.25`, Linear-Softmax rises to **`0.68`**, and derivatives are **`[+0.92, -0.28, -0.68, -0.68]`**—actively pushing weak `0.2` and silent frames down while reinforcing peak `0.8`. For `PSDS1`, if truth is `[1.0, 3.0] s` (`2.0 s`) and one prediction spills over to `[0.5, 3.5] s` (`3.0 s`), frame `F1 = 2 × 2.0 / (2.0 + 3.0) = 0.80 > 0.70`, yet detection tolerance `DTC = 2.0 / 3.0 ≈ 0.667 < 0.70` invalidates the box and drops `PSDS1` to **`0`**.
- **`q-e10-03` (`CLAP` Temperature Margin and Time Reversal)**: At $B = 2$ with cosine margin $\Delta = 0.2$, positive posterior $1 / (1 + e^{-\Delta / T})$ is only **`0.5498`** at $T_{\mathrm{temp}} = 1.0$ but jumps to **`0.8808`** at $T_{\mathrm{temp}} = 0.1$; a lower clamp prevents hard one-hot saturation and vanishing gradients. Global mean pooling commutes over frame permutations, so swapping "dog bark then typing" yields identical mean vectors and cosine **`1.0`**.
- **`q-e10-04` (CQT Adaptive Windows and `160 BPM` Nyquist Floor)**: At $b = 12$, $Q = 1 / (2^{1/12} - 1) \approx \mathbf{16.82}$. Bass `A2 = 110 Hz` needs a **`152.88 ms`** window (`2,446` samples, `6.54 Hz` bandwidth), while treble `A4 = 440 Hz` narrows by 4× to **`38.22 ms`** (`612` samples, `26.16 Hz`). At `160 BPM`, thirty-second notes last `~47 ms` (`46.875 ms` exact), requiring $f_{r,\min} = 2 / 0.047 \approx \mathbf{42.55\ \mathrm{Hz}}$ (`42.67 Hz` exact)—above both `SALMONN (~3 Hz)` and `Qwen2-Audio (25 Hz)`.
- **`q-e10-05` (`Qwen2-Audio` Specimen Engineering Diagnosis)**: In `11_qwen2_audio_7b_config.json`, `max_source_positions = 1500` (`30 s` at `50 Hz`) truncates a `90 s` recording, and `use_mrope = false` strips explicit physical-time coordinates needed for exact second-level knock localization. Workarounds: (1) run overlapping `30 s` windows stitched with external offsets or a strong-label SED post-processor; (2) migrate to a long-window backbone with 3D physical-clock positional encoding (`Audio Flamingo 3 / AF-Next` or `Qwen3-Omni`).

</details>
