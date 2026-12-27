# Workbook: Chapter 20: Extension IV (Elective) — Clinical Pathology, Neural Speech & Scientific Acoustics

🌐 [简体中文](../exercises/ex20_clinical-neuro-and-scientific-acoustics.md) ｜ **English**

> This companion workbook collects all **11** zero-GPU exercises and progressive solutions (`E20-01–E20-11`) for [Chapter 20: Extension IV (Elective) — Clinical Pathology, Neural Speech & Scientific Acoustics](../chapters_en/20_clinical-neuro-and-scientific-acoustics.md) in Volume III alongside the main monograph.
>
> - **Back to chapter**: [Chapter 20: Extension IV (Elective) — Clinical Pathology, Neural Speech & Scientific Acoustics](../chapters_en/20_clinical-neuro-and-scientific-acoustics.md)
> - **Check student stubs**: `.venv/bin/python scripts/omni_lab.py check ch20`
> - **List chapter runners**: `.venv/bin/python scripts/omni_lab.py run ch20 --list`

---

### 20.4.2 11 Zero-GPU Exercises (E20-01 – E20-11: 5 Core Required + 6 Extended)

All 11 exercises run via pure-NumPy kernel [`tonal_clinical_bio_toy.py`](../codes/chapters/ch19/core/tonal_clinical_bio_toy.py) and runner [`chapter19_experiments.py`](../codes/chapters/ch19/chapter19_experiments.py) in `< 0.1 s`, verifying all 10 deterministic WAVs (8 real-derived + 2 synthetic cough/wheeze; 2 Mandarin tone clips in Ch. 3 §3.3.4):

```bash
.venv/bin/python -m codes.chapters.ch19.chapter19_experiments
.venv/bin/python -m codes.chapters.ch19.examples.generate_ch19_audio --check
```

| Exercise Tier | Core Required (5) | Extended (6) | Core Training Objective |
|---|---|---|---|
| **[T1 Warm-Up]** | [E20-02](#e20-02), [E20-05](#e20-05) | — | Dysarthric VSA/FCR & 30 s cutoff; 80 ms ECoG / 10 ms microarray latency |
| **[T2 Derivation]** | [E20-01](#e20-01) | [E20-07](#e20-07), [E20-08](#e20-08) | Stuttering `erfc` cutoff, Sylber 2.0 bitrate, Mel broadening & Nyquist fold |
| **[T3 Experiment ★]** | [E20-10](#e20-10) | [E20-03](#e20-03), [E20-04](#e20-04), [E20-09](#e20-09) | Device deconfounding, respiratory probes, Perch transfer, BPFO & CWRU |
| **[T4 System ★]** | [E20-06](#e20-06) | [E20-11](#e20-11) | Ill-conditioned SPARC Sylvester inversion, DCASE dual-center & dual-mic |

> **Legend**: Exercises follow strict monotonic order `E20-01` – `E20-11`, with `★` marking `[T3 Experiment]` and `[T4 System]` challenges; complete the 5 core exercises first, then pick from the 6 extended problems.

<a id="e20-01"></a>

#### E20-01: `[T2 Derivation · Hand & Script]` Stuttering Silent-Block Fixed-VAD Cutoff vs. Adaptive Hangover Rescue

**Prompt**: `200` stuttered blocks follow $\ln T_{\mathrm{block}} \sim \mathcal{N}(6.75, 0.45^2)$ (`ms`, median ~`854 ms`). Compute theoretical cutoff rates at `600 ms` and `1,800 ms` via Eq. `(20-1)`; then apply Eq. `(20-2)` ($T_{\mathrm{base}}=600\ \mathrm{ms}$, $\Delta T_{\max}=1{,}400\ \mathrm{ms}$, $\alpha_{\mathrm{sed}}=0.5$, mid-sentence $p_{\mathrm{cont}}\in[0.68,0.96]$, $s_{\mathrm{disf}}\in[0.55,0.95]$) and check fluent end-of-sentence hangover ($p_{\mathrm{cont}}=0.05, s_{\mathrm{disf}}=0$).

<details><summary>Reference Solution</summary>

1. **Theory**: At `600 ms`, $(\ln 600 - 6.75)/(0.45\sqrt{2}) \approx -0.5548 \implies$ **`78.37%`** cutoff (`1,500 ms`: `10.5358%`); at `1,800 ms`, argument `+1.1715` lowers cutoff to **`4.88%`**.
2. **Script check**: Across `200` draws, fixed `600 ms` cuts `150` (**`75.0%`**) and `1,500 ms` cuts `20` (`10.0%`); adaptive gating averages `1,989.18 ms` and cuts only `9` (**`4.5%`**), rescuing **`94.0%`** of premature cutoffs while holding fluent turn-ends to $600 + 1400\times 0.05 = \mathbf{670.0\ \mathrm{ms}}$.

</details>

<a id="e20-02"></a>

#### E20-02: `[T1 Warm-Up · Hand & Script]` Dysarthric VSA Collapse, FCR Elevation, and 30 s Window Audit

**Prompt**: Healthy adult formants are `/a/(730, 1090)`, `/i/(270, 2290)`, `/u/(300, 870)` (`Hz`); moderate dysarthria compresses to `/a/(580, 1260)`, `/i/(380, 1790)`, `/u/(400, 1140)`. (1) Compute VSA, area loss `%`, and FCR via Eq. `(20-3)`; (2) compare `35`-word durations at `140 WPM` vs. `48 WPM` and `30 s` clipping loss.

<details><summary>Reference Solution</summary>

1. **VSA & FCR**: Healthy $\mathrm{VSA} = \mathbf{308{,}600.0\ \mathrm{Hz}^2}$, $\mathrm{FCR} = 2530/3020 \approx \mathbf{0.8377}$; dysarthric $\mathrm{VSA} = \mathbf{59{,}700.0\ \mathrm{Hz}^2}$, $\mathrm{FCR} = 3180/2370 \approx \mathbf{1.3418}$—an **`80.65%`** collapse (degenerate `(500, 1500)` gives exact `VSA = 0, FCR = 2.0`).
2. **30 s audit**: `140 WPM` finishes in `15.0 s` intact; `48 WPM` stretches to **`43.75 s`**, so a hard `30 s` cap discards **`31.43%`** of trailing words.

</details>

<a id="e20-03"></a>

#### E20-03: `[T3 Experiment · Zero-GPU Simulation]` ★ Clinical Device Confounding and Orthogonal Deconfounding

**Prompt**: In a `400`-train / `400`-test clinical simulation (pathology effect `0.55`, training device-label correlation `0.90`, device shift `3.2`), evaluate naive ridge vs. Eq. `(20-5)` within-class projection across random confounded, device-balanced, and reversed-hospital splits via Eq. `(20-4)`.

<details><summary>Reference Solution</summary>

| Model | Confounded AUC | Device Leakage AUC | Balanced AUC | Reversed-Hospital AUC |
|---|---:|---:|---:|---:|
| Naive ridge classifier | **`0.8646`** | **`0.9850`** | `0.4786` | `0.1067` |
| Within-class orthogonal projection | `0.5343` | `0.5763` | **`0.5879`** | **`0.5559`** |

Naive ridge exploits hardware shortcuts and inverts on reversed hospitals (`0.1067`); Eq. `(20-5)` strips within-class device shifts and restores both cross-site tests above chance.

</details>

<a id="e20-04"></a>

#### E20-04: `[T3 Experiment · Zero-GPU Probe]` ★ Dry-Cough Impulses vs. Narrowband Expiratory Wheeze Probes

**Prompt**: On the `16 kHz` loudness-calibrated synthetic dry-cough and wheeze waveforms (shared gain `0.9171`, `4.22 dB` RMS spread), extract excess kurtosis $\kappa_{\mathrm{ex}}$, crest factor, spectral flatness, and narrowband peak-to-median ratio (`dB`).

<details><summary>Reference Solution</summary>

| Respiratory Sound | Excess Kurtosis $\kappa_{\mathrm{ex}}$ | Crest Factor | Spectral Flatness | Narrowband Peak-to-Median (`dB`) |
|---|---:|---:|---:|---:|
| Synthetic dry cough bursts | **`33.247`** | **`13.298`** | **`0.4535`** | `18.066 dB` |
| Synthetic expiratory wheeze | **`-0.452`** | `2.442` | `0.0001` | **`75.659 dB`** |

Dry cough is a broadband transient (high $\kappa_{\mathrm{ex}}$, crest, flatness); wheeze is continuous ~`450 Hz` tonal oscillation (negative $\kappa_{\mathrm{ex}}$, near-zero flatness, huge tonal peak).

</details>

<a id="e20-05"></a>

#### E20-05: `[T1 Warm-Up · Hand & Script]` 80 ms Causal ECoG vs. Utterance Buffering and 10 ms Microarray Latency

**Prompt**: An ECoG pipeline has fixed backend stages: encoder `28 ms`, transducer `22 ms`, vocoder `45 ms`, playback buffer `35 ms`. Compare `80 ms` causal streaming, `500 ms` sliding window, and `3,500 ms` utterance buffering via Eqs. `(20-6)`–`(20-7)` in onset latency, speedup, serial $\mathrm{RTF}_{\mathrm{causal}}$, and ratio to the `5 ms` hearing-aid wall, alongside **`10 ms` intracortical BCI (Wairagkar 2025)**.

<details><summary>Reference Solution</summary>

Fixed backend sums to `130.0 ms` (`chapter19_experiments.py` verifies `80 ms ECoG` vs. `3,500 ms` batch):

| BCI Speech Mode | Hop / Utterance Wait | End-to-End Onset | Speedup vs. Batch | Ratio to `5 ms` Wall |
|---|---:|---:|---:|---:|
| Utterance batch (`3.5 s`) | `3,500 ms` | **`3,630.0 ms`** | `1.00×` | `726.0×` |
| `500 ms` sliding quasi-stream | `500 ms` | `630.0 ms` | `5.76×` | `126.0×` |
| `80 ms` causal ECoG (script baseline) | `80 ms` | **`210.0 ms`** | **`17.29×`** | **`42.0×`** |
| **`10 ms` microarray BCI (Wairagkar 2025)** | `10 ms` hop | **`10 ms` class (E2E)** | `~363×` (cross-pipeline scale) | **`2.0×`** (live pitch & singing) |

Note: At `80 ms`, serial $\mathrm{RTF}_{\mathrm{causal}} = (28+22+45)/80 = \mathbf{1.1875} > 1$ requires 3-stage pipelining (slowest stage `45 ms < 80 ms` keeps queues bounded); `~363×` compares `3,630 ms / 10 ms` across architectures because `Wairagkar (2025)` uses a lightweight direct causal vocoder without the `130 ms` ECoG backend.

</details>

<a id="e20-06"></a>

#### E20-06: `[T4 System · Derivation & Zero-GPU]` ★ Ill-Conditioned SPARC AAI and Second-Difference Kinematic Smoothing

**Prompt**: On `1.0 s`, `50 Hz` ($T=50$) 4-channel smooth kinematics (`2–4.5 Hz`) with forward matrix $\mathbf{A}\in\mathbb{R}^{6\times 4}$ having singular values `(1.5, 0.9, 0.35, 0.06)` and `0.08`-std Gaussian observation noise, compare unregularized least squares ($\lambda_{\mathrm{kin}}=0$) vs. smoothed Eq. `(20-8)` and §20.2.3's spectrally decoupled KKT solve ($\lambda_{\mathrm{kin}}=0.35$) in $\kappa(\mathbf{A})$, RMSE reduction, and KKT residual.

<details><summary>Reference Solution</summary>

1. **Condition number**: $\kappa(\mathbf{A}) = 1.5/0.06 = \mathbf{25.0}$; unregularized inversion amplifies noise `16.7×` along the smallest singular axis, pushing RMSE to **`0.7590`**.
2. **Spectral decoupling & KKT**: Diagonalizing $\mathbf{D}_2^\top\mathbf{D}_2$ in Eq. `(20-8)`'s Sylvester KKT equation ($\mathbf{A}^\top\mathbf{A}\mathbf{U} + \lambda_{\mathrm{kin}}\mathbf{U}\mathbf{D}_2^\top\mathbf{D}_2 = \mathbf{A}^\top\mathbf{Y}$) splits it into `50` independent `4×4` SPD solves; at $\lambda_{\mathrm{kin}}=0.35$, KKT gradient norm is **`8.56e-12`** and RMSE drops **`2.88×`** to **`0.2640`**.

</details>

<a id="e20-07"></a>

#### E20-07: `[T2 Derivation · Hand & Script]` SPARC (50 Hz) vs. Sylber 2.0 (4.5 Hz) 60-Second Sequence & Bitrate Ledger

**Prompt**: Compare `60 s` of speech across `50 Hz` HuBERT (`9 bits/frame`), `50 Hz` SPARC (`14` standard / `17` extended channels at `8 bits`), `12.5 Hz` Mimi (`8` codebooks, `1.10 kbps`), and `4.5 Hz` Sylber 2.0 (`12 bits/unit`).

<details><summary>Reference Solution</summary>

| Representation | Frame / Unit Rate | Steps per 60 s | Compression vs. `50 Hz` | Estimated Bitrate |
|---|---:|---:|---:|---:|
| `50 Hz` SSL (HuBERT) | `50.0 Hz` | `3,000` | `1.00×` | `450.0 bps` |
| `50 Hz` SPARC (14ch / 17ch) | `50.0 Hz` | `3,000` | `1.00×` | `5,600.0 bps` (17ch `6,800.0 bps`) |
| `12.5 Hz` Mimi (8 codebooks) | `12.5 Hz` | `750` | `4.00×` | `1,100.0 bps` |
| `4.5 Hz` Sylber 2.0 | `4.5 Hz` | **`270`** | **`11.11×`** | **`54.0 bps`** |

</details>

<a id="e20-08"></a>

#### E20-08: `[T2 Derivation · Hand & Script]` Birdsong/Ultrasound Nyquist Fold-Back and 80-Mel Broadening Theorem

**Prompt**: (1) Compute `80`-Mel (`0–8 kHz`) bandwidth $\Delta f(f)$ at `300 / 6,000 / 7,500 Hz`, the `6 kHz / 300 Hz` broadening ratio, and `256`-Mel `32 kHz` (`f_max = 16 kHz`) width at `6,000 Hz` via Eq. `(20-11)`; (2) compute aliased frequencies for `6.2 kHz` birdsong at `8 kHz` and `45 kHz` bat ultrasound at `16 kHz`.

<details><summary>Reference Solution</summary>

1. **Mel broadening**: $m(8000) \approx 2840.02\ \mathrm{mel}$, $\Delta m = 2840.02/81 \approx 35.06\ \mathrm{mel}$. Widths are `31.11 Hz` (`300 Hz`), **`208.44 Hz`** (`6,000 Hz`), and `255.11 Hz` (`7,500 Hz`)—exact **`6.70×`** broadening; `256`-Mel `32 kHz` narrows `6,000 Hz` to **`82.70 Hz`**.
2. **Nyquist fold-back**: $f_{\mathrm{alias}}(6200; 8000) = |6200 - 8000| = \mathbf{1{,}800.0\ \mathrm{Hz}}$ and $f_{\mathrm{alias}}(45000; 16000) = |45000 - 48000| = \mathbf{3{,}000.0\ \mathrm{Hz}}$.

</details>

<a id="e20-09"></a>

#### E20-09: `[T3 Experiment · Zero-GPU Simulation]` ★ Perch 2.0 "Bittern Lesson" Cross-Taxa Prototype Transfer

**Prompt**: Compare two 16D projections—fine-grained 48-species (equal nonzero singular values) vs. coarse (two `1`s, fourteen `0.08`s)—on 6 unseen marine taxa (`5` support, `25` query each), reporting effective rank, `5-shot` accuracy, and transfer gain.

<details><summary>Reference Solution</summary>

Fine-grained projection keeps effective rank **`16.00`** and reaches **`98.67%`** (`148/150`) `5-shot` accuracy; coarse projection collapses to effective rank **`2.18`** (exact `2.18259`; always substitute projection singular values $\sigma_j$—squaring them first as covariance eigenvalues $\sigma_j^2$ wrongly yields `2.00115`) and **`55.33%`** (`83/150`), yielding a **`+43.33 pp`** fine-grained transfer gain.

</details>

<a id="e20-10"></a>

#### E20-10: `[T3 Experiment · Derivation & Zero-GPU]` ★ Rolling-Bearing BPFO Calculation and Hilbert Envelope Detection

**Prompt**: For $N_b=9$, $f_{\mathrm{shaft}}=30.0\ \mathrm{Hz}$, $d_b=8.2\ \mathrm{mm}$, $D_p=40.0\ \mathrm{mm}$, $\alpha_c=0^\circ$, compute analytic $\mathrm{BPFO}$ via Eq. `(20-12)`, run `2–6.5 kHz` Hilbert demodulation on `16 kHz` synthetic healthy vs. fault (`0.72` severity) clips, report peak frequency, `1× / 2×` SNR, and $\kappa_{\mathrm{ex}}$, and compare with real CWRU SKF 6205.

<details><summary>Reference Solution</summary>

1. **Analytic BPFO**: $\mathrm{BPFO} = \frac{9}{2}\times 30.0\times(1 - \frac{8.2}{40.0}\cos 0^\circ) = 135.0\times 0.795 = \mathbf{107.325\ \mathrm{Hz}}$.
2. **Synthetic check**: Healthy `1×` SNR `6.52 dB`, $\kappa_{\mathrm{ex}} = \mathbf{-0.490}$; fault locks **`107.422 Hz`** (`< 0.1 Hz` error), lifting `1×` SNR to **`38.60 dB`**, `2×` to **`33.74 dB`**, and $\kappa_{\mathrm{ex}}$ to **`+1.135`**.
3. **Real CWRU echo**: On SKF 6205 (`1,796 RPM`), healthy `97.mat` has $\kappa_{\mathrm{raw}} = 2.79$ ($\kappa_{\mathrm{ex}}=-0.21$), while outer-race fault `135.mat` jumps to $\kappa_{\mathrm{raw}} = 6.73$ ($\kappa_{\mathrm{ex}}=+3.73$) with envelope peak `107.8 Hz` matching theoretical `107.3 Hz`.

</details>

<a id="e20-11"></a>

#### E20-11: `[T4 System · Zero-GPU Simulation]` ★ DCASE Task 2 Regime-Shift Adaptation and Dual-Mic Cancellation

**Prompt**: In 12D anisotropic embeddings (regime shift norm `3.4`, orthogonal fault norm `1.65`): (1) compare source, unadapted mixed-regime, and `16`-shot dual-center Mahalanobis $\mathrm{pAUC}_{0.1}$ and PCA-AE AUC via Eqs. `(20-13)` and `(20-15)`, checking theoretical vs. empirical shift inflation; (2) compare single-mic vs. dual-mic reference cancellation $\mathrm{pAUC}_{0.1}$ under DCASE 2026 heavy shop noise.

<details><summary>Reference Solution</summary>

1. **Regime shift & adaptation**: Source achieves Mahalanobis $\mathrm{AUC} = 1.0000$, $\mathrm{pAUC}_{0.1} = \mathbf{1.0000}$; unadapted shift inflates scores by **`62.58`** theory (`60.17` empirical), dropping $\mathrm{pAUC}_{0.1}$ to **`0.6957`** (PCA-AE AUC `0.7175`); `16`-shot dual-center adaptation restores **`0.9997`** (PCA-AE AUC **`1.0000`**).
2. **DCASE 2026 dual-mic**: Heavy noise collapses single-mic $\mathrm{pAUC}_{0.1}$ to **`0.5432`**, while far-field reference subtraction lifts it to **`0.9937`**.

</details>

---

> **If You Remember Only 3 Things, Main-Text Closing Note & Three-Appendix Guide**
>
> 1. **Leave the "Fluent Healthy Adult Airborne Speech" Assumption Behind—Inspect the Physical Interface First**: Stuttering blocks and slow dysarthria require adaptive hangover and unbounded streaming encoders, while clinical modeling must enforce speaker/device/site triple-isolation and within-class orthogonal projection to expose confounder shortcuts.
> 2. **Neural BCI Speech Is Crossing Both Real-Time Synthesis & Privacy-Gating Thresholds**: `10 ms` intracortical direct synthesis and `80 ms` incremental ECoG unlock natural conversation, keyword-gated decoding guards private inner speech, and SPARC / Sylber 2.0 compress speech to `54 bps` through low-frequency articulatory kinematics.
> 3. **Wideband Bioacoustics & Industrial Diagnostics Must Remove the `16 kHz / 80-Mel` Bottleneck First**: High-frequency birdsong and bearing sidebands require `>= 32 kHz` anti-aliased capture and Hilbert envelope demodulation, while operating-regime drift and heavy factory noise call for few-shot dual-center adaptation paired with far-field dual-mic reference cancellation.
>
> **Main-Text Closing Note**: Across Chapters 0–20, *Omni & Speech Language Model Tutorial* has traveled from signal and probability foundations through the core spine (Chapters 1–16: codecs, understanding, synthesis, full-duplex dialogue, Voice Agents, pretraining/SFT/RL, streaming serving, evaluation red lines, and safety compliance). Together with the four frontier extensions (Chapters 17–20), these chapters map modern speech and omni-modal agents from physical sound waves to real-world interaction. Keep carrying the same engineering discipline forward: intuition first, zero skipped formula steps, reproducible experiments, and falsifiable boundaries.
>
> **Quick Guide to the Three Appendices**:
>
> - **[Appendix A: Global Notation Standard (`N1–N9`) & Cross-Repo Tensor Axis Bridge](../chapters_en/21_appendix-symbols-math.md)**: Quick lookup for unified book notation and tensor-axis conventions across major open-source codebases.
> - **[Appendix B: Track Picker Card, Experiment Directory & Six-Layer Fault Triage Tree](../chapters_en/22_appendix-guide.md)**: Role-specific review paths plus a unified index of all exercises, interactive labs, and audio/visual references.
> - **[Appendix C: Gate-3 Advanced Mathematical Toolbox (On-Demand Proofs)](../chapters_en/23_appendix-advanced-math.md)**: Complete derivations for preference optimization, continuous-time discrete diffusion ELBOs, higher-order $\mathrm{SO}(3)$ Wigner-D equivariance, and front-end theory.

---
