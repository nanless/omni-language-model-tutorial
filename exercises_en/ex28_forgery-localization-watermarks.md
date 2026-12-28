# Standalone Solutions · Chapter 28 · Partial Deepfake Localization, Active Audio Watermarks, Voiceprint Anonymization, and Global Compliance

🌐 [简体中文](../exercises/ex28_forgery-localization-watermarks.md) ｜ **English**

> Standalone pure-solution workbook for [Chapter 28](../chapters_en/28_forgery-localization-watermarks.md) (*Volume VII*), collecting all **11** exercises (`E28-01` through `E28-11`) and covering end-of-chapter checks `q-e28-01` through `q-e28-08`. Unified reproduction command: `python3 scripts/omni_lab.py run <cli_spec_id> --trace`.

| Exercise | CLI Spec | Type and Difficulty | Core Topic and Chapter Cross-Reference |
|---|---|---|---|
| [E28-01](#e28-01) | `E16-07` | `[T2 Derivation]` | Post-hoc waveform spread-spectrum watermark and exact binomial test · [`q-e28-05`](../chapters_en/28_forgery-localization-watermarks.md#q-e28-05) |
| [E28-02](#e28-02) | `E16-08` | `[T3 Lab]` | AudioMarkBench neural RVQ re-encoding washout evidence |
| [E28-03](#e28-03) | `E16-09` | `[T3 Lab]` | Latent dirty-paper watermark survival across unseen RVQ · [`q-e28-06`](../chapters_en/28_forgery-localization-watermarks.md#q-e28-06) |
| [E28-04](#e28-04) | `E16-10` | `[T4 System] ★` | Redwing graph-Laplacian discrete-token spectral decay theorem |
| [E28-05](#e28-05) | `E16-11` | `[T4 System] ★` | Shannon watermark capacity, Platt calibration, and fragment collapse · [`q-e28-02`](../chapters_en/28_forgery-localization-watermarks.md#q-e28-02) |
| [E28-06](#e28-06) | `E16-12` | `[T2 Derivation]` | PeakNetFP speed-invariant triple-peak fingerprint · [`q-e28-07`](../chapters_en/28_forgery-localization-watermarks.md#q-e28-07) |
| [E28-07](#e28-07) | `E16-14` | `[T1 Warm-Up]` | Global audio AI compliance matrix audit · [`q-e28-08`](../chapters_en/28_forgery-localization-watermarks.md#q-e28-08) |
| [E28-08](#e28-08) | `V3-E28-08` | `[T3 Lab]` | ASVspoof 5 minDCF, min-tDCF, and C_llr calibration · [`q-e28-03`](../chapters_en/28_forgery-localization-watermarks.md#q-e28-03) |
| [E28-09](#e28-09) | `V3-E28-09` | `[T3 Lab]` | McAdams conjugate pole warping and latent watermark BER · [`q-e28-04`](../chapters_en/28_forgery-localization-watermarks.md#q-e28-04) |
| [E28-10](#e28-10) | `V3-E28-10` | `[T2 Derivation]` | Seven global audio AI statutes inventory (HB-06 §3.4) |
| [E28-11](#e28-11) | `V3-E28-11` | `[T2 Derivation]` | PartialSpoof 20 ms frame localization and 144-corpus traffic-light audit · [`q-e28-01`](../chapters_en/28_forgery-localization-watermarks.md#q-e28-01) |

<a id="e28-01"></a>

### E28-01: `[T2 Derivation · Zero-GPU Verification]` Post-Hoc Waveform Spread-Spectrum Watermark Embedding and Exact Binomial Significance Test

- **CLI**: `python3 scripts/omni_lab.py run E16-07 --trace`
- **Problem**: Embed a `K = 16`-bit spread-spectrum watermark at $\alpha_{\mathrm{wm}} = 0.024$ (key `1607`) into `16 kHz / 1.0 s` speech. Verify embedding SNR and BER under clean conditions and `15 dB AWGN + 6.8 kHz LPF`, then compute exact one-sided binomial $p$-values for exact recovery ($M = 16$) and `q-e28-05` half-error ($M = 8$).

$$
p_{\mathrm{val}}(M, K) = 2^{-K}\sum_{m=M}^{K}\binom{K}{m},
\qquad
z = \frac{M - K/2}{\sqrt{K/4}}
\tag{S28-1}
$$

Here, $K$ and $M$ denote total payload bits and matched bits, $p_{\mathrm{val}}$ denotes the exact one-sided binomial tail probability, and $z$ denotes the normal-approximation statistic.

<details><summary>Reference Solution and Numerical Verification</summary>

1. Exact recovery $M = 16$ gives $p_{\mathrm{val}} = 2^{-16} = \mathbf{1.526\times 10^{-5}}$ ($z = 4.0$); `q-e28-05` at $M = 8$ gives $p_{\mathrm{val}} = (65536 + 12870)/131072 = \mathbf{0.598190}$, carrying no statistical significance.
2. Measured embedding SNR is `32.40 dB`, and both clean audio and `15 dB AWGN + 6.8 kHz LPF` maintain `BER = 0.0` with $p_{\mathrm{val}} = 1.526\times 10^{-5}$.

</details>

- **Common Pitfall**: Reporting BER without payload length $K$ and binomial $p$-value lacks statistical power—even 4/4 bits matches by chance `6.25%` of the time.

<a id="e28-02"></a>

### E28-02: `[T3 Lab · Zero-GPU Simulation]` AudioMarkBench Neural RVQ Codec Re-Encoding Washout Evidence

- **CLI**: `python3 scripts/omni_lab.py run E16-08 --trace`
- **Problem**: Pass the `32.40 dB` waveform-watermarked speech through a 4-codebook, 32-centroid, 16-dim latent, `3.2 kHz` band-limited RVQ codec (seed `1608`), recording reconstruction SNR, quantization MSE, flipped bits, BER, and binomial $p$-value.

<details><summary>Reference Solution and Numerical Verification</summary>

1. Reconstructed speech still sounds crisp at `21.55 dB` SNR with RVQ MSE just `0.0006`, yet `10` of 16 bits flip, pushing `BER = 0.625` and $p_{\mathrm{val}} = 0.8949$—complete washout.
2. Neural codecs retain the perceptually dominant subspace while discarding faint high-frequency phase residuals, erasing post-hoc waveform marks along with codec redundancy.

</details>

- **Common Pitfall**: Crisp perceptual reconstruction (`21.55 dB`) does not mean a post-hoc waveform watermark survived; always verify detector BER and $p$-value.

<a id="e28-03"></a>

### E28-03: `[T3 Lab · Zero-GPU Simulation]` Codec-Latent Dirty-Paper Watermark Survival Across Unseen RVQ Re-Encoding

- **CLI**: `python3 scripts/omni_lab.py run E16-09 --trace`
- **Problem**: Embed a 16-bit dirty-paper watermark at margin $\Delta = 1.20$ (key `1609`) in a low-frequency perceptual DCT latent space, pass it through an unseen 4-layer RVQ codec (seed `1699`), and add `20 dB` white noise. Record SNR, BER, and $p$-value, then solve `q-e28-06` for host `+0.71`, target `+1`, and $\Delta = 0.50$.

$$
\mathbf{z}_{\mathrm{wm}} = \mathbf{z} + \mathbf{P}^{\top}\!\bigl(\Delta\,\tilde{\mathbf{b}} - \mathbf{P}\mathbf{z}\bigr),
\qquad
\hat{\mathbf{s}} = \mathbf{P}\hat{\mathbf{z}} = \Delta\,\tilde{\mathbf{b}} + \mathbf{P}\boldsymbol{\eta}_{\mathrm{codec}}
\tag{S28-2}
$$

Here, $\mathbf{z}$ denotes the host latent vector, $\mathbf{P}$ denotes the keyed orthonormal projection matrix, $\tilde{\mathbf{b}}$ denotes the bipolar payload, $\Delta$ denotes the embedding margin, and $\boldsymbol{\eta}_{\mathrm{codec}}$ denotes re-encoding noise.

<details><summary>Reference Solution and Numerical Verification</summary>

1. Embedding SNR is `18.02 dB` and unseen-RVQ reconstruction SNR is `21.98 dB`. Clean and pure unseen-RVQ streams both achieve `BER = 0.0` ($p = 1.526\times 10^{-5}$); adding `20 dB` white noise flips only 2 bits (`BER = 0.125`, $p = 0.00209$).
2. `q-e28-06`: adjustment $0.50 - 0.71 = \mathbf{-0.21}$ cancels host interference exactly; after `-0.10` codec noise, the received projection remains `+0.40 > 0` with zero sign flip.

</details>

- **Common Pitfall**: Cross-codec survival benchmarks must evaluate against an unseen independent codebook seed so codebook leakage cannot inflate survival rates.

<a id="e28-04"></a>

### E28-04: `[T4 System · Zero-GPU Simulation] ★` Redwing Graph-Laplacian Discrete-Token Watermark Spectral Decay Theorem

- **CLI**: `python3 scripts/omni_lab.py run E16-10 --trace`
- **Problem**: With vocabulary $V = 32$, 4 clusters, intra-cluster transition `0.90`, self-loop `0.40` ($\gamma = 0.60$), length `240`, bias `1.6`, and $r = 2$ re-tokenization steps (seed `1610`), verify $\lambda_2$, two-step decay $(1 - \gamma\lambda_2)^2$, Dirichlet energy, and post-re-tokenization $z$-scores.

$$
\mathcal{E}(\mathbf{f}) = \mathbf{f}^{\top}\mathbf{L}_{\mathrm{rw}}\mathbf{f},
\qquad
\mathbf{T}^r \mathbf{f}_2 = (1 - \gamma\lambda_2)^r \mathbf{f}_2
\tag{S28-3}
$$

Here, $\mathbf{L}_{\mathrm{rw}}$ denotes the random-walk graph Laplacian over acoustic neighbors, $\mathbf{f}_2$ and $\lambda_2$ denote its Fiedler eigenvector and eigenvalue, $\gamma$ denotes escape probability, and $r$ denotes re-tokenization steps.

<details><summary>Reference Solution and Numerical Verification</summary>

1. The Fiedler value is $\lambda_2 = 0.06933$ with theoretical two-step decay `0.91854` and eigen-equation residual $< 10^{-12}$; Dirichlet energy is `0.0947` for Redwing vs. `0.9766` for random hashing.
2. Under `82.92%` token substitution, random hashing collapses from $z = 9.553$ to `0.645`, while Redwing stays strong at **`6.971`** (from `8.779`).

</details>

- **Common Pitfall**: Transplanting random text red–green lists onto discrete speech tokens collapses detection immediately once acoustic-neighbor re-tokenization occurs.

<a id="e28-05"></a>

### E28-05: `[T4 System · Derivation and Lab] ★` Re-Encoded Shannon Watermark Capacity Comparison and PartialSpoof Platt Calibration

- **CLI**: `python3 scripts/omni_lab.py run E16-11 --trace`
- **Problem**: (1) Compare Shannon watermark capacity between a waveform channel (`2,000 Hz, -14 dB`) and a latent channel (`1,200 Hz, +6 dB`). (2) Verify ECE reduction on held-out split `[4:]` after fitting Platt calibration on the first 4 utterances. (3) Compute `q-e28-02` fragment IoU and 6-frame FSM output.

$$
C_{\mathrm{wm}} = B_{\mathrm{eff}}\log_2\!\bigl(1 + 10^{\mathrm{SNR}_{\mathrm{eff}}/10}\bigr),
\qquad
\hat{p}_t = \sigma_{\mathrm{sig}}(a\,z_t + b)
\tag{S28-4}
$$

Here, $B_{\mathrm{eff}}$ and $\mathrm{SNR}_{\mathrm{eff}}$ denote effective bandwidth and post-codec SNR, $z_t$ denotes raw frame logit, and $a, b$ denote Platt calibration parameters.

<details><summary>Reference Solution and Numerical Verification</summary>

1. Capacity is `112.64 bps` for the waveform channel vs. `2,779.75 bps` for the latent channel—a **`24.68×`** gain. Fitting $a^\star = 7.079$ and $b^\star = 14.893$ on the first 4 utterances reduces held-out ECE from `0.2019` to `0.0172` (`11.7×`).
2. `q-e28-02`: fragments `[0.40, 0.48]` and `[0.52, 0.60]` each have IoU `0.40 < 0.50` against `[0.40, 0.60]`, dropping `Seg-F1@0.5` to zero; the 6-frame vector `[0.12, 0.56, 0.85, 0.44, 0.88, 0.15]` through hysteresis FSM (`0.65 / 0.38 / L>=3`) outputs `[0, 0, 1, 1, 1, 0]`.

</details>

- **Common Pitfall**: Always fit Platt parameters on a separate validation set and evaluate on held-out data; never fit and test on the same split.

<a id="e28-06"></a>

### E28-06: `[T2 Derivation · Zero-GPU Simulation]` PeakNetFP Sparse Spectral-Peak Point-Cloud Fingerprint Speed-Invariance Check

- **CLI**: `python3 scripts/omni_lab.py run E16-12 --trace`
- **Problem**: Stretch triple peaks `(1.0, 2.0, 5.0) s` (and `(1.2, 2.4, 6.0) s` for `q-e28-07`) by `1.35×`, compare Shazam gap $\Delta t_{12}$ against `PeakNetFP` log-ratio $\rho_{123}$, and verify Top-1 retrieval across `0.75× / 1.00× / 1.35×` on a 5-track library under `12 dB` noise.

$$
\rho'_{ijk} = \ln\frac{t'_k - t'_i}{t'_j - t'_i} = \ln\frac{s(t_k - t_i)}{s(t_j - t_i)} = \rho_{ijk}
\tag{S28-5}
$$

Here, $t_i < t_j < t_k$ denote three spectral-peak timestamps, $s > 0$ denotes the playback speed factor, and $\rho_{ijk}$ denotes the speed-invariant log-interval ratio.

<details><summary>Reference Solution and Numerical Verification</summary>

1. Absolute gap $\Delta t_{12}$ shifts from `1.00 s` to `1.35 s` and mismatches, whereas both triples hold exact invariance $\rho_{123} = \ln 4 = \mathbf{1.3863}$.
2. Track 0 yields `15` peaks and `270` triplet hashes: both methods hit `100.0%` at `1.00×`, yet Shazam collapses to `0.0%` at both `0.75×` and `1.35×`, while `PeakNetFP` scores `100.0%` across all three speeds.

</details>

- **Common Pitfall**: Two-peak fingerprints built on absolute time differences break completely under modest speed changes.

<a id="e28-07"></a>

### E28-07: `[T1 Warm-Up · Compliance Matrix]` Automated Global Audio AI Regulatory Compliance Matrix Audit

- **CLI**: `python3 scripts/omni_lab.py run E16-14 --trace`
- **Problem**: Audit 5 cross-regional EU/China/US audio configurations, plus `q-e28-08` Product A (`50k`-MAU podcast service using only C2PA 2.1) and Product B (workplace emotion scoring with unconsented voiceprint storage).

<details><summary>Reference Solution and Numerical Verification</summary>

1. Five-case verdicts: EU workplace emotion is `PROHIBITED`; single-layer C2PA is `HIGH_RISK_SINGLE_LAYER`; missing `GB 45438-2025` implicit metadata is `NON_COMPLIANT`; US robocall triggers `3` violations (TCPA, BIPA, ELVIS), while the `80k`-MAU California service is `NON_COMPLIANT` under `CA SB 1000` zero-MAU threshold (`NO FAKES Act` reports `PENDING_NOT_ENACTED`); the fully equipped stack is `COMPLIANT`.
2. `q-e28-08`: Product A breaches `CA SB 1000` (no public detector), lacks washout-resilient latent watermarks, and omits China implicit metadata; Product B breaches EU Art. 5 and Illinois BIPA SB 2979 per-person recovery, requiring removal of emotion scoring and written biometric consent.

</details>

- **Common Pitfall**: Because `CA SB 1000` removed the 1M MAU exemption, small and mid-sized platforms must still provide a free public verification tool.

<a id="e28-08"></a>

### E28-08: `[T3 Lab · Zero-GPU Verification]` ASVspoof 5 Standalone minDCF (β = 1.90), Tandem min-tDCF, and C_llr Calibration Check

- **CLI**: `python3 scripts/omni_lab.py run V3-E28-08 --trace`
- **Problem**: Compute $\beta_{\mathrm{dcf}}$ for $C_{\mathrm{miss}} = 1$, $C_{\mathrm{fa}} = 10$, and $\pi_{\mathrm{spf}} = 0.05$, then verify `minDCF`, `min-tDCF`, `EER`, and $C_{\mathrm{llr}}$ across 400 samples (seed `20262808`). Also hand-compute `q-e28-03` normalized DCF on 8 samples at thresholds `0.0` vs. `-0.5`.

$$
\beta_{\mathrm{dcf}} = \frac{C_{\mathrm{miss}}(1 - \pi_{\mathrm{spf}})}{C_{\mathrm{fa}}\,\pi_{\mathrm{spf}}},
\qquad
C_{\mathrm{llr}} = \frac{1}{2\ln 2}\left(\frac{1}{N_+}\sum_{y_n=1}\ln(1 + e^{-\ell_n}) + \frac{1}{N_-}\sum_{y_n=0}\ln(1 + e^{+\ell_n})\right)
\tag{S28-6}
$$

Here, $\pi_{\mathrm{spf}}$ denotes the spoof prior, $\ell_n$ denotes the log-likelihood-ratio score, and $N_+, N_-$ denote genuine and spoof sample counts.

<details><summary>Reference Solution and Numerical Verification</summary>

1. $\beta_{\mathrm{dcf}} = 0.95 / 0.50 = \mathbf{1.90}$, and all-zero abstention $\ell_n \equiv 0$ yields exactly $C_{\mathrm{llr}}(0) = \mathbf{1.000000\ \mathrm{bit}}$. Script verification gives `minDCF = 0.0335`, `min-tDCF = 0.0750`, `EER = 0.0150`, and $C_{\mathrm{llr}} = \mathbf{0.215972\ \mathrm{bit}}$.
2. `q-e28-03`: with genuine scores `[4.0, 3.0, 1.0, -0.5]` and spoof scores `[0.5, -1.0, -2.0, -3.0]`, normalized DCF drops from `0.7250` at threshold `0.0` to `0.2500` at threshold `-0.5`.

</details>

- **Common Pitfall**: Any $C_{\mathrm{llr}} > 1\ \mathrm{bit}$ indicates calibration worse than an uninformative baseline; calibrate scores before deployment even if EER looks low.

<a id="e28-09"></a>

### E28-09: `[T3 Lab · Zero-GPU Verification]` McAdams Conjugate Pole-Angle Warping Real-Coefficient Identity and Latent Spread-Spectrum BER

- **CLI**: `python3 scripts/omni_lab.py run V3-E28-09 --trace`
- **Problem**: Using three conjugate LPC pole pairs (angles `[0.45, 1.15, 2.05]`, radii `[0.92, 0.88, 0.85]`), verify real-coefficient residual and stability at $\alpha = 0.8$ plus identity error at $\alpha = 1.0$ (matching `q-e28-04`). Then test a 16-bit spread-spectrum mark (strength `0.3`) in a 512-dim latent vector under noiseless and $\sigma = 1.5$ noise conditions.

$$
\phi'_k = \operatorname{sign}(\phi_k)\,\lvert \phi_k \rvert^{\alpha},
\qquad
\tilde{A}(z) = \prod_{k=1}^{P}\bigl(1 - r_k e^{\mathrm{j}\phi'_k} z^{-1}\bigr)
\tag{S28-7}
$$

Here, $r_k < 1$ and $\phi_k$ denote pole radius and phase angle, $\alpha$ denotes the warping exponent, and $\tilde{A}(z)$ denotes the warped vocal-tract polynomial.

<details><summary>Reference Solution and Numerical Verification</summary>

1. Conjugate-symmetric warping with $r_k < 1$ preserves real, stable coefficients: maximum imaginary residual is `0.0`, maximum radius stays `0.92`, and the $\alpha = 1.0$ identity error is $< 10^{-12}$.
2. Latent spread-spectrum embedding reaches `9.5991 dB` SNR, achieving `BER = 0.0` cleanly and `BER = 0.1875` under severe $\sigma = 1.5$ noise.

</details>

- **Common Pitfall**: Breaking conjugate symmetry or pushing any pole radius to $\ge 1$ creates complex distortion or unstable whistling filters.

<a id="e28-10"></a>

### E28-10: `[T2 Derivation · Regulatory Inventory]` Compliance Audit of Seven Global Audio AI Statutes (EU AI Act, GB 45438, and CA SB 1000)

- **CLI**: `python3 scripts/omni_lab.py run V3-E28-10 --trace`
- **Problem**: Parse the statutory ledger in [HB-06 §3.4](../codes/chapters/ch00/research_en/06_benchmarks_errata_and_licenses.md#sec-3-4) to verify total statute count (`REG-01` through `REG-07`), the split between enacted/active vs. pending bills, and coverage of all three anchor jurisdictions.

<details><summary>Reference Solution and Numerical Verification</summary>

1. Parsing confirms exactly `7` statutes (`REG-01..REG-07`): `6` active or enacted and `1` pending legislative bill (the US federal `NO FAKES Act`).
2. All three anchor statutes—EU AI Act, China GB 45438-2025, and California SB 1000—are present and map directly into the automated launch gate $\mathcal{G}_{\mathrm{ship}}$.

</details>

- **Common Pitfall**: Never conflate pending legislative proposals with active laws; every compliance table must separate current legal status by jurisdiction.

<a id="e28-11"></a>

### E28-11: `[T2 Derivation · Specimen Audit]` PartialSpoof 20 ms Frame-Level Tampering Localization and 144-Corpus Four-Layer License Audit

- **CLI**: `python3 scripts/omni_lab.py run V3-E28-11 --trace`
- **Problem**: Parse `SPEC-15` `rt_partialspoof_004` (`3,420 ms` at `20 ms` hop) to verify total frame count, tampered frame span, and tampered fraction (linking to `q-e28-01` utterance dilution), then tally the four-layer license traffic-light counts across all 144 active SSOT corpora.

<details><summary>Reference Solution and Numerical Verification</summary>

1. Total frames equal `171`, with inclusive tampered frames `56..92` spanning `37` frames (`0.2164`, or `21.64%`). In `q-e28-01`, global pooling dilutes a `0.4 s` edit inside a `10 s` clip by `25×`, whereas `SAL` intra-segment consistency clustering localizes edits without relying on seam artifacts.
2. Across the 144 active corpora, license traffic lights close cleanly at `35` green, `60` yellow, and `49` red (`35 + 60 + 49 = 144`).

</details>

- **Common Pitfall**: Counting an inclusive frame range requires adding `1` (`92 - 56 + 1 = 37`); missing that frame shifts boundary labels by `20 ms`.
