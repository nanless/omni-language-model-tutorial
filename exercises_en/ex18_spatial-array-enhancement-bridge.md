# Workbook: Chapter 18: Extension II — Spatial Audio, Mic-Array Bridge & Generative SE

🌐 [简体中文](../exercises/ex18_spatial-array-enhancement-bridge.md) ｜ **English**

> This companion workbook collects all **14** zero-GPU exercises and progressive solutions (`E18-01–E18-14`) for [Chapter 18: Extension II — Spatial Audio, Mic-Array Bridge & Generative SE](../chapters_en/18_spatial-array-enhancement-bridge.md) in Volume III alongside the main monograph.
>
> - **Back to chapter**: [Chapter 18: Extension II — Spatial Audio, Mic-Array Bridge & Generative SE](../chapters_en/18_spatial-array-enhancement-bridge.md)
> - **Check student stubs**: `.venv/bin/python scripts/omni_lab.py check ch18`
> - **List chapter runners**: `.venv/bin/python scripts/omni_lab.py run ch18 --list`

---

### 18.5.2 14 Zero-GPU Exercises (E18-01 – E18-14) and 8-Clip Audition Verification

All 14 exercises run via deterministic pure NumPy (kernel [`spatial_foa_bridge.py`](../codes/chapters/ch15/core/spatial_foa_bridge.py), runner [`chapter15_experiments.py`](../codes/chapters/ch15/chapter15_experiments.py), 8-WAV verifier [`generate_ch15_audio.py`](../codes/chapters/ch15/examples/generate_ch15_audio.py)) in under `0.5 s` from the repository root:

```bash
.venv/bin/python -m codes.chapters.ch15.chapter15_experiments
.venv/bin/python -m codes.chapters.ch15.examples.generate_ch15_audio --check
```

Five core exercises covering all five tracks appear inline below; the remaining nine extended exercises follow in the collapsible section.

<a id="e18-01"></a>

#### E18-01: `[Warm-Up · Hand & Script]` Sister-Book Bridge — 4-Mic ULA DSB vs. Distortionless MVDR

**Prompt**: Take a 4-mic ULA along $-y$ ($y_m = -m d,\ m=0,1,2,3$) with $d = 0.04\,\mathrm{m}$, $f = 2{,}000\,\mathrm{Hz}$, $c = 343\,\mathrm{m/s}$, target at $\phi_s = 0^\circ$ ($\sigma_s^2 = 1$), interferer at $\phi_i = +45^\circ$ ($\sigma_i^2 = 1$, `SIR = 0 dB`), and white sensor noise `SNR = 20 dB` ($\sigma_n^2 = 0.01$). Using §18.1.1 and the sister textbook's Ch. 2/4 steering vector $a_m(\phi)=\exp(j\frac{2\pi f}{c}y_m\sin\phi)$ and MVDR weights $\mathbf{w}_{\mathrm{MVDR}}=\frac{\mathbf{R}_{i+n}^{-1}\mathbf{a}(\phi_s)}{\mathbf{a}(\phi_s)^H\mathbf{R}_{i+n}^{-1}\mathbf{a}(\phi_s)}$ (diagonal loading $10^{-6}$), compute output SINR, target gain, and interferer attenuation for single Mic-0, DSB, and MVDR, plus MVDR's net gains over Mic-0 and DSB.

<details>
<summary>Hint / Key Step / Final Answer</summary>

- **Hint & Key Step**: Steering vector $a_m(\phi) = \exp(-\mathrm{j}2\pi f m d \sin\phi / c)$ gives $\mathbf{a}_s = [1,1,1,1]^\top$ and step phase `~1.036 rad` at $\phi_i = +45^\circ$. Single Mic-0 gives $\mathrm{SINR}_{\mathrm{raw}} = 10\log_{10}\frac{1}{1+0.01} = \mathbf{-0.043\,\mathrm{dB}}$.
- **Final Answer**: DSB maintains `1.0` target gain, leaves `0.1959` interferer power (**`-7.080 dB`**), and reaches $\mathrm{SINR}_{\mathrm{DSB}} = \mathbf{7.025\,\mathrm{dB}}$. MVDR holds exact **`1.0000`** target gain, carves a **`-57.254 dB`** deep null at `+45°`, and boosts output SINR to **`25.076 dB`** (**`+25.119 dB`** over Mic-0; **`+18.051 dB`** over DSB).

</details>

<a id="e18-04"></a>

#### E18-04: `[Challenge ★ · Derivation & Experiment]` Observation Adding (OA) Monotonic SAR Law and U-Shaped WER Valley

**Prompt**: Apply Eq. `(18-7)` $\hat{\mathbf{y}}(\alpha) = \alpha\hat{\mathbf{s}}_{\mathrm{SE}} + (1 - \alpha)\mathbf{y}$ to `E18-03`'s single-mic nonlinear output across $\alpha \in \{0.0, 0.2, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0\}$. Verify Eqs. `(18-8)` and `(18-10)` ($\alpha^2$ artifact scaling and monotonic SAR), and find the optimal $\alpha^\star$ under $\lambda_{\mathrm{art}} = 10.0$ and proxy $\mathrm{WER}_{\mathrm{proxy}}(\alpha) = 5.0 + 26.0\,\frac{P_n(\alpha)}{P_t(\alpha)} + 260.0\,\frac{P_a(\alpha)}{P_t(\alpha)}$ (`%`).

<details>
<summary>Hint / Key Step / Final Answer</summary>

- **Hint & Key Step**: Raw observation carries zero artifact, so $P_a(\alpha) = \alpha^2 P_a(1)$ holds across the grid to machine precision; target SAR rises monotonically with $1-\alpha$ from **`12.2479 dB`** ($\alpha=1.0$) to **`17.0890 dB`** ($\alpha=0.6$) and `18.771 dB` ($\alpha=0.5$).
- **Final Answer**: Raw noisy ($\alpha=0.0$) scores `17.810%` proxy WER while pure aggressive SE ($\alpha=1.0$) worsens to `20.809%`; **coarse-grid optimum $\alpha^\star = 0.5$** hits **`13.094%`** WER and peak AB-SDR **`5.0684 dB`** (fine sweep in Fig. 69(b) bottoms at `13.07%` at $\alpha^\star = 0.47$).

</details>

<a id="e18-06"></a>

#### E18-06: `[Warm-Up · Hand & Script]` Miipher-2 Million-Hour Budget, MeanFlowSE 1-NFE Tradeoff, and URGENT Rift

**Prompt**: (1) Cleaning $1{,}000{,}000$ hours on `64` accelerators (ignoring I/O), compare batch-8 `Miipher-2` ($\mathrm{RTF} = 0.0078$) against an autoregressive enhancer ($\mathrm{RTF} = 0.15$) in accelerator-hours, 64-chip wall-clock days, and speedup; also contrast 16-step streaming diffusion (`2.5 ms/step`, `20 ms` hop) against `MeanFlowSE` 1-NFE (same step time). (2) On the 6-system URGENT example with SI-SDR `[14.8, 13.9, 12.6, 10.2, 8.9, 7.4]` dB and simulated MOS `[3.55, 3.68, 4.18, 4.35, 4.12, 3.95]`, compute Spearman rank correlation $\rho_S$.

<details>
<summary>Hint / Key Step / Final Answer</summary>

- **Hint & Key Step**: Accelerator hours $= H_{\mathrm{audio}}\times\mathrm{RTF}$, wall days $= H_{\mathrm{GPU}}/(64\times 24)$; tie-free Spearman $\rho_S = 1 - \frac{6\sum d_i^2}{n(n^2-1)}$.
- **Final Answer**: (1) `Miipher-2` requires **`7,800`** accelerator-hours (**`5.08`** days) vs. **`150,000`** hours (**`97.66`** days) for AR—a **`19.23×`** speedup. Streaming extension: 16-step diffusion takes `40.0 ms` per `20 ms` hop ($\mathrm{RTF}=2.0$, non-real-time), whereas `MeanFlowSE` 1-NFE takes `2.5 ms` ($\mathrm{RTF}=0.125$, comfortably real-time) with less multi-step drift, though content checks remain mandatory below `-5 dB`. (2) Ascending ranks $r_x=[6,5,4,3,2,1]$, $r_y=[1,2,5,6,4,3]$ give $\sum d_i^2 = 52$ and $\rho_S = 1 - 52/35 = -17/35 = \mathbf{-0.4857}$—resynthesis phase changes penalize SI-SDR even when listening quality improves, so WER, similarity, and blind listening must be audited together.

</details>

<a id="e18-09"></a>

#### E18-09: `[Experiment · Zero-GPU]` Binaural Cone of Confusion (ITD / ILD) vs. Single-Frame 4-Channel FOA

**Prompt**: Using our unified frame and Eq. `(18-11)` ($a_{\mathrm{head}} = 0.0875\,\mathrm{m},\ c = 343\,\mathrm{m/s}$), compute Woodworth ITD and front-back ambiguity for two angle sets: (A) hand-check set $\phi \in \{+45^\circ, +135^\circ, -45^\circ\}$; (B) script verification set (`chapter15_experiments.py`) $\phi \in \{+30^\circ, +150^\circ, -60^\circ\}$. Then compare binaural ILD (4 virtual loudspeakers, `seed=1409`, `4096`-sample `16 kHz` white noise), mono-downmix ILD, and single-frame 4-channel FOA disambiguation.

<details>
<summary>Hint / Key Step / Final Answer</summary>

- **Hint & Key Step**: Scale factor $a_{\mathrm{head}}/c \approx 0.2551\,\mathrm{ms}$. For `+45°` and `+135°`, $\alpha_{\mathrm{lat}} = \pi/4$ gives $\tau_{\mathrm{ITD}} = 0.2551(\pi/4 + \sqrt{2}/2) = \mathbf{+0.3807\,\mathrm{ms}}$; for `+30°` and `+150°`, $\alpha_{\mathrm{lat}} = \pi/6$ gives $\mathbf{+0.2611\,\mathrm{ms}}$.
- **Final Answer**: (1) **Cone of confusion**: front-back ITD difference is identically **`0.0 ms`** in both sets; mirror right-front angles yield **`-0.3807 ms`** (`-45°`) and **`-0.4881 ms`** (`-60°`). (2) **Binaural ILD & mono collapse**: white noise gives mirrored **`+4.688 dB` / `-4.688 dB`** at $\pm 45^\circ$ (real female speech in `ch15_05/06` yields **`+3.166 dB` / `-3.166 dB`** due to lower high-frequency energy) and **`+3.766 dB` / `-3.766 dB`** at $\pm 30^\circ$; mono downmix zeroes all to **`0.000 dB`**. (3) **4-channel FOA resolution**: the sign of $\operatorname{Re}(W_{\mathrm{FOA}}^* X)$ and Eq. `(18-15)` resolve `[45.0°, 135.0°]` and **`[30.0°, 150.0°]`** cleanly in one frame.

</details>

<a id="e18-14"></a>

#### E18-14: `[System · Selection & Script]` Hard-Constraint Front-End-to-Omni Stack Routing Across Five Real Scenarios

**Prompt**: Apply §18.5.1's constraints and `select_frontend_omni_stack`'s 6-level priority router. Priority levels: (1) open-fit or $\le 5\,\mathrm{ms}$ → `1.3 ms` hearable stack (needs budget $\ge 1.5\,\mathrm{ms}$ with `0.2 ms` margin). (2) Offline cleaning → `0.0 ms` Miipher-2; (3) $\ge 4$ mics + spatial → `20.0 ms` spatial stack; (4) 1 mic + spatial → `30.0 ms` SING. (5) $\ge 2$ mics → `24.0 ms` linear array (`LINEAR_ARRAY_PLUS_OA_OMNI`); (6) 1 mic real-time non-spatial → `32.0 ms` continuous SE+OA. Output stack ID, algorithmic latency, and feasibility for:

- (1) Open-fit hearing aid (`2.0 ms`, 2 mics, spatial); (2) Far-field meeting room (`40 ms`, 4 mics, spatial); (3) Single-mic smart glasses (`50 ms`, 1 mic, spatial); (4) Hands-free phone duplex agent (`40 ms`, 1 mic, non-spatial); (5) Million-hour offline corpus cleaning.

<details>
<summary>Hint / Key Step / Final Answer</summary>

- **Hint & Key Step**: Check mic count, spatial flag, open-fit flag, and latency cap per scenario; tightening the 4-mic spatial budget to `19.99 ms` (`< 20.0 ms`) flips the feasibility gate to false.
- **Final Answer**: (1) **`ULTRA_LOW_LATENCY_HEARABLE`** (`1.3 ms <= 2.0 ms`, feasible, `0.7 ms` margin); (2) **`FOA_OR_ARRAY_SPATIAL_OMNI`** (`20.0 ms <= 40 ms`, feasible); (3) **`SING_MONAURAL_MICROSTRUCTURE`** (`30.0 ms <= 50 ms`, feasible); (4) **`SINGLE_MIC_CONTINUOUS_GEN_SE_OA`** (`32.0 ms <= 40 ms`, feasible); (5) **`MIIPHER2_CORPUS_CLEANER`** (`0.0 ms` offline tag, feasible; budget throughput at batch-8 `RTF = 0.0078`).

</details>

<details>
<summary>Extended Exercises: Phase Destruction, OPD, FOA, SING, SO(3) & Comb Wall (9 Problems)</summary>

> Covered IDs: `E18-02`, `E18-03`, `E18-05`, `E18-07`, `E18-08`, `E18-10` to `E18-13`.

<a id="e18-02"></a>

#### E18-02: `[Experiment · Zero-GPU]` Array-Before-Codec Cascade Order and Independent-Codec Phase Destruction

Keeping [E18-01](#e18-01)'s fixed 4-mic MVDR weights $\mathbf{w}_{\mathrm{MVDR}}$, inject independent uniform phase jitter $\Delta\phi_m \sim \mathcal{U}[-\sigma_\phi, +\sigma_\phi]$ across $\sigma_\phi \in \{0^\circ, 15^\circ, 30^\circ, 60^\circ, 90^\circ\}$ (`300` trials, `seed=1402`). Compare against Eq. `(18-3)` and report the `60°` SINR drop and leakage.

- **Reference Answer**: Mean SINRs across the five levels are **`25.076` / `20.556` / `16.845` / `10.355` / `5.823 dB`**. At `60°`, SINR plunges **`14.721 dB`** (target gain drops to `0.8598`); mean linear leakage converts to **`-10.0703 dB`** (matching Eq. `18-3`) while per-trial dB mean is **`-12.3774 dB`** (`2.3071 dB` Jensen difference).

<a id="e18-03"></a>

#### E18-03: `[Experiment · Zero-GPU]` Iwamoto OPD Decomposition and AB-SDR Artifact Penalty

On `16 kHz`, $N = 4096$ unit-RMS harmonic speech $\mathbf{s}$ and `+3 dB` white noise $\mathbf{n}$ (`seed=1403`), evaluate Eqs. `(18-4)`–`(18-6)` ($\lambda_{\mathrm{art}} = 10.0$) for raw $\mathbf{y} = \mathbf{s} + \mathbf{n}$, linear MVDR $\hat{\mathbf{s}}_{\mathrm{MVDR}} = \mathbf{s} + 0.316\mathbf{n}$, and nonlinear SE $\hat{\mathbf{s}}_{\mathrm{SE}} = 0.90\mathbf{s} + 0.14\mathbf{n} + 0.22\mathbf{a}_\perp$.

- **Reference Answer**: Raw noisy and linear MVDR have **`0.0`** artifact power, with `SDR = AB-SDR` equal to **`3.0742 dB`** and **`13.0302 dB`**. Nonlinear SE hits `SNR_res = 19.1744 dB`, standard `SDR = 11.4455 dB`, and `SAR_tgt = 12.2479 dB` (script `nonlin_sar_db = 12.3001 dB` uses the BSS Eval numerator $P_t + P_n$ vs. $P_t$), yet `AB-SDR` collapses to **`2.1606 dB`** (worse than raw); Pythagorean energy conservation and orthogonality both hold to machine precision.

<a id="e18-05"></a>

#### E18-05: `[Challenge ★ · Derivation & Experiment]` Generative SE Low-SNR Phoneme Hallucination Cliff

On 8 phoneme prototypes on the $\mathbb{R}^4$ unit sphere with a bigram prior (`60` utterances × `16` frames, `35%` proper-noun/digit jumps, `seed=1405`), sweep $\mathrm{SNR} \in \{-10, -5, 0, +5, +10\}\,\mathrm{dB}$ comparing discriminative MMSE, discrete-input SELM (`LM weight 1.35`), and continuous hybrid LM (`0.45`).

- **Reference Answer**: At `-5 dB`, discriminative off-manifold MSE is **`0.1271`** (recon `0.1851`), while generative off-manifold MSE stays **`0.0000`** (recon `0.3917` / `0.2495`). Discrete SELM hallucinates **`58.78%` / `48.22%`** at `-10 / -5 dB` (`-5 dB` PER `71.15%`), whereas continuous hybrid cuts hallucination to **`28.56%` / `15.11%`** (`-5 dB` PER `50.42%`) and beats discriminative PER at `+5 dB` (**`2.60%`**, `0.00%` hallucination vs. `2.92%` discriminative and `26.77%` SELM).

<a id="e18-07"></a>

#### E18-07: `[Experiment · Zero-GPU]` AmbiX (ACN/SN3D) FOA Active-Intensity 3D Localization and Diffuseness

Using Eqs. `(18-12)`, `(18-13)`, and `(18-15)` (Hann STFT, `N_FFT=512`, hop `256`, `seed=1407`), encode free-field waves at $(\phi, \theta_{\mathrm{el}}) \in \{(45^\circ, 0^\circ), (-60^\circ, 30^\circ), (135^\circ, -20^\circ)\}$ and verify DOA error and diffuseness; then measure diffuseness of a 24-source Fibonacci-sphere isotropic diffuse field.

- **Reference Answer**: Free-field DOAs recover **`(45.0°, 0.0°)`**, **`(-60.0°, 30.0°)`**, and **`(135.0°, -20.0°)`** with **`0.0000°`** max error and **`0.0000`** diffuseness; the 24-source diffuse field measures **`0.9783`** (exact `0.978337`).

<a id="e18-08"></a>

#### E18-08: `[Challenge ★ · Derivation & Experiment]` Mono-Downmix Spatial Collapse and Artificial Diffuseness Law

Encode a `16 kHz`, `0.32 s` source at `(45°, 20°)` (`seed=1408`) into AmbiX FOA; verify full 4-channel error, mono $W_{\mathrm{FOA}}$ $L_2$ difference against `(160°, -35°)` and Eq. `(18-16)` Fisher info, 4-channel mean $L_2$ difference between `(30°, 15°)` and `(60°, 15°)`, and artificial diffuseness for $\sigma_\phi \in \{0^\circ, 20^\circ, 45^\circ, 90^\circ\}$ vs. Eq. `(18-18)`.

- **Reference Answer**: Full 4-channel error **`0.0000°`**, diffuseness `0.0000`; mono $W_{\mathrm{FOA}}$ $L_2$ difference, Fisher info, and the `30°` vs. `60°` 4-channel mean difference are all **`0.0`**. Jitter at `45°` measures **`0.1864`** (theory `0.1894`), and `90°` measures **`0.5954`** (theory $1 - 4/\pi^2 = \mathbf{0.5947}$).

<a id="e18-10"></a>

#### E18-10: `[Challenge ★ · Derivation & Experiment]` SING Single-Mic Microstructure Sensing and Narrowband Failure

Run `E18-10` in `chapter15_experiments.py` (Eq. `18-19`, 3-notch single-mic model, `seed=1410`, 8 sectors × 25 trials = 200, chance `12.5%`) across `16 kHz` broadband (`15 dB` SNR), telephone proxy (`<= 3.4 kHz`), and `1 kHz` pure tone.

- **Reference Answer**: Broadband hits `196/200` (**`98.0%`**, MAE **`1.57°`**); telephone proxy drops to `117/200` (**`58.5%`**, MAE **`39.60°`**); `1 kHz` pure tone collapses to `24/200` (**`12.0%`**, near `12.5%` chance, MAE **`86.40°`**).

<a id="e18-11"></a>

#### E18-11: `[Experiment · Zero-GPU]` $\mathrm{SO}(3)$ Wigner-D Spherical-Harmonic Rotation Equivariance & Energy Invariance

For a `2048`-sample AmbiX FOA signal from `(35°, 15°)` (`seed=1411`), build intrinsic Z–Y–X rotations $\mathbf{R}_1(40^\circ, -20^\circ, 15^\circ)$ and $\mathbf{R}_2(-55^\circ, 25^\circ, -10^\circ)$ with block-diagonal $\mathbf{D}_{\mathrm{AmbiX}}(\mathbf{R})$ per §18.4.1 and [Appendix C §23.4](../chapters_en/23_appendix-advanced-math.md#sec-23-4) (sister textbook Ch. 14), checking orthogonality, determinant, group homomorphism, intensity equivariance, energy/diffuseness invariance, and rotated DOA.

- **Reference Answer**: Orthogonality, group homomorphism, and intensity equivariance all match to machine precision, determinant is **`+1.0`**, energy and diffuseness errors are **`0.0`**, and rotated DOA lands at **`(77.5524°, 39.8134°)`**.

<a id="e18-12"></a>

#### E18-12: `[Experiment · Zero-GPU]` Open-Fit Hearing-Aid Comb Filtering and the 5 ms Illustrative Budget

Under §18.4.2's feedforward comb-filter model and Eq. `(18-27)` ($g_d = 1.0, g_p = 0.85$), compute first notch $f_{\mathrm{notch},0}$, notch spacing $\Delta f$, notch count in closed `[300, 4000] Hz`, peak-to-valley depth $D_{\mathrm{p2v}}$, and `≤ 5 ms` pass/fail for $\tau_p \in \{1, 2, 5, 12, 80\}\,\mathrm{ms}$.

- **Reference Answer**: Peak-to-valley depth stays **`21.82 dB`** across all delays. Passing: `1 ms` (`500 / 1000 Hz`, **`4`** notches), `2 ms` (`250 / 500 Hz`, **`7`**), `5 ms` (`100 / 200 Hz`, **`19`** closed / `18` strict interior, `0 ms` margin). Failing: `12 ms` (`41.67 / 83.33 Hz`, **`44`**), `80 ms` (`6.25 / 12.50 Hz`, **`296`**, triggers `≥20 ms` flag).

<a id="e18-13"></a>

#### E18-13: `[Challenge ★ · Derivation & Experiment]` Semantic Hearing Shared Binaural Real Mask vs. Independent Masks

On a `16 kHz`, `0.40 s` (`24`-frame STFT, `seed=1413`) binaural cocktail party (target at `+45°`, reference ILD `+3.279 dB`; interferer at `-40°`; input SINR `-3.582 dB`), compare shared real-valued mask $M_{\mathrm{shared}}$ against independent per-ear Wiener masks $M_L, M_R$ using §18.4.3 and Eq. `(18-29)`'s ITF-preservation condition.

- **Reference Answer**: The shared real mask lifts SINR to **`+4.741 dB`** (**`+8.323 dB`** gain) with only **`7.46e-8 dB`** TF-weighted ILD distortion (`0.365 dB` global); independent per-ear masks achieve **`+6.082 dB`** SINR (`+1.341 dB` higher) but introduce **`5.238 dB`** TF ILD distortion (`2.095 dB` global), distorting spatial localization severely.

</details>

---

> **If You Remember Only 3 Things & Next Chapter Navigation**
>
> 1. **Run Coherent Linear Array Processing Before Neural Codecs**: Just `60°` of independent per-channel codec phase jitter scatters `31.6%` of interferer energy, collapsing MVDR's `-57.25 dB` null and slashing SINR by `14.72 dB`.
> 2. **Guard Single-Mic Denoisers Against OPD Artifacts & Generative SE Against Low-SNR Hallucinations**: When ASR is not jointly fine-tuned, observation adding ($\alpha \approx 0.5\text{–}0.7$) attenuates orthogonal projection distortion as $\alpha^2$; below `-5 dB` SNR, preserve continuous acoustic features and audit WER, speaker similarity, and blind listening together.
> 3. **Never Downmix Spatial Audio to Mono & Keep Wearable Passthrough `<= 5 ms` with Shared Masks**: Four-channel FOA breaks the front-back cone of confusion in a single frame via $W_{\mathrm{FOA}}^* X$, while open-fit hearing aids must keep low-latency beamforming and shared binaural real masks on the direct path and offload slow semantic understanding to a sidecar branch.
>
> **Next Chapter Navigation**: Having bridged physical spatial front ends and generative speech enhancement into omni-modal backbones, proceed to **[Chapter 19: Extension III — Talking Avatars, Voice-to-GUI & Embodied Audio-VLA](../chapters_en/19_embodied-av-avatars-gui-agents.md)** to couple 3D hearing, lip sync, and hardware E-stop safety with real-world physical and visual interaction.

---
