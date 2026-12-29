# Volume 7 Standalone Solutions · Chapter 37 · Spatial Arrays, Real-Time Avatars, and Embodied Safety

🌐 [简体中文](../exercises/ex37_elective-spatial-arrays-avatars-embodied.md) ｜ **English**

> This workbook provides standalone solutions for [Chapter 37: Spatial Array Front-End Interfaces, Real-Time Avatars, and Embodied Safety E-Stop](../chapters_en/37_elective-spatial-arrays-avatars-embodied.md#q-e37-01), covering all **11** exercises (`E37-01`–`E37-11`). Every derivation aligns with `q-e37-01`–`q-e37-11` and the `E18` / `E19` / `V3-E37` CLI kernels.
>
> - **Back to Chapter**: [Chapter 37 Main Text](../chapters_en/37_elective-spatial-arrays-avatars-embodied.md) | **CLI Entry**: `python3 scripts/omni_lab.py run <cli_spec_id> --trace`

## Exercise Index and CLI Reproducibility Map

> **CLI Compatibility Mapping Note**: In the table below, the `E18-*` and `E19-*` identifiers bound to `E37-01`–`E37-09` are legacy compatibility `cli_spec_id` values. Their CLI readings come from the reference regression suites registered in `schema/exercise_registry_v3.json` for backward compatibility, while each hand derivation aligns one-to-one with `q-e37-01`–`q-e37-09`. Exercises `E37-10` and `E37-11` run the new `V3-E37-10` and `V3-E37-11` kernels directly.

| Exercise | Tier / Type | CLI ID | Chapter Anchor and Verification Core |
|---|---|---|---|
| [`E37-01`](#e37-01) | T1 · Cross-Spectrum Sign | `E18-01` | [`q-e37-01`](../chapters_en/37_elective-spatial-arrays-avatars-embodied.md#q-e37-01) `GCC-PHAT` sign and 4-mic ULA |
| [`E37-02`](#e37-02) | T2 · Closed-Form | `E18-03` | [`q-e37-02`](../chapters_en/37_elective-spatial-arrays-avatars-embodied.md#q-e37-02) Two-mic MVDR and phase destruction law |
| [`E37-03`](#e37-03) | T3 · Group Proof | `E18-04` | [`q-e37-03`](../chapters_en/37_elective-spatial-arrays-avatars-embodied.md#q-e37-03) AmbiX `SO(3)` conservation and OA |
| [`E37-04`](#e37-04) | T2 · Projection Check | `E18-07` | [`q-e37-04`](../chapters_en/37_elective-spatial-arrays-avatars-embodied.md#q-e37-04) 3D OPD, OA, and FOA localization |
| [`E37-05`](#e37-05) | T2 · Eval Governance | `E18-12` | [`q-e37-05`](../chapters_en/37_elective-spatial-arrays-avatars-embodied.md#q-e37-05) Phoneme hallucination, URGENT, and licenses |
| [`E37-06`](#e37-06) | T3 · Physics Audit | `E19-02` | [`q-e37-06`](../chapters_en/37_elective-spatial-arrays-avatars-embodied.md#q-e37-06) Cone of confusion, diffuseness, and `SING` |
| [`E37-07`](#e37-07) | T2 · Binaural Delay | `E19-03` | [`q-e37-07`](../chapters_en/37_elective-spatial-arrays-avatars-embodied.md#q-e37-07) `5 ms` comb wall and shared binaural mask |
| [`E37-08`](#e37-08) | T3 · Multi-Clock | `E19-08` | [`q-e37-08`](../chapters_en/37_elective-spatial-arrays-avatars-embodied.md#q-e37-08) Crystal drift, resampling, and PTS lock |
| [`E37-09`](#e37-09) | T2 · Steady Damping | `E19-10` | [`q-e37-09`](../chapters_en/37_elective-spatial-arrays-avatars-embodied.md#q-e37-09) SyncNet blind spot, dual anchor, and damping |
| [`E37-10`](#e37-10) | T3 · Gating Experiment | `V3-E37-10` | [`q-e37-10`](../chapters_en/37_elective-spatial-arrays-avatars-embodied.md#q-e37-10) Adaptive FPS, GUI gate, and `G40` check |
| [`E37-11`](#e37-11) | T3 · E-Stop Experiment | `V3-E37-11` | [`q-e37-11`](../chapters_en/37_elective-spatial-arrays-avatars-embodied.md#q-e37-11) `Case-09` E-stop, glasses, and `G40` FOA |

---

> **CLI Compatibility Note (`E37-01`–`E37-09`)**: The CLI compatibility readings for the 9 exercises below come from the reference regression suites bound in `schema/exercise_registry_v3.json` for backward compatibility, while each worked derivation aligns one-to-one with `q-e37-01`–`q-e37-09` in the main text.

<a id="e37-01"></a>

### E37-01 · G40 GCC-PHAT Cross-Spectrum Sign and $k_{\mathrm{lag}}$

- **Type**: T1 Spectral Phase | **CLI (Legacy Compatibility)**: `python3 scripts/omni_lab.py run E18-01 --trace` | **Chapter**: [`q-e37-01`](../chapters_en/37_elective-spatial-arrays-avatars-embodied.md#q-e37-01)
- **Prompt**: For $x_2[n]=x_1[n-2]$, compare peak locations under $X_2 X_1^*$ versus $X_1 X_2^*$, verify `k_lag=+2` in `G40`, and explain why bare $\tau$ cannot be reused here.

$$R_{21}(\omega_m) = \frac{X_2(\omega_m)X_1^*(\omega_m)}{|X_2 X_1^*|} = e^{-\mathrm{j}\omega_m k_0} \xrightarrow{\mathrm{IFFT}} \delta[k - k_0], \qquad R_{12}(\omega_m) \xrightarrow{\mathrm{IFFT}} \delta[k + k_0] \tag{S37-1}$$

Here, $X_1$ and $X_2$ denote discrete Fourier spectra of microphones 1 and 2, $\omega_m$ is the $m$-th discrete angular frequency, $k_0 = +2$ is the sample lag of mic 2 behind mic 1, $R_{21}$ and $R_{12}$ denote the two conjugate orderings of the normalized cross-spectrum, and $\delta[\cdot]$ is the unit impulse.

<details><summary>Show Step-by-Step Solution and Numerical Verification</summary>

1. **Peak sign and notation contract**: With $X_2 X_1^*$ as in Eq. `(37-2)`, the positive IFFT exponent cancels $e^{-\mathrm{j}\omega_m k_0}$ to peak at $k=\mathbf{+2}$; swapping to $X_1 X_2^*$ mirrors the peak to **`-2`** and flips left/right azimuth. Under global convention `N2`, bare $\tau \in [0,1]$ is reserved for continuous flow time, so sample lag is denoted $k_{\mathrm{lag}}$.
2. **CLI compatibility reading (`E18-01`, reference regression suite)**: For a 4-mic ULA, single-mic input SINR is `-0.043 dB`, DSB reaches `7.025 dB`, and MVDR suppresses interference to `-57.254 dB`, lifting output SINR to **`25.076 dB`** (`+18.051 dB` over DSB).

</details>

**Common Pitfall**: Reversing the conjugate order flips only a single minus sign; always validate directionality with both positive and negative known delays before deployment.

---

<a id="e37-02"></a>

### E37-02 · Two-Mic Half-Wavelength MVDR and Phase Destruction Law

- **Type**: T2 Derivation | **CLI (Legacy Compatibility)**: `python3 scripts/omni_lab.py run E18-03 --trace` | **Chapter**: [`q-e37-02`](../chapters_en/37_elective-spatial-arrays-avatars-embodied.md#q-e37-02)
- **Prompt**: Derive $\mathbf{w}_{\mathrm{MVDR}}=[0.5, 0.5]^\top$ for $\mathbf{a}_s=[1,1]^\top$ and $\mathbf{a}_i=[1,-1]^\top$ and verify the null; compute coherence retention and leakage at $\sigma_\phi=60^\circ$ to justify the array-before-codec rule.

$$\mathbf{w}_{\mathrm{MVDR}} = \frac{\mathbf{R}_{nn}^{-1}\mathbf{a}_s}{\mathbf{a}_s^H\mathbf{R}_{nn}^{-1}\mathbf{a}_s} = \frac{1}{2}\begin{bmatrix}1\\1\end{bmatrix}, \qquad \eta_{\mathrm{coh}}(\sigma_\phi) = \left(\frac{\sin\sigma_\phi}{\sigma_\phi}\right)^{\!2}, \qquad \eta_{\mathrm{leak}} = 1 - \eta_{\mathrm{coh}} \tag{S37-2}$$

Here, $\mathbf{R}_{nn}$ denotes the interference-plus-noise covariance matrix, $\sigma_\phi$ is the phase-jitter half-width in radians, and $\eta_{\mathrm{coh}}, \eta_{\mathrm{leak}}$ denote coherence retention and leakage fractions.

<details><summary>Show Step-by-Step Solution and Numerical Verification</summary>

1. **Closed form and null**: Because $\mathbf{a}_s^H\mathbf{a}_i=0$, we have $\mathbf{R}_{nn}^{-1}\mathbf{a}_s=\sigma_w^{-2}\mathbf{a}_s$, yielding $\mathbf{w}_{\mathrm{MVDR}}=[0.5,0.5]^\top$. Target response is $\mathbf{w}^H\mathbf{a}_s=\mathbf{1.0}$ and interferer response is $\mathbf{w}^H\mathbf{a}_i=\mathbf{0.0}$.
2. **Phase destruction**: At $\sigma_\phi = \pi/3$, $\eta_{\mathrm{coh}} = ((\sqrt{3}/2)/(\pi/3))^2 = \mathbf{68.39\%}$ and $\eta_{\mathrm{leak}} = \mathbf{31.61\%}$ (collapsing null depth by roughly `14.7 dB`). Independent per-channel codecs scramble inter-mic phase, so beamforming must run on synchronized PCM before encoding.
3. **CLI compatibility reading (`E18-03`, reference regression suite)**: Linear MVDR incurs `0.0` artifact energy (`SDR = AB-SDR = 13.0302 dB`), whereas nonlinear single-mic SE scores `11.4455 dB` SDR but drops to `2.1606 dB` AB-SDR.

</details>

**Common Pitfall**: Convert $\sigma_\phi$ to radians ($60^\circ = \pi/3$) before evaluating $\sin(\sigma_\phi)/\sigma_\phi$; plugging degrees directly gives a grossly wrong fraction.

---

<a id="e37-03"></a>

### E37-03 · AmbiX FOA SO(3) Conservation and Intensity Equivariance

- **Type**: T3 Proof | **CLI (Legacy Compatibility)**: `python3 scripts/omni_lab.py run E18-04 --trace` | **Chapter**: [`q-e37-03`](../chapters_en/37_elective-spatial-arrays-avatars-embodied.md#q-e37-03)
- **Prompt**: From Eq. `(37-4)`, prove $W_{\mathrm{FOA}}$ invariance, per-frame energy conservation, and active intensity equivariance $\mathbf{I}'_{\mathrm{xyz}}=\mathbf{R}\mathbf{I}_{\mathrm{xyz}}$ for any $\mathbf{R}\in\mathrm{SO}(3)$, verifying `G40` error $< 10^{-12}$.

$$\mathbf{D}_{\mathrm{AmbiX}}^\top \mathbf{D}_{\mathrm{AmbiX}} = \begin{bmatrix}1 & \mathbf{0}^\top \\ \mathbf{0} & \mathbf{P}\mathbf{R}^\top\mathbf{R}\mathbf{P}^\top\end{bmatrix} = \mathbf{I}_4, \qquad \mathbf{I}'_{\mathrm{xyz}} = \operatorname{Re}\bigl(W_{\mathrm{FOA}}^{*\prime}(\mathbf{R}\mathbf{v}_{\mathrm{xyz}})\bigr) = \mathbf{R}\,\mathbf{I}_{\mathrm{xyz}} \tag{S37-3}$$

Here, $\mathbf{D}_{\mathrm{AmbiX}}$ denotes the `4×4` AmbiX rotation matrix, $\mathbf{P}$ is the `[X,Y,Z] → [Y,Z,X]` permutation matrix, $\mathbf{R}\in\mathrm{SO}(3)$ is a 3D rotation, and $\mathbf{I}_{\mathrm{xyz}}$ is active acoustic intensity.

<details><summary>Show Step-by-Step Solution and Numerical Verification</summary>

1. **Three conservation proofs**: The top row `[1,0,0,0]` keeps $W'_{\mathrm{FOA}}\equiv W_{\mathrm{FOA}}$ invariant. Orthogonality $\mathbf{D}^\top\mathbf{D}=\mathbf{I}_4$ preserves per-frame norm $\|\mathbf{b}'[n]\|_2^2=\|\mathbf{b}[n]\|_2^2$. Unpermuting back to Cartesian order gives $\mathbf{v}'_{\mathrm{xyz}}=\mathbf{R}\mathbf{v}_{\mathrm{xyz}}$; pulling real matrix $\mathbf{R}$ outside $\operatorname{Re}(\cdot)$ proves $\mathbf{I}'_{\mathrm{xyz}}=\mathbf{R}\mathbf{I}_{\mathrm{xyz}}$.
2. **Verification and CLI compatibility reading (`E18-04`, reference regression suite)**: In `G40`, omnidirectional error is `0.0`, per-frame energy error is $< 10^{-12}$, and intensity equivariance error is $< 10^{-12}$. On the `E18-04` reference regression suite, pure SE worsens WER from `17.81%` to `20.809%`, whereas `50/50` observation adding ($\alpha=0.5$) lowers WER to **`13.094%`**.

</details>

**Common Pitfall**: AmbiX orders channels as `[W, Y, Z, X]`; forgetting the conjugation $\mathbf{P}\mathbf{R}\mathbf{P}^\top$ misaligns all lateral and front-back axes.

---

<a id="e37-04"></a>

### E37-04 · OPD Decomposition and Observation Adding (OA) Hand Calculation

- **Type**: T2 Hand Calculation | **CLI (Legacy Compatibility)**: `python3 scripts/omni_lab.py run E18-07 --trace` | **Chapter**: [`q-e37-04`](../chapters_en/37_elective-spatial-arrays-avatars-embodied.md#q-e37-04)
- **Prompt**: Recompute SDR, $\mathrm{SAR}_{\mathrm{tgt}}$, and `AB-SDR` for the 3D example in §37.2.1 at $\alpha=1.0$ and `0.5` ($\lambda_{\mathrm{art}}=10$) with $\mathbf{s}=[1,0,0]^\top$, $\mathbf{n}=[0.2,1,0]^\top$, and $\hat{\mathbf{s}}=[0.85,0.25,0.40]^\top$; explain why competing speech requires TSE/PSE instead of OA.

$$\mathrm{SDR} = 10\log_{10}\frac{y_x^2}{y_y^2+y_z^2}, \qquad \mathrm{SAR}_{\mathrm{tgt}} = 10\log_{10}\frac{y_x^2}{y_z^2}, \qquad \mathrm{AB\text{-}SDR}(10) = 10\log_{10}\frac{y_x^2}{y_y^2+10y_z^2} \tag{S37-4}$$

Here, $y_x, y_y, y_z$ denote the three orthogonal components of the blended vector $\hat{\mathbf{y}}(\alpha)=\alpha\hat{\mathbf{s}}+(1-\alpha)(\mathbf{s}+\mathbf{n})$.

<details><summary>Show Step-by-Step Solution and Numerical Verification</summary>

| $\alpha$ | $\hat{\mathbf{y}}(\alpha)$ | Energy $(P_s, P_n, P_a)$ | SDR | $\mathrm{SAR}_{\mathrm{tgt}}$ | `AB-SDR(10)` |
|---:|---|---|---:|---:|---:|
| `1.0` | `[0.850, 0.250, 0.400]` | `(0.7225, 0.0625, 0.1600)` | `+5.12 dB` | `+6.55 dB` | **`-3.62 dB`** |
| `0.5` | `[1.025, 0.625, 0.200]` | `(1.0506, 0.3906, 0.0400)` | `+3.87 dB` | **`+14.19 dB`** | **`+1.23 dB`** |

1. **Physical conclusion**: Blending at $\alpha=0.5$ cuts orthogonal artifact power by `4×`, lifting `AB-SDR` by `+4.85 dB`. Under competing talkers, however, mixing back the raw observation reintroduces intelligible interfering speech into ASR and causes cross-talk insertions, requiring TSE or PSE instead.
2. **CLI compatibility reading (`E18-07`, reference regression suite)**: AmbiX FOA free-field localization achieves `0.0°` max error across three test directions, and the isotropic diffuse field measures $\psi = 0.9783$.

</details>

**Common Pitfall**: Higher standard SDR does not guarantee lower ASR word error rate; orthogonal enhancement artifacts hurt recognizers far more than stationary background noise.

---

<a id="e37-05"></a>

### E37-05 · Low-SNR Phoneme Hallucination, URGENT, and Four-Layer Licensing

- **Type**: T2 Diagnosis and Governance | **CLI (Legacy Compatibility)**: `python3 scripts/omni_lab.py run E18-12 --trace` | **Chapter**: [`q-e37-05`](../chapters_en/37_elective-spatial-arrays-avatars-embodied.md#q-e37-05)
- **Prompt**: Contrast discriminative SE, `SELM` (`48.2%`), and `LLaSE-G1` (`15.1%`) at `-5 dB`; explain the `-0.49` negative correlation between SI-SDR and MOS; specify which license layer must be audited before commercial deployment of `LLaSE-G1`.

$$\mathcal{E}_{\mathrm{total}} = \mathcal{E}_{\mathrm{resid}} + \mathcal{E}_{\mathrm{halluc}}(\mathrm{SNR}), \qquad \mathrm{WER}_{\mathrm{SELM}}(-5\ \mathrm{dB}) = 48.2\% > \mathrm{WER}_{\mathrm{LLaSE\text{-}G1}} = 15.1\% \tag{S37-5}$$

Here, $\mathcal{E}_{\mathrm{resid}}$ denotes residual noise and truncation error, and $\mathcal{E}_{\mathrm{halluc}}$ denotes phoneme hallucination error induced by generative priors at low SNR.

<details><summary>Show Step-by-Step Solution and Numerical Verification</summary>

1. **Three-way trade-off and negative correlation**: At `-5 dB`, `SELM` relies on discrete semantic priors to fabricate clean-sounding words at `48.2%` WER, ruling it out for transcription or forensics. `LLaSE-G1` lowers error to `15.1%`, while high-fidelity pipelines still prefer discriminative SE plus moderate OA. Generative models resynthesize high-frequency phase unaligned to the raw waveform, dragging down SI-SDR while raising human MOS and yielding `-0.49` correlation.
2. **License check and CLI compatibility reading (`E18-12`, reference regression suite)**: Shipping `LLaSE-G1` commercially requires auditing the **weight layer (including upstream pretrained encoder weights and training-corpus terms)** rather than code licenses alone. The `E18-12` reference regression suite reports `4 / 7 / 19 / 44 / 296` comb notches at `1 / 2 / 5 / 12 / 80 ms` delay with a `21.82 dB` peak-to-valley swing.

</details>

**Common Pitfall**: Relying solely on no-reference perceptual scores such as UTMOS misses severe low-SNR semantic fabrication; always pair them with WER checks.

---

<a id="e37-06"></a>

### E37-06 · Cone of Confusion, FOA Pseudo-Diffuseness, and SING Bandwidth

- **Type**: T3 Accounting | **CLI (Legacy Compatibility)**: `python3 scripts/omni_lab.py run E19-02 --trace` | **Chapter**: [`q-e37-06`](../chapters_en/37_elective-spatial-arrays-avatars-embodied.md#q-e37-06)
- **Prompt**: Compute $\tau_{\mathrm{ITD}}$ at $+45^\circ$ and $+135^\circ$; prove $\psi_{\mathrm{art}}=1-4/\pi^2 \approx 0.595$ at $\sigma_\phi=90^\circ$; explain why `8 kHz` sampling breaks `SING`.

$$\tau_{\mathrm{ITD}}(\phi) = \frac{a_{\mathrm{head}}}{c}\bigl(\alpha_{\mathrm{lat}} + \sin\alpha_{\mathrm{lat}}\bigr), \qquad \psi_{\mathrm{art}}(\sigma_\phi) = 1 - \left(\frac{\sin\sigma_\phi}{\sigma_\phi}\right)^{\!2} \tag{S37-6}$$

Here, $a_{\mathrm{head}}=0.0875\ \mathrm{m}$ and $c=343\ \mathrm{m/s}$ denote head radius and sound speed, $\alpha_{\mathrm{lat}}=\arcsin(\sin\phi)$ is the folded lateral angle, and $\psi_{\mathrm{art}}$ is non-phase-preserving pseudo-diffuseness.

<details><summary>Show Step-by-Step Solution and Numerical Verification</summary>

1. **Cone of confusion and pseudo-diffuseness**: Because $\sin 135^\circ = \sin 45^\circ = \sqrt{2}/2$, both azimuths fold to $\alpha_{\mathrm{lat}} = \pi/4$ and produce identical $\tau_{\mathrm{ITD}} = (0.0875/343)(\pi/4+\sqrt{2}/2) = \mathbf{380.74\ \mu\mathrm{s}}$. Setting $\sigma_\phi=\pi/2$ gives $\psi_{\mathrm{art}} = 1 - 4/\pi^2 = \mathbf{0.5947}$ (`59.5%`).
2. **`SING` bandwidth limit and CLI compatibility reading (`E19-02`, reference regression suite)**: `SING` encodes direction via micro-cavity diffraction notches in `4–12 kHz`; an `8 kHz` narrowband link caps Nyquist at `4 kHz` and erases every spatial cue. On `E19-02`, a 3-frame lag recovers `-119.83 ms` yet keeps `LSE-C` high at `1.1015` (versus `0.0313` for random lip motion).

</details>

**Common Pitfall**: An `8 kHz` Bluetooth HFP link strips `>4 kHz` directional notches at the physical layer; no downstream model can recover single-mic azimuth afterward.

---

<a id="e37-07"></a>

### E37-07 · Hearing-Aid `≤ 5 ms` Delay Wall and Shared Binaural Masks

- **Type**: T2 Accounting | **CLI (Legacy Compatibility)**: `python3 scripts/omni_lab.py run E19-03 --trace` | **Chapter**: [`q-e37-07`](../chapters_en/37_elective-spatial-arrays-avatars-embodied.md#q-e37-07)
- **Prompt**: Count `[300, 4000] Hz` comb notches at `2 ms` and `12 ms` delay; compare ILD distortion between shared `(0.6, 0.6)` and split `(0.9, 0.3)` binaural masks.

$$f_{\mathrm{notch},m} = \frac{2m + 1}{2\tau_p}, \qquad \Delta\mathrm{ILD} = 20\log_{10}\frac{M_L}{M_R}\ \mathrm{dB} \tag{S37-7}$$

Here, $\tau_p$ denotes hearing-aid group delay, $m\in\mathbb{N}$ is the notch order, and $M_L, M_R$ denote left and right ear mask gains.

<details><summary>Show Step-by-Step Solution and Numerical Verification</summary>

1. **Comb notches and ILD distortion**: A `2 ms` delay spaces notches every `500 Hz` across `750..3750 Hz`, yielding **`7`** notches. A `12 ms` delay spaces them every `83.33 Hz`, packing **`44`** notches and metallic coloration into the speech band. Shared `(0.6, 0.6)` masks induce **`0.00 dB`** ILD error, whereas split `(0.9, 0.3)` masks distort ILD by $20\log_{10}3 = \mathbf{+9.54\ \mathrm{dB}}$ (`E18-13` measures `5.24 dB`).
2. **CLI compatibility reading (`E19-03`, reference regression suite)**: A `+100 ppm` clock offset drifts `360.0 ms` in one hour; `25 → 90 Hz` resampling RMSE drops from `0.1247` (ZOH) and `0.0647` (FOH) down to **`0.0125`** with lookahead linear interpolation.

</details>

**Common Pitfall**: Amplitude masks convert to decibels via `20 log10`; using `10 log10` halves the true `+9.54 dB` distortion to `+4.77 dB`.

---

<a id="e37-08"></a>

### E37-08 · Crystal Drift, Resampling, and Shared-PTS Phase Locking

- **Type**: T3 Accounting | **CLI (Legacy Compatibility)**: `python3 scripts/omni_lab.py run E19-08 --trace` | **Chapter**: [`q-e37-08`](../chapters_en/37_elective-spatial-arrays-avatars-embodied.md#q-e37-08)
- **Prompt**: Compute one-hour drift at `+100 ppm`; evaluate ZOH, FOH, and linear interpolation for `[0.2, 0.8, 0.2]` at `60 ms`; recompute `E19-01` optimal hold `250.0 ms` and total TTFA `405.0 ms`.

$$\delta_{\mathrm{drift}}(T) = 10^{-3}\,T\,\Delta\epsilon, \qquad \tau_{\mathrm{hold}}^* = \frac{L_{\mathrm{la}}}{f_v} + \tau_{\mathrm{ren}}, \qquad \mathrm{TTFA}_{\mathrm{AV}} = t_{\mathrm{aud}}^{(0)} + \tau_{\mathrm{hold}}^* + \tau_{\mathrm{net}} \tag{S37-8}$$

Here, $T$ denotes duration in seconds, $\Delta\epsilon$ is crystal offset in `ppm`, and $L_{\mathrm{la}}, f_v, \tau_{\mathrm{ren}}, \tau_{\mathrm{net}}$ denote lookahead frames, video frame rate, rendering latency, and network delay.

<details><summary>Show Step-by-Step Solution and Numerical Verification</summary>

1. **Drift and resampling**: One-hour drift equals $10^{-3} \times 3600 \times 100 = \mathbf{360.0\ \mathrm{ms}}$ (`9×` the `+40 ms` window). At `60 ms` (midpoint $\eta=0.5$ between frame 1 at `0.8` and frame 2 at `0.2`), ZOH outputs **`0.80`**, FOH extrapolates to **`1.10`** (corner overshoot), and lookahead linear interpolation yields **`0.50`** at a `40 ms` delay cost.
2. **PTS lock and CLI compatibility reading (`E19-08`, reference regression suite)**: In `E19-01`, $t_{\mathrm{aud}}^{(0)}=140$, $L_{\mathrm{la}}=3$, $f_v=25$, $\tau_{\mathrm{ren}}=130$, and $\tau_{\mathrm{net}}=15$ give $\tau_{\mathrm{hold}}^* = 120 + 130 = \mathbf{250.0\ \mathrm{ms}}$ and total TTFA **`405.0 ms`**. In `E19-08`, unauthorized wire transfer blocks automatically, authorization takes `2.6 s`, and barge-in rolls back in reverse order `[Step 2, Step 1]`.

</details>

**Common Pitfall**: Emitting ready audio immediately without applying the $\tau_{\mathrm{hold}}^*$ buffer creates a severe `+250 ms` audio-early sync error.

---

<a id="e37-09"></a>

### E37-09 · SyncNet Blind Spot, Dual-Anchor Drift, and Raised-Cosine Damping

- **Type**: T2 Accounting | **CLI (Legacy Compatibility)**: `python3 scripts/omni_lab.py run E19-10 --trace` | **Chapter**: [`q-e37-09`](../chapters_en/37_elective-spatial-arrays-avatars-embodied.md#q-e37-09)
- **Prompt**: Recompute `-120.5 ms` at `25 FPS` for $s^*=+3$ and $d(2/3/4)=0.72/0.30/0.70$, explaining the high-`LSE-C` blind spot; compare 60 s open-loop drift against $\alpha=0.18$ dual-anchor steady drift; compute all three $K=3$ damped frames.

$$\mathrm{RMSE}_{\mathrm{AR}}(t) = \sigma\sqrt{t}, \qquad \mathrm{RMSE}_{\mathrm{DA}}(\infty) = \frac{\sigma}{\sqrt{\alpha(2-\alpha)}}, \qquad w(u_k) = \frac{1-\cos(\pi u_k)}{2} \tag{S37-9}$$

Here, $\sigma=0.025$ denotes per-step perturbation, $t=1{,}500$ is the frame count over `60 s`, $\alpha=0.18$ is the anchor pull-back coefficient, and $u_k = k/(K+1)$.

<details><summary>Show Step-by-Step Solution and Numerical Verification</summary>

1. **Blind spot and drift**: Sub-frame shift is $\delta^* = 0.02/1.64 = +0.0122$ frames, giving $\hat{\Delta}_{\mathrm{sync}} = -(3.0122) \times 40 = \mathbf{-120.49\ \mathrm{ms}}$; `LSE-C` scores only peak sharpness at the best shift and never penalizes constant lag. Over `60 s`, open-loop drift reaches **`0.9682`**, whereas dual-anchor steady-state drift caps at **`0.0437`** (a **`22.17×`** drop).
2. **Damped closure and CLI compatibility reading (`E19-10`, reference regression suite)**: For $K=3$, weights `{0.1464, 0.5000, 0.8536}` close a `0.80` jaw opening smoothly through **`[0.683, 0.400, 0.117]`**. On `E19-10`, exact stopping distances are `4.725 cm / 50.925 cm`: under `65 ms` local E-stop, Python banker's rounding prints `4.72 cm` while chapter half-up rounding records `4.73 cm` (`0.719 m/s` safe arm speed); under `1,385 ms` cloud full-chunk latency, Python banker's rounding prints `50.92 cm` while chapter half-up rounding records `50.93 cm` (`0.107 m/s`).

</details>

**Common Pitfall**: Reporting `LSE-C` alone misrates a consistently three-frame-late avatar as high quality; always report zero-lag distance $d(0)$ and $\hat{\Delta}_{\mathrm{sync}}$ together.

---

<a id="e37-10"></a>

### E37-10 · Adaptive Screen Throttling, Three-Tier GUI Gating, and G40 Array Check

- **Type**: T3 Experiment | **CLI**: `python3 scripts/omni_lab.py run V3-E37-10 --trace` | **Chapter**: [`q-e37-10`](../chapters_en/37_elective-spatial-arrays-avatars-embodied.md#q-e37-10)
- **Prompt**: Compute one-hour $f_{\mathrm{eff}}$, tokens, and savings for `1.0 / 0.3 FPS` at `25%` activity ($N_{\mathrm{tok}}=258$); design three-tier gating and reverse rollback for the four-step invoice flow; verify `G40` via `V3-E37-10`.

$$f_{\mathrm{eff}} = \rho_{\mathrm{act}}f_{\mathrm{act}} + (1-\rho_{\mathrm{act}})f_{\mathrm{idle}}, \qquad R_{\mathrm{save}} = 1 - \frac{f_{\mathrm{eff}}}{f_{\mathrm{fix}}}, \qquad N_{\mathrm{vis}} = T f_{\mathrm{eff}} N_{\mathrm{tok}} \tag{S37-10}$$

Here, $\rho_{\mathrm{act}}=0.25$ denotes active screen fraction, $f_{\mathrm{act}}$ and $f_{\mathrm{idle}}$ denote active and idle frame rates, $T=3{,}600\ \mathrm{s}$, and $N_{\mathrm{tok}}=258$ is tokens per visual frame.

<details><summary>Show Step-by-Step Solution and Numerical Verification</summary>

1. **Frame-rate ledger and three-tier gating**: $f_{\mathrm{eff}} = \mathbf{0.475\ \mathrm{FPS}}$, producing `1,710` frames and **`441,180`** tokens per hour—saving **`52.5%`** over fixed `1 FPS` (`90.5%` over `5 FPS`), while dropping stale frames under congestion. The invoice flow follows **L0 read-only push → L1 reversible state edit with barge-in rollback `[Step 2 → Step 1]` → L2 irreversible wire hard-blocked on two-factor confirmation**.
2. **`V3-E37-10` (`G40`) run**: `GCC-PHAT` recovers lags `[-3, 0, +2, +5]` exactly (`k_lag=+2`); two-mic MVDR returns weights `[0.5, 0.5]`, unity target gain `1.0`, and endfire null magnitude **`0.0`**.

</details>

**Common Pitfall**: Never execute L2 irreversible actions optimistically with post-hoc undo; hard-block execution until explicit two-factor confirmation completes.

---

<a id="e37-11"></a>

### E37-11 · Case-09 Robotic E-Stop, Smart-Glasses Thermal Budget, and G40 FOA Check

- **Type**: T3 Experiment | **CLI**: `python3 scripts/omni_lab.py run V3-E37-11 --trace` | **Chapter**: [`q-e37-11`](../chapters_en/37_elective-spatial-arrays-avatars-embodied.md#q-e37-11)
- **Prompt**: Recompute braking distances for `E19-10` and high-speed `Case-09` ($v_0=1.0\ \mathrm{m/s}, a_{\mathrm{brake}}=2.0\ \mathrm{m/s^2}, d_{\mathrm{clear}}=40\ \mathrm{cm}$); distill the on-device gating rule from the `770 mWh` glasses budget; verify `G40` FOA via `V3-E37-11`.

$$d_{\mathrm{stop}}(v_0) = v_0\,t_{\mathrm{react}} + \frac{v_0^2}{2a_{\mathrm{brake}}}, \qquad T_{\mathrm{batt}} = \frac{60\,E_{\mathrm{batt}}}{P_{\mathrm{avg}}} \tag{S37-11}$$

Here, $v_0$ and $a_{\mathrm{brake}}$ denote arm velocity and deceleration, $t_{\mathrm{react}}$ is reaction latency, $E_{\mathrm{batt}}=770\ \mathrm{mWh}$ is battery capacity, and $P_{\mathrm{avg}}$ is average power draw.

<details><summary>Show Step-by-Step Solution and Numerical Verification</summary>

1. **Dual-regime braking**: On `E19-10`, deceleration distance is `2.45 cm` and exact stopping distances are **`4.725 cm / 50.925 cm`**: under `65 ms` local E-stop, chapter half-up rounding records **`4.73 cm`** while Python banker's rounding prints `4.72 cm`; under `1,385 ms` cloud full-chunk latency, chapter half-up rounding records **`50.93 cm`** while Python banker's rounding prints `50.92 cm`. On high-speed `Case-09`, deceleration alone takes `25.0 cm`: a `35 ms` local stop halts at **`28.5 cm`** (`11.5 cm` margin), whereas a `730 ms` cloud-plus-chunk path crosses the `40 cm` red line at **`400 ms`** and coasts to **`98.0 cm`**.
2. **Glasses budget and gating principle**: Always-on streaming draws `1,655 mW`, lasting just `27.9 min` and breaching the `800 mW` thermal wall. On-device wake-word gating cuts cloud duty cycle to `8%` (`321 mW`), extending runtime `5.16×` to **`143.9 min`**. Core rule: **keep safety E-stop, coherent front ends, and wake gating inside the local fast loop, placing slow semantic models behind or alongside it.**
3. **`V3-E37-11` (`G40`) run**: Total FOA energy error is $< 10^{-12}$, per-frame energy error is $< 10^{-12}$, omnidirectional $W_{\mathrm{FOA}}$ error is `0.0`, active intensity equivariance error is $< 10^{-12}$, and orthogonality error is $< 10^{-12}$.

</details>

**Common Pitfall**: At high arm speeds, reaction latency dominates stopping distance linearly; safety E-stop paths must completely bypass cloud links and action-chunk queues.
