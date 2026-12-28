# Chapter 37 · Elective Topic: Spatial Array Front-End Interfaces, Real-Time Avatars, and Embodied Safety E-Stop

🌐 [简体中文](../chapters/37_elective-spatial-arrays-avatars-embodied.md) ｜ **English**

> **Vol.6 Elective Extension Scope**: This standalone closing chapter of **Vol.6 (Elective Extensions)** does not block linear reading of Volumes 1–5; read by domain need. Estimated study time is **50–65 minutes** (evidence cutoff: `2026-12-25`).
>
> - **Physical Division with the Sister Book**: Deep array geometry, closed-form beamformer derivations, WPE dereverberation, and hearing-aid multichannel Wiener filtering (MWF-ITF) live in the sister book *Microphone Array Signal Processing* (Chapters 4–9, 14, 15, and 18). Rather than repeating low-level array mathematics, this chapter defines the **physical interface contracts** linking multi-microphone front-ends and heterogeneous peripherals to omni-modal models. Full model lineages, pricing, and four-layer licenses live in the [Ecosystem and Compliance Hub](../site_en/ecosystem.html#tab-repos) and [HB-06 §2.3](../codes/chapters/ch00/research_en/06_benchmarks_errata_and_licenses.md#sec-2-3).
> - **Kernels, Micro-Toys, and Interactive Labs**: Paired with standalone pure-NumPy kernel [`g40_gcc_phat_mvdr_foa.py`](../codes/kernels/g40_gcc_phat_mvdr_foa.py) (`G40`), legacy kernels [`chapter15_experiments.py`](../codes/chapters/ch15/chapter15_experiments.py) and [`chapter18_experiments.py`](../codes/chapters/ch18/chapter18_experiments.py), micro-toys [`toy11_spatial_comb_se.py`](../codes/toys/toy11_spatial_comb_se.py) (`omni_lab.py toy 11`) and `toy 12`, plus [Lab 6B](../assets/readme/lab/lab06_quantization_vram_spatial.html?lang=en), [Sim-16](../assets/readme/lab/sim16_av_lipsync_estop.html?lang=en), and [Lab 4](../assets/readme/lab/lab04_duplex_latency_bargein.html?lang=en).

Connecting an omni-modal voice LLM to physical rooms and real actuators exposes three counterintuitive failures. Placing a single-channel denoiser in front of ASR boosts objective quality scores while making Word Error Rate worse. Downmixing or independently encoding microphone arrays destroys spatial direction regardless of backend model scale. In avatars, screen-viewing GUI agents, and robotic arms, slow rendering and open-loop action chunks trigger lip-sync drift, accidental payments, or safety collisions. All three share one physical law: **microsecond inter-mic phase, millisecond ear-canal pass-through, and local safety E-stop must stay inside fast physical loops, while semantic reasoning runs downstream or on a sidecar path**.

![Figure 37-1 (37-SVG-1): Overview of the G40 spatial array interface contract, the open-fit hearing-aid 5 ms latency wall, and Case-09 real-time avatar and robotic-arm E-stop boundaries](../figures_en/svg/svg_v3_v6_04_spatial_mvdr_foa_embodied_estop.svg)

*Figure 37-1 (37-SVG-1) summarizes the chapter's three hard lines. Left panel locks the three `G40` physical anchors (`GCC-PHAT` $k_{\mathrm{lag}} = +2$, two-mic half-wavelength `MVDR` $\mathbf{w}=[0.5,0.5]^\top$, and FOA `SO(3)` energy conservation with intensity equivariance); middle panel maps the open-fit hearing-aid `≤ 5 ms` comb-filter wall; right panel contrasts `Case-09` avatar `[-125, +45] ms` sync windows against local robotic E-stop (`65 ms / 4.73 cm` or `35 ms / 28.5 cm`) versus cloud-blocked clearance breaches.*

> **Minimal Operational Metrics Box and Cross-Domain Glossary**
>
> - **Lip-sync lead** $\Delta_{\mathrm{AV}} = t_{\mathrm{vid}} - t_{\mathrm{aud}}$ (also written $\Delta_{\mathrm{sync}}$): Positive means audio leads video; negative means audio lags video. The **ITU-R BT.1359 detectability window is `[-125, +45] ms`**, the **EBU R37 tight window is `[-60, +40] ms`**, and audio lag is $\tau_{\mathrm{lag}} = -\Delta_{\mathrm{AV}}$.
> - **SyncNet `LSE-D` ($\downarrow$) / `LSE-C` ($\uparrow$)**: Minimum audiovisual embedding distance across candidate frame shifts and its margin below the median. High `LSE-C` does not rule out constant lag; always pair it with $d(0)$ and $\hat{\Delta}_{\mathrm{sync}}$.
> - **Disambiguation**: **Blendshape** denotes 52 facial muscle weights; **3DGS** rasterizes 3D Gaussian splats at `60–90 FPS`; **DOM / WAI-ARIA** refers to the web accessibility tree (distinct from the multimodal ARIA architecture); **VLA** emits `0.5–2.0 s` trajectory blocks at `5–10 Hz`, called **Action Chunking**.

### Unified Spatial Coordinates and Core Chapter Symbols

This chapter and `Lab 6B` use a right-handed coordinate frame: straight ahead $+x$ defines azimuth $\phi = 0^\circ$ (left positive, right negative, $+90^\circ$ directly left), horizontal elevation is $\theta_{\mathrm{el}} = 0^\circ$ (up positive), and unit direction of arrival is $\mathbf{u}(\phi, \theta_{\mathrm{el}}) = [\cos\theta_{\mathrm{el}}\cos\phi,\, \cos\theta_{\mathrm{el}}\sin\phi,\, \sin\theta_{\mathrm{el}}]^\top$.

| Symbol | Meaning and Engineering Intuition | First Seen |
|---|---|---|
| $k_{\mathrm{lag}},\ \mathbf{w}_{\mathrm{MVDR}},\ \sigma_\phi$ | Discrete GCC-PHAT lag index (distinct from flow time $\tau$), MVDR weights, and independent-codec phase-jitter half-width | §37.1.1 |
| $\mathbf{e}_{\mathrm{art}},\ \alpha,\ \mathrm{AB\text{-}SDR}$ | Orthogonal processing artifact, enhancement weight (observation remix $\omega = 1 - \alpha$), and artifact-weighted SDR | §37.2.1 |
| $\tau_{\mathrm{ITD}},\ W_{\mathrm{FOA}},\ \mathbf{I}_a,\ \psi$ | Interaural time difference, AmbiX omnidirectional pressure, active intensity vector, and sound-field diffuseness | §37.2.3 |
| $\tau_p,\ \Delta f_{\mathrm{comb}},\ M_{\mathrm{shared}}$ | Hearing-aid group delay, comb-notch spacing ($1/\tau_p$), and shared binaural real-valued mask | §37.2.4 |
| $\delta_{\mathrm{drift},k}(T),\ \tau_{\mathrm{hold}}^*,\ \mathrm{TTFA}_{\mathrm{AV}}$ | Cumulative multi-clock drift, shared-PTS audio hold buffer, and audiovisual time-to-first-audio | §37.3.1 |
| $\Delta_{\mathrm{AV}},\ \mathrm{LSE\text{-}D/C},\ w(u_k)$ | BT.1359 audiovisual lead, SyncNet distance/confidence, and $C^1$ raised-cosine barge-in damping weight | §37.3.2 |
| $f_{\mathrm{eff}},\ R_{\mathrm{save}},\ t_{\mathrm{react}},\ d_{\mathrm{stop}},\ v_{\max}$ | Effective screen frame rate, token savings ratio, E-stop reaction time, stopping distance, and max safe arm speed | §37.4.1 |

---

<a name="sec-37-1"></a>

## 37.1 Physical Array Interface Contract, the Array-Before-Codec Law, and G40 Core Derivations

Physical front-ends and neural models hold complementary duties: **the physical front-end resolves inter-microphone phase and causal separation in coherent PCM, while the downstream neural model supplies semantic and acoustic-manifold priors**. Once microsecond inter-mic phase is corrupted at the entry port, no parameter budget downstream can recover a spatial null.

![Figure 37-2 (18-ARCH-1): Four-microphone physical front-end, phase-preserving Spatial AuT dual-stream injection, and low-latency hearing-aid bypass architecture](../figures_en/svg/svg_arch_ch18_spatial_array_aut_hearing_aid.svg)

*Figure 37-2 (18-ARCH-1) lays out the multichannel routing contract. The left block runs AEC, WPE, MVDR, and observation adding inside a `10–30 ms` coherent PCM window; the upper-right path feeds a frozen LLM via phase-preserving Spatial AuT adapters, while the lower-right path protects `<= 2 ms` asymmetric-STFT ear-canal pass-through.*

When bridging arrays to omni-modal models and full-duplex voice agents, the nine front-end algorithms from the sister book collapse into three causal stages:

| Physical Stage and Sister-Book Scope | Core Tasks and Canonical Algorithms | Interface Value for Omni-Modal Models and Voice Agents |
|---|---|---|
| **Stage 1 · Known echo and reverb**<br>Sister book Chapter 6 AEC · Chapter 7 WPE | Acoustic echo cancellation (speaker reference) and linear dereverberation (WPE) | Strips loudspeaker echo to prevent self-barge-in and clears late reverb for crisp consonants |
| **Stage 2 · Geometry and separation**<br>Sister book Chapters 4–5 DOA/BF · Chapters 8–9 | Sound localization (GCC/SRP-PHAT) and distortionless beamforming (DSB/MVDR) | Suppresses off-axis interference via inter-mic phase without spectral holes; supplies 3D cues |
| **Stage 3 · Clock sync and edge link**<br>Sister book Chapters 10–11, 14–15 | Sample-rate offset (SRO) compensation, First-Order Ambisonics (FOA), micro-arrays | Keeps total front-end latency within `10–30 ms` to preserve conversational turn budgets |

<a name="sec-37-1-1"></a>

### 37.1.1 The Array-Before-Codec Phase Destruction Law and Null Leakage Table

Edge pipelines often compress each microphone channel separately with Mimi or EnCodec, ship tokens to the cloud, decode them, and attempt beamforming afterward. Plane-wave steering vectors and complex MVDR derivations live in Chapters 4–5 of the sister book; here we quantify exactly how per-channel coding destroys spatial nulls.

Build intuition on a 4-microphone uniform linear array (`E18-01`: spacing $d = 4\ \mathrm{cm}$, frequency `2 kHz`, sound speed $c = 343\ \mathrm{m/s}$, wavelength $\lambda = c/f \approx 17.15\ \mathrm{cm}$). A broadside target at $0^\circ$ hits all four mics in phase, scaling amplitude `4×` (`+6.0 dB` white-noise gain). An interferer at $+45^\circ$ incurs inter-mic path difference $\Delta L = d\sin 45^\circ \approx 2.8\ \mathrm{cm}$ (`59.3°` phase step). In coherent PCM, linear MVDR closes the four interference phasors into a **`-57.3 dB`** deep null, raising SINR from `-0.04 dB` to **`25.1 dB`**.

If each channel passes through an independent neural codec first, random per-channel phase jitter $\Delta\phi_m \sim \mathcal{U}[-\sigma_\phi, +\sigma_\phi]$ perturbs the interference steering vector to $\tilde{\mathbf{a}}_i = \mathbf{a}_i \odot e^{\mathrm{j}\Delta\boldsymbol{\phi}}$. Writing $\operatorname{sinc}_{\mathrm{rad}}(\sigma_\phi) = \sin(\sigma_\phi)/\sigma_\phi$, taking expected output power gives the **Independent-Codec Phase Destruction Law** (`E18-02`):

$$
\mathbb{E}\!\left[\bigl|\mathbf{w}_{\mathrm{MVDR}}^H \tilde{\mathbf{a}}_i\bigr|^2\right] = \left|\mathbf{w}_{\mathrm{MVDR}}^H \mathbf{a}_i\right|^2 \operatorname{sinc}_{\mathrm{rad}}^2(\sigma_\phi) + \bigl(1 - \operatorname{sinc}_{\mathrm{rad}}^2(\sigma_\phi)\bigr)\,\|\mathbf{w}_{\mathrm{MVDR}}\|_2^2 \tag{37-1}
$$

Here, $\mathbf{a}_i$ denotes the original interference steering vector, $\tilde{\mathbf{a}}_i$ represents the phase-corrupted vector, $\sigma_\phi \in [0, \pi]$ denotes phase-jitter half-width in radians, $\operatorname{sinc}_{\mathrm{rad}}(\sigma_\phi)$ represents the coherence retention factor, and $\|\mathbf{w}_{\mathrm{MVDR}}\|_2^2$ denotes white-noise gain.

Equation `(37-1)` reveals that coherent interference leaks out as incoherent power scaled by $1 - \operatorname{sinc}_{\mathrm{rad}}^2(\sigma_\phi)$ through the beamformer's white-noise gain. At typical vocoder jitter $\sigma_\phi = 60^\circ = \pi/3\ \mathrm{rad}$, $\operatorname{sinc}_{\mathrm{rad}}(\pi/3) \approx 0.827$, retaining only `68.4%` coherence while **`31.6%`** of interference energy escapes the null. Boundary checks hold cleanly: $\sigma_\phi \to 0$ restores the `-57.3 dB` null, while $\sigma_\phi \to \pi$ eliminates nulling altogether.

Simulation `E18-02` reports per-trial dB averages across `300` runs. Note that Jensen's inequality creates a `2.3 dB` gap at `60°` between mean-power dB (`-10.1 dB`) and mean-dB (`-12.4 dB`), so benchmarks must lock one convention:

| Per-Channel Phase Jitter $\sigma_\phi$ | Target Amplitude Retention | Interference Null Leakage (dB) | Mean Output SINR (dB) | Loss vs. Coherent PCM (dB) |
|---:|---:|---:|---:|---:|
| **`0°` (array before codec)** | **`1.000`** | **`-57.3`** | **`25.1`** | `0.0` |
| `15°` (mild jitter) | `0.992` | `-23.5` | `20.6` | `-4.5` |
| `30°` (moderate codec loss) | `0.964` | `-18.7` | `16.8` | `-8.2` |
| `60°` (typical neural vocoder) | `0.860` | `-12.4` | `10.4` | **`-14.7`** |
| `90°` (low-rate independent RVQ) | `0.720` | `-9.7` | `5.8` | **`-19.3`** |

Just `15°` of jitter lifts the null floor by `33.7 dB`, and `60°` slashes SINR by **`14.7 dB`**. This establishes the non-negotiable **physical interface contract**: **clock-synchronized coherent multi-mic PCM $\to$ AEC $\to$ WPE $\to$ linear MVDR $\to$ neural audio codec / omni-modal LLM**. Hardware must share one TDM/I2S master oscillator, stamp every output frame on one clock, and tap the full-duplex AEC reference pre-amplifier or via hardware loopback.

![Figure 37-3 (18-SVG): Unified spatial coordinates, FOA spherical-harmonic polarity, and MVDR null steering](../figures_en/svg/svg_ch18_foa_beamforming.svg)

![Figure 37-4 (Fig. 130): End-to-end system bridge from microphone-array physical front-end (AEC/WPE/MVDR) to neural codecs and omni-modal LLMs](../figures_en/fig130_concept_array_to_omni_bridge.png)

*Figure 37-3 (18-SVG) and Figure 37-4 (Fig. 130) show the complete handoff: synchronized `(4, 160000)` PCM collapses to coherent `(1, 160000)` audio in the physical front-end before entering a `12.5 Hz` neural codec.*

> **Failure Boundary**: If microphones run on cheap independent oscillators with uncompensated `> 50 ppm` sample-rate offset (SRO), or if operating frequency crosses $d > \lambda/2$ into spatial grating lobes, inter-mic coherence collapses within hundreds of milliseconds even without neural coding. Apply online SRO resampling first.

<a name="sec-37-1-2"></a>

### 37.1.2 Three Core G40 Derivations: GCC-PHAT Sign, Two-Mic Half-Wavelength MVDR, and FOA Rotation Invariance

Paired with standalone pure-NumPy kernel [`codes/kernels/g40_gcc_phat_mvdr_foa.py`](../codes/kernels/g40_gcc_phat_mvdr_foa.py), these three closed-form derivations let LLM engineers verify spatial interface invariants in ten lines of math.

#### Derivation 1: `GCC-PHAT` Cross-Spectrum Sign Convention and Discrete Lag Index $k_{\mathrm{lag}}$

To avoid colliding with continuous flow time $\tau \in [0, 1]$, we denote "how many samples channel 2 arrives after channel 1" by integer lag $k_{\mathrm{lag}} \in \mathbb{Z}$. Given equal-length signals $x_1[n], x_2[n]$ with $N_{\mathrm{FFT}}$-point DFTs $X_1(\omega_m), X_2(\omega_m)$ ($\omega_m = 2\pi m / N_{\mathrm{FFT}}$), Generalized Cross-Correlation with Phase Transform (`GCC-PHAT`) enforces the strict $X_2 X_1^*$ sign convention:

$$
R_{\mathrm{PHAT}}(\omega_m) = \frac{X_2(\omega_m)\,X_1^*(\omega_m)}{\lvert X_2(\omega_m)\,X_1^*(\omega_m)\rvert + \varepsilon}, \qquad
\hat{k}_{\mathrm{lag}} = \arg\max_{k_{\mathrm{lag}}} \frac{1}{N_{\mathrm{FFT}}} \sum_{m=0}^{N_{\mathrm{FFT}}-1} R_{\mathrm{PHAT}}(\omega_m)\,e^{\mathrm{j}\omega_m k_{\mathrm{lag}}}
\tag{37-2}
$$

Here, $X_1^*(\omega_m)$ denotes the complex conjugate of channel 1's spectrum, $\varepsilon > 0$ represents a small division guard (`1e-12` in `G40`), $k_{\mathrm{lag}}$ denotes the discrete sample lag index, and $\hat{k}_{\mathrm{lag}}$ represents the peak integer delay estimate.

Step-by-step check: let channel 2 lag channel 1 by `2` samples, so $x_2[n] = x_1[n - 2]$. By the DFT shift property, $X_2(\omega_m) = X_1(\omega_m)\,e^{-\mathrm{j} 2\omega_m}$. Forming the numerator gives $X_2(\omega_m) X_1^*(\omega_m) = \lvert X_1(\omega_m)\rvert^2 e^{-\mathrm{j} 2\omega_m}$. Dividing by magnitude ($\varepsilon \to 0^+$) whitens the colored speech spectrum to the pure phase factor $R_{\mathrm{PHAT}}(\omega_m) = e^{-\mathrm{j} 2\omega_m}$. Substituting into the inverse DFT in Equation `(37-2)` produces $\frac{1}{N_{\mathrm{FFT}}}\sum_{m=0}^{N_{\mathrm{FFT}}-1} e^{\mathrm{j}\omega_m(k_{\mathrm{lag}} - 2)} = \delta[k_{\mathrm{lag}} - 2]$, peaking exclusively at $k_{\mathrm{lag}} = +2$. Reversing the cross-spectrum to $X_1 X_2^*$ flips the peak to `-2`, mirroring left and right array bearings.

#### Derivation 2: Exact Closed-Form Weights for Two-Mic Half-Wavelength ($d = \lambda/2$) `MVDR`

Consider a two-mic array at its half-wavelength frequency $d = \lambda/2$. A broadside target at $\phi_s = 0^\circ$ has zero path difference and steering vector $\mathbf{a}_s = [1, 1]^\top$. An endfire interferer at $\phi_i = +90^\circ$ has path difference $\lambda/2$ (phase $\pi$, $e^{-\mathrm{j}\pi} = -1$) and steering vector $\mathbf{a}_i = [1, -1]^\top$, strictly orthogonal to the target ($\mathbf{a}_s^H \mathbf{a}_i = 0$).

With interferer power $\sigma_i^2$ and sensor white noise $\sigma_w^2 > 0$, the noise-plus-interference covariance is $\mathbf{R}_{nn} = \sigma_i^2 \mathbf{a}_i \mathbf{a}_i^H + \sigma_w^2 \mathbf{I}_2$. Multiplying on the right by $\mathbf{a}_s$ kills the outer product via $\mathbf{a}_i^H \mathbf{a}_s = 0$, leaving $\mathbf{R}_{nn}\mathbf{a}_s = \sigma_w^2 \mathbf{a}_s$, or equivalently $\mathbf{R}_{nn}^{-1}\mathbf{a}_s = \sigma_w^{-2}\mathbf{a}_s$. Substituting into the closed-form MVDR solution gives:

$$
\mathbf{w}_{\mathrm{MVDR}} = \frac{\mathbf{R}_{nn}^{-1}\mathbf{a}_s}{\mathbf{a}_s^H \mathbf{R}_{nn}^{-1}\mathbf{a}_s}
= \frac{\sigma_w^{-2}\,\mathbf{a}_s}{\sigma_w^{-2}\,(\mathbf{a}_s^H \mathbf{a}_s)}
= \frac{1}{2}\begin{bmatrix}1\\1\end{bmatrix}
= \begin{bmatrix}0.5\\0.5\end{bmatrix}
\tag{37-3}
$$

Here, $\mathbf{R}_{nn} \in \mathbb{C}^{2\times 2}$ denotes the interference-plus-noise covariance matrix, $\mathbf{a}_s = [1, 1]^\top$ represents the broadside target steering vector, and $\mathbf{w}_{\mathrm{MVDR}} = [0.5, 0.5]^\top$ denotes the distortionless minimum-variance weight vector.

Plugging in `G40` values ($\sigma_i^2 = 10.0, \sigma_w^2 = 0.1$) confirms all three properties: distortionless target response $\mathbf{w}_{\mathrm{MVDR}}^H \mathbf{a}_s = 0.5 + 0.5 = 1.0$, exact endfire null $\mathbf{w}_{\mathrm{MVDR}}^H \mathbf{a}_i = 0.5 - 0.5 = 0.0$, and residual output noise power $\mathbf{w}_{\mathrm{MVDR}}^H \mathbf{R}_{nn} \mathbf{w}_{\mathrm{MVDR}} = 0.5\sigma_w^2 = 0.05$ (`3 dB` white-noise cut with complete interferer cancellation).

#### Derivation 3: AmbiX FOA `SO(3)` Rotation Energy Conservation and Intensity Equivariance

Headset or smart-glasses head turns correspond to 3D rotations $\mathbf{R} \in \mathrm{SO}(3)$ ($\mathbf{R}^\top\mathbf{R} = \mathbf{I}_3, \det(\mathbf{R}) = +1$). AmbiX ACN/SN3D channel order $\mathbf{b}[n] = [W_{\mathrm{FOA}}[n], Y[n], Z[n], X[n]]^\top$ maps Cartesian axes through an orthogonal permutation matrix $\mathbf{P}$ via $(y, z, x)^\top = \mathbf{P}(x, y, z)^\top$ ($\mathbf{P}^\top\mathbf{P} = \mathbf{I}_3$). The 4-channel rotation operator is block-diagonal orthogonal:

$$
\mathbf{D}_{\mathrm{AmbiX}}(\mathbf{R}) = \begin{bmatrix} 1 & \mathbf{0}^\top \\ \mathbf{0} & \mathbf{P}\mathbf{R}\mathbf{P}^\top \end{bmatrix}, \qquad
\mathbf{b}'[n] = \mathbf{D}_{\mathrm{AmbiX}}(\mathbf{R})\,\mathbf{b}[n]
\tag{37-4}
$$

Here, $\mathbf{D}_{\mathrm{AmbiX}}(\mathbf{R}) \in \mathbb{R}^{4\times 4}$ denotes the AmbiX rotation matrix, while $\mathbf{b}[n]$ and $\mathbf{b}'[n]$ represent pre- and post-rotation 4-channel FOA frame vectors.

Three physical invariants follow directly line by line:

1. **Omnidirectional pressure $W_{\mathrm{FOA}}$ is strictly invariant**: Row 1 of $\mathbf{D}_{\mathrm{AmbiX}}(\mathbf{R})$ is always $[1, 0, 0, 0]$, so $W'_{\mathrm{FOA}}[n] = W_{\mathrm{FOA}}[n]$ at every frame.
2. **Per-frame and total energy are strictly conserved**: Since $\mathbf{R}^\top\mathbf{R} = \mathbf{I}_3$ and $\mathbf{P}^\top\mathbf{P} = \mathbf{I}_3$, we get $\mathbf{D}^\top\mathbf{D} = \mathrm{diag}(1, \mathbf{P}\mathbf{R}^\top\mathbf{P}^\top\mathbf{P}\mathbf{R}\mathbf{P}^\top) = \mathbf{I}_4$, so $\|\mathbf{b}'[n]\|_2^2 = \|\mathbf{b}[n]\|_2^2$.
3. **Active acoustic intensity is strictly $\mathrm{SO}(3)$-equivariant**: Writing Cartesian dipoles $\mathbf{d}[n] = [X, Y, Z]^\top = \mathbf{P}^\top[Y, Z, X]^\top$, rotation yields $\mathbf{d}'[n] = \mathbf{P}^\top(\mathbf{P}\mathbf{R}\mathbf{P}^\top)\mathbf{P}\mathbf{d}[n] = \mathbf{R}\mathbf{d}[n]$, so $\mathbf{I}'_{\mathrm{xyz}} = \frac{1}{T}\sum_n W'_{\mathrm{FOA}}[n]\mathbf{d}'[n] = \mathbf{R}\mathbf{I}_{\mathrm{xyz}}$. Higher-order HOA and Wigner-D transforms live in Vol.7 Appendix C (`40_appendix-advanced-math.md`); hardware limits arise from capsule spatial aliasing above `4–5 kHz` and IMU lag beyond `30–50 ms`.

Running `.venv/bin/python codes/kernels/g40_gcc_phat_mvdr_foa.py` confirms every closed-form invariant:

| `G40` Verification Check | Closed-Form Theoretical Result | `g40_gcc_phat_mvdr_foa.py` Measured Output | Engineering Criterion |
|---|---|---|---|
| `GCC-PHAT` ($x_2[n]=x_1[n-2]$) | $k_{\mathrm{lag}} = +2$ | `gcc_phat_k_lag = 2` | Exact $X_2 X_1^*$ cross-spectrum sign alignment |
| 2-mic half-wavelength `MVDR` | $\mathbf{w}=[0.5, 0.5]^\top$, target `1`, null `0` | `w=[0.5, 0.5]`, `resp_s=1.0`, `abs(resp_i)=0.0` | Distortionless constraint and endfire null both exact |
| FOA `SO(3)` energy conservation | Total error `0`, frame error `0` | `total_err = 0.0`, `max_frame_err` $< 10^{-12}$ (float64 machine-precision floor) | Meets machine-zero precision ($< 10^{-12}$) |
| FOA intensity equivariance | $\|\mathbf{I}' - \mathbf{R}\mathbf{I}\|_\infty = 0$ | `intensity_equivariance_err` $< 10^{-12}$ (float64 machine-precision floor) | World-locked bearing across arbitrary head turns |

---

<a name="sec-37-2"></a>

## 37.2 The SE-ASR Gap, Binaural Spatial Interfaces, and the Hearing-Aid Latency Wall

Moving to single-microphone devices, binaural earbuds, or 3D spatial LLMs introduces four distinct boundaries: single-mic SE-ASR degradation, low-SNR phoneme hallucination, binaural front-back confusion and mono collapse, and the open-fit hearing-aid `≤ 5 ms` latency wall.

<a name="sec-37-2-1"></a>

### 37.2.1 Iwamoto OPD Orthogonal Decomposition and Observation Adding (OA)

Wiring an aggressive single-mic nonlinear denoiser directly ahead of ASR triggers the **SE-ASR mismatch paradox**: objective quality climbs while downstream Word Error Rate degrades below raw noisy input. Iwamoto et al. (`arXiv:2201.06685`) explained this via **Orthogonal Projection Decomposition (OPD)**. Raw noisy audio $\mathbf{y} = \mathbf{s} + \mathbf{n}$ lives cleanly inside the 2D physical subspace spanned by $\mathbf{A} = [\mathbf{s}, \mathbf{n}]$, where ASR models already recognize stationary noise. Aggressive nonlinear masking carves out musical noise and consonant dropouts orthogonal to that plane—alien processing artifacts that confuse ASR.

Using projectors $\mathbf{P}_s = \mathbf{s}\mathbf{s}^\top/\|\mathbf{s}\|_2^2$ and $\mathbf{P}_{sn} = \mathbf{A}(\mathbf{A}^\top\mathbf{A})^{-1}\mathbf{A}^\top$, any enhanced waveform $\hat{\mathbf{s}}$ splits into three mutually orthogonal pieces obeying Pythagorean energy conservation (`E18-03`):

$$
\begin{aligned}
\mathbf{s}_{\mathrm{target}} &= \mathbf{P}_s \hat{\mathbf{s}} = \gamma_s \mathbf{s}, \qquad
\mathbf{e}_{\mathrm{noise}} = (\mathbf{P}_{sn} - \mathbf{P}_s)\,\hat{\mathbf{s}}, \qquad
\mathbf{e}_{\mathrm{art}} = (\mathbf{I}_N - \mathbf{P}_{sn})\,\hat{\mathbf{s}}, \\
\|\hat{\mathbf{s}}\|_2^2 &= \|\mathbf{s}_{\mathrm{target}}\|_2^2 + \|\mathbf{e}_{\mathrm{noise}}\|_2^2 + \|\mathbf{e}_{\mathrm{art}}\|_2^2
\end{aligned}
\tag{37-5}
$$

Here, $\gamma_s = \mathbf{s}^\top\hat{\mathbf{s}}/\|\mathbf{s}\|_2^2$ denotes target speech gain, while $\mathbf{s}_{\mathrm{target}}$, $\mathbf{e}_{\mathrm{noise}}$, and $\mathbf{e}_{\mathrm{art}}$ represent target speech, in-plane residual noise, and orthogonal processing artifacts.

Pairing Ochiai et al.'s (`arXiv:2404.14860`) artifact-weighted SDR ($\mathrm{AB\text{-}SDR}$) with a one-line **Observation Adding (OA)** remix $\hat{\mathbf{y}}(\alpha) = \alpha\,\hat{\mathbf{s}} + (1 - \alpha)\,\mathbf{y}$ shrinks orthogonal artifact power quadratically as $\alpha^2$ without retraining either model (`E18-04`):

$$
\begin{aligned}
\mathrm{AB\text{-}SDR}(\lambda_{\mathrm{art}}) &= 10\log_{10}\frac{\|\mathbf{s}_{\mathrm{target}}\|_2^2}{\|\mathbf{e}_{\mathrm{noise}}\|_2^2 + \lambda_{\mathrm{art}}\|\mathbf{e}_{\mathrm{art}}\|_2^2}, \qquad
\|\mathbf{e}_{\mathrm{art}}(\alpha)\|_2^2 = \alpha^2 \|\mathbf{e}_{\mathrm{art}}\|_2^2, \\
\frac{\|\mathbf{s}_{\mathrm{target}}(\alpha)\|_2^2}{\|\mathbf{e}_{\mathrm{art}}(\alpha)\|_2^2} &= \left(\gamma_s + (1 + c)\frac{1 - \alpha}{\alpha}\right)^{\!2}\,\frac{\|\mathbf{s}\|_2^2}{\|\mathbf{e}_{\mathrm{art}}\|_2^2}, \qquad \alpha \in (0, 1]
\end{aligned}
\tag{37-6}
$$

Here, $\lambda_{\mathrm{art}} > 1$ denotes the artifact penalty multiplier (reverting to standard SDR at `1`), $\alpha$ represents the enhancement weight (with raw remix share $\omega = 1 - \alpha$), and $c = \mathbf{s}^\top\mathbf{n}/\|\mathbf{s}\|_2^2$ denotes finite-length speech-noise correlation.

Verify on a 3D hand example: let $\mathbf{s} = [1.0, 0, 0]^\top$, $\mathbf{n} = [0.2, 1.0, 0]^\top$, $\mathbf{y} = [1.2, 1.0, 0]^\top$, and enhanced output $\hat{\mathbf{s}} = [0.85, 0.25, 0.40]^\top$ (third entry `0.40` is orthogonal artifact). With $\lambda_{\mathrm{art}} = 10$, pure enhancement ($\alpha = 1.0$) posts `+5.12 dB` standard SDR yet plunges to **`-3.62 dB`** AB-SDR. Half-and-half remixing ($\alpha = 0.5$) produces `[1.025, 0.625, 0.200]`, quartering artifact power (`0.16 → 0.04`), lifting AB-SDR by **`+4.85 dB`** to **`+1.23 dB`**, and boosting $\mathrm{SAR}_{\mathrm{tgt}}$ from `6.55 dB` to **`14.19 dB`**.

Across the `E18-03 / E18-04` grid ($\lambda_{\mathrm{art}} = 10$), linear MVDR introduces zero artifacts (`SDR = AB-SDR = 13.03 dB`), whereas aggressive single-mic SE obeys a U-shaped WER curve under OA:

| Enhancement Weight $\alpha$ (Remix $\omega = 1 - \alpha$) | Standard SDR (dB) | Target $\mathrm{SAR}_{\mathrm{tgt}}$ (dB) | AB-SDR (dB) | Proxy ASR WER (%) |
|---:|---:|---:|---:|---:|
| `0.0` (raw noisy input) | `3.07` | $+\infty$ (artifact-free) | `3.07` | `17.8` |
| **`0.5` (coarse-grid optimum)** | `7.17` | `18.8` | **`5.07`** | **`13.1`** |
| `0.6` (production sweet spot) | `8.20` | `17.1` | `4.85` | `13.5` |
| `1.0` (pure aggressive SE) | **`11.45`** | `12.2` | `2.16` | **`20.8`** (worse than raw) |

![Figure 37-5 (Fig. 69): SE-ASR mismatch paradox contrasting Iwamoto OPD decomposition, monotonic SAR gain under observation adding, and the U-shaped WER valley](../figures_en/fig69_ch14_se_asr_opd_oa.png)

*Figure 37-5 (Fig. 69) contrasts the `-9.3 dB` AB-SDR gap of aggressive nonlinear SE against the U-shaped WER minimum carved out by observation adding ($\omega^* = 0.53$ reaching `13.07%`).*

**Headphone Listening Lab (Group A: four enhancement comparisons at shared export gain `0.7594`; lower your volume first)** — Real female speech mixed with cafe noise (`+2 dB SNR`, `0.35 s` reverb); listen for consonant holes and background texture:

| Audition Link (`3.20 s / 16 kHz`) | Left / Right Level (dBFS) | Listening Cues and OPD / OA Diagnosis |
|---|---:|---|
| [ch15_01_noisy_reverb_input.wav](../codes/chapters/ch15/audio/ch15_01_noisy_reverb_input.wav) | `-18.3` / `-18.2` | Real female speech in cafe noise and reverb; formants remain intact |
| [ch15_02_aggressive_se_musical_noise.wav](../codes/chapters/ch15/audio/ch15_02_aggressive_se_musical_noise.wav) | `-20.9` / `-20.7` | Aggressive spectral subtraction cuts noise yet injects metallic bubbles and consonant holes ($\mathrm{SAR} = 4.4\ \mathrm{dB}$) |
| [ch15_03_observation_adding_balanced.wav](../codes/chapters/ch15/audio/ch15_03_observation_adding_balanced.wav) | `-20.1` / `-19.9` | `40%` raw remix ($\alpha = 0.60$): gentle noise floor fills holes, lifting $\mathrm{SAR}$ to **`9.5 dB`** |
| [ch15_04_generative_clean_recon.wav](../codes/chapters/ch15/audio/ch15_04_generative_clean_recon.wav) | `-20.4` / `-20.4` | Dry female reference (not run through SE) serving as §37.2.2 manifold baseline |

> **Failure Boundary and TSE / PSE Handoff**: OA requires strict sample-level alignment. Below `-5 dB SNR` or whenever **intelligible competing speech** is present, remixing raw audio pulls interferers straight back in; switch to enrolled Personalized Speech Enhancement (PSE) or audiovisual Target Speaker Extraction (TSE, see [Chapter 9](09_speaker-diarization-tse-avsr.md)).

<a name="sec-37-2-2"></a>

### 37.2.2 Low-SNR Phoneme Hallucination Cliff and the URGENT Metric-Perception Gap

Under heavy noise, discriminative MSE regression averages over uncertain outcomes and muffles crisp high-frequency consonants. **Generative speech enhancement** samples from the clean speech manifold instead, yet introduces a subtler risk: **phoneme hallucination**. At severe negative SNRs, language priors confidently hallucinate a name like `"Kobe"` or passcode `"3-7-2"` into crystal-clear but completely wrong `"code"`.

![Figure 37-6 (18-ARCH-2): Four-route comparison of neural speech enhancement and multi-speaker separation across TF-GridNet/BSRNN, MeanFlowSE, Miipher-2/UniSE, and LLaSE-G1](../figures_en/svg/svg_arch_ch18_neural_se_separation_routes.svg)

*Figure 37-6 (18-ARCH-2) maps four enhancement paradigms. Discriminative backbones (`TF-GridNet / BSRNN`) never hallucinate phonemes yet turn muffled in extreme noise, while `MeanFlowSE` (`arXiv:2509.23299`) achieves `1-NFE` single-step flow matching via mean velocity fields. `Miipher-2` (`arXiv:2505.04457`) hits `RTF = 0.0078` at batch 8 on TPU v4i (cleaning one million hours in `~5.1` days on 64 chips, `19.2×` faster than AR). `LLaSE-G1` (`arXiv:2503.00493`) replaces discrete `SELM` (`arXiv:2312.09747`) with dual-channel continuous WavLM features across five tasks, though its default `X-Codec 2.0` weights carry `CC-BY-NC-4.0` restrictions requiring license review.*

Zero-GPU experiment `E18-05` compares discriminative MMSE, discrete `SELM`, and continuous-likelihood hybrid LM across `-10` to `+10 dB`:

| Input SNR | Discriminative (Off-Manifold MSE / Error) | Discrete SELM (Error / Hallucination) | Continuous Hybrid (Error / Hallucination) | Generative Off-Manifold MSE |
|---:|---:|---:|---:|---:|
| **`-10 dB`** | `0.164` / `74.8%` | `81.5%` / **`58.8%`** | `72.3%` / **`28.6%`** | **`0.000`** |
| **`-5 dB`** | `0.127` / `54.0%` | `71.2%` / **`48.2%`** | `50.4%` / **`15.1%`** | **`0.000`** |
| `+5 dB` | `0.056` / `2.9%` | `26.8%` / `19.1%` | **`2.6%`** / **`0.0%`** | `0.000` |

![Figure 37-7 (Fig. 162): Generative speech enhancement phoneme-hallucination cliff across -10 to +10 dB SNR and the -5 dB multidimensional URGENT profile](../figures_en/fig162_ch15_gen_se_hallucination_urgent.png)

*Figure 37-7 (Fig. 162) illustrates the **metric-perception gap** exposed by the **URGENT Challenges** (`arXiv:2506.01611`, `arXiv:2601.13531`). Continuous acoustic likelihood cuts `-5 dB` phoneme hallucinations by **`3.2×`** (`48.2% → 15.1%`) and zeros them at `+5 dB`, while the right panel exposes how generative systems top naturalness while lagging on content fidelity (in `E18-06`, SI-SDR vs. simulated MOS has Spearman correlation **`-0.49`**).*

Production guardrails split cleanly by risk tier: use multi-mic linear arrays, OA remixing, or enrolled PSE for digits, passcodes, and clinical intake—never unconstrained generative completion. Everyday calls (`0 to +15 dB`) can adopt `MeanFlowSE` or `LLaSE-G1` gated by `SIM-o` and blind listening, while sub-`-5 dB` calls should trigger confidence-gated repeat prompts rather than relying on UTMOS alone.

<a name="sec-37-2-3"></a>

### 37.2.3 Binaural Front-Back Cone of Confusion, AmbiX FOA Pseudo-Diffuseness, Spatial AuT, and SING

Human horizontal localization relies on interaural time difference (**ITD**) below `1.5 kHz`, handing off after phase wrapping above `1.5 kHz` to interaural level difference (**ILD**) head shadowing and pinna **HRTF** notches. For rigid spherical head radius $a_{\mathrm{head}} = 0.0875\ \mathrm{m}$, sound speed $c = 343.0\ \mathrm{m/s}$, and lateral angle $\alpha_{\mathrm{lat}} = \arcsin(\sin\phi) \in [-\pi/2, +\pi/2]$, Woodworth's diffraction formula gives:

$$
\tau_{\mathrm{ITD}}(\phi) = \frac{a_{\mathrm{head}}}{c}\bigl(\alpha_{\mathrm{lat}} + \sin\alpha_{\mathrm{lat}}\bigr) \tag{37-7}
$$

Here, $a_{\mathrm{head}}$ denotes spherical head radius, $c$ represents sound speed, and $\alpha_{\mathrm{lat}}$ denotes lateral angle in radians. Because $\sin 135^\circ = \sin 45^\circ$, front-left $+45^\circ$ and back-left $+135^\circ$ share the exact same $\tau_{\mathrm{ITD}} = \mathbf{+0.381\ \mathrm{ms}}$ (peaking at `0.656 ms` at $+90^\circ$), forming the classic binaural **front-back cone of confusion**.

![Figure 37-8 (Fig. 153): Physical intuition of binaural ITD path difference, ILD head shadow, the front-back cone of confusion, and 4-channel FOA disambiguation](../figures_en/fig153_concept_binaural_itd_ild_cone.png)

*Figure 37-8 (Fig. 153) contrasts the binaural cone of confusion with 4-channel FOA resolution: adding the front-back dipole $X$ flips sign between `+45°` ($X=+0.707\,s$) and `+135°` ($X=-0.707\,s$).*

**AmbiX (ACN `[W, Y, Z, X]` / SN3D) FOA** pairs omnidirectional pressure $W_{\mathrm{FOA}}[n] = s[n]$ with three orthogonal velocity dipoles $[Y, Z, X]^\top = [u_y, u_z, u_x]^\top s[n]$ to span full 3D space. Writing the STFT dipole vector $\mathbf{v}[k,\ell] = [X, Y, Z]^\top$, active acoustic intensity $\mathbf{I}_a$, energy density $E$, direction estimates, and **sound-field diffuseness** $\psi$ are (`E18-07`):

$$
\begin{aligned}
\mathbf{I}_a[k, \ell] &= \operatorname{Re}\!\Bigl(W_{\mathrm{FOA}}^*[k, \ell]\,\mathbf{v}[k, \ell]\Bigr), \qquad
E[k, \ell] = \frac{1}{2}\Bigl(\bigl|W_{\mathrm{FOA}}[k, \ell]\bigr|^2 + \|\mathbf{v}[k, \ell]\|_2^2\Bigr), \\
\hat{\phi} &= \operatorname{atan2}(I_y, I_x), \qquad
\hat{\theta}_{\mathrm{el}} = \operatorname{atan2}\!\left(I_z,\ \sqrt{I_x^2 + I_y^2}\right), \qquad
\psi = 1 - \frac{\|\bar{\mathbf{I}}_a\|_2}{\bar{E}}
\end{aligned}
\tag{37-8}
$$

Here, $W_{\mathrm{FOA}}^*$ denotes the conjugate omnidirectional spectrum (taking the real part rejects $90^\circ$ standing waves), $\bar{\mathbf{I}}_a = [I_x, I_y, I_z]^\top$ and $\bar{E}$ represent time-frequency summed intensity and energy, and $\psi \in [0, 1]$ measures diffuse-field fraction (free-field single source gives $\psi = 0$ with `0.0°` error in `E18-07`; 24-source diffuse field measures $\psi = \mathbf{0.978}$).

Downmixing FOA to mono or running per-channel codecs causes irreversible collapse (`E18-08`). Single-channel $W_{\mathrm{FOA}}$ has a zero Fisher information matrix (falling back to `90°` uniform random bearing error), while independent phase jitter $\sigma_\phi$ across the four channels fabricates **pseudo-diffuseness** $\psi_{\mathrm{art}}$ even in dry audio:

$$
\mathcal{I}_{\mathrm{Fisher}}(\phi, \theta_{\mathrm{el}}) = \mathbf{0}_{2\times 2}\ (\text{mono } W_{\mathrm{FOA}}), \qquad \psi_{\mathrm{art}}(\sigma_\phi) = 1 - \left(\frac{\sin\sigma_\phi}{\sigma_\phi}\right)^{\!2} \tag{37-9}
$$

Here, $\mathcal{I}_{\mathrm{Fisher}}$ denotes the azimuth-elevation Fisher information matrix, $\sigma_\phi \in [0, \pi]$ represents per-channel phase-jitter half-width in radians, and $\psi_{\mathrm{art}} \in [0, 1]$ denotes fabricated pseudo-diffuseness.

| Independent Phase Jitter $\sigma_\phi$ | Intensity Retention $\lVert\bar{\mathbf{I}}_a\rVert/\bar{E}$ | Measured Pseudo-Diffuseness $\psi$ | Theoretical Eq. (37-9) |
|---:|---:|---:|---:|
| `0°` (joint phase-preserving FOA) | `1.000` | `0.000` | `0.000` |
| `20°` (mild phase offset) | `0.960` | `0.040` | `0.040` |
| `45°` (moderate codec loss) | `0.814` | `0.186` | `0.189` |
| **`90°` (independent RVQ vocoder)** | **`0.405`** | **`0.595`** | **`0.595`** ($= 1 - 4/\pi^2$) |

![Figure 37-9 (Fig. 70): First-Order Ambisonics (FOA/AmbiX) active-intensity localization, mono downmix spatial collapse, and independent-codec pseudo-diffuseness curve](../figures_en/fig70_ch14_foa_spatial_collapse.png)

*Figure 37-9 (Fig. 70) shows mono downmixing collapsing the intensity vector to the origin `||I_a|| = 0` on the left, while the right panel matches Equation `(37-9)` closely as `90°` jitter erases nearly `60%` of direct sound intensity.*

**Headphone Listening Lab (Group B: three AmbiX FOA binaural renders at shared export gain `1.1134`; wear headphones and lower volume first)**:

| Binaural Audition Link (`3.20 s / 16 kHz`) | Left / Right Level (dBFS) | Binaural ILD (dB) | Listening Cues |
|---|---:|---:|---|
| [ch15_05_binaural_left_45deg_foa.wav](../codes/chapters/ch15/audio/ch15_05_binaural_left_45deg_foa.wav) | `-19.9` / `-23.0` | **`+3.17`** | FOA `+45°` front-left voice: louder and `+0.38 ms` earlier in left ear |
| [ch15_06_binaural_right_45deg_foa.wav](../codes/chapters/ch15/audio/ch15_06_binaural_right_45deg_foa.wav) | `-23.0` / `-19.9` | **`-3.17`** | FOA `-45°` front-right mirror: louder and `-0.38 ms` earlier in right ear |
| [ch15_07_mono_downmix_spatial_collapse.wav](../codes/chapters/ch15/audio/ch15_07_mono_downmix_spatial_collapse.wav) | `-22.5` / `-22.5` | **`0.00`** | $W_{\mathrm{FOA}}$-only mono downmix: identical ears collapse image inside the head |

<div class="sim-embed-card" data-sim-src="../assets/readme/lab/lab06_quantization_vram_spatial.html?embed=1&amp;lang=en" data-sim-title="Lab 6B Interactive Micro-Simulator: 4-Channel FOA Spatial Sound Field and Mono Collapse">
  <div class="sim-embed-bar">
    <div class="sim-embed-info">
      Micro-Simulator: Lab 6B 4-Channel FOA Azimuth Compass and Mono-Collapse Listening
      <span class="sim-embed-sub">Expand to Tab 6B, toggle +45° FL vs. +135° BL to verify cone-of-confusion disambiguation (same +0.381 ms ITD, flipped X sign), then try Counterexample B</span>
    </div>
    <div class="sim-embed-actions">
      <button type="button" class="sim-activate-btn" aria-expanded="false">Expand Interactive Simulator</button>
      <a class="btn-link" href="../assets/readme/lab/lab06_quantization_vram_spatial.html?lang=en" target="_blank" rel="noopener">Open Fullscreen</a>
    </div>
  </div>
  <div class="sim-embed-stage"></div>
</div>

**Spatial AuT Interfaces and `MiDashengLM-Spatial`**: To inject 3D azimuth, distance, and room $T_{60}$ perception without harming mono understanding, modern spatial LLMs converge on a **phase-preserving dual-stream adapter contract**—exemplified by `Spatial-AST` (`arXiv:2402.01591`), `ELSA` (`arXiv:2409.11369`), `DCASE 2025 Stereo SELD` (`arXiv:2507.12042`), and **`MiDashengLM-Spatial`** (`arXiv:2610.11156`). Binaural pipelines feed left/right Mel spectra plus interaural phase $\sin/\cos(\mathrm{IPD})$, while FOA feeds $W_{\mathrm{FOA}}$ Mel spectra plus normalized 3D active intensity vectors into hot-pluggable `Spatial AuT` adapters attached to a frozen semantic backbone. In `MiDashengLM-Spatial`, single-channel inputs run through the untouched mono trunk while multichannel inputs automatically activate the spatial side-branch; inspect the original diagram via the in-site text link [MiDashengLM-Spatial Architecture Figure (PF-90, Tier-2, CC BY 4.0, Hu et al., arXiv:2610.11156 Fig. 2)](../figures/papers/tier2/PF-90.png).

**`SING` Single-Mic Physical Microstructure (`arXiv:2504.08907`, `E18-10`)**: Ultralight glasses can localize with just one microphone inside an asymmetric 3D-printed micro-cavity (path differences $\Delta L \approx 1\text{–}4\ \mathrm{cm}$). Half-wavelength interference ($f_{\mathrm{notch}} = c/(2\Delta L)$, e.g., `4.29 kHz` for `4 cm`) etches an azimuth-unique notch barcode across `2–7.5 kHz` that feeds straight into a standard mono encoder:

$$
Y_{\mathrm{SING}}(f) = H_{\mathrm{SING}}(f, \phi)\,S(f) + N(f) \tag{37-10}
$$

Here, $Y_{\mathrm{SING}}(f)$ denotes the single-mic complex spectrum, $H_{\mathrm{SING}}(f, \phi)$ represents the angle-dependent cavity transfer function, and $S(f), N(f)$ denote source and noise spectra. `E18-10` (`200` trials across 8 sectors; chance `12.5%`) isolates the bandwidth requirement:

| Acoustic Test Condition (8 Sectors, $360^\circ$) | Hits / Total | Sector Accuracy | Mean Angular Error | Physical Diagnosis |
|---|---:|---:|---:|---|
| **`16 kHz` wideband speech (`0.1–7.8 kHz`)** | `196 / 200` | **`98.0%`** | **`1.57°`** | Illuminates all three high-frequency notches; breaks front-back ambiguity |
| **Narrowband telephony proxy (`<= 3.4 kHz`)** | `117 / 200` | `58.5%` | `39.6°` | Band-limiting erases two notches; sharp resolution drop |
| **`1 kHz` pure narrowband tone** | `24 / 200` | **`12.0%`** | **`86.4°`** | Zero energy in notch band; collapses to random guessing |

![Figure 37-10 (Fig. 131): Comparison of FOA SO(3) spherical-harmonic equivariance and SING single-microphone physical micro-cavity spectral-notch sensing](../figures_en/fig131_concept_foa_so3_sing_sensing.png)

*Figure 37-10 (Fig. 131) contrasts 4-channel FOA rotation equivariance with `SING` single-mic notch sensing, which requires at least `16 kHz` wideband capture to avoid `8 kHz` Bluetooth HFP truncation.*

<a name="sec-37-2-4"></a>

### 37.2.4 The Open-Fit Hearing-Aid 5 ms Latency Wall and Semantic Hearing Shared Binaural Masks

In open-fit hearing aids and transparency earbuds, unoccluded direct sound (gain $g_d$) interferes inside the ear canal with processed audio delayed by $\tau_p$ (gain $g_p$), creating a **feedforward comb filter** (full transfer function in Chapter 15 of the sister book). Notch spacing scales inversely with $\tau_p$, while peak-to-valley depth depends on the gain ratio (`E18-12`):

$$
f_{\mathrm{notch}, m} = \frac{2m + 1}{2\tau_p}, \quad m = 0, 1, 2, \dots, \qquad \Delta f_{\mathrm{comb}} = \frac{1}{\tau_p}, \qquad D_{\mathrm{p2v}} = 20\log_{10}\frac{g_d + g_p}{\lvert g_d - g_p \rvert}\ \mathrm{dB} \tag{37-11}
$$

Here, $f_{\mathrm{notch}, m}$ denotes the $m$-th destructive notch frequency, $\Delta f_{\mathrm{comb}}$ represents adjacent notch spacing, and $D_{\mathrm{p2v}}$ denotes ideal peak-to-valley comb depth. With $g_d = 1.0, g_p = 0.85$, comb depth stays fixed at **`21.8 dB`**. Under `toy11` settings ($g_d = 1.0, g_p = 0.88$, $\tau_p = 2\ \mathrm{ms}$), the first notch sits at $f_{\mathrm{notch},0} = \mathbf{250\ \mathrm{Hz}}$ ($|H(250)| = 0.12$), the first peak hits `500 Hz` ($|H(500)| = 1.88$), peak-to-valley depth measures **`23.90 dB`**, and only `7` notches fall inside `[300, 4000] Hz`. Pushing delay to `12 ms` drops the first notch to `41.7 Hz` and carves **`44`** tight notches across speech, creating a harsh tin-can coloration.

| Relative Delay $\tau_p$ | Representative System | Notch Spacing (Hz) | Notches in `[300, 4000] Hz` | `≤ 5 ms` Budget Check |
|---:|---|---:|---:|---|
| **`1.0 ms`** | Short-delay hardware DSP | `1,000.0` | **`4`** | Passes with `4 ms` headroom |
| **`2.0 ms`** | Asymmetric-STFT low-latency front-end | `500.0` | **`7`** | Passes with `3 ms` headroom |
| `5.0 ms` | Open-fit ear-canal hard ceiling | `200.0` | `19` | Zero margin remaining |
| **`12.0 ms`** | Standard short-frame STFT denoiser | `83.3` | **`44`** | Exceeds ceiling by `7 ms` (tin-can effect) |
| **`80.0 ms`** | Waiting for one Mimi codec frame | `12.5` | **`296`** | Far over budget; unfit for in-line pass-through |

Consequently, `20–80 ms` neural codecs and LLMs cannot sit inline on open-fit pass-through audio. Keep ear-canal pass-through on short-synthesis asymmetric STFT (`arXiv:2409.10358`, `1–2 ms` synthesis tail) and offload semantic control to an asynchronous sidecar.

![Figure 37-11 (Fig. 71): Open-fit hearing-aid comb filtering and latency budget comparison across 1, 2, 5, and 12 ms notch densities](../figures_en/fig71_ch14_hearing_aid_comb_wall.png)

*Figure 37-11 (Fig. 71) and audition clip [ch15_08_hearing_aid_comb_12ms_vs_2ms.wav](../codes/chapters/ch15/audio/ch15_08_hearing_aid_comb_12ms_vs_2ms.wav) (shared gain `0.8339`; lower volume first) contrast `12 ms` metallic ringing with `2 ms` transparent audio; run `.venv/bin/python scripts/omni_lab.py toy 11` ([`toy11_spatial_comb_se.py`](../codes/toys/toy11_spatial_comb_se.py)) with `--verify` to confirm `250 Hz` and `23.90 dB`.*

**`Semantic Hearing` (`arXiv:2311.00320`) Shared Binaural Real Mask**: Fusing binaural features to predict **one shared non-negative real mask** $M_{\mathrm{shared}}[k,\ell] \in [0, 1]$ applied identically to left and right spectra $S_L, S_R$ cancels the mask out of the interaural ratio, preserving spatial imaging exactly (`E18-13`):

$$
\frac{M_{\mathrm{shared}}[k, \ell]\,S_L[k, \ell]}{M_{\mathrm{shared}}[k, \ell]\,S_R[k, \ell]} = \frac{S_L[k, \ell]}{S_R[k, \ell]} = \mathrm{ITF}_{\mathrm{tgt}}[k, \ell] \implies \Delta\mathrm{ILD}[k,\ell] \equiv 0, \quad \Delta\mathrm{IPD}[k,\ell] \equiv 0 \tag{37-12}
$$

Here, $M_{\mathrm{shared}}$ denotes the shared binaural real mask, $\mathrm{ITF}_{\mathrm{tgt}}$ represents the target interaural transfer function ratio, and $\Delta\mathrm{ILD}, \Delta\mathrm{IPD}$ denote level and phase cue errors. For target amplitudes `(1.0, 0.5)` (`+6.02 dB` true ILD), a shared mask `(0.6, 0.6)` preserves ILD with zero error, whereas independent masks `(0.9, 0.3)` skew ILD by `+9.54 dB`. In `E18-13` (`-3.58 dB` input SINR), shared masking lifts SINR to `+4.74 dB` with virtually zero cue distortion, while independent masking reaches `+6.08 dB` at the cost of **`5.24 dB`** ILD distortion (cascade MWF-ITF from Chapter 18 of the sister book for dense overlap).

---

<a name="sec-37-3"></a>

## 37.3 Real-Time Audio-Driven Avatars: Multi-Clock Locking, Dual-Anchor Drift Control, and Case-09 Part I

Giving a full-duplex voice agent an animated face spans five orders of magnitude in clock rates: `16–24 kHz` PCM, `12.5–50 Hz` codecs, `25–30 FPS` lip motion, `60–90 FPS` 3DGS rendering, `0.3–10 FPS` screen sampling, and `50–1,000 Hz` embodied servo loops.

![Figure 37-12 (19-ARCH-1): Three real-time avatar paradigms, dual-system Voice-to-GUI risk gating, and embodied Audio-VLA hardware E-stop architecture](../figures_en/svg/svg_arch_ch19_avatar_vgui_audiovla_systems.svg)

*Figure 37-12 (19-ARCH-1) captures the unifying multi-clock rule: slow rendering and planning never block fast perception or safety loops. The top lane compares three avatar routes; the middle and bottom lanes enforce irreversible GUI confirmation gates and `< 50 ms` embodied E-stop bypasses.*

<a name="sec-37-3-1"></a>

### 37.3.1 Heterogeneous Clocks, Crystal Drift, Resampling, and the Shared-PTS Lock Law

Under **zero-order hold (ZOH)**, a stream with period $T_k$ suffers worst-case staleness $T_k$, mean staleness $T_k/2$, and jitter standard deviation $T_k/\sqrt{12}$ (`E19-03`):

| Subsystem | Rate $f_k$ / Period $T_k$ | ZOH Max Staleness | ZOH Jitter Std | Core Physical Constraint |
|---|---|---:|---:|---|
| **Audio PCM waveform** | `16–24 kHz` / `0.04–0.06 ms` | `0.06 ms` | `0.02 ms` | Continuous pressure and formant fidelity |
| **Neural speech codec** | `12.5–50 Hz` / `20–80 ms` | `80.0 ms` | `23.1 ms` | Semantic compression and streaming AR |
| **Lip-motion latents** | `25–30 FPS` / `33.3–40 ms` | `40.0 ms` | `11.5 ms` | Coarticulation and `[-60, +40] ms` window |
| **AR / 3DGS high-refresh render** | `60–90 FPS` / `11.1–16.7 ms` | `16.7 ms` | `4.8 ms` | `< 20 ms` motion-to-photon headset comfort |
| **Cloud screen sampling** | `0.3–10 FPS` / `100–3,333 ms` | `3,333 ms` | `962 ms` | Visual token cost and context ceilings |
| **Embodied VLA / servo control** | `50 Hz` (servo `1,000 Hz`) | `20.0 ms` | `5.8 ms` | Contact impedance stability and stopping margin |

Two independent crystal oscillators differing by $\epsilon_k - \epsilon_{\mathrm{ref}}$ (`ppm`) accumulate drift independent of nominal rate over duration $T$ (`s`). Upsampling source stream $\mathbf{x}[m]$ ($f_{\mathrm{src}}$) to target time $t_j$ ($m_j = \lfloor t_j f_{\mathrm{src}} \rfloor$, $\eta_j = t_j f_{\mathrm{src}} - m_j$) spans three canonical operators:

$$
\begin{aligned}
\delta_{\mathrm{drift},k}(T) &= 10^{-3}\,T\,(\epsilon_k - \epsilon_{\mathrm{ref}})\ \mathrm{ms}, &
\hat{\mathbf{x}}_{\mathrm{ZOH}}(t_j) &= \mathbf{x}[m_j]\ \bigl(\bar{\tau}_{\mathrm{grp}} = \tfrac{1}{2f_{\mathrm{src}}}\bigr), \\
\hat{\mathbf{x}}_{\mathrm{FOH}}(t_j) &= \mathbf{x}[m_j] + \eta_j\bigl(\mathbf{x}[m_j] - \mathbf{x}[m_j - 1]\bigr), &
\hat{\mathbf{x}}_{\mathrm{lin}}(t_j) &= (1 - \eta_j)\,\mathbf{x}[m_j] + \eta_j\,\mathbf{x}[m_j + 1]
\end{aligned}
\tag{37-13}
$$

Here, $\delta_{\mathrm{drift},k}$ denotes cumulative clock offset, while $\hat{\mathbf{x}}_{\mathrm{ZOH}}$, $\hat{\mathbf{x}}_{\mathrm{FOH}}$, and $\hat{\mathbf{x}}_{\mathrm{lin}}$ represent zero-order hold, causal first-order extrapolation, and one-frame lookahead linear interpolation. Over `3,600 s`, a `+100 ppm` mismatch drifts **`360.0 ms`** (`9×` the `+40 ms` ceiling), requiring continuous PLL or ASRC tracking on long sessions. Checking `[0.2, 0.8, 0.2]` at `25 Hz` evaluated at `60 ms` ($\eta_j = 0.5$): ZOH outputs `0.8` (`20 ms` mean staleness), FOH overshoots corners to `1.1`, and 1-frame lookahead linear interpolation outputs `0.5` (`40 ms` wall-clock wait, cutting `25 → 90 Hz` RMSE from `0.125` ZOH and `0.065` FOH down to **`0.013`**).

Merging fast audio with slower visual rendering obeys the **Shared-PTS Lock Law**, injecting an audio hold buffer $\tau_{\mathrm{hold}}^*$ matched to visual lookahead plus rendering latency (`E19-01`):

$$
\tau_{\mathrm{hold}}^* = \frac{L_{\mathrm{la}}}{f_v} + \tau_{\mathrm{ren}}, \qquad \bigl|\Delta_{\mathrm{sync}}^{\mathrm{mux}}\bigr| \le \frac{1}{2 f_v}, \qquad \mathrm{TTFA}_{\mathrm{AV}} = t_{\mathrm{aud}}^{(0)} + \tau_{\mathrm{hold}}^* + \tau_{\mathrm{net}} \tag{37-14}
$$

Here, $L_{\mathrm{la}}$ denotes visual lookahead frames, $f_v$ represents video frame rate, $\tau_{\mathrm{ren}}$ and $\tau_{\mathrm{net}}$ denote rendering and network jitter latencies, and $t_{\mathrm{aud}}^{(0)}$ represents audio first-packet time. Under `E19-01` ($t_{\mathrm{aud}}^{(0)} = 140\ \mathrm{ms}$, $L_{\mathrm{la}} = 3$ frames, $f_v = 25\ \mathrm{FPS}$, $\tau_{\mathrm{ren}} = 130\ \mathrm{ms}$, $\tau_{\mathrm{net}} = 15\ \mathrm{ms}$), unbuffered TTS leaks **`+250.0 ms`** early audio; holding audio by $\tau_{\mathrm{hold}}^* = \mathbf{250.0\ \mathrm{ms}}$ locks residual skew within `<= 20 ms` at total first-packet latency **`405.0 ms`**.

![Figure 37-13 (Fig. 136): Real-time avatar multi-clock synchronization interface with a 24 kHz audio master clock, shared-PTS hold buffering, and SRO phase-locked loop drift rejection](../figures_en/fig136_concept_avatar_multiclock_sync.png)

*Figure 37-13 (Fig. 136) shows production WebRTC clock locking: `24 kHz` hardware PCM serves as the sole PTS origin, audio waits for rendering before joint playout, and a green PLL pulls `+60 ppm` (`+108 ms` over `30 min`) drift back inside tolerance.*

<a name="sec-37-3-2"></a>

### 37.3.2 Asymmetric ITU-R BT.1359 Tolerance Windows, SyncNet Sub-Frame Refinement, and Listening Check 19-A

Because sound travels far slower than light, human viewers reject audio arriving ahead of lip motion harshly. Across this book, we apply the unified **ITU-R BT.1359 / EBU R37** lead convention $\Delta_{\mathrm{sync}} = t_{\mathrm{vid}} - t_{\mathrm{aud}}$:

$$
\begin{aligned}
\text{EBU R37 Tight Window:} &\quad -60\ \mathrm{ms} \le \Delta_{\mathrm{sync}} \le +40\ \mathrm{ms}, \\
\text{ITU-R BT.1359 Detectability:} &\quad -125\ \mathrm{ms} \le \Delta_{\mathrm{sync}} \le +45\ \mathrm{ms}, \\
\text{ITU-R BT.1359 Acceptability:} &\quad -185\ \mathrm{ms} \le \Delta_{\mathrm{sync}} \le +90\ \mathrm{ms}
\end{aligned}
\tag{37-15}
$$

Here, $\Delta_{\mathrm{sync}} > 0$ denotes audio leading video and $\Delta_{\mathrm{sync}} < 0$ represents audio lagging video. Both have `60 ms` magnitude, yet `-60 ms` stays inside the tight EBU band while `+60 ms` breaches both `+40 ms` and `+45 ms`.

SyncNet / Wav2Lip (`arXiv:2008.10010`) searches candidate frame shifts $s \in [-S, S]$ for minimum Euclidean embedding distance $d(s)$ at $s^* = \arg\min_s d(s)$ and refines sub-frame offset $\delta^*$ via three-point parabolic interpolation (`E19-02`):

$$
\begin{aligned}
\mathrm{LSE\text{-}D} &= d(s^*), \qquad
\mathrm{LSE\text{-}C} = \mathrm{median}_{s \in [-S, S]} d(s) - d(s^*), \\
\delta^* &= \frac{d(s^*-1) - d(s^*+1)}{2\bigl(d(s^*-1) - 2d(s^*) + d(s^*+1)\bigr)}, \qquad
\hat{\Delta}_{\mathrm{sync}} = -\frac{s^* + \delta^*}{f_v}\times 1000\ \mathrm{ms}
\end{aligned}
\tag{37-16}
$$

Here, lower $\mathrm{LSE\text{-}D}$ denotes tighter match, higher $\mathrm{LSE\text{-}C}$ represents sharper valley contrast, and $\delta^* \in [-0.5, 0.5]$ denotes sub-frame correction. Checking $s^* = +3$ with $d(+2)=0.72, d(+3)=0.30, d(+4)=0.70$ gives $\delta^* \approx +0.012$ frames and $\hat{\Delta}_{\mathrm{sync}} \approx \mathbf{-120.5\ \mathrm{ms}}$. Experiment `E19-02` compares three cases:

| `E19-02` Test Condition (`4.8 s / 25 FPS`) | Locked Shift $s^*$ | Recovered Lead $\hat{\Delta}_{\mathrm{sync}}$ | `LSE-D` (lower better) | `LSE-C` (higher better) |
|---|---:|---:|---:|---:|
| **Case A · Zero-offset sync** | `0` | `0.0 ms` | **`0.000`** | **`1.41`** |
| **Case B · 3-frame lag + noise** | `+3` | **`-119.8 ms`** (`0.2 ms` err) | `0.298` | **`1.10`** (hides desync) |
| **Case C · Random unrelated lips** | Arbitrary | No physical sync | `1.37` | **`0.031`** (collapses near zero) |

Case B exposes a pervasive benchmark blind spot: reporting `LSE-C` alone completely hides a constant `-120 ms` track lag. Production gates must enforce both in-window $\lvert\hat{\Delta}_{\mathrm{sync}}\rvert$ and low zero-shift distance $d(0)$.

![Figure 37-14 (Fig. 78): Single-frame audio-lead red line under unified ITU-R BT.1359 signs and SyncNet -120 ms constant-lag blind-spot warning](../figures_en/fig78_ch17_lipsync_itu_bt1359.png)

*Figure 37-14 (Fig. 78) shows `TaoAvatar (11.1 ms)`, `LivePortrait (18.0 ms)`, and `MuseTalk 1.5 (32.0 ms)` comfortably inside the `+40 ms` green band, while the right panel warns how high `LSE-C` hides a `-120 ms` shift.*

> **Listening Check 19-A `[Audio Pack v2 Percussion Pair]`: Exact `0 ms` Lock vs. `120 ms` Desync (shared gain `0.7616`; lower your volume first)**
>
> Both `3.60 s / 16 kHz` clips derive from real CC0 clay-drum hits at matched `-18.0 dBFS` RMS. Pair them with `omni_lab.py toy 12` visual beats (`0.40 / 0.90 / 1.40 / 1.90 / 2.40 / 2.90 s`) to feel a `120 ms` (`+1,920`-sample) lag:
>
> | Audition Clip (Audio Pack v2) | Strike Timestamps | Offset vs. Visual Grid | Blind Listening and Sync Diagnosis |
> |---|---|---|---|
> | [`av_sync_0ms.wav`](../assets/audio/v2/scenes/av_sync_0ms.wav) | `0.40, 0.90, 1.40, 1.90, 2.40, 2.90 s` | $\Delta_{\mathrm{sync}} = \mathbf{0.0\ \mathrm{ms}}$ | Drum strikes land directly on visual beats inside `[-60, +40] ms` |
> | [`av_sync_plus120ms_desync.wav`](../assets/audio/v2/scenes/av_sync_plus120ms_desync.wav) | `0.52, 1.02, 1.52, 2.02, 2.52, 3.02 s` | `+120.0 ms` lag (BT.1359 **`-120.0 ms`**) | Visual flash precedes sound by an audible gap, `60 ms` past EBU tight bound |

<a name="sec-37-3-3"></a>

### 37.3.3 Dual-Anchor Drift Suppression, Case-09 Part I, and 120 ms Raised-Cosine Damping

Audio-driven avatars split into three architectural tracks. When searching the literature, distinguish two similarly named papers: space-separated **`Avatar Forcing`** (`arXiv:2601.00664`) targets duplex reactive nodding while listening, whereas closed-form **`AvatarForcing`** (`arXiv:2603.14331`) targets 1.3B single-GPU minute-scale zero-drift rendering:

- **Route 1 · 3DGS and implicit keypoints** (`TaoAvatar` `arXiv:2503.17032`, `Ditto` `arXiv:2411.19509`, `LivePortrait` `arXiv:2407.03168`): `30–90 FPS` (`11–45 ms`) on a single GPU or headset with zero identity drift, though extreme head turns remain constrained (swap out non-commercial face detectors for commercial builds).
- **Route 2 · Cinematic 2D diffusion DiT** (`Wan2.2-S2V` `arXiv:2508.18621`, `InfiniteTalk` `arXiv:2508.14033`): Highest full-body gesture realism, operating offline or at multi-second latency.
- **Route 3 · Real-time streaming diffusion** (`Live Avatar` `arXiv:2512.04677` and both `Avatar Forcing` / `AvatarForcing` lines): Uses sliding-window few-step distillation and dual anchoring; 14B real-time configs typically require multi-GPU clusters.

Streaming diffusion's primary failure mode is **minute-scale identity drift**. Adding independent per-step perturbations $\boldsymbol{\varepsilon}_t \sim \mathcal{N}(\mathbf{0}, \sigma^2\mathbf{I}_D)$ causes open-loop autoregressive deviation $\mathbf{e}_t = \mathbf{x}_t - \mathbf{x}_0$ to grow unboundedly as $\sqrt{t}$. Dual-anchor temporal forcing pulls every step back toward frame 0 with strength $\alpha \in (0, 1)$, bounding steady-state variance forever (`E19-04`):

$$
\begin{aligned}
\text{Open-loop AR:} &\quad \mathbf{e}_t = \mathbf{e}_{t-1} + \boldsymbol{\varepsilon}_t \implies \mathrm{RMSE}_{\mathrm{AR}}(t) = \sigma\sqrt{t}, \\
\text{Dual-Anchor:} &\quad \mathbf{e}_t = (1 - \alpha)\,\mathbf{e}_{t-1} + \boldsymbol{\varepsilon}_t \implies
\mathbb{E}\!\left[\frac{1}{D}\|\mathbf{e}_t\|_2^2\right] = \sigma^2\,\frac{1 - (1 - \alpha)^{2t}}{2\alpha - \alpha^2} \;\xrightarrow{t \to \infty}\; \frac{\sigma^2}{2\alpha - \alpha^2}
\end{aligned}
\tag{37-17}
$$

Here, $\mathbf{e}_t \in \mathbb{R}^D$ denotes latent identity drift, $\sigma$ represents per-step noise standard deviation, and $\alpha$ denotes reference-anchor pull strength. Over `60 s` at `25 FPS` (`1,500` frames) with $\sigma = 0.025$ and $\alpha = 0.18$, open-loop drift climbs to **`0.968`** (measured `1.005`), whereas dual-anchor forcing caps steady-state RMSE at **`0.044`** (measured `0.045`)—a **`22.2×`** reduction. Refresh local anchors during large head turns to avoid ghosting.

![Figure 37-15 (Fig. 164): 60-second open-loop autoregressive avatar drift divergence versus dual-anchor steady-state convergence and latency-expressiveness trade-offs across three paradigms](../figures_en/fig164_ch18_avatar_drift_and_paradigms.png)

*Figure 37-15 (Fig. 164) contrasts 60-second open-loop divergence with dual-anchor stability ($\alpha = 0.15$ cuts drift `20.4×`) on the left, while comparing 3DGS against offline `Hallo3 / Sonic / OmniHuman-1.5` diffusion on the right.*

#### Case-09 Part I: Frame-by-Frame Comparison of Two 1-Second Avatar Pipelines and Four Listening Clips

In **Case-09 Part I**, a system speaks a `1.0 s` reply over `t = 0–1,000 ms` (TTS first packet at `140 ms`). Using $\Delta_{\mathrm{AV}} = t_{\mathrm{vid}} - t_{\mathrm{aud}}$, we compare **Route A: 2D pixel diffusion (`380 ms` chunk render, unbuffered audio)** against **Route B: 3DGS / Blendshape 90 Hz (`11.1 ms/frame`, `28 ms` total render)**:

| Wall Clock | Route A: 2D Diffusion (`380 ms` render, unbuffered) | Route B: 3DGS / Blendshape 90 Hz (`28 ms` render) | Lip-Sync Verdict ($\Delta_{\mathrm{AV}} = t_{\mathrm{vid}} - t_{\mathrm{aud}}$) |
|---:|---|---|---|
| `0 ms` | TTS starts; video waits for first audio block | Same; 90 Hz rasterizer idles hot in memory | Silent baseline PTS origin |
| `140 ms` | First audio chunk plays straight to speaker; 2D denoises | First audio chunk feeds Blendshape solver | Route A speaks while face stays frozen |
| `168 ms` | 2D still denoising (`+28 ms` audio lead and growing) | First 90 Hz lip frame displays (`28 ms` lag) | Route B unbuffered $\Delta_{\mathrm{AV}} = \mathbf{+28\ \mathrm{ms}}$, inside EBU green band |
| `250 ms` | `110 ms` spoken already; lips have not moved | `8` frames rendered (with `28 ms` hold, $\lvert\Delta_{\mathrm{AV}}\rvert \le 5.6\ \mathrm{ms}$) | Route A nears BT.1359 ceiling; Route B stays locked |
| `520 ms` | First 2D block displays at $\Delta_{\mathrm{AV}} = \mathbf{+380\ \mathrm{ms}}$ | Smooth 90 Hz lip motion continues drift-free | Route A shatters **BT.1359 `+45 ms`** (holding audio pushes TTFA to `520 ms`) |
| `1,000 ms` | Speech ends while video trails `380 ms` behind | Frame 90 closes mouth cleanly on final phoneme | Route B achieves `< 190 ms` TTFA with zero desync |

Alongside the two percussion tracks in 19-A, audition real male-voice lip-sync anchor [`ch18_avatar_lipsync_anchor.wav`](../codes/chapters/ch18/audio/ch18_avatar_lipsync_anchor.wav) versus its 3-frame lagged twin [`ch18_avatar_desync_lag120ms.wav`](../codes/chapters/ch18/audio/ch18_avatar_desync_lag120ms.wav) (shared gain `1.1806`; visual beat markers `0.32 / 0.80 / 1.28 / 1.76 / 2.24 s`).

#### 120 ms Raised-Cosine Damping Against Silent Lip-Chewing on Barge-In

During full-duplex barge-in, audio mutes within `< 50 ms` while `4–12` pre-rendered frames sit in the visual queue. Flushing the queue snaps the jaw harshly; draining it leaves `320 ms` of silent mouth movement. Blending motion latents across $K = 3$ frames (`120 ms`) using $u_k = k/(K+1)$ and a $C^1$ **raised-cosine damper** brings endpoints cleanly to zero velocity (`E19-05`):

$$
\mathbf{m}(t_{\mathrm{int}} + k - 1) = \bigl(1 - w(u_k)\bigr)\,\mathbf{m}_{\mathrm{spk}}(t_{\mathrm{int}} + k - 1) + w(u_k)\,\mathbf{m}_{\mathrm{lst}}(t_{\mathrm{int}} + k - 1), \qquad w(u_k) = \frac{1}{2}\bigl(1 - \cos(\pi u_k)\bigr) \tag{37-18}
$$

Here, $t_{\mathrm{int}}$ denotes the barge-in frame, $\mathbf{m}_{\mathrm{spk}}$ and $\mathbf{m}_{\mathrm{lst}}$ represent speaking and listening motion latents, and $w(u_k)$ denotes the raised-cosine weight. For $K = 3$, weights `{0.146, 0.500, 0.854}` close an `0.80` jaw opening smoothly through `0.68 → 0.40 → 0.12`. Experiment `E19-05` compares three policies:

| Barge-In Policy (`25 FPS`, 8-frame backlog) | Silent Lip-Chew Duration | Peak Velocity | Peak Acceleration | Engineering Diagnosis |
|---|---:|---:|---:|---|
| **Hard flush (drop buffered frames)** | **`0 ms`** | `0.57` | `0.57` | Instant jaw snap; visible visual glitch |
| **Drain queue (play all 8 frames)** | `320 ms` | Smooth | Smooth | Mouth keeps chewing silently for one-third of a second |
| **`120 ms` raised-cosine damping ($K=3$)** | **`60 ms` half-decay** | **`0.30`** (`1.91×` lower) | **`0.15`** (`3.74×` lower) | Zero endpoint velocity; natural silent mouth closure |

In listening mode, driving head nods causally from `200 ms` user prosody lifts phrase-boundary cross-correlation from `-0.015` (static loops) to **`0.480`** (use spherical linear interpolation, SLERP, for large head rotations).

<div class="sim-embed-card" data-sim-src="../assets/readme/lab/sim16_av_lipsync_estop.html?embed=1&amp;lang=en" data-sim-title="Sim-16 Real-Kernel Lab: Cross-Rate Resampling Lip-Sync Lock and Embodied Voice E-Stop Clearance">
  <div class="sim-embed-bar">
    <div class="sim-embed-info">
      Micro-Simulator: Sim-16 Real-Kernel Lab — Cross-Rate Lip-Sync Lock and Embodied Voice E-Stop Clearance
      <span class="sim-embed-sub">Tab 1 sweeps ITU/EBU lip-sync lead; Tab 2 contrasts 25→90 Hz resampling and VoiceGuard local E-stop versus action-chunk collision envelopes</span>
    </div>
    <div class="sim-embed-actions">
      <button type="button" class="sim-activate-btn" aria-expanded="false">Expand Interactive Simulator</button>
      <a class="btn-link" href="../assets/readme/lab/sim16_av_lipsync_estop.html?lang=en" target="_blank" rel="noopener">Open Fullscreen</a>
    </div>
  </div>
  <div class="sim-embed-stage"></div>
</div>

> **Interactive Playbook ([Open Sim-16 Fullscreen](../assets/readme/lab/sim16_av_lipsync_estop.html?lang=en) | Pair with [Lab 4](../assets/readme/lab/lab04_duplex_latency_bargein.html?lang=en))**: In Tab 1, trigger `Counterexample A (+75 ms)` and `Counterexample B (unbuffered +250 ms)` to test PTS holding; in Tab 2, trigger `Counterexample C (cloud + 1.0 s action chunk hitting 50.9 cm)` against `4.7 cm` local E-stop clearance.

<a name="sec-37-3-4"></a>

### 37.3.4 [Optional] Audiovisual Perception Fusion Limits: ASD Attribution and the AV-ASR Homophene Ceiling

In noisy multi-person rooms, Softmax-normalized visual lip-motion scores fused with audio VAD probability (`E19-06`) raise active-speaker posterior attribution in a three-person scene ($p_{\mathrm{vad}}=0.92, c=(0.08, 0.78, 0.14), T_{\mathrm{temp}}=0.18$) from `0.307` to **`0.877`**, adding **`1.27 bits`** of information gain. Under extreme noise, however, lip-reading hits a physical **homophene ceiling** on bilabials `/p, b, m/`: at `20%` target WER, vision delivers **`+5.36 dB`** equivalent SNR gain (cutting `-5 dB` WER from `72.0%` to `26.5%`), yet `-15 dB` still stalls at **`35.4%`** (approaching the `36%` visual ambiguity floor). When masks or side profiles occlude lips, fall back to §37.1 array DOA.

![Figure 37-16 (19-SVG-1): Three-person Active Speaker Detection (ASD) lip-motion focusing and bilabial /p,b,m/ viseme collapse comparison](../figures_en/svg/svg_ch19_asd_viseme_fusion.svg)

*Figure 37-16 (19-SVG-1) contrasts lip-motion attribution gain against the physical `/p, b, m/` viseme error floor.*

---

<a name="sec-37-4"></a>

## 37.4 Real-Time Screen Viewing, Three-Tier Voice-to-GUI Gating, and Embodied Hardware E-Stop

In live screen agents and physical robot arms, multi-clock mismatches turn directly into visual token bills, irreversible click hazards, and physical collision margins.

<a name="sec-37-4-1"></a>

### 37.4.1 Adaptive Screen Frame Throttling and Three-Tier Voice-to-GUI Risk Gating

Streaming raw `30 FPS` screen video (`258` tokens/frame) burns `464,400` tokens every minute. Commercial APIs and open models alike (`MiniCPM-o 4.5` `arXiv:2604.27393`, `MoshiVis` `arXiv:2503.15633`; live pricing in the [Ecosystem Pricing Tab](../site_en/ecosystem.html#tab-pricing)) converge on **active/idle dual-rate adaptive sampling with drop-old-keep-latest congestion control**. Given session duration $T$, active fraction $\rho_{\mathrm{act}}$, active/idle rates $f_{\mathrm{act}}, f_{\mathrm{idle}}$, and per-frame tokens $N_{\mathrm{tok}}$, effective frame rate, token savings, and total visual tokens are (`E19-07`):

$$
f_{\mathrm{eff}} = \rho_{\mathrm{act}}\,f_{\mathrm{act}} + (1 - \rho_{\mathrm{act}})\,f_{\mathrm{idle}}, \qquad R_{\mathrm{save}} = 1 - \frac{f_{\mathrm{eff}}}{f_{\mathrm{fix}}}, \qquad N_{\mathrm{vis}} = T\,f_{\mathrm{eff}}\,N_{\mathrm{tok}} \tag{37-19}
$$

Here, $f_{\mathrm{eff}}$ denotes effective frame rate, $R_{\mathrm{save}}$ represents token savings relative to fixed rate $f_{\mathrm{fix}}$, and $N_{\mathrm{vis}}$ denotes total visual token count. Over one hour ($N_{\mathrm{tok}}=258$) under `1.0 / 0.3 FPS` adaptive sampling, idle screens run at `0.300 FPS` (`278,640` tokens, `70.0%` savings), while typical office work ($\rho_{\mathrm{act}}=25\%$) averages **`0.475 FPS`** (`441,180` tokens)—saving **`52.5%`** vs. `1 FPS` and **`90.5%`** vs. `5 FPS`. Always **drop stale frames during congestion** to prevent clicking outdated UI layouts.

For Voice-to-GUI execution, `UITron-Speech` (`arXiv:2506.11127`) maps raw speech and screenshots end to end to eliminate ASR cascade errors. Production orchestrators enforce **DOM / WAI-ARIA tree actions first (`0.2–0.6 s`), falling back to pixel grounding on custom canvases (`1.0–2.5 s`)**, governed by a **three-tier risk gate**:

| Action Risk Tier | Representative Actions | Spoken Feedback and Two-Factor Confirmation | Mid-Execution Voice Barge-In Handling |
|---|---|---|---|
| **Tier 1 · Read-only query** | Scroll page, filter table, open detail panel | Execute asynchronously with brief spoken summary | Abort query immediately; no rollback needed |
| **Tier 2 · Reversible draft edit** | Fill draft form, switch tab, save draft | Narrate key fields live; accept spoken corrections | Cancel pending steps and run reverse compensation |
| **Tier 3 · Irreversible write** | Bank wire, drop database, send external email | Hard block; read amount/recipient aloud + 2FA confirm | Cancel freely before confirmation; never pre-commit |

`E19-08` tests a four-step invoice workflow (DOM `0.45 s` → DOM `0.35 s` → canvas pixel fallback `1.40 s` → irreversible wire `0.40 s`): unauthorized execution halts automatically at `2.20 s`; authorized runs finish in **`2.60 s`** (canvas fallback alone accounts for `53.8%`); interrupting at `1.10 s` aborts steps 3–4 immediately and rolls back `[Step 2, Step 1]` in reverse order.

![Figure 37-17 (Fig. 137): Voice-to-GUI numerical confirmation gate, smart-glasses edge-cloud power budgets, and embodied Audio-VLA sub-50 ms local detection path](../figures_en/fig137_concept_voice_gui_audiovla.png)

*Figure 37-17 (Fig. 137) pairs the Voice-to-GUI confirmation gate and smart-glasses power budget with the `< 50 ms` embodied local E-stop bypass.*

<a name="sec-37-4-2"></a>

### 37.4.2 Action-Chunk E-Stop Blind Spots, Contact Kurtosis 10.4, and Case-09 Part II

To bridge `5–10 Hz` planning and `1,000 Hz` servo loops, mainstream Vision-Language-Action (VLA) models output `0.5–2.0 s` open-loop trajectories called **Action Chunking**. If a worker shouts "Stop!" at `0.2 s`, waiting for the active chunk to finish plus cloud round-trip latency drives the robotic arm straight through the safety clearance line.

When grippers are visually occluded, a microphone also acts as a high-frequency tactile sensor. Motors hum at `60–800 Hz`, whereas snap-fit clicks generate `~1 ms` broadband transients spanning `2–8 kHz`. A `>= 2 kHz` high-pass filter rejects motor hum by **`37.5 dB`** (`E19-09`). Scoring frame anomalies $z[\ell]$ against the first `80` quiet frames' MAD (× `1.4826`) and computing raw fourth-order kurtosis $\kappa_{\mathrm{raw}}$ over active segments ($z \ge 5.5$) separates contact modes sharply: a **snap impact** lasts `10 ms` with kurtosis **`10.4`**, whereas **continuous slip** lasts `445 ms` with kurtosis **`3.71`** (near Gaussian `3.0`; cross-check with contact mics and torque sensors in noisy grinding cells).

Eliminating the action-chunk blind spot requires a **local hardware E-stop bypass wired directly to the servo bus** outside the VLA (`VoiceGuard`, `arXiv:2611.19984` reports `210 ms` median pallet stop). With total reaction time $t_{\mathrm{react}}$, initial end-effector speed $v_0 \ge 0$, and braking deceleration $a_{\mathrm{brake}} > 0$, stopping distance $d_{\mathrm{stop}}$ and maximum safe speed $v_{\max}$ within clearance $d_{\mathrm{clear}}$ are (`E19-10`; teaching kinematics do not replace ISO/TS 15066 physical certification):

$$
\begin{aligned}
t_{\mathrm{react}} &= t_{\mathrm{frame}} + t_{\mathrm{det}} + t_{\mathrm{bus}} + t_{\mathrm{llm}} + t_{\mathrm{chunk}}, \qquad
d_{\mathrm{stop}}(v_0) = \underbrace{v_0\,t_{\mathrm{react}}}_{d_{\mathrm{react}}} + \underbrace{\frac{v_0^2}{2\,a_{\mathrm{brake}}}}_{d_{\mathrm{decel}}}, \\
v_{\max} &= a_{\mathrm{brake}}\!\left(\sqrt{t_{\mathrm{react}}^2 + \frac{2\,d_{\mathrm{clear}}}{a_{\mathrm{brake}}}} - t_{\mathrm{react}}\right)
\end{aligned}
\tag{37-20}
$$

Here, $d_{\mathrm{react}}$ denotes reaction coasting distance and $d_{\mathrm{decel}}$ represents uniform braking distance; under long latency, $v_{\max} \approx d_{\mathrm{clear}}/t_{\mathrm{react}}$ bottlenecks speed directly. In `E19-10` ($v_0 = 0.35\ \mathrm{m/s}$, $a_{\mathrm{brake}} = 2.5\ \mathrm{m/s^2}$, clearance $d_{\mathrm{clear}} = 15.0\ \mathrm{cm}$, fixed braking segment `2.45 cm`), three architectures diverge dramatically:

| E-Stop Architecture (`E19-10` Slow Benchmark) | Total Reaction $t_{\mathrm{react}}$ | Reaction Coast $d_{\mathrm{react}}$ | Total Stop vs. `15 cm` Red Line | Max Safe Speed $v_{\max}$ |
|---|---:|---:|---|---:|
| **Local hardware bypass** | **`65 ms`** | `2.28 cm` | **`4.73 cm`** (`10.3 cm` margin) | **`0.719 m/s`** |
| **Cloud + half action chunk** | `885 ms` | `30.98 cm` | **`33.43 cm`** (breaches by `18.4 cm`) | `0.163 m/s` |
| **Cloud + full action chunk** | **`1,385 ms`** | `48.48 cm` | **`50.93 cm`** (breaches by `35.9 cm`) | **`0.107 m/s`** (`6.7×` slower) |

`SocialVLA` (`arXiv:2610.02360`) acts even before a spoken stop finishes by summing net log-likelihood ratios across gasp ($g$), recoil ($v$), and spoken stop ($s$) channels (`E19-11`):

$$
\mathrm{LLR}_{\mathrm{fused}}(t) = \sum_{c \in \{g, v, s\}} \left(\ln\frac{p_c(t)}{1 - p_c(t)} - \ln\frac{\pi_0}{1 - \pi_0}\right) \ge \theta_{\mathrm{hold}} \tag{37-21}
$$

Here, $p_g, p_v, p_s$ denote per-channel probabilities, $\pi_0 = 0.05$ represents the prior (log-odds `-2.94`), and $\theta_{\mathrm{hold}} = 3.5\ \mathrm{nat}$ denotes the hold threshold. Experiment `E19-11` (`25 FPS`) traces frame-by-frame fusion:

| Frame and Timestamp | Channel Probabilities $(p_g, p_v, p_s)$ | Net Evidence $(\mathrm{LLR}_g, \mathrm{LLR}_v, \mathrm{LLR}_s)$ | Fused Score vs. `3.5` Gate |
|---|---|---|---|
| Frame 5 (`200 ms`) | `(0.42, 0.05, 0.05)` | `(2.62, 0.00, 0.00)` | `2.62 < 3.5` (hold off) |
| **Frame 6 (`240 ms`)** | `(0.68, 0.35, 0.05)` | `(3.70, 2.33, 0.00)` | **`6.02 >= 3.5`** (multimodal early E-stop) |
| Frame 14 (`560 ms`) | `(0.05, 0.05, 0.88)` | `(0.00, 0.00, 4.94)` | **`4.94 >= 3.5`** (speech-only trigger) |

Combining gasp and recoil triggers E-stop at `240 ms`—reclaiming **`320 ms`** ahead of speech-only detection (`560 ms`) and saving **`11.2 cm`** of travel at `0.35 m/s`.

![Figure 37-18 (19-SVG-2): Cross-rate 25 to 90 Hz resampling and embodied voice E-stop braking clearance trajectories](../figures_en/svg/svg_ch19_av_sync_estop.svg)

![Figure 37-19 (Fig. 79): Embodied Audio-VLA >2 kHz contact micro-transient detection (kurtosis κ=10.37) and 65 ms local braking kinematic envelope](../figures_en/fig79_ch17_audiovla_multiclock_control.png)

*Figure 37-18 (19-SVG-2) and Figure 37-19 (Fig. 79) confirm `> 2 kHz` impact kurtosis `10.37`, `65 ms / 4.73 cm` local braking vs. `50.93 cm` chunk-blocked overshoot, and the `320 ms` multimodal head start.*

> **Listening Check 19-B `[Audio Pack v2 Workshop E-Stop]`: Urgent Stop Command Under Heavy Industrial Bearing Noise (lower your volume first)**
>
> This `2.60 s / 16 kHz` clip mixes an offline synthesized urgent stop command (`controlled_tts_demo`) with real CWRU `135.mat` outer-race bearing-fault noise at `+3.0 dB` active SNR (export gain `1.058`, RMS `-18.3 dBFS`):
>
> | Audition Clip (Audio Pack v2) | Onset and Active SNR | Listening Cues and Scope Boundary |
> |---|---|---|
> | [`estop_urgent_zh.wav`](../assets/audio/v2/scenes/estop_urgent_zh.wav) | `0.45 s` onset, `+3.0 dB` SNR (CWRU fault bearing background) | Experience metallic impulse masking on urgent stop speech (demonstration only; does not certify physical stopping time) |

#### Case-09 Part II: 1,500 ms Robotic-Arm E-Stop Timeline and Three Listening Clips

Pushing **Case-09** to high-speed transit: a robotic arm approaches an operator at $v_0 = \mathbf{1.0\ \mathrm{m/s}}$ with braking $a_{\mathrm{brake}} = \mathbf{2.0\ \mathrm{m/s^2}}$ and **`40.0 cm`** clearance, giving a fixed mechanical deceleration distance $d_{\mathrm{decel}} = 1.0^2/4.0 = \mathbf{25.0\ \mathrm{cm}}$ (`500 ms`). Comparing Option A (local bypass `35 ms`) against Option B (cloud + action chunk `730 ms`) reinforces the `E19-10` slow benchmark (`65 ms / 4.73 cm` vs. `50.93 cm`):

| Time Window | Option A: Local Hardware Bypass (`35 ms` trigger) | Option B: Cloud LLM + Action Chunk (`730 ms` trigger) | Clearance Verdict (`40.0 cm` Red Line) |
|---|---|---|---|
| `0 ms` | Worker shouts "Stop!" at `1.0 m/s` arm speed | Same; audio chunk begins uploading to cloud | `40.0 cm` from operator |
| `0 → 35 ms` | Local trigger + hard bus interrupt fires; `3.5 cm` coast | Audio still uploading; `3.5 cm` coast | Option A enters full braking (`36.5 cm` left) |
| `35 → 400 ms` | Smooth braking reaches `26.7 cm` cumulative travel | Cloud + chunk still open; arm crosses **`40.0 cm`** at `1.0 m/s` | **Option B breaches red line at `400 ms`** |
| `400 → 535 ms` | Braking finishes (`25.0 cm`); arm stops at **`28.5 cm`** | Unchecked forward travel hits `53.5 cm` | **Option A preserves `11.5 cm` margin** |
| `535 → 730 ms` | Mechanical brake locked awaiting manual reset | Late command arrives at `730 ms` (`73.0 cm` coasted already) | Option B overshoots `33.0 cm` before braking starts |
| `730 → 1,500 ms` | Locked stationary and safe | Finally stops at `1,230 ms` and **`98.0 cm`** (`58.0 cm` breach) | Never chain safety stops behind cloud or chunks |

Pair `estop_urgent_zh.wav` with two extra workshop clips: [`ch18_robot_contact_slip_impact.wav`](../codes/chapters/ch18/audio/ch18_robot_contact_slip_impact.wav) (gain `1.3056`; hear the `0.80 s` snap impact vs. `1.55–2.00 s` slip with `85.0 dB` high-pass hum rejection) and [`ch18_voiceguard_estop_workshop.wav`](../codes/chapters/ch18/audio/ch18_voiceguard_estop_workshop.wav) (`1.20–1.56 s`, `+3.0 dB` SNR).

<a name="sec-37-4-3"></a>

### 37.4.3 Smart-Glasses Edge-Cloud Gating Budget and Unified Three-Line Acceptance Gates

Smart glasses (`770 mWh` battery) face a strict skin-temperature limit (`41–43°C`, capping sustained power at `<= 800 mW`). Always-on streaming burns **`1,655 mW`** and dies in **`27.9 min`**. Placing low-power on-device wake and frame-change gating upfront cuts cloud duty cycle to **`8%`**, dropping mean power to **`321 mW`** and extending runtime **`5.16×`** to **`143.9 min`** (Figure 37-17a, `E19-12`). Wearable and embodied integration must clear three unified acceptance gates: avatar lip-sync within `-60 to +40 ms` (never `LSE-C` alone); high-risk GUI writes blocked behind spoken two-factor confirmation with reverse rollback; and embodied E-stop physically bypassed around cloud links and action chunks with measured stopping margin.

---

<a name="sec-37-5"></a>

## 37.5 Cross-Domain Selection Failure Matrix and Chapter Exercises

<a name="sec-37-5-1"></a>

### 37.5.1 Hard-Constraint Selection and Failure-Boundary Matrix Across Six Scenarios

| Scenario and Hardware Constraint | Hard Budget / Red Line | Recommended Interface Stack | One-Sentence Falsifiable Failure Boundary |
|---|---|---|---|
| **1. Open-fit hearing aid / earbuds**<br>2–4 binaural mics, vented canal | `2.0 ms` (`≤ 5 ms`) | Asymmetric STFT + shared binaural mask (slow semantics on sidecar) | `12 ms` carves `44` tin-can notches; split masks add `5.24 dB` ILD error |
| **2. Far-field room / FOA**<br>4–8 clock-locked mics | `10–30 ms` front-end | Coherent PCM AEC $\to$ WPE $\to$ MVDR / Spatial AuT | Per-channel coding at `60°` loses `14.7 dB`; `90°` creates `59.5%` pseudo-diffuseness |
| **3. Ultralight single-mic glasses**<br>1 mic + `770 mWh` cell | `>= 16 kHz`, `<= 800 mW` | `SING` asymmetric cavity + `8%` edge wake gate (`143.9 min`) | `8 kHz` narrowband erases notches; always-on `1,655 mW` drains in `27.9 min` |
| **4. Speakerphone and corpus cleaning**<br>1–2 mics or cloud GPUs | `<= 32 ms` / high throughput | AEC + `MeanFlowSE`/`LLaSE-G1` + OA / `Miipher-2` | Aggressive SE worsens WER via OPD; `SELM` hallucinates `48.2%` at `-5 dB`; use TSE/PSE for crosstalk |
| **5. Real-time audio-driven avatar**<br>`24 kHz` + `25–90 FPS` | EBU `[-60, +40] ms` | 3DGS 90 Hz or dual-anchor streaming diffusion + PTS hold + `120 ms` damper | Unbuffered audio breaks `+45 ms`; open-loop melts in 60 s; `LSE-C` alone hides `-120 ms` lag |
| **6. Screen GUI and robotic arm**<br>`0.3–1 FPS` / `1 kHz` servo | 3-tier gate / `< 50 ms` | `1.0/0.3 FPS` drop-old-keep-latest + DOM-first + local E-stop bypass | Cloud + full chunk coasts to `50.93 cm` (`98.0 cm` fast), breaching safety clearance |

<a name="sec-37-5-2"></a>

### 37.5.2 Core Chapter Exercises (E37-01 to E37-11, 11 Problems)

> Complete derivations and verification scripts for all **11 zero-GPU problems** live in the companion workbook (compatible with `omni_lab.py check ch18` / `check ch19`, legacy workbooks [`ex18`](../exercises_en/ex18_spatial-array-enhancement-bridge.md) / [`ex19`](../exercises_en/ex19_embodied-av-avatars-gui-agents.md), and capstone [`CAP-19`](../exercises_en/ex19_embodied-av-avatars-gui-agents.md#cap-19)). Run `omni_lab.py toy 11` / `toy 12` and `codes/kernels/g40_gcc_phat_mvdr_foa.py` for hands-on checks.

<a id="q-e37-01"></a>

1. **`E37-01` (`G40` GCC-PHAT sign and $k_{\mathrm{lag}}$)**: For $x_2[n] = x_1[n - 2]$, compare correlation peaks under $X_2 X_1^*$ versus $X_1 X_2^*$ in Equation `(37-2)`. Run `g40_gcc_phat_mvdr_foa.py` to confirm `gcc_phat_k_lag = +2` and explain why bare flow time $\tau$ must not be reused here.

<a id="q-e37-02"></a>

2. **`E37-02` (Two-mic half-wavelength MVDR and phase destruction law)**: Derive $\mathbf{w}_{\mathrm{MVDR}} = [0.5, 0.5]^\top$ from Equation `(37-3)` for $\mathbf{a}_s = [1, 1]^\top$ and $\mathbf{a}_i = [1, -1]^\top$, checking distortionless response and null depth. Then compute coherence retention and leakage at $\sigma_\phi = 60^\circ$ via Equation `(37-1)` to justify the array-before-codec law.

<a id="q-e37-03"></a>

3. **`E37-03` (AmbiX FOA `SO(3)` conservation and intensity equivariance)**: Starting from Equation `(37-4)`, prove omnidirectional pressure invariance, per-frame energy conservation, and active intensity equivariance $\mathbf{I}'_{\mathrm{xyz}} = \mathbf{R}\mathbf{I}_{\mathrm{xyz}}$ for any $\mathbf{R}\in\mathrm{SO}(3)$, verifying `< 10^{-12}` error in `G40`.

<a id="q-e37-04"></a>

4. **`E37-04` (OPD decomposition and observation adding OA)**: Recompute SDR, $\mathrm{SAR}_{\mathrm{tgt}}$, and `AB-SDR` for the 3D example in §37.2.1 at $\alpha = 1.0$ and `0.5` using Equations `(37-5)`–`(37-6)`. Explain why OA breaks down under competing speech and when to switch to TSE or PSE.

<a id="q-e37-05"></a>

5. **`E37-05` (Low-SNR phoneme hallucination, URGENT, and four-layer licensing)**: Compare discriminative SE, `SELM` (`48.2%`), and `LLaSE-G1` (`15.1%`) at `-5 dB`, explain the `-0.49` negative correlation between SI-SDR and MOS, and identify which weight layer requires license clearance before shipping `LLaSE-G1` commercially.

<a id="q-e37-06"></a>

6. **`E37-06` (Cone of confusion, FOA pseudo-diffuseness, and `SING` bandwidth)**: Compute $\tau_{\mathrm{ITD}}$ at $+45^\circ$ and $+135^\circ$ via Equation `(37-7)`. Prove $\psi_{\mathrm{art}} = 1 - 4/\pi^2 \approx 0.595$ at $\sigma_\phi = 90^\circ$ via Equation `(37-9)`, and explain via Equation `(37-10)` why `8 kHz` Bluetooth breaks `SING`.

<a id="q-e37-07"></a>

7. **`E37-07` (Hearing-aid `≤ 5 ms` wall and shared binaural masks)**: Use Equation `(37-11)` to count `[300, 4000] Hz` comb notches at `2 ms` vs. `12 ms` and run `toy11_spatial_comb_se.py --verify`. Compare ILD distortion of shared `(0.6, 0.6)` versus split `(0.9, 0.3)` masks using Equation `(37-12)`.

<a id="q-e37-08"></a>

8. **`E37-08` (Crystal drift, resampling, and shared-PTS locking)**: Using Equations `(37-13)`–`(37-14)`, compute one-hour drift at `+100 ppm`, evaluate ZOH/FOH/linear outputs for `[0.2, 0.8, 0.2]` at `60 ms`, and verify `E19-01` optimal hold `250.0 ms` and total TTFA `405.0 ms`.

<a id="q-e37-09"></a>

9. **`E37-09` (SyncNet blind spot, dual-anchor drift, and raised-cosine damping)**: Recompute `-120.5 ms` via Equation `(37-16)` and explain why high `LSE-C` misses constant lag. Contrast 60 s open-loop vs. $\alpha = 0.18$ steady-state drift via Equation `(37-17)`, and compute all three $K = 3$ damped jaw frames via Equation `(37-18)`.

<a id="q-e37-10"></a>

10. **`E37-10` (Adaptive screen throttling and three-tier Voice-to-GUI gating)**: Apply Equation `(37-19)` to find 1-hour $f_{\mathrm{eff}}$, visual tokens, and savings under `1.0 / 0.3 FPS` at `25%` activity. Design a three-tier confirmation and reverse-rollback state machine for the four-step invoice workflow.

<a id="q-e37-11"></a>

11. **`E37-11` (`Case-09` robotic E-stop and smart-glasses thermal budget)**: Recompute `E19-10` (`65 ms / 4.73 cm` vs. `50.93 cm`) and `Case-09` high-speed braking (`35 ms / 28.5 cm` vs. `730 ms` breaching at `400 ms`) via Equation `(37-20)`. Combine Equation `(37-21)` and the `770 mWh` glasses budget to state the on-device gating principle.

---

## Further Reading and Primary References

1. **Sister Book, SE-ASR Bridging, and Low-Latency Hearing Aids**: *Microphone Array Signal Processing* (Chapters 4–9, 14, 15, and 18); Iwamoto et al. (2022), *OPD* (`arXiv:2201.06685`); Ochiai et al. (2024), *AB-SDR* (`arXiv:2404.14860`); Wu and Braun (2024), *Ultra-Low Latency SE* (`arXiv:2409.10358`); Semantic Hearing (`arXiv:2311.00320`).
2. **Generative Speech Enhancement, Single-Step Flow Matching, and Spatial Audio LLMs**: SELM (`arXiv:2312.09747`); LLaSE-G1 (`arXiv:2503.00493`); Miipher-2 (`arXiv:2505.04457`); MeanFlowSE (`arXiv:2509.23299`); URGENT Challenges (`arXiv:2506.01611`, `arXiv:2601.13531`); Spatial-AST (`arXiv:2402.01591`); ELSA (`arXiv:2409.11369`); SING (`arXiv:2504.08907`); DCASE 2025 Stereo SELD (`arXiv:2507.12042`); MiDashengLM-Spatial (`arXiv:2610.11156`).
3. **Audiovisual Sync, Real-Time Avatars, Screen GUI Agents, and Embodied Safety E-Stop**: ITU-R Recommendation BT.1359-1 (1998); EBU Recommendation R37 (2007); Wav2Lip (`arXiv:2008.10010`); LivePortrait (`arXiv:2407.03168`); Ditto (`arXiv:2411.19509`); TaoAvatar (`arXiv:2503.17032`); InfiniteTalk (`arXiv:2508.14033`); Wan2.2-S2V (`arXiv:2508.18621`); Live Avatar (`arXiv:2512.04677`); Avatar Forcing (`arXiv:2601.00664`); AvatarForcing (`arXiv:2603.14331`); MoshiVis (`arXiv:2503.15633`); UITron-Speech (`arXiv:2506.11127`); MiniCPM-o 4.5 (`arXiv:2604.27393`); SocialVLA (`arXiv:2610.02360`); VoiceGuard (`arXiv:2611.19984`).
