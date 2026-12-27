# Chapter 18: Extension II — Spatial Audio, Mic-Array Bridge & Generative SE

🌐 [简体中文](../chapters/18_spatial-array-enhancement-bridge.md) ｜ **English**

> **Volume II Positioning & Reading Guide**: This chapter belongs to **Volume II: Advanced Frontier Topics**, an independent elective module that does not block sequential reading of Volume I. Estimated deep-reading time is **40–55 minutes** (sources verified as of `2026-12-25`).
>
> - **Division of Scope with Sister Textbook & Volume I**: Low-level array geometry, closed-form beamformer derivations, and hearing-aid multichannel Wiener filtering live in our sister textbook *Microphone Array Signal Processing* (Chapters 4–9, 14, 15, and 18). Rather than repeating those derivations, this chapter focuses on the **physical interface contract**, **phase-destruction law**, **generative SE hallucination cliff**, and **spatial audio LLM interfaces**; multi-speaker target speaker extraction (TSE) and voiceprint-guided personalized speech enhancement (PSE) connect directly to Volume I [Chapter 4](04_asr-translation-speaker.md). Model release rosters and four-tier license terms live in the [Ecosystem & Compliance Atlas](../site_en/ecosystem.html#tab-repos) and [HB-06 §2.3](../codes/chapters/ch00/research_en/06_benchmarks_errata_and_licenses.md#sec-2-3).
> - **Code, Micro-Toy & Interactive Lab**: Pure-NumPy kernels and listening clips keep the legacy prefix `ch15` (entry [`chapter15_experiments.py`](../codes/chapters/ch15/chapter15_experiments.py), audio [`generate_ch15_audio.py`](../codes/chapters/ch15/examples/generate_ch15_audio.py)). Chapter exercises and the unified CLI use `E18-01`–`E18-14`. Run `.venv/bin/python scripts/omni_lab.py toy 11` to hear over-denoising holes versus `2 ms` comb filtering, and explore [Lab 6B (FOA Azimuth Compass & Mono Collapse)](../assets/readme/lab/lab06_quantization_vram_spatial.html?lang=en).

Engineers deploying voice assistants in conference rooms or noisy streets routinely hit two counterintuitive failures. First, placing a single-mic neural denoiser in front of ASR boosts PESQ and SI-SDR dramatically, yet downstream WER gets *worse* than feeding the raw noisy recording. Second, downmixing four-channel spatial audio to mono before an omni-modal LLM makes it impossible for even a massive model to tell whether a speaker stands left or right. This chapter bridges physical acoustics to foundation models along one clean spine: **the Array-First, Codec-Second contract $\to$ SE–ASR mismatch and generative SE hallucination boundaries $\to$ spatial LLM interfaces and wearable latency walls**.

### Unified Spatial Coordinates & Core Symbol Reference

This chapter and `Lab 6B` adopt a single right-handed coordinate frame: straight ahead $+x$ is azimuth $\phi = 0^\circ$ (**left positive, right negative**: $+90^\circ$ due left, $-90^\circ$ due right), horizontal elevation is $\theta_{\mathrm{el}} = 0^\circ$ (**up positive, down negative**), and the 3-D unit arrival vector is $\mathbf{u}(\phi, \theta_{\mathrm{el}}) = [\cos\theta_{\mathrm{el}}\cos\phi,\, \cos\theta_{\mathrm{el}}\sin\phi,\, \sin\theta_{\mathrm{el}}]^\top$.

| Symbol | Meaning & Engineering Intuition | First Seen |
|---|---|---|
| $\mathbf{w}_{\mathrm{MVDR}},\ \sigma_\phi$ | Minimum-variance distortionless linear beamformer weights and per-channel codec phase-jitter half-width (rad) | §18.1.2 |
| $\mathbf{e}_{\mathrm{art}},\ \alpha,\ \omega$ | Orthogonal processing artifact component, enhanced-speech mix weight, and raw observation mix ($\omega = 1 - \alpha$) | §18.1.3 |
| $\mathrm{AB\text{-}SDR},\ \lambda_{\mathrm{art}}$ | Artifact-boosted SDR and power penalty multiplier on orthogonal artifacts (curing high-SDR / bad-WER mismatch) | §18.1.3 |
| $\tau_{\mathrm{ITD}},\ \alpha_{\mathrm{lat}}$ | Interaural time difference and lateral angle $\arcsin(\sin\phi)$ (source of the front-back cone of confusion) | §18.3.1 |
| $W_{\mathrm{FOA}},\ \mathbf{v},\ \mathbf{I}_a,\ \psi$ | AmbiX omnidirectional pressure, dipole velocity vector, active intensity vector, and sound-field diffuseness | §18.3.1 |
| $\tau_p,\ \Delta f_{\mathrm{comb}},\ M_{\mathrm{shared}}$ | Hearing-aid group delay, comb-filter notch spacing ($1/\tau_p$), and shared binaural real-valued mask | §18.4.2 |

---

<a name="sec-18-1"></a>

## 18.1 Physical Array Front-End to Omni-Modal Model Interface Contract

Linear physical front-ends and neural foundation models are not rivals; they solve complementary halves of the problem. **Linear physics exploits microsecond inter-microphone phase geometry for causal separation, while neural models contribute semantic and acoustic manifold priors.** Once inter-channel phase is scrambled or downmixed at the entrance, no amount of downstream model scale can recover it.

![Figure 18-ARCH-1: Four-mic physical array front-end, Spatial AuT phase-preserving dual-stream injection, and open-fit hearing-aid low-latency bypass](../figures_en/svg/svg_arch_ch18_spatial_array_aut_hearing_aid.svg)

**Figure 18-ARCH-1** maps the end-to-end contract branching from a coherent multi-microphone array to both a spatial foundation model and a low-latency hearing aid. On the left, the physical front-end runs multichannel AEC, WPE dereverberation, MVDR null steering, and Observation Adding (OA) strictly inside a clock-synchronized coherent PCM budget of `10–30 ms`, avoiding the independent-codec red line (`60°` jitter drops SINR by `14.7 dB`; `90°` jitter fabricates `59.5%` pseudo-diffuseness). On the right, workloads split cleanly by latency wall: the upper branch injects phase-preserving `[Mel, Ix, Iy, Iz]` cues across frozen LLM layers via a Spatial AuT adapter, while the lower branch preserves a `<= 2 ms` asymmetric-STFT direct ear-canal path and offloads scene understanding to an asynchronous side-chain. Whenever spatial nulling or open-fit acoustics matter, every `20–80 ms` neural codec must sit downstream of the physical front-end or on the asynchronous control branch.

<a name="sec-18-1-1"></a>

### 18.1.1 Three-Stage Front-End Interface Map (Bridging Sister Textbook to Omni-Modal LMs)

When feeding full-duplex Voice Agents (Chapters 9–10) and omni-modal LLMs, the nine classic signal-processing blocks from *Microphone Array Signal Processing* organize into three causal interface gates:

| Physical Stage & Sister-Book Reference | Core Task & Representative Algorithms | Interface Value to Omni-Modal LMs & Voice Agents |
|---|---|---|
| **Stage 1 · Known Echo & Reverb Removal**<br>Sister Book Ch. 6 AEC · Ch. 7 WPE | Acoustic echo cancellation (AEC via speaker reference) and linear dereverberation (WPE) | Prerequisite for full duplex: stops self-barge-in from loudspeaker bleed and preserves crisp plosives |
| **Stage 2 · Geometric Steering & Separation**<br>Sister Book Ch. 4–5 DOA/BF · Ch. 8–9 Sep | Direction finding (GCC/SRP-PHAT), distortionless beamforming (DSB/MVDR), and spatial separation | Suppresses off-axis interferers via phase without punching spectral holes; exports 3-D directional cues |
| **Stage 3 · Clock Sync & Edge Ingress**<br>Sister Book Ch. 10–11, 14–15 | Sampling-rate offset (SRO) compensation, first-order Ambisonics (FOA), and low-latency micro-arrays | Keeps front-end latency inside `10–30 ms`, protecting the end-to-end conversational turn budget |

<a name="sec-18-1-2"></a>

### 18.1.2 The "Array-First, Codec-Second" Phase-Destruction Law

Edge teams sometimes try to save uplink bandwidth by compressing each microphone channel independently with Mimi or EnCodec, then decoding in the cloud for beamforming. Plane-wave steering vectors, uniform linear array delay tables, and Wirtinger-calculus MVDR derivations live in *Microphone Array Signal Processing* (Chapters 4–5). Here we focus directly on the physical prohibition governing neural-codec ingress: **independent per-channel coding destroys spatial nulls**.

In coherent PCM (`E18-01`: $M_{\mathrm{mic}} = 4$ uniform linear array, `4 cm` spacing, `2 kHz`, target at $0^\circ$, equal-power interferer at $+45^\circ$), linear MVDR carves a **`-57.3 dB`** null at $+45^\circ$ and lifts SINR from `-0.04 dB` to **`25.1 dB`** while holding target gain at `1.0`.

A quick 4-mic ULA hand calculation exposes the wave physics behind that null. At sound speed $c = 343\ \mathrm{m/s}$, a `2 kHz` tone has wavelength $\lambda = c / f = 343 / 2000 \approx \mathbf{17.15\ \mathrm{cm}}$ (about `17 cm`) across adjacent spacing $d = 4\ \mathrm{cm}$. A target wave arriving straight ahead at $0^\circ$ hits all four capsules simultaneously with zero path or phase lag, summing coherently to **`4×`** single-mic amplitude (`+6.0 dB` gain over independent sensor noise).

For a side interferer at $+45^\circ$, each microphone sees an extra acoustic path $\Delta L = d\sin 45^\circ \approx 4 \times 0.707 = \mathbf{2.8\ \mathrm{cm}}$, creating a per-step phase lag of $360^\circ \times (2.8 / 17) \approx \mathbf{59.3^\circ}$. MVDR complex weights hold the $0^\circ$ target sum at unity while rotating and scaling the four interferer phasors so they close head-to-tail at the origin, carving the `-57.3 dB` null. Audition the enhancement distortions and `±45°` spatial cues in [`ch15_01_noisy_reverb_input.wav`](../codes/chapters/ch15/audio/ch15_01_noisy_reverb_input.wav) through [`ch15_06_binaural_right_45deg_foa.wav`](../codes/chapters/ch15/audio/ch15_06_binaural_right_45deg_foa.wav) below.

Now suppose independent neural codecs introduce uniform random phase jitter $\Delta\phi_m \sim \mathcal{U}[-\sigma_\phi, +\sigma_\phi]$ on each mic, perturbing the interferer steering vector to $\tilde{\mathbf{a}}_i = \mathbf{a}_i \odot e^{\mathrm{j}\Delta\boldsymbol{\phi}}$. Writing the radian sinc factor $\operatorname{sinc}_{\mathrm{rad}}(\sigma_\phi) = \sin(\sigma_\phi)/\sigma_\phi$, taking expectations yields the **independent-codec phase-destruction law** (`E18-02`):

$$
\mathbb{E}\!\left[\bigl|\mathbf{w}_{\mathrm{MVDR}}^H \tilde{\mathbf{a}}_i\bigr|^2\right] = \left|\mathbf{w}_{\mathrm{MVDR}}^H \mathbf{a}_i\right|^2 \operatorname{sinc}_{\mathrm{rad}}^2(\sigma_\phi) + \bigl(1 - \operatorname{sinc}_{\mathrm{rad}}^2(\sigma_\phi)\bigr)\,\|\mathbf{w}_{\mathrm{MVDR}}\|_2^2 \tag{18-3}
$$

Here, $\mathbf{a}_i$ and $\tilde{\mathbf{a}}_i$ are the clean and phase-jittered interferer steering vectors, $\sigma_\phi \in [0, \pi]$ is the phase-jitter half-width (in radians), $\operatorname{sinc}_{\mathrm{rad}}(\sigma_\phi) = \sin(\sigma_\phi)/\sigma_\phi$ is the coherence retention factor, and $\|\mathbf{w}_{\mathrm{MVDR}}\|_2^2$ is the beamformer white-noise gain.

Equation `(18-3)` explains why spatial cancellation collapses so abruptly: a fraction $1 - \operatorname{sinc}_{\mathrm{rad}}^2(\sigma_\phi)$ of the previously canceled coherent interferer scatters into incoherent noise and leaks straight through the white-noise gain. At typical neural vocoder jitter $\sigma_\phi = 60^\circ = \pi/3\ \mathrm{rad}$, $\operatorname{sinc}_{\mathrm{rad}}(\pi/3) = \frac{3\sqrt{3}}{2\pi} \approx 0.827$, retaining only `68.4%` coherence and leaking **`31.6%`** of interferer power outside the null. Sanity checks hold at both limits: $\sigma_\phi \to 0$ restores the `-57.3 dB` null, whereas $\sigma_\phi \to \pi$ wipes out spatial nulling entirely.

Sweeping five jitter levels across `300` Monte Carlo trials (`E18-02`) reports per-trial dB means below. Note that log concavity creates a `2.3 dB` Jensen gap at `60°` between taking dB of mean power (`-10.1 dB`) and averaging per-trial dB (`-12.4 dB`), so always keep aggregation consistent when benchmarking:

| Per-Channel Phase Jitter $\sigma_\phi$ | Target Gain Retained | Interferer Null Leakage (dB) | Mean Output SINR (dB) | Loss vs. Coherent PCM (dB) |
|---:|---:|---:|---:|---:|
| **`0°` (Array-First, Codec-Second)** | **`1.000`** | **`-57.3`** | **`25.1`** | `0.0` |
| `15°` (mild jitter) | `0.992` | `-23.5` | `20.6` | `-4.5` |
| `30°` (moderate codec error) | `0.964` | `-18.7` | `16.8` | `-8.2` |
| `60°` (typical neural vocoder) | `0.860` | `-12.4` | `10.4` | **`-14.7`** |
| `90°` (low-bitrate independent RVQ) | `0.720` | `-9.7` | `5.8` | **`-19.3`** |

Even `15°` of jitter lifts the `-57.3 dB` null by `33.7 dB`; `60°` slashes SINR by **`14.7 dB`** while canceling nearly `14%` of target speech itself. Multi-mic systems must therefore enforce the **Array-First, Codec-Second contract**: **clock-synchronized coherent multi-mic PCM $\to$ AEC $\to$ WPE $\to$ linear MVDR $\to$ neural audio codec / omni-modal LLM**.

Three practical deployment constraints follow directly. First, all microphones must share a single master clock oscillator (TDM or I2S synchronous capture) rather than independent USB soundcards drifting by tens of ppm. Second, the front-end handoff must stamp sample rate and frame alignment explicitly so downstream VAD or streaming chunkers never clip leading syllables. Third, in full-duplex voice agents (Chapter 9), tap the AEC reference ahead of speaker distortion—or from a hardware loopback—so nonlinear loudspeaker saturation does not break linear cancellation.

![Figure 18-SVG-1: Unified right-handed spatial coordinates, FOA spherical-harmonic polarity, and MVDR null steering at +45 degrees](../figures_en/svg/svg_ch18_foa_beamforming.svg)

![Figure 130: End-to-end bridge from physical microphone-array front-ends (AEC, WPE, MVDR) through observation adding or generative SE into neural audio codecs and omni-modal LLMs](../figures_en/fig130_concept_array_to_omni_bridge.png)

**Figure 18-SVG-1** and **Figure 130** lay out this interface visually. Figure 18-SVG-1 aligns our right-handed coordinate axes, four-channel FOA polar patterns, and the `+45°` MVDR null (clipped at `-35 dB` for radial readability). Figure 130 shows how `(4, 160000)` coherent PCM collapses to single-channel `(1, 160000)` in the physical front-end before observation adding, generative SE, or `12.5 Hz` neural coding—while allowing speaker embeddings and semantic priors to guide front-end extraction.

> **Failure Boundary**: If microphones run on uncompensated independent crystals (`> 50 ppm` SRO) or exceed half-wavelength spacing ($d > \lambda/2$, creating spatial grating lobes), cross-mic coherence breaks down within hundreds of milliseconds even without a codec; run online SRO resampling first.

<a name="sec-18-1-3"></a>

### 18.1.3 The SE–ASR Mismatch Paradox, Iwamoto OPD & Observation Adding (OA)

On a single-mic phone or headset without a linear array, wiring an aggressive nonlinear denoiser directly ahead of Whisper or a speech LLM triggers the **SE–ASR mismatch paradox**: standard SDR and listening cleanliness soar, yet ASR WER rises above raw noisy audio. Iwamoto et al. (`arXiv:2201.06685`) exposed the geometry using **Orthogonal Projection Decomposition (OPD)**. The raw noisy mixture $\mathbf{y} = \mathbf{s} + \mathbf{n}$ lies strictly inside the 2-D physical plane spanned by clean speech $\mathbf{s}$ and natural noise $\mathbf{n}$ (column space of $\mathbf{A} = [\mathbf{s}, \mathbf{n}]$), which multi-condition ASR has already seen in pretraining. Aggressive nonlinear masking carves "watery" musical noise and consonant cutouts that poke orthogonally out of that plane—unseen artifacts that confuse the recognizer.

Using orthogonal projectors $\mathbf{P}_s = \mathbf{s}\mathbf{s}^\top / \|\mathbf{s}\|_2^2$ and $\mathbf{P}_{sn} = \mathbf{A}(\mathbf{A}^\top\mathbf{A})^{-1}\mathbf{A}^\top$, any enhanced waveform $\hat{\mathbf{s}}$ splits into three mutually orthogonal parts (`E18-03`):

$$
\begin{aligned}
\mathbf{s}_{\mathrm{target}} &= \mathbf{P}_s \hat{\mathbf{s}} = \gamma_s \mathbf{s}, \qquad \gamma_s = \frac{\mathbf{s}^\top \hat{\mathbf{s}}}{\|\mathbf{s}\|_2^2}, \\
\mathbf{e}_{\mathrm{noise}} &= (\mathbf{P}_{sn} - \mathbf{P}_s)\,\hat{\mathbf{s}}, \\
\mathbf{e}_{\mathrm{art}} &= (\mathbf{I}_N - \mathbf{P}_{sn})\,\hat{\mathbf{s}}.
\end{aligned} \tag{18-4}
$$

In Eq. `(18-4)`, $\mathbf{P}_s$ and $\mathbf{P}_{sn}$ project onto the speech axis and the speech-plus-noise plane, $\gamma_s$ is target gain, and $\mathbf{s}_{\mathrm{target}}, \mathbf{e}_{\mathrm{noise}}, \mathbf{e}_{\mathrm{art}}$ denote target speech, in-plane residual noise, and orthogonal processing artifacts. Because all pairwise inner products vanish, finite-length non-orthogonal signals still obey exact Pythagorean energy conservation:

$$
\|\hat{\mathbf{s}}\|_2^2 = \|\mathbf{s}_{\mathrm{target}}\|_2^2 + \|\mathbf{e}_{\mathrm{noise}}\|_2^2 + \|\mathbf{e}_{\mathrm{art}}\|_2^2. \tag{18-5}
$$

The three right-hand terms represent target power $P_t$, residual noise power $P_n$, and orthogonal artifact power $P_a$. From these we define residual SNR ($\mathrm{SNR}_{\mathrm{res}}$), target signal-to-artifact ratio ($\mathrm{SAR}_{\mathrm{tgt}}$), and the Artifact-Boosted SDR ($\mathrm{AB\text{-}SDR}$) of Ochiai et al. (`arXiv:2404.14860`):

$$
\begin{aligned}
\mathrm{SNR}_{\mathrm{res}} &= 10\log_{10}\frac{\|\mathbf{s}_{\mathrm{target}}\|_2^2}{\|\mathbf{e}_{\mathrm{noise}}\|_2^2}, \qquad
\mathrm{SAR}_{\mathrm{tgt}} = 10\log_{10}\frac{\|\mathbf{s}_{\mathrm{target}}\|_2^2}{\|\mathbf{e}_{\mathrm{art}}\|_2^2}, \\
\mathrm{AB\text{-}SDR}(\lambda_{\mathrm{art}}) &= 10\log_{10}\frac{\|\mathbf{s}_{\mathrm{target}}\|_2^2}{\|\mathbf{e}_{\mathrm{noise}}\|_2^2 + \lambda_{\mathrm{art}}\|\mathbf{e}_{\mathrm{art}}\|_2^2}.
\end{aligned} \tag{18-6}
$$

Here, $\lambda_{\mathrm{art}} > 1$ penalizes orthogonal artifacts more harshly than natural noise ($\lambda_{\mathrm{art}} = 1$ recovers standard SDR). Without retraining either front-end or ASR, **Observation Adding (OA)** mixes back a fraction of the raw noisy recording in one line:

$$
\hat{\mathbf{y}}(\alpha) = \alpha\,\hat{\mathbf{s}} + (1 - \alpha)\,\mathbf{y}, \qquad \alpha \in [0, 1]. \tag{18-7}
$$

In this blend, $\alpha$ denotes the enhanced-speech weight and $\omega = 1 - \alpha$ weights raw noisy observation $\mathbf{y}$. Because $\mathbf{y}$ has zero orthogonal artifact, mixing drops artifact power quadratically by $\alpha^2$ (a 50/50 blend cuts artifact power by `75%`):

$$
\mathbf{e}_{\mathrm{art}}(\alpha) = (\mathbf{I}_N - \mathbf{P}_{sn})\bigl(\alpha\hat{\mathbf{s}} + (1 - \alpha)\mathbf{y}\bigr) = \alpha\,\mathbf{e}_{\mathrm{art}} \implies \|\mathbf{e}_{\mathrm{art}}(\alpha)\|_2^2 = \alpha^2 \|\mathbf{e}_{\mathrm{art}}\|_2^2. \tag{18-8}
$$

Here, $\mathbf{e}_{\mathrm{art}}(\alpha)$ is the post-mixing orthogonal artifact. Meanwhile, target speech recovers linearly; writing finite-sample speech-noise correlation as $c = \mathbf{s}^\top \mathbf{n} / \|\mathbf{s}\|_2^2$, target SAR rises monotonically with raw-mix weight $\omega = 1 - \alpha$ (`E18-04`):

$$
\frac{\|\mathbf{s}_{\mathrm{target}}(\alpha)\|_2^2}{\|\mathbf{e}_{\mathrm{art}}(\alpha)\|_2^2} = \left(\gamma_s + (1+c)\frac{1 - \alpha}{\alpha}\right)^{\!2}\,\frac{\|\mathbf{s}\|_2^2}{\|\mathbf{e}_{\mathrm{art}}\|_2^2}, \qquad \alpha \in (0, 1]. \tag{18-10}
$$

In Eq. `(18-10)`, $\mathbf{s}_{\mathrm{target}}(\alpha)$ denotes the blended target projection and $(1-\alpha)/\alpha$ increases strictly as raw audio is mixed back in.

A tiny 3-D example makes the geometry concrete. Let clean speech $\mathbf{s} = [1.0, 0, 0]^\top$, noise $\mathbf{n} = [0.2, 1.0, 0]^\top$, raw observation $\mathbf{y} = [1.2, 1.0, 0]^\top$, and nonlinear output $\hat{\mathbf{s}} = [0.85, 0.25, 0.40]^\top$, where `0.40` along axis 3 is pure orthogonal artifact. With $\lambda_{\mathrm{art}} = 10$, pure enhancement ($\alpha = 1.0$) scores `+5.12 dB` standard SDR yet sinks to **`-3.62 dB`** AB-SDR. Blending halfway ($\alpha = 0.5$) gives `[1.025, 0.625, 0.200]`, shrinking artifact power from `0.16` to `0.04`: standard SDR trims slightly to `+3.87 dB`, while AB-SDR leaps **`+4.85 dB`** to **`+1.24 dB`** and $\mathrm{SAR}_{\mathrm{tgt}}$ jumps from `6.55 dB` to **`14.19 dB`**.

Across the full `E18-03 / E18-04` grid ($\lambda_{\mathrm{art}} = 10$), linear MVDR has zero artifact (`SDR = AB-SDR = 13.03 dB`), while aggressive single-mic SE traces a clear U-shaped WER curve under OA:

| Enhanced Weight $\alpha$ (Raw Mix $\omega = 1 - \alpha$) | Standard SDR (dB) | Target $\mathrm{SAR}_{\mathrm{tgt}}$ (dB) | AB-SDR (dB) | Proxy ASR WER (%) |
|---:|---:|---:|---:|---:|
| `0.0` (raw noisy audio) | `3.07` | $+\infty$ (zero artifact) | `3.07` | `17.8` |
| **`0.5` (coarse-grid optimum)** | `7.17` | `18.8` | **`5.07`** | **`13.1`** |
| `0.6` (engineering sweet spot) | `8.20` | `17.1` | `4.85` | `13.5` |
| `1.0` (pure aggressive SE) | **`11.45`** | `12.2` | `2.16` | **`20.8`** (worse than raw) |

![Figure 69: SE-ASR mismatch paradox showing Iwamoto orthogonal projection decomposition, monotonic SAR recovery under observation adding (OA), and U-shaped ASR WER curve](../figures_en/fig69_ch14_se_asr_opd_oa.png)

**Figure 69** captures this contrast cleanly. Panel `(a)` shows standard SDR and AB-SDR splitting by `-9.3 dB` on aggressive single-mic SE; panel `(b)` shows OA raising SAR monotonically and carving a U-shaped WER minimum (`13.07%`) at $\omega^* = 0.53$.

**Headphone Listening Lab (Group A: 4 Enhancement Comparisons, shared gain `0.7594`; lower volume first)**: Derived from real Mandarin female speech (`zh_female_clean.wav`) mixed with real cafe babble (`env_cafe_babble_real.wav`). Listen to pause floor texture and voiceless consonants:

| Audio Clip (`3.20 s / 16 kHz`) | L / R Level (dBFS) | Listening Focus & OPD / OA Diagnosis |
|---|---:|---|
| [ch15_01_noisy_reverb_input.wav](../codes/chapters/ch15/audio/ch15_01_noisy_reverb_input.wav) | `-18.3` / `-18.2` | Real female speech + cafe babble (`+2 dB` SNR) + `0.35 s` reverb; formants stay intact |
| [ch15_02_aggressive_se_musical_noise.wav](../codes/chapters/ch15/audio/ch15_02_aggressive_se_musical_noise.wav) | `-20.9` / `-20.7` | Aggressive spectral subtraction lowers floor yet spawns metallic bubbles and consonant cutouts ($\mathrm{SAR} = 4.4\ \mathrm{dB}$) |
| [ch15_03_observation_adding_balanced.wav](../codes/chapters/ch15/audio/ch15_03_observation_adding_balanced.wav) | `-20.1` / `-19.9` | Mixing back `40%` raw audio ($\alpha = 0.60$): gentle floor fills holes and lifts $\mathrm{SAR}$ to **`9.5 dB`** |
| [ch15_04_generative_clean_recon.wav](../codes/chapters/ch15/audio/ch15_04_generative_clean_recon.wav) | `-20.4` / `-20.4` | Dry real female speech reference (no SE model run), serving as the §18.2 manifold target |

> **Try It Now (`omni-lab toy 11`)**: Run `.venv/bin/python scripts/omni_lab.py toy 11` (supports `--in your_voice.wav`) to compare aggressive over-denoising holes against `2 ms` comb-filter coloration in 10 seconds.
>
> **Bridge to Volume I Chapter 4 TSE/PSE & Failure Boundary**: OA requires sample-accurate time alignment between enhanced and raw streams. More importantly, below `-5 dB` SNR or in **cocktail-party scenes with clear competing talkers**, mixing raw audio drags the interfering voice right back in, defeating both single-mic denoising and OA. In those regimes, hand off to Volume I [Chapter 4](04_asr-translation-speaker.md) **Target Speaker Extraction (TSE)** and **Personalized Speech Enhancement (PSE)** guided by an enrolled voiceprint or visual cue.

---

<a name="sec-18-2"></a>

## 18.2 Generative SE Hallucination Boundaries & Multi-Speaker Front-Ends

Averaging two sharp faces yields a blurry ghost. Likewise, when loud noise masks a voiceless fricative that could be `/s/` or `/f/`, discriminative MSE regression outputs their conditional mean—flattening both high-frequency peaks into dull mush. Instead, **generative speech enhancement** samples from the clean speech manifold, avoiding mean blur at the price of a subtler risk: **at very low SNR, strong language priors confidently invent crisp, natural-sounding wrong words (phoneme hallucination)**.

![Figure 18-ARCH-2: Four architectural routes for neural speech enhancement and multi-speaker separation (TF-GridNet-BSRNN / MeanFlowSE / Miipher-2-UniSE / LLaSE-G1)](../figures_en/svg/svg_arch_ch18_neural_se_separation_routes.svg)

**Figure 18-ARCH-2** partitions modern neural speech enhancement and multi-speaker separation into four complementary routes. On the left, discriminative time-frequency backbones (`TF-GridNet / BSRNN / SpatialNet`) regress complex STFT masks with `0%` phoneme hallucination at the cost of low-SNR mean blur. The two middle columns balance latency against manifold sharpness: `MeanFlowSE` straightens trajectories via average velocity fields and JVPs into 1-NFE streaming inference, while `Miipher-2 / UniSE` pairs a frozen USM encoder with parallel adapters (`RTF = 0.0078`) for million-hour corpus restoration—contrasting sharply with hard-discrete `SELM`, whose `-5 dB` hallucination rate hits `48.2%`. On the far right, `LLaSE-G1` feeds dual-channel continuous WavLM features without task IDs to unify five enhancement and separation tasks while cutting `-5 dB` hallucinations `3.2×` to `15.1%`, though its default `X-Codec 2.0` weights carry non-commercial restrictions. Match each stack to your risk tolerance: use discriminative filters or OA for digits and medical speech, 1-NFE flow matching for live calls, frozen-SSL adapters for offline cleaning, and full license verification before shipping unified multi-task front-ends.

<a name="sec-18-2-1"></a>

### 18.2.1 Three Architectural Tracks & Multi-Speaker Front-End Collaboration

Full release timelines, public benchmark tables, and four-tier license audits for speech enhancement and restoration live in the [Ecosystem & Compliance Atlas](../site_en/ecosystem.html#tab-repos) and [HB-06 §2.3](../codes/chapters/ch00/research_en/06_benchmarks_errata_and_licenses.md#sec-2-3) (general sound and music separation live in [Chapter 8 §8.4](08_music-sfx-av-generation.md#sec-8-4)). Systematically, modern enhancement divides into three tracks:

- **Track 1 · Efficient Discriminative & Linear-Attention Backbones**: Designed for mid-to-high SNR real-time denoising and low-latency cocktail-party separation within edge budgets, though aggressive single-mic suppression risks §18.1.3 OPD artifacts.
- **Track 2 · Continuous Diffusion & 1-NFE Single-Step Flow Matching**: Models the clean acoustic manifold in spectral or SSL latent space to eliminate mean blur, using average-velocity fields (`MeanFlowSE`) to compress inference to 1 NFE.
- **Track 3 · Continuous-Input Speech LMs & Million-Hour Offline Restoration**: Drops lossy discrete front-end quantization in favor of continuous SSL features for unified denoising, TSE, packet-loss concealment, and AEC—or uses frozen encoders plus parallel adapters for high-throughput corpus cleaning.

Real meetings, classrooms, and homes rarely contain only stationary hum; they feature **competing human voices at comparable loudness**. Unconditional denoisers cannot tell which voice belongs to the user and hallucinate heavily under cross-talk. Production stacks therefore form a two-stage bridge with Volume I [Chapter 4](04_asr-translation-speaker.md): multi-mic devices steer a linear beamformer first and feed conditional PSE/TSE to suppress co-directional interferers, while single-mic devices condition a continuous-input enhancer directly on an enrolled voiceprint or lip-motion cue before ASR or LLM decoding.

<a name="sec-18-2-2"></a>

### 18.2.2 Four Core Trade-Offs & License Red Lines

1. **Continuous Features Over Hard Quantization (`SELM` $\to$ `LLaSE-G1 / UniSE`)**: `SELM` (`2312.09747`) runs $k$-means quantization on noisy WavLM features before the LM, throwing away continuous acoustic uncertainty and triggering timbre drift and phoneme hallucination. `LLaSE-G1` (`2503.00493`) feeds continuous WavLM features with task-ID-free dual-channel I/O to unify denoising, **TSE**, AEC, packet-loss concealment, and separation—echoing Volume I [Chapter 4](04_asr-translation-speaker.md).
2. **1-NFE Single-Step Flow Matching Breaks the Latency Wall (`MeanFlowSE`)**: Multi-step diffusion refiners (like `Diffiner`) strain real-time budgets; connecting to [Chapter 14 §14.4](14_streaming-serving-edge.md#sec-14-4), **`MeanFlowSE`** (`2509.23299`) uses average velocity fields and JVPs for teacher-free **1-NFE generation**, uniting real-time latency with manifold sharpness.
3. **Million-Hour Offline Cleaning Runs on Throughput (`Miipher-2`)**: `Miipher-2` (`2505.04457`) freezes multilingual USM and pairs parallel adapters with WaveFit to reach **`RTF = 0.0078`** (batch 8 on TPU v4i). Cleaning a million hours on 64 accelerators takes only ~`5.1` days (`E18-06`), beating an autoregressive restorer (`RTF = 0.15`, `97.7` days) by **`19.2×`**.
4. **Four-Tier License Audit Warning**: Although `LLaSE-G1` code is Apache-2.0, its default **X-Codec2 weights carry `CC-BY-NC-4.0`**. Commercial deployments must swap in a permissive codec and audit all four dependency layers (see [HB-06 §3.3](../codes/chapters/ch00/research_en/06_benchmarks_errata_and_licenses.md#sec-3-3)).

<a name="sec-18-2-3"></a>

### 18.2.3 The Low-SNR Phoneme Hallucination Cliff & the URGENT Metric–Perception Rift

In `-5 dB` street traffic, a user saying a proper noun like `"Kobe"` or verification digits `"3-7-2"` can be resynthesized by a strong-prior generative denoiser into crystal-clear `"code"`. Zero-GPU experiment `E18-05` tests discriminative MMSE, hard-discrete `SELM`, and continuous-likelihood hybrid LM across `-10` to `+10 dB` on an 8-phoneme vocabulary with `35%` proper-noun jumps:

| Input SNR | Discriminative (Off-Manifold MSE / Error) | Discrete SELM (Error / Hallucination) | Continuous Hybrid (Error / Hallucination) | Generative Off-Manifold MSE |
|---:|---:|---:|---:|---:|
| **`-10 dB`** | `0.164` / `74.8%` | `81.5%` / **`58.8%`** | `72.3%` / **`28.6%`** | **`0.000`** |
| **`-5 dB`** | `0.127` / `54.0%` | `71.2%` / **`48.2%`** | `50.4%` / **`15.1%`** | **`0.000`** |
| `+5 dB` | `0.056` / `2.9%` | `26.8%` / `19.1%` | **`2.6%`** / **`0.0%`** | `0.000` |

![Figure 162: Generative speech enhancement phoneme-hallucination cliff from -10 to +10 dB SNR and -5 dB multidimensional URGENT evaluation profile](../figures_en/fig162_ch15_gen_se_hallucination_urgent.png)

**Figure 162** illustrates the **metric–perception rift** documented across the **URGENT 2024–2026 Challenges** (`2506.01611`, `2601.13531`). On the left, keeping continuous acoustic likelihood cuts hallucination **`3.2×`** at `-5 dB` (`48.2%` down to `15.1%`) and eliminates it at `+5 dB`. On the right, both generative models score `100%` manifold naturalness at `-5 dB` (sounding like a clean human) while lagging the discriminative baseline in content fidelity and signal reconstruction (`E18-06` shows Spearman correlation **`-0.49`** between intrusive SI-SDR and simulated MOS).

Three practical guardrails balance perceptual polish against hallucination risk in production:

| Workload & SNR Regime | Front-End & Enhancement Stack | Fidelity & Anti-Hallucination Gate |
|---|---|---|
| **Digits, OTPs, Medical Dictation (any SNR)** | Linear multi-mic array first; single-mic OA ($\alpha \in [0.5, 0.6]$) or Ch. 4 voiceprint PSE | Disable unconstrained generative completion; gate release on WER/CER and exact digit accuracy |
| **Everyday Calls & Meetings (`0 to +15 dB`)** | Continuous-input generative SE (`MeanFlowSE` / `LLaSE-G1`) into ASR/LLM | Co-monitor `SIM-o / SIM-r` timbre stability and blind listening to catch fricative distortion |
| **Extreme Traffic or Competing Speech (`< -5 dB`)** | Beamforming or audio-visual TSE first, followed by confidence gating | Fall back to "please repeat" when acoustic confidence drops below threshold instead of guessing |

Following the four audio evaluation rules in [Chapter 15](15_evaluation-benchmarks-selection.md), never ship a front-end on UTMOS or DNSMOS alone: require intrusive content fidelity (WER/PER), speaker consistency (distinguishing `SIM-o` vs. `SIM-r`), and same-group blind listening.

---

<a name="sec-18-3"></a>

## 18.3 Spatial Audio Collapse, Spatial AuT Interfaces & SING Single-Mic Sensing

Most general audio LLMs downmix multi-channel audio to mono at the door, erasing 3-D scene geometry in one line of code. Leaving full binaural and spherical-harmonic derivations to *Microphone Array Signal Processing* (Chapters 2, 14, and 18), this section focuses on **mono spatial collapse, spatial LLM interface contracts, and SING single-mic acoustics**.

<a name="sec-18-3-1"></a>

### 18.3.1 Binaural Cone of Confusion & AmbiX First-Order Ambisonics (FOA)

Human localization combines low-frequency (`< 1.5 kHz`) interaural time difference (**ITD**), high-frequency (`> 1.5 kHz`) head-shadow level difference (**ILD**), and outer-ear **HRTF** filtering (SOFA 2.1 standard). For rigid-sphere head radius $a_{\mathrm{head}} = 0.0875\ \mathrm{m}$, sound speed $c = 343.0\ \mathrm{m/s}$, and lateral angle $\alpha_{\mathrm{lat}} = \arcsin(\sin\phi) \in [-\pi/2, +\pi/2]$, Woodworth's diffraction formula gives:

$$
\tau_{\mathrm{ITD}}(\phi) = \frac{a_{\mathrm{head}}}{c}\bigl(\alpha_{\mathrm{lat}} + \sin\alpha_{\mathrm{lat}}\bigr). \tag{18-11}
$$

Here, $a_{\mathrm{head}} = 0.0875\ \mathrm{m}$ is effective head radius, $c = 343.0\ \mathrm{m/s}$ is speed of sound, and $\alpha_{\mathrm{lat}} = \arcsin(\sin\phi)$ is the lateral angle in radians. Because $\sin 135^\circ = \sin 45^\circ$, front-left $+45^\circ$ and back-left $+135^\circ$ share the exact same $\tau_{\mathrm{ITD}} = \mathbf{+0.381\ \mathrm{ms}}$ (peaking at `0.656 ms` at $+90^\circ$), forming the binaural **cone of confusion**. Above `~1.5 kHz`, half-wavelengths fall below head width, wrapping ITD phase and handing localization to high-frequency ILD.

![Figure 153: Physical intuition of binaural localization showing ITD path difference, high-frequency ILD head shadow, front-back cone of confusion, and 4-channel FOA disambiguation](../figures_en/fig153_concept_binaural_itd_ild_cone.png)

To cover the full 3-D sphere without front-back ambiguity, industry standardizes on **AmbiX (ACN channel order with SN3D normalization) First-Order Ambisonics (FOA)**: one omnidirectional pressure capsule $W_{\mathrm{FOA}}$ plus three orthogonal figure-of-eight dipole velocity capsules $(Y, Z, X)$:

$$
\mathbf{b}_{\mathrm{AmbiX}}[n] = \begin{bmatrix} W_{\mathrm{FOA}}[n] \\ Y[n] \\ Z[n] \\ X[n] \end{bmatrix} = \begin{bmatrix} 1 \\ \cos\theta_{\mathrm{el}}\sin\phi \\ \sin\theta_{\mathrm{el}} \\ \cos\theta_{\mathrm{el}}\cos\phi \end{bmatrix} s[n] = \begin{bmatrix} 1 \\ u_y \\ u_z \\ u_x \end{bmatrix} s[n]. \tag{18-12}
$$

In Eq. `(18-12)`, $s[n]$ denotes the dry source signal and $\mathbf{u} = [u_x, u_y, u_z]^\top$ is the unit arrival vector. At front-left $+45^\circ$, $X = +0.707\,s$; at back-left $+135^\circ$, $X = -0.707\,s$—a sign flip that separates front from back instantly. In the STFT domain with velocity vector $\mathbf{v}[k, \ell] = [X, Y, Z]^\top$, taking the real part of the pressure-velocity cross-spectrum rejects $90^\circ$-out-of-phase standing waves and yields the 3-D **active intensity vector** $\mathbf{I}_a$ and energy density $E$ (`E18-07`):

$$
\mathbf{I}_a[k, \ell] = \operatorname{Re}\!\Bigl(W_{\mathrm{FOA}}^*[k, \ell]\,\mathbf{v}[k, \ell]\Bigr), \qquad E[k, \ell] = \frac{1}{2}\Bigl(\bigl|W_{\mathrm{FOA}}[k, \ell]\bigr|^2 + \|\mathbf{v}[k, \ell]\|_2^2\Bigr). \tag{18-13}
$$

Here, $W_{\mathrm{FOA}}^*$ is the complex conjugate of omnidirectional pressure and $\mathbf{v}[k, \ell] = [X, Y, Z]^\top$ is the dipole velocity spectrum. Accumulating over time-frequency into global intensity $\bar{\mathbf{I}}_a = [I_x, I_y, I_z]^\top$ and total energy $\bar{E}$ recovers 3-D azimuth $\hat{\phi}$, elevation $\hat{\theta}_{\mathrm{el}}$, and **sound-field diffuseness** $\psi \in [0, 1]$:

$$
\hat{\phi} = \operatorname{atan2}(I_y, I_x), \qquad \hat{\theta}_{\mathrm{el}} = \operatorname{atan2}\!\left(I_z,\ \sqrt{I_x^2 + I_y^2}\right), \qquad \psi = 1 - \frac{\|\bar{\mathbf{I}}_a\|_2}{\bar{E}}. \tag{18-15}
$$

In this metric, $\psi = 0$ denotes a pure direct-field source (`E18-07` achieves `0.0°` great-circle error across three directions) and $\psi \to 1$ marks isotropic reverberation (a 24-source diffuse field measures **`0.978`**).

<a name="sec-18-3-2"></a>

### 18.3.2 Mono-Downmix Spatial Collapse & Independent-Codec Pseudo-Diffuseness

Collapsing 4-channel FOA to mono triggers irreversible spatial information loss (`E18-08`):

- **Zero Fisher Information in $W_{\mathrm{FOA}}$**: In free field, omnidirectional pressure $W_{\mathrm{FOA}}[n] = s[n]$ is angle-independent. By the data-processing inequality, zero upstream derivatives mean no downstream LLM can recover direction (uniform azimuth guesses average `90°` error):

$$
\frac{\partial W_{\mathrm{FOA}}[n]}{\partial \phi} \equiv 0, \qquad \frac{\partial W_{\mathrm{FOA}}[n]}{\partial \theta_{\mathrm{el}}} \equiv 0 \implies \mathcal{I}_{\mathrm{Fisher}}(\phi, \theta_{\mathrm{el}}) = \mathbf{0}_{2\times 2}. \tag{18-16}
$$

Here, $\mathcal{I}_{\mathrm{Fisher}}(\phi, \theta_{\mathrm{el}})$ is the $2 \times 2$ Fisher information matrix over azimuth and elevation; an all-zero matrix implies zero directional mutual information.

- **Iso-Gain Cone Under Channel Averaging**: Summing $\frac{1}{4}(1 + u_x + u_y + u_z)s[n]$ collapses the sphere onto scalar gains—`(30°, 15°)` and `(60°, 15°)` produce identical waveforms.
- **Pseudo-Diffuseness Under Independent 4-Channel Coding**: Even keeping all four channels fails if independent vocoders add uniform phase jitter $\sigma_\phi$ (rad). Active intensity magnitude shrinks by $\operatorname{sinc}_{\mathrm{rad}}^2(\sigma_\phi)$, injecting artificial **pseudo-diffuseness** into dry speech:

$$
\psi_{\mathrm{art}}(\sigma_\phi) = 1 - \left(\frac{\sin\sigma_\phi}{\sigma_\phi}\right)^{\!2}. \tag{18-18}
$$

In Eq. `(18-18)`, $\sigma_\phi \in [0, \pi]$ denotes per-channel phase-jitter half-width (rad) and $\psi_{\mathrm{art}} \in [0, 1]$ is fabricated diffuseness. `E18-08` confirms close match between theory and simulation:

| Independent Phase Jitter $\sigma_\phi$ | Intensity Retention $\lVert\bar{\mathbf{I}}_a\rVert/\bar{E}$ | Measured Pseudo-Diffuseness $\psi$ | Theory Eq. (18-18) |
|---:|---:|---:|---:|
| `0°` (joint phase-preserving FOA) | `1.000` | `0.000` | `0.000` |
| `20°` (mild phase offset) | `0.960` | `0.040` | `0.040` |
| `45°` (moderate codec error) | `0.814` | `0.186` | `0.189` |
| **`90°` (independent RVQ vocoder)** | **`0.405`** | **`0.595`** | **`0.595`** ($= 1 - 4/\pi^2$) |

At `90°` independent vocoder jitter, nearly `60%` of direct acoustic intensity disappears, warping an anechoic voice into a reverberant hall.

![Figure 70: First-order Ambisonics (FOA/AmbiX) active intensity localization, mono-downmix spatial collapse, and independent-codec pseudo-diffuseness curve](../figures_en/fig70_ch14_foa_spatial_collapse.png)

**Figure 70** shows mono downmix collapsing `+45° / +135° / -60°` intensity vectors onto the origin cross `||I_a|| = 0` on the left, while simulated red points track Eq. `(18-18)` tightly on the right.

**Headphone Listening Lab (Group B: 3 AmbiX FOA Binaural Clips, shared gain `1.1134`; wear headphones and lower volume)**:

| Binaural Audio Clip (`3.20 s / 16 kHz`) | L / R Level (dBFS) | Binaural ILD (dB) | Listening Focus |
|---|---:|---:|---|
| [ch15_05_binaural_left_45deg_foa.wav](../codes/chapters/ch15/audio/ch15_05_binaural_left_45deg_foa.wav) | `-19.9` / `-23.0` | **`+3.17`** | FOA `+45°` front-left real female voice: louder and `+0.38 ms` earlier at left ear |
| [ch15_06_binaural_right_45deg_foa.wav](../codes/chapters/ch15/audio/ch15_06_binaural_right_45deg_foa.wav) | `-23.0` / `-19.9` | **`-3.17`** | FOA `-45°` exact mirror: louder and `-0.38 ms` earlier at right ear |
| [ch15_07_mono_downmix_spatial_collapse.wav](../codes/chapters/ch15/audio/ch15_07_mono_downmix_spatial_collapse.wav) | `-22.5` / `-22.5` | **`0.00`** | Mono $W_{\mathrm{FOA}}$ downmix: identical L/R samples collapse sound inside head center |

<div class="sim-embed-card" data-sim-src="../assets/readme/lab/lab06_quantization_vram_spatial.html?embed=1&lang=en" data-sim-title="Lab 6B Interactive Micro-Simulator: 4-Channel FOA Azimuth Compass & Mono-Downmix Spatial Collapse">
  <div class="sim-embed-bar">
    <div class="sim-embed-info">
      Micro-Simulator: Lab 6B 4-Channel FOA Azimuth Compass &amp; Mono-Downmix Spatial Collapse
      <span class="sim-embed-sub">Expand and switch to Tab 6B: toggle +45° FL vs. +135° BL to verify cone-of-confusion disambiguation (ITD stays +0.381 ms while X flips sign), then click Case B to hear mono spatial collapse</span>
    </div>
    <div class="sim-embed-actions">
      <button type="button" class="sim-activate-btn" aria-expanded="false">Expand Interactive Micro-Simulator</button>
      <a class="btn-link" href="../assets/readme/lab/lab06_quantization_vram_spatial.html?lang=en">Open Fullscreen</a>
    </div>
  </div>
  <div class="sim-embed-stage"></div>
</div>

<a name="sec-18-3-3"></a>

### 18.3.3 Spatial AuT Interface Contracts & SING Single-Mic Microstructures

To teach audio LLMs 3-D scene awareness without eroding mono ASR accuracy, 2024–2026 **Spatial AuT / spatial audio LLM** architectures converge on three clean interface contracts. Full lineages covering Spatial-AST, ELSA, Sci-Phi, Spatial-Omni, MiDashengLM-Spatial, SAIL, HLR-LLM, DCASE Stereo SELD, and spatial generation live in the [Ecosystem & Compliance Atlas](../site_en/ecosystem.html#tab-repos):

- **Contract 1 · Phase-Preserving Dual-Stream Injection**: Keep the mono semantic trunk intact while feeding a lightweight spatial adapter (`SO-Encoder`, `Spatial-Dasheng`, or Spatial AuT-style injectors) frame-aligned phase features—L/R Mel plus IPD sin/cos for binaural, or omnidirectional Mel plus normalized 3-D active intensity for FOA. Injecting across multiple depths preserves ASR while unlocking direction, distance, room $T_{60}$, and multi-source attribute binding.
- **Contract 2 · Joint Multi-Channel Coding & Coordinate Validation**: For spatial generation, never run independent vocoders per channel (which injects up to `59.5%` pseudo-diffuseness via Eq. 18-18); predict source content and spatial transfer jointly, and assert `AmbiX (ACN/SN3D)` channel order and right-handed sign conventions at pipeline ingress.
- **Contract 3 · Consumer Stereo Transfer (DCASE Stereo SELD)**: When hardware offers only smartphone stereo instead of FOA, adopt DCASE Stereo SELD labels (`on-screen/off-screen + azimuth + distance`) and pair with Chapter 19 visual ASD to resolve front-back ambiguity.

**`SING` Single-Mic Acoustic Microstructure (`arXiv:2504.08907`, `E18-10`)**: Ultra-light glasses or pins often cannot host four synchronized mics. **SING** places a single mic inside an asymmetric 3-D-printed micro-cavity (path differences $\Delta L \approx 1\text{–}4\ \mathrm{cm}$). Half-wavelength interference ($f_{\mathrm{notch}} = c/(2\Delta L)$, e.g. `4.29 kHz` at $\Delta L = 4\ \mathrm{cm}$) etches angle-dependent "acoustic barcode" notches across `2–7.5 kHz`, letting an unmodified single-channel Whisper + LLM pipeline localize direction:

$$
Y_{\mathrm{SING}}(f) = H_{\mathrm{SING}}(f, \phi)\,S(f) + N(f) \tag{18-19}
$$

Here, $Y_{\mathrm{SING}}(f)$ is the captured single-mic spectrum, $H_{\mathrm{SING}}(f, \phi)$ is the azimuth-dependent cavity transfer function, and $S(f), N(f)$ are source and noise spectra. `E18-10` (8 sectors, `200` trials, `12.5%` chance baseline) exposes both its wideband strength and narrowband cliff:

| Acoustic Condition (Single-Mic 8-Sector $360^\circ$) | Hits / Trials | Sector Accuracy | Mean Angular Error | Physical Diagnosis |
|---|---:|---:|---:|---|
| **`16 kHz` wideband speech (`0.1–7.8 kHz`)** | `196 / 200` | **`98.0%`** | **`1.57°`** | Wideband illuminates 3 high-band notches, breaking front-back ambiguity |
| **Telephony narrowband (`<= 3.4 kHz`)** | `117 / 200` | `58.5%` | `39.6°` | Bandlimit erases 2 notches; angular acuity drops sharply |
| **`1 kHz` narrowband pure tone** | `24 / 200` | **`12.0%`** | **`86.4°`** | Zero energy in notch band; collapses to random guessing |

![Figure 131: Comparison of 4-channel FOA SO(3) spherical-harmonic equivariance versus SING single-microphone physical micro-cavity spectral-notch sensing](../figures_en/fig131_concept_foa_so3_sing_sensing.png)

**Figure 131** pairs the two hardware paradigms side by side: 4-channel FOA suits smart speakers, VR, and robots, whereas SING requires only one ADC yet demands at least `16 kHz` capture (Bluetooth HFP `8 kHz` wipes out its notches).

The table below aligns all three spatial sensing front-ends into one architecture selection view:

| Spatial Capture Form | Channels & Sample Rate | Standard Phase-Preserving Input to Spatial LLM | Primary Blind Spot & Mitigation |
|---|---|---|---|
| **Binaural / Earbuds** | `2` ch, `16–48 kHz` | L/R log-Mel + interaural phase difference (IPD) sin/cos | Front-back cone of confusion; disambiguate with head-tracking IMU or visual ASD |
| **FOA (AmbiX)** | `4` ch, `16–48 kHz` | $W_{\mathrm{FOA}}$ Mel + normalized 3-D active intensity vector | Concurrent equal-energy TF overlap bends resultant intensity; pair with TF masking or higher-order arrays |
| **SING Micro-Cavity** | `1` ch, must be `>= 16 kHz` | Standard single-channel log-Mel (`2–7.5 kHz` etched notches) | Narrowband tones or `8 kHz` Bluetooth HFP blind localization; fall back to multi-mic arrays |

---

<a name="sec-18-4"></a>

## 18.4 [★★ Advanced Elective] Head Rotation, Hearing-Aid `≤ 5 ms` Wall & Binaural Masks

Wearable audio devices impose three tight physical boundaries when bridging to foundation models. Full matrix and Euler derivations stay in the sister textbook; below are the engineering invariants that govern system architecture.

<a name="sec-18-4-1"></a>

### 18.4.1 FOA Spherical-Harmonic $\mathrm{SO}(3)$ Rotation Equivariance

When a user wearing smart glasses turns left, body-fixed audio directions rotate and break multi-turn speaker tracking. First-order FOA forms an exact linear representation of the 3-D rotation group $\mathrm{SO}(3)$. Left-multiplying the four channels by an IMU-driven $4 \times 4$ block-diagonal orthogonal matrix $\mathbf{D}_{\mathrm{AmbiX}}(\mathbf{R})$ rotates the sound field back to world coordinates with zero distortion. Complete Wigner-D rotation matrices, FuMa-to-AmbiX conversion, and higher-order $n \ge 2$ HOA theory live in [Appendix C §23.4.3](23_appendix-advanced-math.md#sec-23-4-3) alongside Sister Book Ch. 14 (verified in `E18-11`). Remember two conservation laws: active intensity rotates **equivariantly** with the field, while omnidirectional pressure $W_{\mathrm{FOA}}$, total energy $E$, and diffuseness $\psi$ stay strictly **invariant**. Watch two failure modes: tetrahedral capsule aliasing above `4–5 kHz` and IMU-to-audio timestamp skew exceeding `30–50 ms` during brisk head turns.

<a name="sec-18-4-2"></a>

### 18.4.2 The Open-Fit Hearing-Aid `≤ 5 ms` Latency Wall & Side-Chain Bypass

In open-fit hearing aids or transparency-mode earbuds, direct ambient leakage (gain $g_d$) mixes coherently inside the ear canal with processed audio delayed by $\tau_p$ seconds (gain $g_p$). Frequencies whose delay equals an odd number of half-cycles cancel destructively, creating a **feedforward comb filter** (full complex transfer function in Sister Book Ch. 15). Two concise engineering laws govern the coloration: notch spacing is strictly $1/\tau_p$, and peak-to-valley depth depends solely on the gain ratio:

$$
f_{\mathrm{notch}, m} = \frac{2m + 1}{2\tau_p}, \quad m = 0, 1, 2, \dots, \qquad \Delta f_{\mathrm{comb}} = \frac{1}{\tau_p}, \qquad D_{\mathrm{p2v}} = 20\log_{10}\frac{g_d + g_p}{\lvert g_d - g_p \rvert}\ \mathrm{dB}. \tag{18-27}
$$

In Eq. `(18-27)`, $f_{\mathrm{notch}, m}$ denotes the $m$-th destructive notch frequency, $\Delta f_{\mathrm{comb}}$ is notch spacing, and $D_{\mathrm{p2v}}$ is ideal peak-to-valley depth set by direct leakage $g_d$ and processed gain $g_p$. At $g_d = 1.0, g_p = 0.85$, depth stays fixed at **`21.8 dB`**, while delay $\tau_p$ sets notch density across `[300, 4000] Hz` (`E18-12`).

Plugging $\tau_p = 2\ \mathrm{ms} = 0.002\ \mathrm{s}$ into Eq. `(18-27)` pinpoints the first two cancellation notches immediately: $m = 0$ lands at $f_{\mathrm{notch},0} = 1 / (2 \times 0.002) = \mathbf{250\ \mathrm{Hz}}$ and $m = 1$ at $f_{\mathrm{notch},1} = 3 / (2 \times 0.002) = \mathbf{750\ \mathrm{Hz}}$, spaced every `500 Hz` for `7` notches across the speech band. Stretching delay to `12 ms` drops the first notch to `41.7 Hz` and tightens spacing to `83.3 Hz`, carving `44` dense notches that directly match the hollow-tinny to transparent shift heard in [`ch15_08_hearing_aid_comb_12ms_vs_2ms.wav`](../codes/chapters/ch15/audio/ch15_08_hearing_aid_comb_12ms_vs_2ms.wav) below:

| Relative Delay $\tau_p$ | Typical System Form | Notch Spacing (Hz) | Notches in `[300, 4000] Hz` | `≤ 5 ms` Budget Audit |
|---:|---|---:|---:|---|
| **`1.0 ms`** | Ultra-low-latency hardware DSP | `1,000.0` | **`4`** | Passes (`4 ms` margin) |
| **`2.0 ms`** | Asymmetric-STFT causal front-end | `500.0` | **`7`** | Passes (`3 ms` margin) |
| `5.0 ms` | Direct-path ceiling | `200.0` | `19` | Zero margin left |
| **`12.0 ms`** | Standard short-frame STFT denoiser | `83.3` | **`44`** | Exceeds by `7 ms` (hollow metallic tint) |
| **`80.0 ms`** | Waiting for one Mimi codec frame | `12.5` | **`296`** | Unusable inline in open-fit direct path |

Neural codecs and LLMs operating on `20–80 ms` hops therefore cannot sit inline in an open-fit ear-canal path. Instead, run an asymmetric-STFT causal front-end (`arXiv:2409.10358`: long analysis history for frequency resolution, `1–2 ms` short synthesis tail) inline, and place slower scene understanding and speaker selection on an **asynchronous side-chain control loop**.

![Figure 71: Open-fit hearing-aid comb filtering and latency budget comparing notch density at 1, 2, 5, and 12 ms alongside direct vs. codec path delays](../figures_en/fig71_ch14_hearing_aid_comb_wall.png)

**Figure 71** and listening clip [ch15_08_hearing_aid_comb_12ms_vs_2ms.wav](../codes/chapters/ch15/audio/ch15_08_hearing_aid_comb_12ms_vs_2ms.wav) (real female master, gain `0.8339`; wear headphones and lower volume) make the gap unmistakable: the first half (`12 ms`, `44` notches) sounds hollow and tinny, whereas switching to `2 ms` (`7` notches) restores natural openness. Run `.venv/bin/python scripts/omni_lab.py toy 11` to experience it directly (occluded earbuds with $g_d \ll g_p$ suppress ambient leakage and avoid comb coloration).

<a name="sec-18-4-3"></a>

### 18.4.3 Semantic Hearing & Shared Real-Valued Binaural Masks

**Semantic Hearing** (`arXiv:2311.00320`) filters real-time soundscapes by natural-language prompt (keeping sirens and a companion's voice) while keeping stereo images anchored in space. Fusing binaural features to predict **one shared non-negative real mask** $M_{\mathrm{shared}}[k, \ell] \in [0, 1]$ applied identically to left and right spectra $S_L, S_R$ cancels the mask out of the interaural transfer ratio, guaranteeing zero ILD and IPD distortion on every active bin (`E18-13`):

$$
\frac{M_{\mathrm{shared}}[k, \ell]\,S_L[k, \ell]}{M_{\mathrm{shared}}[k, \ell]\,S_R[k, \ell]} = \frac{S_L[k, \ell]}{S_R[k, \ell]} = \mathrm{ITF}_{\mathrm{tgt}}[k, \ell] \implies \Delta\mathrm{ILD}[k,\ell] \equiv 0, \quad \Delta\mathrm{IPD}[k,\ell] \equiv 0. \tag{18-29}
$$

Here, $M_{\mathrm{shared}}[k, \ell] \in [0, 1]$ is the common real mask, $\mathrm{ITF}_{\mathrm{tgt}}$ is the target interaural transfer function, and $\Delta\mathrm{ILD}, \Delta\mathrm{IPD}$ are post-enhancement cue errors. Suppose target magnitudes are $(\lvert S_L \rvert, \lvert S_R \rvert) = (1.0, 0.5)$ (true ILD `+6.02 dB`). A shared mask `(0.6, 0.6)` outputs `(0.60, 0.30)` with zero distortion (`+6.02 dB`), whereas independent masks `(0.9, 0.3)` skew output ILD to `+15.56 dB` (**`+9.54 dB`** image pull). In `E18-13` (`-3.58 dB` input SINR), a shared mask lifts SINR to `+4.74 dB` with virtually zero ILD error, while independent per-ear masks achieve `+6.08 dB` SINR at the price of **`5.24 dB`** ILD distortion. Under complete TF overlap from strong interferers, cascade the shared mask with binaural multichannel Wiener filtering (MWF-ITF, Sister Book Ch. 18).

---

<a name="sec-18-5"></a>

## 18.5 Deployment Selection Matrix & Standalone Workbook

<a name="sec-18-5-1"></a>

### 18.5.1 Five Acoustic Deployment Scenarios & Falsifiable Red Lines

| Deployment Scenario & Hardware | Latency Budget | Recommended Stack (`E18-14`) | Key Guardrails & Failure Red Lines |
|---|---|---|---|
| **1. Open-Fit Hearing Aid / Transparency Earbuds**<br>2–4 binaural mics, vented canal | `2.0 ms` (stricter than `≤ 5 ms`) | Asymmetric-STFT causal network + shared binaural mask (`1.3 ms` algo) | Never put `20–80 ms` codec frames inline; push scene understanding to an async side-chain |
| **2. Far-Field Smart Speaker / Conference Room**<br>4–8 sync mics or 4-ch FOA | `20–40 ms` front-end | Coherent PCM AEC $\to$ WPE $\to$ MVDR / FOA into spatial LLM | Enforce Array-First, Codec-Second (`60°` jitter costs `14.7 dB` SINR); keep 4-ch phase intact, never downmix mono |
| **3. Ultra-Light Single-Mic Glasses / Pin**<br>1 mic + physical micro-cavity | `30–50 ms` front-end | SING `16 kHz` asymmetric shell + Whisper + LoRA LLM | Preserve `2–7.5 kHz` wideband (avoid `8 kHz` HFP); fall back to multi-mic arrays on pure tones |
| **4. Hands-Free Smartphone Duplex Agent**<br>1–2 mics + loudspeaker | `<= 32 ms` front-end | Linear AEC + continuous-feature SE (`LLaSE-G1` / `MeanFlowSE`) + OA or Ch. 4 TSE/PSE | Bare aggressive spectral subtraction raises WER via OPD; switch to TSE/PSE under competing talkers or `<-5 dB` |
| **5. Million-Hour Offline Corpus Cleaning**<br>Multi-GPU / TPU cluster | Throughput-first | Miipher-2 (frozen USM + parallel adapters + WaveFit, `RTF = 0.0078`) | Avoid high-RTF autoregressive restorers; spot-check WER and `SIM-o` against phoneme hallucination |

### Hands-On Micro-Toy & Standalone Workbook (E18-01–E18-14, 14 Exercises)

> To keep the main text focused on core principles without inline solution spoilers, all **14 zero-GPU exercises (`E18-01–E18-14`)** live in Volume III.
>
- **10-Second Audible Failure Micro-Toy (`toy11`)**: Run `.venv/bin/python scripts/omni_lab.py toy 11` to hear aggressive over-denoising holes versus `2 ms` comb filtering firsthand (supports `--in your_voice.wav` and `--student` self-check).
- **Open Full Workbook & Solutions**: [Chapter 18: Extension II — Spatial Audio, Mic-Array Bridge & Generative SE Workbook (14 exercises)](../exercises_en/ex18_spatial-array-enhancement-bridge.md)
- **Auto-Grade Student Fill-Ins**: `.venv/bin/python scripts/omni_lab.py check E18-01` or `check ch18`

## Further Reading & Core References

1. **Sister Textbook & SE–ASR Bridge**: *Microphone Array Signal Processing* (Chapters 4–9, 14, 15, and 18); Iwamoto et al. (2022), *OPD* (`arXiv:2201.06685`); Ochiai et al. (2024), *AB-SDR* (`arXiv:2404.14860`); Wu & Braun (2024), *Ultra-Low Latency SE* (`arXiv:2409.10358`).
2. **Generative SE, 1-NFE Flow Matching & URGENT**: SELM (`arXiv:2312.09747`); LLaSE-G1 (`arXiv:2503.00493`); Miipher-2 (`arXiv:2505.04457`); MeanFlowSE (`arXiv:2509.23299`); URGENT Challenges (`arXiv:2506.01611`, `2601.13531`).
3. **Spatial Acoustics, Binaural & Spatial Audio LLMs**: Semantic Hearing (`arXiv:2311.00320`); Spatial-AST (`arXiv:2402.01591`); ELSA (`arXiv:2409.11369`); SING (`arXiv:2504.08907`); DCASE 2025 Stereo SELD (`arXiv:2507.12042`); MiDashengLM-Spatial (`arXiv:2610.11156`); full SE and spatial LLM release ledgers, benchmarks, and licenses live in the [Ecosystem & Compliance Atlas](../site_en/ecosystem.html#tab-repos) and [HB-06 §3.3](../codes/chapters/ch00/research_en/06_benchmarks_errata_and_licenses.md#sec-3-3).
