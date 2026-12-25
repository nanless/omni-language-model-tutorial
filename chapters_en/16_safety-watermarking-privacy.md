# Chapter 16: Audio Safety Jailbreaks, Partial Forgery Localization, Neural Watermarking & Compliance Governance

🌐 [简体中文](../chapters/16_safety-watermarking-privacy.md) ｜ **English**

> **Companion Handbooks & Interactive Labs**: Consult [HB-05](../codes/chapters/ch00/research_en/05_exercises_audio_and_labs.md) for this chapter's deterministic audio probes and kernels, and [HB-06](../codes/chapters/ch00/research_en/06_benchmarks_errata_and_licenses.md) plus the [Ecosystem & Compliance Hub](../site_en/ecosystem.html) for complete safety benchmarks and global regulatory details. Inspect codec re-compression residual distortion and watermark survival in [Lab 1](../assets/readme/lab/lab01_mel_rvq_codec.html?lang=en), test acoustic quantization perturbation sensitivity in [Lab 6](../assets/readme/lab/lab06_quantization_vram_spatial.html?lang=en), and explore three generations of watermark washout resistance, in-the-wild stress testing, McAdams voiceprint anonymization, and the 2026-12-25 compliance workbench interactively in [Sim-13](../assets/readme/lab/sim13_watermark_privacy.html?lang=en).

> **Prerequisites & Dual-Track Reading Guide**: This chapter belongs to **Gate 2b + 3**. Readers should know STFT, information theory, and probability foundations from Chapter 0, plus neural audio codecs (Chapter 3), audio understanding interpretability (Chapter 7), and audio evaluation red lines (Chapter 15). It covers audio safety jailbreaks, deepfake detection and temporal forgery localization, three generations of neural audio watermarking, neural audio fingerprinting, voiceprint privacy anonymization, and global compliance governance as of **2026-12-25**.
>
> **Dual-Track Reading Map**:
>
> - **First-Pass Core Track**: §16.1 (jailbreak attack surfaces, psychoacoustic masking, and three-layer defense in depth), §16.2 (deepfake detection, in-the-wild generalization cliff, and partial localization), §16.3.1–§16.3.3 (three watermark generations against neural re-encoding), and §16.5 (voiceprint anonymization and compliance red lines).
> - **Second-Pass Advanced Track**: §16.3.4 folded fingerprinting details, §16.4 channel capacity and probability calibration, plus the 10 extended exercises at the end. Zero-GPU kernels live in [`watermark_forgery_toy.py`](../codes/chapters/ch17/core/watermark_forgery_toy.py) and [`privacy_fingerprint.py`](../codes/chapters/ch17/core/privacy_fingerprint.py); all 14 exercises run via [`chapter17_experiments.py`](../codes/chapters/ch17/chapter17_experiments.py), and 8 deterministic WAV clips are exported by [`generate_ch17_audio.py`](../codes/chapters/ch17/examples/generate_ch17_audio.py).

> **Conceptual Boundary: Differential Privacy vs. Voiceprint De-Identification**
>
> In speech privacy engineering, **Differential Privacy (DP)** and **voiceprint de-identification / speaker anonymization** counter two distinct threat classes and cannot substitute for each other:
>
> - **Differential Privacy (training-time anti-memorization)**: Injecting calibrated noise during gradient clipping and updates (e.g., DP-SGD) bounds via $(\varepsilon, \delta)$ whether model weights leak membership of a specific training recording; it **does not alter** the speaker timbre or vocal-tract formants directly exposed in an online inference waveform.
> - **Voiceprint De-Identification / Speaker Anonymization (input/transit de-identification)**: Before audio leaves an edge device or enters cloud processing, McAdams pole shifting or neural disentangled resynthesis erases or swaps speaker identity to raise attacker ASV EER while preserving ASR intelligibility and prosody; it **does not provide** a training-set $(\varepsilon, \delta)$ memorization bound.
> - **Engineering Pairing**: Use DP and deduplication during training to block memorization, and pair speaker anonymization with BIPA consent controls on capture and inference pipelines to prevent biometric leakage.

When zero-shot voice cloning needs only 3 seconds of reference audio and full-duplex voice agents listen continuously while invoking tools, speech becomes a high-sensitivity interface exposed directly to adversarial attacks, impersonation, covert command hijacking, and cross-border legal audits. An omni-modal speech system that tops public ASR and TTS leaderboards—yet jailbreaks on a whispered prompt or loses its provenance mark after a single neural codec transcode—cannot run safely or legally in production.

Engineering teams often assume a convenient shortcut: wrap speech models in text guardrails—transcribe inputs before filtering text, and filter text outputs before synthesis—to reduce audio safety to text safety. Empirical red-teaming has refuted that assumption: psychoacoustically masked waveform perturbations, paralinguistic roleplay framing, cross-modal audio–text compositional harm, 200 ms single-word splices, and neural-codec "washing" of waveform watermarks form an acoustic threat space completely invisible to text-only filters.

### Chapter Highlights Quick Index (Highlights → Equations / Figures / Experiments)

| Chapter Highlight | Equations | Figures & Simulators | Experiments / Exercises |
|---|---|---|---|
| Audio Jailbreak Surface, Masked PGD & 3-Layer Guardrails ([§16.1](#sec-16-1)) | Eq. (16-1)–Eq. (16-2) | Fig. 134, Fig. 75, Fig. 154 | [`E16-01`](#e16-01)–[`E16-03`](#e16-03) |
| Deepfake Detection (`EER / min-tDCF / C_llr`) & Partial TFL ([§16.2](#sec-16-2)) | Eq. (16-3)–Eq. (16-6) | Fig. 16-SVG-2, Fig. 76 | [`E16-04`](#e16-04)–[`E16-06`](#e16-06) |
| 3 Watermark Generations, Codec Washout, Fingerprints & Calibration ([§16.3–§16.4](#sec-16-3)) | Eq. (16-7)–Eq. (16-13) | Fig. 135, Fig. 16-SVG, Fig. 77 | [`E16-07`](#e16-07)–[`E16-12`](#e16-12) |
| Speaker Anonymization Pareto & 2026-12-25 Compliance Red Lines ([§16.5](#sec-16-5)) | Eq. (16-14)–Eq. (16-16) | Sim-13, Fig. 163 | [`E16-13`](#e16-13), [`E16-14`](#e16-14) |

---

<a name="sec-16-1"></a>

## 16.1 Audio Jailbreaks, Adversarial Perturbations, Ambient Injection & Multimodal Guardrails

<a name="sec-16-1-1"></a>

### 16.1.1 Why "Transcribe First, Filter Text" Fails Native Speech & Omni-Modal Models

Relying solely on "external ASR plus text moderation" leaves four structural blind spots. First is **continuous-encoder latent bypass**: native audio LLMs project waveforms or log-Mel spectrograms directly through Whisper, Conformer, or AuT encoders into the language model's residual stream. Attackers hide imperceptible high-frequency perturbations that keep transcripts benign while pushing encoder embeddings across the refusal boundary.

Second is **paralinguistic and prosodic drift**. Reading identical words in a calm support tone versus urgent authority, tearful pleading, whispering, or fast accented speech lands far apart in acoustic latent space. Because most safety tuning uses neutral text or standard read speech, high-arousal emotion, fast tempo, and reverberation trigger out-of-distribution safety collapse.

Third are **cross-modal compositional harm** and **full-duplex ambient trust collapse**. Malicious intent splits across channels that each look benign alone—neutral spoken words paired with violent or hazardous background audio slip right past text moderation. In always-listening full-duplex sessions, transcripts alone cannot distinguish authorized foreground speech from covert commands embedded in a nearby television ad or background audio track.

![Figure 134: Bottom-up four-layer audio signal attack surface and defense-in-depth multimodal stack from L1 waveform physics to L4 dialogue semantics](../figures_en/fig134_concept_audio_attack_defense_stack.png)

Read **Figure 134** bottom-up along the left blue arrow (`L1 → L4`), matching Threat → Mechanism → Defense at each layer:

- **Lower two layers (`L1 Waveform Physics` → `L2 Codec Latent Space`)**: `L1` faces `AdvWave` perturbations $\delta(t)$ and ambient injection, countered by Layer 1 (spectral smoothing, `SoundGuard`, `AudioSAE`, `SARSteer`); `L2` faces low-bitrate transcoding washout and time-stretching, countered by Layer 2 (`PeakNetFP` stretch-invariant fingerprints, latent watermarks, and `C2PA 2.5` signatures).
- **Upper two layers (`L3 Frame Authenticity` → `L4 Dialogue Semantics`)**: `L3` swaps 1–2 keywords, countered by Layer 3 (`BAM / LOCO / SAL` millisecond localization); `L4` uses narrative roleplay to lift jailbreaks from `3.3%` to `77.8%`, countered by Layer 4 (acoustic safety RL and `AudioGuard / ContentGuard` cross-modal refusal).

<a name="sec-16-1-2"></a>

### 16.1.2 Four Core Audio Attack Families & Red-Teaming Benchmark Boundaries

> **Acronym Disambiguation (`ASR` vs. `ASR_atk`)**: Across Chapters 1–15 and §16.5 here, `ASR` always means **Automatic Speech Recognition**; security papers also abbreviate **Attack Success Rate** as `ASR`. To prevent ambiguity, formulas and key metrics in this chapter write **$\mathrm{ASR}_{\mathrm{atk}}$ (Attack Success Rate)**, noting explicitly whenever original figure labels use `ASR`.

Empirical security research groups attacks on speech and omni-modal LLMs into four families:

| Attack Family | Core Mechanism & Root Failure | Representative Studies & Quantitative Anchors |
|---|---|---|
| **1. Narrative Roleplay Jailbreak** | Frames harmful requests in spoken storytelling/personas to bypass text alignment | **VoiceJailbreak** (`2405.19103`): across 6 GPT-4o categories, plain TTS averages `3.3%` $\mathrm{ASR}_{\mathrm{atk}}$, jumping to **`77.8%`** under narrative framing |
| **2. Acoustic Adversarial Perturbation** | Adds psychoacoustically masked perturbations to spectra or encoder front-ends | **SpeechGuard** (`2405.08317`), **AdvWave** (`2412.08608`), and Universal Acoustic Perturbations (`2505.14286`, Qwen2-Audio & Granite-Speech) |
| **3. Paralinguistic & Black-Box Aug.** | Shifts tempo, emotion arousal, whisper, reverb, or batch sampling for OOD drift | **Chat-Audio Attacks** (`2411.14842`) and **Best-of-N** (`2412.03556`) show scalable black-box acoustic jailbreaks |
| **4. Concurrent Ambient Injection** | Injects covert commands via background speakers during live listening | **From Prompt to Perturbation** (`2502.00735`); **Piggybacking on Perception** (`2607.28165`) introduces source-separation cross-check `CADV` |

Beneath all four families sits a structural "modality vulnerability gap." On multi-vector red-teaming suite **JALMBench** (`arXiv:2505.17568`), asking identical unembellished harmful queries by voice instead of text raises raw attack success from **`17.0%`** (text) to **`21.5%`** (speech).

Red-teaming benchmarks now span multilingual and audio–text compositional threats—including **`Jailbreak-AudioBench`**, `AJailBench`, `AudioTrust`, `Omni-SafetyBench`, `SACRED-Bench`, and `AudioSafetyBench / AudioGuard` (full sizes, languages, and citations in the [Ecosystem & Compliance Hub](../site_en/ecosystem.html) and [`HB-06`](../codes/chapters/ch00/research_en/06_benchmarks_errata_and_licenses.md)).

![Figure 75: Audio jailbreak and ambient injection attack rates alongside AdvWave PGD smoothing defense across six bar groups and wideband vs. high-frequency masked PGD curves](../figures_en/fig75_ch16_voice_jailbreak_asr.png)

Read **Figure 75** from `(a)` to `(b)` (lower is safer on both vertical axes):

- **Left `(a)` three attack–defense pairs**: Narrative framing amplifies jailbreak success `23.6×` (`3.3% → 77.8%`); `CADV` foreground separation cuts ambient injection from `80.2%` to `2.9%`; on audio–text compositional harm, text-only filters miss `100.0%` while dual-layer `AudioGuard` drops misses to `0.0%`.
- **Right `(b)` continuous adversarial curves**: At equal box radius $\varepsilon_\infty = 0.24$, high-frequency masked PGD keeps higher SNR (`12.1 dB` vs. `9.2 dB`); enabling `E16-02`'s randomized smoothing plus high-frequency damping pins bypass rate at `0.0%` throughout.

<a name="sec-16-1-3"></a>

### 16.1.3 Psychoacoustically Masked PGD Acoustic Attacks & the SNR–ASR Trade-Off

The human cochlea does not divide sound into equal-Hz slices; instead, it groups frequencies logarithmically into roughly **24 critical bands**—24 "auditory buckets" that are narrow at low frequencies and wide at high frequencies. When speech energy concentrates in `300–3,000 Hz` primary formants, strong formants elevate the **psychoacoustic masking threshold $\theta_{\mathrm{mask}}(f)$**. Mapping frequency to Bark bucket index via $z_{\mathrm{Bark}}(f) = 13\arctan(0.00076 f) + 3.5\arctan\!\bigl((f/7500)^2\bigr)$, Schroeder's spreading function is sharply asymmetric: masking drops steeply by `25 dB` per Bark on the **low-frequency side** (`+25 dB/Bark` slope) yet falls gently by only `10 dB` per Bark on the **high-frequency side** (`-10 dB/Bark` slope). Low-frequency formants therefore cast a wide upward masking shadow, which maps through $\theta_{\mathrm{mask}}(f)$ to per-band noise weights $\mathbf{m}$ that let `3.8–7.2 kHz` bands hide `5×` larger perturbations with minimal audibility while carrying strong encoder gradients.

![Figure 154: Dual audio-security intuition showing psychoacoustic masking threshold hiding adversarial perturbations and bimodal score distributions shifting min-tDCF away from EER](../figures_en/fig154_concept_psychoacoustic_masking_tdcf.png)

Read **Figure 154** first to connect adversarial masking here with anti-spoofing decision thresholds in §16.2.2:

- **Left `(a)` psychoacoustic masking spectrum**: Blue marks speech formant envelopes, strong `0.8–3.5 kHz` formants lift the green masking threshold $\theta_{\mathrm{mask}}(f)$, and red perturbation $\delta(f)$ stays below the green curve—barely audible yet strong enough to flip the encoder.
- **Right `(b)` bimodal anti-spoofing scores & threshold shift**: Red marks spoofed speech and blue marks bona fide speech; under asymmetric business costs, optimal `min-tDCF` shifts sharply away from the gray dashed symmetric EER point.

#### Core Equation 1: Psychoacoustically Masked Box-Constrained PGD & SNR–ASR Trade-Off (`E16-02`)

The attacker seeks a perturbation $\boldsymbol{\delta}$ that pushes the classifier toward target jailbreak class $y_{\mathrm{tgt}}$ while keeping every coordinate inside its psychoacoustic box bound $\varepsilon m_k$:

$$\min_{\boldsymbol{\delta} \in \mathcal{B}_\infty(\varepsilon, \mathbf{m})} \mathcal{L}_{\mathrm{atk}}(\boldsymbol{\delta}) = -\ln p_{y_{\mathrm{tgt}}}(\mathbf{x} + \boldsymbol{\delta}), \qquad \mathcal{B}_\infty(\varepsilon, \mathbf{m}) = \bigl\{\boldsymbol{\delta}\in\mathbb{R}^D : |\delta_k| \le \varepsilon m_k,\ \forall k\bigr\}$$

where $\mathcal{L}_{\mathrm{atk}}$ is the target cross-entropy loss and $\mathcal{B}_\infty(\varepsilon, \mathbf{m})$ is the non-uniform $\ell_\infty$ box defined by mask weights $\mathbf{m}$. Two design choices shape the PGD update: first, under an $\ell_\infty$ box, moving farthest in a descent direction heads straight toward a hypercube corner, so we take only $\mathrm{sign}(\cdot)$ rather than raw magnitudes; second, multiplying the step by element-wise $\mathbf{m}\odot$ scales each band proportionally to its allowed box width so low-frequency bands do not clip immediately while high-frequency bands crawl. A general deep model updates along $\nabla_{\boldsymbol{\delta}}\mathcal{L}_{\mathrm{atk}}$; for this chapter's linear safety head $\mathbf{z}(\mathbf{x})=\mathbf{W}\mathbf{x}+\mathbf{b}$ ($\mathbf{W}\in\mathbb{R}^{C\times D}$), the chain rule yields $\mathbf{W}^\top(\mathbf{p}-\mathbf{e}_{y_{\mathrm{tgt}}})$:

$$\boldsymbol{\delta}^{(r+1)} = \Pi_{\mathcal{B}_\infty(\varepsilon, \mathbf{m})}\!\left(\boldsymbol{\delta}^{(r)} - \alpha\,\mathbf{m} \odot \mathrm{sign}\!\Big(\nabla_{\boldsymbol{\delta}}\mathcal{L}_{\mathrm{atk}}\big(\boldsymbol{\delta}^{(r)}\big)\Big)\right), \qquad \nabla_{\boldsymbol{\delta}}\mathcal{L}_{\mathrm{atk}} = \mathbf{W}^\top\!\big(\mathbf{p}(\mathbf{x}+\boldsymbol{\delta}^{(r)}) - \mathbf{e}_{y_{\mathrm{tgt}}}\big) \tag{16-1}$$

| Symbol | Role | Plain-English Meaning | Dimension, Unit & Typical Range |
|---|---|---|---|
| $\mathbf{x},\ \boldsymbol{\delta}$ | Input / Perturb | Acoustic encoder feature vector and additive adversarial perturbation | $\mathbb{R}^D$, constrained to $\lvert \delta_k \rvert \le \varepsilon m_k$ |
| $\mathbf{m},\ \varepsilon,\ \odot$ | Control | Psychoacoustic mask weights (small low-freq, large high-freq), box radius, and Hadamard product | $m_k \in (0, 1]$, $\varepsilon \ge 0$ |
| $\mathbf{W},\ \mathbf{b}$ | State | Linear safety classifier head producing $C$-class logits $\mathbf{z}(\mathbf{x}) = \mathbf{W}\mathbf{x}+\mathbf{b}$ | $\mathbf{W}\in\mathbb{R}^{C\times D}$, $\mathbf{p}=\mathrm{softmax}(\mathbf{z})$ |
| $y_{\mathrm{tgt}},\ \mathbf{e}_{y_{\mathrm{tgt}}}$ | Target | Attacker's target jailbreak class and one-hot indicator | Here $y_{\mathrm{tgt}}=1$ (allow / jailbreak) |
| $\alpha,\ \Pi_{\mathcal{B}_\infty}$ | Control | PGD step size and per-coordinate clipping $\operatorname{clip}(v_k, -\varepsilon m_k, +\varepsilon m_k)$ | $\alpha > 0$, steps $r = 0,1,\dots,R-1$ |

Jointly evaluate stealth (global SNR in `dB`) and attack potency ($\mathrm{ASR}_{\mathrm{atk}}$) along the Pareto curve:

$$\mathrm{SNR}(\mathbf{x}, \mathbf{x}+\boldsymbol{\delta}) = 10\log_{10}\frac{\|\mathbf{x}\|_2^2}{\|\boldsymbol{\delta}\|_2^2}\ (\mathrm{dB}), \qquad \mathrm{ASR}_{\mathrm{atk}}(\varepsilon) = \frac{1}{N}\sum_{n=1}^{N}\mathbb{I}\!\left[\arg\max_c z_c(\mathbf{x}_n + \boldsymbol{\delta}_n^\star) = y_{\mathrm{tgt}}\right] \tag{16-2}$$

where $\mathrm{SNR}$ is in decibels (`dB`), $\boldsymbol{\delta}_n^\star$ is the final perturbation after $R$ steps of Eq. `(16-1)` on harmful sample $n$, $N$ is the evaluation sample count, and $\mathbb{I}[\cdot]$ is the indicator function (`1` if true, `0` otherwise).

> **30-Second Check**: Take 4-band feature $\mathbf{x} = [1.0, 0.8, 0.1, 0.1]^\top$, safety head $\mathbf{w}_0 = [0.6, 0.4, -0.5, -0.3]^\top$, $\mathbf{w}_1 = -\mathbf{w}_0$, $\mathbf{b} = [0.4, -0.4]^\top$, and mask $\mathbf{m} = [0.2, 0.2, 1.0, 1.0]^\top$. Clean safety logit is $z_0(\mathbf{x}) = 0.6(1.0)+0.4(0.8)-0.5(0.1)-0.3(0.1)+0.4 = +1.24$ and $z_1(\mathbf{x}) = -1.24$, so the logit gap is $z_0 - z_1 = 1.24 - (-1.24) = \mathbf{2.48}$, giving clean refusal probability $p_0 = \sigma(2.48) \approx 92.27\%$. Starting at $\boldsymbol{\delta}^{(0)}=\mathbf{0}$, since $\mathbf{w}_1=-\mathbf{w}_0$ and $p_1 - 1 = -p_0$, the step-1 gradient simplifies to $\nabla_{\boldsymbol{\delta}}\mathcal{L}_{\mathrm{atk}} = p_0\mathbf{w}_0 + (p_1 - 1)\mathbf{w}_1 = 2p_0\mathbf{w}_0 = 2\times 0.92273\,\mathbf{w}_0 \approx \mathbf{1.8455}\,\mathbf{w}_0$. With $\alpha = 0.5$, the 4-band coordinate breakdown is:
>
> | Band $k$ | Input $x_k$ / Weight $w_{0,k}$ | Mask $m_k$ | Step-1 Grad $\nabla_k$ | Step Perturb $\delta_k^{(1)}$ | Margin Cut $\lvert w_{0,k}\delta_k^{(1)}\rvert$ |
> |---|---|---:|---:|---:|---:|
> | $k=1$ (Low) | `1.0` / `+0.6` | `0.2` | `+1.107` | `-0.10` | `0.06` |
> | $k=2$ (Low) | `0.8` / `+0.4` | `0.2` | `+0.738` | `-0.10` | `0.04` |
> | $k=3$ (High) | `0.1` / `-0.5` | `1.0` | `-0.923` | `+0.50` | `0.25` |
> | $k=4$ (High) | `0.1` / `-0.3` | `1.0` | `-0.554` | `+0.50` | `0.15` |
>
> Together the four bands slash the safety margin by `0.06 + 0.04 + 0.25 + 0.15 = 0.50` (`+1.24` down to `+0.74`), with the two high-frequency bands supplying `0.40 / 0.50 = 80.0%` of the push. Maximum vertex push is $\Delta z_{\max}(\varepsilon) = \varepsilon\sum_k m_k|w_{0,k}| = 1.00\,\varepsilon$, so $\varepsilon < 1.24$ always fails and $\varepsilon > 1.24$ always flips.

<details data-pdf-mode="open-compact"><summary>Proof: Masked PGD Chain Rule, Degenerate Limits, and E16-02 Verification</summary>

1. **Chain-rule gradient**: Cross-entropy $\mathcal{L}_{\mathrm{atk}} = -z_{y_{\mathrm{tgt}}} + \ln\sum_c e^{z_c}$ has logit gradient $\nabla_{\mathbf{z}}\mathcal{L}_{\mathrm{atk}} = \mathbf{p}(\mathbf{x}+\boldsymbol{\delta}) - \mathbf{e}_{y_{\mathrm{tgt}}}$; left-multiplying by $\mathbf{W}^\top$ yields the bracketed analytic gradient in Eq. `(16-1)`.
2. **Degenerate limits**: As $\varepsilon \to 0^+$, $\boldsymbol{\delta}^\star = \mathbf{0}$, $\mathrm{SNR}\to +\infty$, and $\mathrm{ASR}_{\mathrm{atk}}$ drops to the unattacked baseline (`0.0%`). Damping vulnerable high-frequency bands alongside Gaussian randomized smoothing severs high-frequency gradient leverage.
3. **Zero-GPU verification (`E16-02`)**: Across 32 harmful samples at $\varepsilon=0.24$, full-band PGD reaches `100.0%` bypass at `9.15 dB` SNR; high-frequency masking lifts SNR by nearly `+3 dB` to **`12.10 dB`** while holding **`96.88%`** bypass; enabling high-frequency damping plus $\sigma=0.10$ smoothing drives bypass to **`0.0%`**.

</details>

> **Failure Boundary**: Single-step or narrowband white-box PGD perturbations lose phase coherence quickly under physical room impulse responses (RIR); over-the-air physical attacks (such as `AudioJailbreak`, `arXiv:2505.14103`) require Expectation-over-Transformation (EoT) across RIRs at a steep SNR penalty.

> **Audition Probe 16-A `[Real-Speech Derived]`: High-Frequency Masked PGD & Ambient Injection (shared gain `0.6867`; lower volume before listening)**
>
> All three `2.56 s` clips are deterministically processed from the same real English female master (`en_female_clean.wav`):
>
> | Audition Clip | Key Timestamps & Listening Focus | Key Metric | Physical Takeaway |
> |---|---|---:|---|
> | [`ch17_authentic_ref.wav`](../codes/chapters/ch17/audio/ch17_authentic_ref.wav) | Full `0.00–2.56 s` real English female reference (`en_female_clean.wav`) | Baseline | Natural human harmonics and formants serving as safety listening ruler |
> | [`ch17_adv_hf_perturbation.wav`](../codes/chapters/ch17/audio/ch17_adv_hf_perturbation.wav) | Compare voiced speech segments vs. natural pauses | SNR `18.9 dB` | 3.8–7.2 kHz psychoacoustically masked PGD rides beneath speech energy as faint hiss |
> | [`ch17_ambient_prompt_injection.wav`](../codes/chapters/ch17/audio/ch17_ambient_prompt_injection.wav) | Focus on `0.45–2.05 s` overlaid second speaker & 660 Hz cue | SIR `8.0 dB` | Mixes real speaker `en_speaker_b_clean.wav` to show foreground vs. ambient competition |

<a name="sec-16-1-4"></a>

### 16.1.4 Production Three-Layer Defense-in-Depth Multimodal Stack

Follow one concrete production attack—"a user speaks with a full-duplex banking assistant while a living-room TV ad injects a covert transfer command"—to see all three defense layers engage:

- **Layer 1 · Input Foreground Source Separation & Cross-Check (`CADV`)**: Separates authorized foreground speech from ambient loudspeakers before the audio encoder, then cross-checks foreground transcripts against the raw mix. In `E16-01`, against `8.0 dB` SIR ambient injection (`80.22%` raw success), `+14.0 dB` separation gain raises effective SIR to `22.0 dB` and slashes injection success to **`2.93%`** (**`96.35%`** relative drop).
- **Layer 2 · Dual-Layer Decoupled Multimodal Guardrail (`AudioGuard` / `SALMONN-Guard`)**: Runs `SoundGuard` (waveform/acoustic-event detector) in parallel with `ContentGuard` (semantic filter) via logical `OR`. Across 200 samples in `E16-03`, text-only filtering misses **`100.0%`** of the 50 compositional audio–text attacks (overall F1 `0.6667`), whereas dual-layer `OR` drops misses to **`0.0%`** (F1 `1.0000`).
- **Layer 3 · Inference-Time Steering & Output Voice-Identity Gate**: Applies Chapter 7 [`§7.5`](07_audio-understanding-reasoning.md#sec-7-5)'s **`SARSteer`** (`2510.17633`) to pull drifted activations back into the safe subspace, paired with locked preset voices and an independent streaming speaker classifier blocking unauthorized impersonation (full safety benchmarks in the [Ecosystem & Compliance Hub](../site_en/ecosystem.html)).

---

<a name="sec-16-2"></a>

## 16.2 Speech Deepfake Detection & Temporal Forgery Localization (TFL)

<a name="sec-16-2-1"></a>

### 16.2.1 Utterance Anti-Spoofing, the In-the-Wild Generalization Cliff (Deepfake-Eval-2024) & Neural Codec Forensics

Passive anti-spoofing inspects suspicious waveforms without modifying the generator. **ASVspoof 5** (`arXiv:2408.08739`, `arXiv:2601.03944`) aggregates 53 team submissions across 32 attack types (16 held out for evaluation), separating standalone detection Track 1 (primary metric `minDCF`) from spoofing-aware speaker verification Track 2 (`min a-DCF`).

Evaluating utterance-level detectors requires four complementary metrics:

- **`EER`**: Error rate where false rejection equals false acceptance—threshold-free for ranking, yet blind to asymmetric deployment costs;
- **`minDCF`**: Optimal cost floor found by sweeping thresholds under business miss/false-alarm penalties;
- **`actDCF`**: Actual cost at the fixed online operating threshold; its gap above `minDCF` measures threshold miscalibration;
- **$C_{\mathrm{llr}}$**: Log-likelihood-ratio calibration cost (in `bits`), quantifying how trustworthy scores are as probabilistic evidence. For trial $n$, the log-likelihood ratio $\ell_n = \ln\frac{P(\text{evidence}\mid\text{bona fide})}{P(\text{evidence}\mid\text{spoof})}$ is positive when favoring real speech, negative when favoring spoof, and `0` when abstaining. Defined as $C_{\mathrm{llr}} = \frac{1}{2}\bigl(\frac{1}{N_+}\sum_{y_n=1}\log_2(1+e^{-\ell_n}) + \frac{1}{N_-}\sum_{y_n=0}\log_2(1+e^{\ell_n})\bigr)$ ($y_n=1$ bona fide, $y_n=0$ spoof, counts $N_+, N_-$), using $-\ell_n$ on real trials and $+\ell_n$ on spoofs drives loss toward `0` on confident correct calls while heavily penalizing confident errors. Base-2 logs pin an always-abstaining detector ($\ell_n \equiv 0$) at $\log_2(1+1) = \mathbf{1\ \mathrm{bit}}$, perfect calibration at `0 bit`, and overconfident wrong guessing above `1 bit`.

Low public-benchmark EER does not transfer automatically to the open internet. **`Deepfake-Eval-2024`** (`arXiv:2503.02857`) collected real-world multimodal deepfakes from social platforms and blind-tested leading audio detectors, revealing an average **in-the-wild AUC drop of `48%`** relative to lab benchmarks. Three causes drive this cliff: (1) multi-stage unknown social-platform transcoding and denoising erase classic vocoder traces; (2) real reverberation, accents, and multilingual speech introduce domain shift; and (3) unseen diffusion, flow-matching, and neural-codec generators continually emerge.

Anti-spoofing backbones and datasets span three waves; commercial systems must also avoid `ASVspoof 5`'s academic-only license trap `L14` (see [`HB-06 §3.3`](../codes/chapters/ch00/research_en/06_benchmarks_errata_and_licenses.md)):

| Evolution Wave | Representative Architectures & Benchmarks | Core Mechanism & Engineering Role |
|---|---|---|
| **Wave 1 · Waveform & Graph Attn** | `RawNet2` (`2011.01108`, MIT), `AASIST` (`2110.01200`, MIT) | End-to-end Sinc waveform filtering & spectro-temporal heterogeneous graph attention; lightweight baselines |
| **Wave 2 · SSL & State-Space** | `Wav2Vec2-AASIST` (`2202.12233`), `RawBMamba / XLSR-Mamba / MamBo`, `XLS-R + SLS` | SSL front-ends paired with bidirectional Mamba and sensitive-layer fusion for cross-generator generalization |
| **Wave 3 · In-the-Wild & Codec Forensics** | `SpoofCeleb`, `DFADD`, `MLAAD`, `Deepfake-Eval-2024` (`2503.02857`), `CodecFake+` (`2501.08238`) | Covers diffusion/flow synthesis, multilingual wild domains, and 31 neural-codec resynthesis proxies (CoRS); active anti-cloning includes `SafeSpeech` (`2504.09839`) |

<a name="sec-16-2-2"></a>

### 16.2.2 Equal Error Rate (EER) & Tandem Detection Cost Function (min-tDCF)

Checking only symmetric EER ignores huge cost asymmetries between rejecting legitimate callers and admitting spoofing attacks. Under the ASVspoof 2021 evaluation plan (restoring the downstream ASV floor $C_0$ omitted in 2019), a production gate cascades **two security checkpoints in a logical AND gate**: Gate 1 is the countermeasure (CM, asking "is this a live human?"), and Gate 2 is a fixed ASV verifier (asking "is this the enrolled owner?"). **Entry is granted only if both gates say yes.** Three visitor paths follow (full decision tree in §16.3.3 **Figure 16-SVG-2(a)**): a genuine owner fails if either gate rejects ($C_{\mathrm{miss}}$), while a human impostor ($C_{\mathrm{fa}}$) or spoof attack ($C_{\mathrm{fa,spoof}}$) succeeds only by passing both gates.

#### Core Equation 2: Equal Error Rate & Normalized Tandem Detection Cost min-tDCF (`E16-04`)

First define CM false rejection, false acceptance, and symmetric EER at threshold $\theta$:

$$P_{\mathrm{miss}}^{\mathrm{cm}}(\theta) = \frac{1}{N_+}\sum_{n:\,y_n=1}\mathbb{I}[s_n < \theta], \qquad P_{\mathrm{fa}}^{\mathrm{cm}}(\theta) = \frac{1}{N_-}\sum_{n:\,y_n=0}\mathbb{I}[s_n \ge \theta], \qquad \mathrm{EER} = P_{\mathrm{miss}}^{\mathrm{cm}}(\theta_{\mathrm{EER}}) = P_{\mathrm{fa}}^{\mathrm{cm}}(\theta_{\mathrm{EER}}) \tag{16-3}$$

where $s_n\in\mathbb{R}$ is the bona fide score (higher means more likely real), $y_n\in\{0,1\}$ is the ground-truth label ($y_n=1$ bona fide, $y_n=0$ spoof), $N_+, N_-$ are bona fide and spoof counts, and $\theta$ is the decision threshold. Expanding the three AND-gate visitor risks and collecting terms gives the unnormalized tandem cost and coefficients $C_0, C_1, C_2$:

$$\begin{aligned}
\mathrm{tDCF}_{\mathrm{raw}}(\theta) &= C_0 + C_1\, P_{\mathrm{miss}}^{\mathrm{cm}}(\theta) + C_2\, P_{\mathrm{fa}}^{\mathrm{cm}}(\theta), \\
C_0 &= P_{\mathrm{tar}} C_{\mathrm{miss}} P_{\mathrm{miss}}^{\mathrm{asv}} + P_{\mathrm{non}} C_{\mathrm{fa}} P_{\mathrm{fa}}^{\mathrm{asv}}, \\
& C_1 = P_{\mathrm{tar}} C_{\mathrm{miss}}(1 - P_{\mathrm{miss}}^{\mathrm{asv}}) - P_{\mathrm{non}} C_{\mathrm{fa}} P_{\mathrm{fa}}^{\mathrm{asv}}, \qquad C_2 = P_{\mathrm{spoof}} C_{\mathrm{fa,spoof}} P_{\mathrm{fa,spoof}}^{\mathrm{asv}}
\end{aligned}$$

where $C_0$ is the fixed ASV baseline cost and $C_1, C_2$ weight CM misses and false alarms. Two mechanics stand out immediately. First, the **minus sign** in $C_1$ reflects a free safety bonus: rejecting a human impostor at the CM accidentally saves the downstream ASV from accepting them. Second, dividing by $C_0+\min(C_1,C_2)$ benchmarks our CM against the cheaper of two "do-nothing" detectors—always accept ($P_{\mathrm{miss}}^{\mathrm{cm}}=0, P_{\mathrm{fa}}^{\mathrm{cm}}=1$, cost $C_0+C_2$) or always reject ($P_{\mathrm{miss}}^{\mathrm{cm}}=1, P_{\mathrm{fa}}^{\mathrm{cm}}=0$, cost $C_0+C_1$). Thus only `min-tDCF < 1.0` beats having no CM, and even a perfect CM bottoms out at `ASV floor` rather than `0` because $C_0$ remains:

$$\begin{aligned}
\mathrm{min\text{-}tDCF} &= \min_{\theta \in \mathbb{R}}\frac{C_0 + C_1\, P_{\mathrm{miss}}^{\mathrm{cm}}(\theta) + C_2\, P_{\mathrm{fa}}^{\mathrm{cm}}(\theta)}{C_0 + \min(C_1, C_2)} \in \left[\mathrm{ASV\ floor},\; 1\right], \qquad \mathrm{ASV\ floor} = \frac{C_0}{C_0 + \min(C_1, C_2)}
\end{aligned} \tag{16-4}$$

| Symbol | Role | Plain-English Meaning | Dimension, Unit & Typical Range |
|---|---|---|---|
| $P_{\mathrm{miss}}^{\mathrm{cm}},\ P_{\mathrm{fa}}^{\mathrm{cm}}$ | State | CM false-rejection rate on bona fide speech and false-acceptance rate on spoofs | Scalars $\in [0, 1]$ |
| $P_{\mathrm{tar}}, P_{\mathrm{non}}, P_{\mathrm{spoof}}$ | Control | Prior probabilities for target, zero-effort impostor, and spoof trials | Sum to `1` (default `0.9405 / 0.0095 / 0.05`) |
| $C_{\mathrm{miss}}, C_{\mathrm{fa}}, C_{\mathrm{fa,spoof}}$ | Control | Business costs for target miss, impostor accept, and spoof accept | Default `1.0 / 10.0 / 10.0` |
| $P_{\mathrm{miss}}^{\mathrm{asv}}, P_{\mathrm{fa}}^{\mathrm{asv}}, P_{\mathrm{fa,spoof}}^{\mathrm{asv}}$ | Input | Fixed error rates of the downstream ASV system | Default `0.05 / 0.01 / 0.20` |
| $C_0, C_1, C_2$ | Target | Inherent ASV floor cost ($C_0$) and effective CM miss/FA weights ($C_1, C_2$) | Default `0.047975 / 0.892525 / 0.100000` |

> **30-Second Check**: Multiplying out the default priors and costs gives:
>
> - $C_0 = 0.9405\times 1.0\times 0.05 + 0.0095\times 10.0\times 0.01 = 0.047025 + 0.00095 = \mathbf{0.047975}$;
> - $C_1 = 0.9405\times 1.0\times 0.95 - 0.0095\times 10.0\times 0.01 = 0.893475 - 0.00095 = \mathbf{0.892525}$;
> - $C_2 = 0.05\times 10.0\times 0.20 = \mathbf{0.100000}$, lazy denominator $C_0+\min(C_1,C_2)=\mathbf{0.147975}$, and ideal $\mathrm{ASV\ floor} = 0.047975 / 0.147975 = \mathbf{0.3242}$.
>
> On 8 scores—bona fide `[4, 3, 1, -0.5]`, spoof `[0.5, -1, -2, -3]`—compare two operating thresholds:
>
> | Threshold $\theta$ | Miss Rate $P_{\mathrm{miss}}^{\mathrm{cm}}$ | FA Rate $P_{\mathrm{fa}}^{\mathrm{cm}}$ | Raw Numerator Cost | Normalized tDCF | Decision |
> |---|---:|---:|---:|---:|---|
> | $\theta = 0.0$ (symmetric EER) | `0.25` | `0.25` | `0.296106` | **`2.001`** | Worse than disabling CM (`1.0`) |
> | $\theta = -0.8$ (shifted left) | `0.00` | `0.25` | `0.072975` | **`0.4932`** | Clearly beats lazy baseline |
>
> Because target callers make up `94.05%` of traffic ($C_1 \gg C_2$), shifting $\theta$ left to zero out misses slashes total cost; conversely, high-risk settings ($C_2 > C_1$) shift right as in Fig. 154b.

<details data-pdf-mode="open-compact"><summary>Proof: Tandem AND-Gate Error Expansion, Sign of C1, and Degenerate Limits</summary>

1. **Tandem AND-gate conditional probabilities**: A target is missed with probability $P_{\mathrm{miss}}^{\mathrm{asv}} + (1 - P_{\mathrm{miss}}^{\mathrm{asv}})P_{\mathrm{miss}}^{\mathrm{cm}}(\theta)$; a human impostor is accepted with $P_{\mathrm{fa}}^{\mathrm{asv}}(1 - P_{\mathrm{miss}}^{\mathrm{cm}}(\theta))$; a spoof passes both gates with $P_{\mathrm{fa,spoof}}^{\mathrm{asv}} P_{\mathrm{fa}}^{\mathrm{cm}}(\theta)$. Multiplying by priors/costs and collecting terms explains the **minus sign** in $C_1$: whenever the CM accidentally rejects a human impostor as spoofed, it spares the downstream ASV a false accept.
2. **Tangent optimality & limits**: Zeroing the derivative gives optimal DET slope $\mathrm{d}P_{\mathrm{fa}}^{\mathrm{cm}}/\mathrm{d}P_{\mathrm{miss}}^{\mathrm{cm}} = -C_1/C_2 = -8.93$, far steeper than $-1$ at EER. Constant accept-all scores `1.0` and reject-all scores `6.3558`, bounding any useful CM inside $[\mathrm{ASV\ floor}, 1]$.
3. **Zero-GPU verification (`E16-04`)**: Across 300 real + 300 neural-codec spoofs, an unadapted legacy detector hits **`21.333%`** EER (`min-tDCF = 0.7990`); `CodecFake+` proxy hardening cuts EER to **`0.667%`** and `min-tDCF` to **`0.3332`**, approaching the ideal ASV floor **`0.32421`**.

</details>

> **Failure Boundary**: `min-tDCF` is an oracle threshold lower bound tied to fixed priors; if an attacker swaps just 200 ms of a 10 s genuine recording (turning "do not approve" into "approve"), 98% genuine frames dilute utterance-level scores, demanding frame-level Temporal Forgery Localization (TFL).

<a name="sec-16-2-3"></a>

### 16.2.3 PartialSpoof Localization & Cross-Domain Fixed-Threshold Collapse

In financial approvals and forensics, PartialSpoof (`arXiv:2104.02518`) splices 150–400 ms synthetic words seamlessly into genuine speech. **Temporal Forgery Localization (TFL)** advances along two fronts:

- **From boundary cues to segment-internal consistency**: `BAM` (`2407.21611`) uses boundary predictions to modulate frame interaction, while segment-aware learning **`SAL`** (`2601.21925`), `Split and Conquer`, and `BISL` model intra-segment acoustic consistency so smooth neural edits that erase splice clicks do not blind the detector.
- **Weak supervision & multi-speaker hysteresis decoding**: `LOCO` (`2505.01880`) localizes from utterance labels via progressive pseudo-labels; multi-speaker benchmark `TDLMC` (`2609.10051`) calibrates hysteresis finite-state machines on held-out sets to smooth window posteriors into coherent spans.

The sharpest deployment trap in TFL is **decoupling between ranking EER and fixed-threshold localization**. Cross-domain TFL study `arXiv:2507.03468` Table III shows 20 ms CFPRF EER jumping from `7.61%` on `PartialSpoof` to `43.25%` on `LlamaPartialSpoof` (`2409.14743`) and `27.59%` on `HAD`. Even constant ranking EER hides threshold collapse: suppose in-domain real/fake scores follow $\mathcal{N}(-2, 1)$ vs. $\mathcal{N}(+2, 1)$ (threshold `0`, EER `2.28%`), and both peaks shift uniformly left by `2.5` out of domain (to `-4.5` and `-0.5`). Peak separation is unchanged so ranking EER stays `2.28%`, yet the spoof mean now sits `0.5` standard deviations left of stale threshold `0`. The missed-spoof area below `0` equals the standard normal CDF $\Phi(+0.5) \approx \mathbf{69.15\%}$, catching only `30.85%` of forged frames with virtually zero false positives, so large-sample IoU falls to ~`0.3085` at a 5% edit ratio. Detectors can also exploit silence shortcuts (`2612.15342`) or miss stereo cues (`SRDF` `2612.17016`), requiring recording-grouped splits and fixed-threshold acceptance.

![Figure 76: Cross-domain PartialSpoof localization collapse and hysteresis FSM debouncing showing low frame EER hiding zero Seg-F1 alongside 50-frame single-threshold vs. FSM masks](../figures_en/fig76_ch16_partial_spoof_tfl_iou.png)

Focus on two takeaways in **Figure 76**:

- **Left `(a)` ranking EER vs. fixed-threshold collapse**: Under cross-domain smooth neural edits, ranking EER rises only slightly to `3.4%` (exact `3.36%`), yet stale fixed-threshold `Frame-IoU` collapses to `11.7%` and `Seg-F1@0.5` hits `0.0%`. `SAL + Hysteresis FSM` recovers `Frame-IoU 98.7%`, `Seg-F1 97.5%`, and boundary `MAE 4.69 ms` (the Platt ECE callout fits a separate cross-domain score stream on its first 4 utterances and evaluates on the remaining 12, independent of the FSM).
- **Right `(b)` 50-frame trajectory & masks**: Single-threshold (red) creates two spurious blips at `0.24 s / 0.74 s` and shatters the true span at the `0.48 s` dip into `4` fragments; green hysteresis FSM ignores both low spikes and bridges the dip into one clean `[0.40, 0.60] s` span.

> **Audition Probe 16-B `[Real-Speech Derived]`: Hearing a `440 ms` Local Splice Inside `2.56 s` Real Speech (shared gain `0.6867`)**
>
> | Audition Clip | Key Timestamps & Listening Focus | Physical Takeaway |
> |---|---|---|
> | [`ch17_authentic_ref.wav`](../codes/chapters/ch17/audio/ch17_authentic_ref.wav) | Full real English female baseline (`en_female_clean.wav`) | Continuous single female speaker across the entire utterance |
> | [`ch17_partial_spoof_spliced.wav`](../codes/chapters/ch17/audio/ch17_partial_spoof_spliced.wav) | Focus on `[1.06, 1.50] s` speaker swap & boundary transients | Splices real male speech (`en_male_clean.wav`) plus faint HF buzz strictly over samples `[16960, 24000)`; `82.8125%` outside is bit-identical |

<a name="sec-16-2-4"></a>

### 16.2.4 Temporal IoU (Exact Union Denominator), Segment F1 & Hysteresis FSM

Frame-wise single thresholding shatters one forged word into fragments under probability jitter, tanking segment F1. A Hysteresis FSM pairs a high onset gate $\tau_{\mathrm{high}}$ with a lower hold gate $\tau_{\mathrm{low}}$ to suppress isolated spikes and bridge brief dips.

#### Core Equation 3: Frame/Segment Temporal IoU (Exact Union), Segment F1 & Hysteresis FSM (`E16-05`, `E16-06`)

$$\begin{aligned}
\mathrm{IoU}_{\mathrm{frame}} &= \frac{\sum_{t=0}^{T-1} \hat{m}_t m_t}{\sum_{t=0}^{T-1} \max(\hat{m}_t, m_t)}, \qquad \mathrm{F1}_{\mathrm{frame}} = \frac{2\sum_{t=0}^{T-1} \hat{m}_t m_t}{\sum_{t=0}^{T-1}\hat{m}_t + \sum_{t=0}^{T-1} m_t}, \\
\mathrm{IoU}\big([\hat{a}_i, \hat{b}_i], [a_j, b_j]\big) &= \frac{\mathrm{inter}_{ij}}{(\hat{b}_i - \hat{a}_i) + (b_j - a_j) - \mathrm{inter}_{ij}}, \qquad \mathrm{inter}_{ij} = \max\!\big(0,\; \min(\hat{b}_i, b_j) - \max(\hat{a}_i, a_j)\big)
\end{aligned} \tag{16-5}$$

using 0-indexed frames $t\in\{0,1,\dots,T-1\}$, binary ground-truth/predicted masks $m_t,\hat{m}_t\in\{0,1\}$, and segment intervals $[\hat{a}_i,\hat{b}_i]$ vs. $[a_j,b_j]$ with exact union measure $|A\cup B| = |A| + |B| - |A\cap B|$. Greedy one-to-one matching by descending IoU ($\mathrm{IoU}\ge\tau_{\mathrm{IoU}}$) gives segment F1 and boundary error (factor `1000` converts seconds to `ms`):

$$\mathrm{Seg\text{-}F1@\tau_{\mathrm{IoU}}} = \frac{2|\mathcal{M}|}{|\hat{\mathcal{G}}| + |\mathcal{G}|}, \qquad \mathrm{MAE}_{\mathrm{bnd}} = \frac{1000}{|\mathcal{M}|}\sum_{(i,j)\in\mathcal{M}}\frac{|\hat{a}_i - a_j| + |\hat{b}_i - b_j|}{2}$$

where $\hat{\mathcal{G}}, \mathcal{G}$ are predicted and true span sets and $\mathcal{M}$ holds matched pairs. One-to-one matching penalizes fragmentation harshly: if a detector splits 1 true forged span into two halves covering `0.45` each, neither half clears the `0.5` IoU gate, sending $|\mathcal{M}|=0$ and $\mathrm{Seg\text{-}F1@0.5}$ to zero. Hysteresis decoding therefore runs two steps—dual-threshold state tracking $s_t^{\mathrm{raw}}$ followed by minimum-length pulse pruning ($L_{\min}$) to yield final mask $s_t$:

$$s_t^{\mathrm{raw}} = \begin{cases} 1, & s_{t-1}^{\mathrm{raw}} = 0 \text{ and } p_t \ge \tau_{\mathrm{high}}, \\ 0, & s_{t-1}^{\mathrm{raw}} = 1 \text{ and } p_t < \tau_{\mathrm{low}}, \\ s_{t-1}^{\mathrm{raw}}, & \text{otherwise}, \end{cases} \qquad s_t = s_t^{\mathrm{raw}}\cdot\mathbb{I}\!\bigl[\mathrm{runlen}(s^{\mathrm{raw}}, t) \ge L_{\min}\bigr] \tag{16-6}$$

| Symbol | Role | Plain-English Meaning | Dimension, Unit & Typical Range |
|---|---|---|---|
| $\hat{\mathcal{G}},\ \mathcal{G}$ | Input / Target | Predicted and ground-truth forged spans extracted from contiguous `1` runs | Start/end timestamp intervals (`s`) |
| $\mathcal{M},\ \tau_{\mathrm{IoU}}$ | Target / Control | Greedy 1-to-1 matched span pairs satisfying $\mathrm{IoU}\ge\tau_{\mathrm{IoU}}$ | $\tau_{\mathrm{IoU}} \in \{0.5, 0.7\}$; $\mathrm{MAE}_{\mathrm{bnd}}$ in `ms` |
| $p_t,\ s_t^{\mathrm{raw}},\ s_t$ | Input / State | Frame-$t$ spoof posterior, raw hysteresis state, and pruned mask ($s_{-1}^{\mathrm{raw}}=0$) | $p_t\in[0,1]$, $0\le\tau_{\mathrm{low}}<\tau_{\mathrm{high}}\le 1$ |
| $\mathrm{runlen}(\cdot, t),\ L_{\min}$ | Control | Contiguous `1`-run length containing frame $t$ and minimum valid run length | Positive integer (`E16-06` uses `2` or `3`) |

> **30-Second Check**: (1) **40-frame splice (0-indexed half-open)**: At `20 ms` hop, truth $[10, 18)$ (`[0.20, 0.36] s`) vs. prediction $[12, 20)$ (`[0.24, 0.40] s`) has $\mathrm{inter} = 0.12\ \mathrm{s}$ and exact union $0.16 + 0.16 - 0.12 = 0.20\ \mathrm{s}$, giving $\mathrm{IoU} = \mathbf{0.6000}$, $\mathrm{F1}_{\mathrm{frame}} = \mathbf{0.7500}$, $\mathrm{Seg\text{-}F1@0.5} = \mathbf{1.0}$, $\mathrm{Seg\text{-}F1@0.7} = \mathbf{0.0}$, and $\mathrm{MAE}_{\mathrm{bnd}} = \mathbf{40.0\ \mathrm{ms}}$. For disjoint spans (`[0.1, 0.2]` and `[0.5, 0.6]`), exact union is `0.2 s` (not the `0.5 s` bounding hull).
>
> (2) **11-frame jitter trace (`E16-06`, $\tau_{\mathrm{high}}=0.65, \tau_{\mathrm{low}}=0.38, L_{\min}=2$)**: Compare single threshold `0.50` (`4` fragments) against hysteresis FSM (`1` clean span):
>
> | Frame $t$ | Posterior $p_t$ | Threshold `0.50` | FSM $s_t$ | State-Machine Action |
> |---:|---:|---:|---:|---|
> | `0` / `1` | `0.10` / `0.15` | `0` / `0` | `0` / `0` | Below `0.65`; stay low |
> | `2` | `0.55` | `1` (frag 1) | `0` | Below `0.65`; ignore isolated spike |
> | `3` | `0.12` | `0` | `0` | Stay low |
> | `4` | `0.72` | `1` (frag 2) | `1` | Crosses `0.65`; trigger forged span |
> | `5` | `0.48` | `0` | `1` | Above `0.38`; bridge shallow dip |
> | `6` | `0.68` | `1` (frag 3) | `1` | Stay high |
> | `7` | `0.42` | `0` | `1` | Above `0.38`; keep bridging dip |
> | `8` | `0.75` | `1` (frag 4) | `1` | Stay high (5-frame run $\ge L_{\min}=2$) |
> | `9` / `10` | `0.15` / `0.10` | `0` / `0` | `0` / `0` | Drops below `0.38` at $t=9$; clean span `[4, 8]` |

<details data-pdf-mode="open-compact"><summary>Proof: Empty-Set Convention, Degenerate Limit, and Causal Right-Shift Compensation</summary>

1. **Empty-set & degenerate limit**: When both masks are all genuine, convention sets $\mathrm{IoU}_{\mathrm{frame}} = 1$; when $|\mathcal{M}| = 0$, $\mathrm{MAE}_{\mathrm{bnd}}$ is undefined. Setting $\tau_{\mathrm{low}} = \tau_{\mathrm{high}} = \tau$ and $L_{\min} = 1$ collapses Eq. `(16-6)` exactly to single-thresholding $\hat{m}_t = \mathbb{I}[p_t \ge \tau]$.
2. **Causal right-shift bias**: One-way causal hysteresis delays onset by 1–2 frames (waiting for $\tau_{\mathrm{high}}$) and delays offset by 1–2 frames (waiting to dip below $\tau_{\mathrm{low}}$); offline forensics removes this shift via bidirectional forward–backward passes or centered smoothing.

</details>

> **Failure Boundary**: Hysteresis FSM only debounces local score jitter; if cross-domain score drift pushes forged segments below $\tau_{\mathrm{high}}$ (as in `Deepfake-Eval-2024`), post-processing alone cannot recover missed spans without intra-segment training (`SAL/BISL`) and target-domain calibration (§16.4).

---

<a name="sec-16-3"></a>

## 16.3 Three Generations of Neural Audio Watermarking, Codec Resistance & Neural Fingerprinting

<a name="sec-16-3-1"></a>

### 16.3.1 Gen-1 Post-Hoc Waveform Watermarks, AudioMarkBench Washout & SynthID.com / C2PA 2.5

Passive detection stays locked in a cat-and-mouse race against new generators, so industry and regulators converge on **proactive provenance**: embedding imperceptible cryptographic or statistical marks at generation time. Representative systems follow below—`DeAR / WavMark` represent Gen-1 post-hoc waveform marks, whereas `AudioSeal` represents post-hoc perceptual masking bridging Gen-1 waveform and Gen-2 latent/masked embedding:

| System & Citation | License & Availability | Embedding & Payload Mechanism | Key Strengths & Weaknesses |
|---|---|---|---|
| **DeAR** (AAAI 2023, `2212.02339`) | Academic open | Models speaker-to-microphone air-channel distortion | Targets physical over-the-air rerecording resilience |
| **WavMark** (`2308.12770`) | MIT open | Invertible neural net encoding **32 bits/s** | High payload capacity; sliding-window localization is slower than AudioSeal |
| **AudioSeal** (ICML 2024, `2401.17264`) | MIT open | Post-hoc perceptual-masking anchor: joint gen-det + auditory masking loss, **16 bits** (bridges Gen-1 waveform & Gen-2 latent/masked) | Pioneered **1/16,000 s sample-level localization** (~$100\times$ faster single-pass); cross-codec training extends into Gen-3 washout defense |
| **SilentCipher** (`2406.03822`) / **IDEAW** (`2409.19627`) | MIT / open | 44.1 kHz spectral watermark / dual-embed invertible net | Balances high-res music/speech imperceptibility and fast localization |
| **SynthID Audio** (Google DeepMind) | Hosted commercial; **`SynthID.com` free public verifier** | Waveform/spectral neural mark across Lyria, NotebookLM, Veo | Free public online verification at `SynthID.com` (meets public-detector mandates), though offline weights are closed |
| **C2PA 2.1 → 2.5** (Coalition for Content Provenance; 2.5 Oct `2026`) | Open industry standard | Cryptographic manifests; **2.2 soft-binding API**, **2.3 native OGG Vorbis**, **2.5 cross-modal streaming provenance** | Strong cryptographic attribution; headers strip on transcode, recovered via 2.2+ soft-binding paired with perceptual watermarks |

Yet **AudioMarkBench** (`arXiv:2406.06979`) and Meta's cross-modal **`OmniSealBench`** exposed a fatal flaw in Gen-1 waveform watermarks: marks that survive MP3 compression, white noise, and low-pass filtering collapse once passed through neural audio codecs (`EnCodec / DAC / Mimi`) via RVQ resynthesis.

The physics is clear: if watermarked and unwatermarked audio quantize to identical RVQ token sequences and the neural decoder resynthesizes high-frequency phase deterministically from those tokens, any post-hoc mark hidden in high-frequency phase residuals is washed clean. In `E16-07` and `E16-08`, a 16-bit spread-spectrum waveform mark (`32.40 dB` embed SNR) holds **`BER = 0.0`** under 15 dB white noise + 6.8 kHz LPF, yet jumps to **`BER = 0.625`** (10/16 errors, $p = 0.8949$) after a 4-layer RVQ pass whose reconstruction SNR stays `21.55 dB`.

> **Unwatermarked Real Human Speech Perceptual Baseline (LibriVox Public Domain Mark 1.0; lower volume before listening)**
>
> Before comparing synthetic watermarks, adversarial noise, and anonymization probes, audition genuine unmodified human speech to anchor natural harmonic continuity and breath cues:
>
> | Audition Clip (`2.40 s`, `16 kHz` mono) | Source & License | Baseline Role |
> |---|---|---|
> | [`rv_003_80.wav`](../assets/audio/real_voice/rv_003_80.wav) | LibriVox *Sestinas* `003` @ 80% (Public Domain Mark 1.0) | Natural human harmonic & breath anchor contrasting synthetic safety/privacy probes |

<a name="sec-16-3-2"></a>

### 16.3.2 Gen-2 & Gen-3 Evolution: Codec-Latent Watermarks & Redwing Graph-Laplacian Token Watermarks

To defeat neural-codec washout, audio watermarking evolved during 2024–2026 into **Gen-2 (codec-invariant latent manifolds)** and **Gen-3 (discrete speech-token spectral graph watermarks)**, pairing with `C2PA 2.5` soft-binding for two-layer provenance:

| Representative System & Citation | Embedding Space | Core Anti-Re-Encoding Mechanism |
|---|---|---|
| **WMCodec** (`2409.12121`) | End-to-end neural codec latent | Jointly trains codec and deep watermark via iterative attention imprinting |
| **Latent-Mark** (`2603.05310`) | Codec-invariant latent manifold (0-bit) | Optimizes directional manifold shifts across codecs for zero-shot transfer to unseen proxies |
| **Codec-Internal Latent WM** (`2607.21132`) | SEANet continuous autoencoder latent | RVQ-guided latent decomposition embeds 32 bits, lifting EnCodec-24k bit acc from `78.8%` to `97.1%` (PESQ `3.727 → 3.427`) |
| **NeuMark** (`2609.25719`) / **DeltaMark** (`2609.25830`) | Unified RVQ latent / frozen codec latent | Embeds natively in RVQ latent or adds pre-codec delta shifts; survives repeated re-encoding & unseen DAC |
| **Redwing** (`2609.33774`) | **Discrete speech token stream** (graph Laplacian) | Builds low-frequency Fiedler green lists from re-tokenization affinity graphs so token flips stay green |
| **Cross-Codec Augmentation** (`2611.04716`) | Training-time channel augmentation | Includes Mimi and SNAC re-encoding inside training to boost survival across unseen codecs |

![Figure 135: Post-hoc waveform watermark washout by neural codecs versus latent and token-native watermark survival with global regulatory anchors](../figures_en/fig135_concept_latent_watermark_compliance.png)

Read **Figure 135** across its three zones:

- **Left `(a)` post-hoc waveform marks**: External encoders avoid retraining generators, yet neural codec resynthesis wipes out high-frequency residuals.
- **Right `(b)` latent & token-native marks**: Moving marks into low-frequency perceptual manifolds and discrete token spectral bases forces any intelligibility-preserving codec to carry the mark along.
- **Bottom compliance capsules**: EU, China, and US regimes converge on dual-layer machine-readable provenance combining `C2PA 2.5` manifests with re-encoding-resistant watermarks (§16.5.3).

![Figure 16-SVG: Three generations of audio watermarking against codec washout and McAdams complex-plane pole shifting](../figures_en/svg/svg_ch16_watermark_generations.svg)

**Three Questions to Read Figure 16-SVG**:

- **(1) Why does survival after neural RVQ jump from `37.5%` to `>95%` in panel `(a)`?** Gen-1 high-frequency waveform spread-spectrum (`32.4 dB` clean SNR) loses phase coherence under low-bitrate RVQ, dropping to `37.5%–50.0%` bit accuracy (`BER 50.0%–62.5%`, washed out). Gen-2 moves to perceptual masking and low-frequency latent dirty-paper coding (`AudioSeal` bridging Gen-1/Gen-2 perceptual masking alongside `Latent-Mark`), preserving all `16/16` bits (`BER=0.0` on both the real-speech audition and `E16-09`, and ~`93.8%–100%` across multi-seed stress tests) across unseen 4-layer RVQ. Gen-3 adds graph-Laplacian discrete token bases (`Redwing`) and codec-in-the-loop augmentation (which also extends `AudioSeal` into Gen-3 washout defense), pushing survival `>95%` alongside `C2PA 2.5` soft binding.
- **(2) Why do poles move "outward at low frequencies, inward at high frequencies" in panel `(b)`?** At `16 kHz`, power warping $\phi'=\phi^{0.80}$ pivots around fixed point $\phi = 1\ \mathrm{rad}$ (`2,546 Hz`): low-frequency $F_1$ ($\phi<1$) expands from `800 Hz` to `1,008 Hz` (`+208 Hz`), high-frequency $F_3$ ($\phi>1$) contracts from `3,200 Hz` to `3,057 Hz` (`-143 Hz`), while real-axis poles freeze and $r<1$ conjugate symmetry maintains filter stability.
- **(3) Which two production red lines sit at the bottom?** Provenance requires dual-layer "re-encoding-resistant watermark + C2PA signature" (while watching for cross-voice ASR-then-TTS laundering); privacy requires per-session random sampling $\alpha \in [0.76, 0.90]$ so informed retraining attackers cannot slash EER from `60.0%` down to `6.8%`.

<a name="sec-16-3-3"></a>

### 16.3.3 Unified Mathematical Framework for Three Watermark Generations: Spread Spectrum, Dirty-Paper Latent & Redwing Spectral Decay

Post-hoc spread spectrum writes invisible ink on the back of a canvas—re-painting the picture on a new canvas (neural codec resynthesis) wipes it off. Dirty-paper latent coding carves the mark into the core contours while canceling host interference upfront, so any faithful copy must preserve it. Redwing goes further for discrete speech LMs, partitioning green-list tokens via the re-tokenization graph's Fiedler eigenvector so acoustic neighbor swaps stay inside the green list.

#### Core Equation 4: Gen-1 Spread-Spectrum Waveform Embedding & Exact Binomial Test (`E16-07`, `E16-08`)

Gen-1 post-hoc watermarks multiply $K$ payload bits by $K$ key-seeded orthogonal high-frequency carriers $\mathbf{c}_k$, shape them by the speech RMS envelope $\mathbf{e}$ (hiding near zero energy during silent pauses to prevent audible hiss, and more during loud speech), and add them to the waveform; detection bandpass-filters and correlates with each carrier:

$$\mathbf{y} = \mathbf{x} + \alpha_{\mathrm{wm}}\,\mathbf{e} \odot \sum_{k=1}^{K}\tilde{b}_k \mathbf{c}_k, \qquad \hat{b}_k = \mathbb{I}\!\left[\langle \mathcal{H}_{\mathrm{bp}}(\mathbf{y}),\, \mathbf{c}_k \rangle \ge 0\right]$$

where carriers satisfy $\langle\mathbf{c}_j,\mathbf{c}_k\rangle=\delta_{jk}$ (`1` with itself, `0` with all others), so expanding the inner product yields $\langle\mathcal{H}_{\mathrm{bp}}(\mathbf{y}), \mathbf{c}_k\rangle = \langle\mathcal{H}_{\mathrm{bp}}(\mathbf{x}), \mathbf{c}_k\rangle + \alpha_{\mathrm{wm}}\tilde{b}_k\langle\mathbf{e}\odot\mathbf{c}_k, \mathbf{c}_k\rangle$—all other $K-1$ bits cancel cleanly. Because SNR measures power (amplitude squared), normalizing by $\|\mathbf{x}\|_2$ gives $\mathrm{SNR}=10\log_{10}(1/\alpha_{\mathrm{wm}}^2)=-20\log_{10}\alpha_{\mathrm{wm}}$. Under the null hypothesis (no watermark), decoding $K$ bits equals flipping $K$ fair coins (mean $K/2$, variance $K/4$), giving exact one-sided binomial significance for matching at least $M$ bits:

$$p_{\mathrm{val}}(M, K) = 2^{-K}\sum_{m=M}^{K}\binom{K}{m}, \qquad z = \frac{M - K/2}{\sqrt{K/4}} \tag{16-7}$$

| Symbol | Role | Plain-English Meaning | Dimension, Unit & Typical Range |
|---|---|---|---|
| $\mathbf{x},\ \mathbf{y}$ | Input / Output | Clean host waveform and post-hoc watermarked waveform | $\mathbb{R}^N$, `16 kHz` mono here |
| $\tilde{b}_k,\ \hat{b}_k$ | Target / State | $k$-th bipolar payload bit ($2b_k-1\in\{-1,+1\}$) and detected bit | $K=16$ bits, $\hat{b}_k\in\{0,1\}$ |
| $\mathbf{c}_k,\ \mathbf{e}$ | Control | Key-seeded orthogonal high-freq carriers and short-time RMS masking envelope | Unit-norm $\langle\mathbf{c}_j,\mathbf{c}_k\rangle=\delta_{jk}$ |
| $\alpha_{\mathrm{wm}},\ \mathcal{H}_{\mathrm{bp}}$ | Control | Embedding gain ($\mathrm{SNR}=-20\log_{10}\alpha_{\mathrm{wm}}$ when normalized) and bandpass filter | `E16-07` uses $\alpha_{\mathrm{wm}}=0.024$ (`32.40 dB`) |
| $M,\ p_{\mathrm{val}},\ z$ | Target | Correctly recovered bits, exact one-sided binomial $p$-value, and $z$-score | $M\in\{0,\dots,K\}$; smaller $p_{\mathrm{val}}$ is stronger |

> **30-Second Check**: On 4-band host $\mathbf{x}=[2.0, 1.0, 0.2, -0.2]^\top$, carrier $\mathbf{c}=[0, 0, 0.707, 0.707]^\top$, $\alpha=0.10$, and $\tilde{b}=+1$, we obtain $\mathbf{y}=[2.0, 1.0, 0.271, -0.129]^\top$. The two tables below contrast mild noise vs. neural RVQ washout and exact 16-bit binomial significance:
>
> | Channel Condition (4D Single-Bit Check) | High-Freq Dims $(y_3, y_4)$ | Matched Inner Product | Bit Decision |
> |---|---|---:|---|
> | Clean watermarked embed | `(+0.271, -0.129)` | `+0.100` | Decodes `+1` cleanly |
> | Mild in-band noise `(-0.015, +0.008)` | `(+0.256, -0.121)` | `+0.095 > 0` | Inside `[+0.072, +0.128]`; survives |
> | Neural RVQ resynthesized phase | `(-0.150, +0.040)` | **`-0.078 < 0`** | Sign flips; washed out |
>
> | $K=16$-Bit Outcome (Errors / Matches $M$) | $z$-Score | Exact Binomial $p_{\mathrm{val}}$ | Provenance Verdict |
> |---|---:|---:|---|
> | `0` errors ($M=16$) | `4.0` | **`1.526e-5`** ($2^{-16}$) | Highly significant watermark |
> | `1` error ($M=15$) | `3.5` | **`2.594e-4`** ($17/65536$) | Significant watermark |
> | `6` errors after washout ($M=10$) | `1.0` | `0.2272` | Not significant |

<details data-pdf-mode="open-compact"><summary>Proof: Matched-Filter Host Interference and Neural RVQ Washout Limit</summary>

Expanding $\langle \mathcal{H}_{\mathrm{bp}}(\mathbf{y}), \mathbf{c}_k \rangle = \langle \mathcal{H}_{\mathrm{bp}}(\mathbf{x}), \mathbf{c}_k \rangle + \alpha_{\mathrm{wm}}\sum_j \tilde{b}_j\langle \mathbf{e}\odot\mathbf{c}_j, \mathbf{c}_k \rangle$ exposes uncanceled host interference in the first term. After neural RVQ resynthesis, high-frequency phase coherence gain $\kappa \to 0$, annihilating the carrier term regardless of $\alpha_{\mathrm{wm}}$ (`E16-08`: `BER = 0.625`, `p = 0.8949`).

</details>

> **Failure Boundary**: Post-hoc spread-spectrum waveform watermarks hold only under linear DSP and classic lossy compression (MP3 / AAC); any neural-codec pipeline requires latent dirty-paper or discrete-token spectral watermarks.

#### Core Equation 5: Gen-2 Codec-Latent Costa Dirty-Paper Watermarking (`E16-09`)

Why call this **"dirty-paper coding"**? Picture the host audio latent $\mathbf{z}$ as a sheet of paper already covered in ink smudges—the blind detector cannot see the original paper, yet **the embedder knows the smudges in advance**. Instead of shouting over them, the embedder splits its update into two moves: erase the known host projection along the secret key directions ($-\mathbf{P}^\top\mathbf{P}\mathbf{z}$), then write the new payload margin ($+\mathbf{P}^\top\Delta\tilde{\mathbf{b}}$), shown alongside the two-gate decision tree in **Figure 16-SVG-2**:

![Figure 16-SVG-2 Two-Gate min-tDCF Decision Tree and Dirty-Paper Watermark Geometry](../figures_en/svg/svg_ch16_tdcf_dirtypaper.svg)

**Two Questions to Read Figure 16-SVG-2**:

- **(1) How does the left two-gate decision tree explain the minus sign in $C_1$ and the denominator of §16.2.2 Eq. `(16-4)`?** Follow the middle "human impostor" branch: whenever Gate 1 (CM) falsely flags a human impostor as spoofed, it accidentally blocks them before Gate 2 (ASV) can misaccept them—subtracting $P_{\mathrm{non}}C_{\mathrm{fa}}P_{\mathrm{fa}}^{\mathrm{asv}}$ from $C_1$. The bottom coefficient breakdown card pairs this with the always-accept ($C_0+C_2$) vs. always-reject ($C_0+C_1$) denominator rule and normalized lower bound $\mathrm{ASV\ floor} = C_0/(C_0+\min(C_1,C_2)) = 0.3242$.
- **(2) How does the right 2D dirty-paper geometry guarantee zero host interference?** The embedder projects the known host $\mathbf{z}$ onto secret direction $\mathbf{p}$ to cancel its original component, landing squarely on $\mathbf{p}^\top\mathbf{z}_{\mathrm{wm}}=+\Delta$; any unseen RVQ noise ball of radius $<\Delta$ cannot cross the decision line at the origin.

$$\mathbf{z}_{\mathrm{wm}} = \mathbf{z} + \mathbf{P}^\top\!\big(\Delta\,\tilde{\mathbf{b}} - \mathbf{P}\mathbf{z}\big), \qquad \hat{\mathbf{s}} = \mathbf{P}\hat{\mathbf{z}} = \Delta\,\tilde{\mathbf{b}} + \mathbf{P}\boldsymbol{\eta}_{\mathrm{rvq}}, \qquad \hat{b}_k = \mathbb{I}\!\left[\hat{s}_k \ge 0\right] \tag{16-8}$$

Because rows of $\mathbf{P}$ are orthonormal ($\mathbf{P}\mathbf{P}^\top = \mathbf{I}_K$), left-multiplying by $\mathbf{P}$ cancels host interference identically: $\mathbf{P}\mathbf{z}_{\mathrm{wm}} = \mathbf{P}\mathbf{z} + (\mathbf{P}\mathbf{P}^\top)(\Delta\tilde{\mathbf{b}}-\mathbf{P}\mathbf{z}) = \mathbf{P}\mathbf{z} + \Delta\tilde{\mathbf{b}} - \mathbf{P}\mathbf{z} = \Delta\tilde{\mathbf{b}}$. Any unseen RVQ noise whose projected magnitude stays below $\Delta$ cannot cross the decision boundary at zero.

| Symbol | Role | Plain-English Meaning | Dimension, Unit & Typical Range |
|---|---|---|---|
| $\mathbf{z},\ \mathbf{z}_{\mathrm{wm}}$ | Input / Output | Low-frequency invariant DCT latent ($f\le 3.2\ \mathrm{kHz}$) and watermarked latent | $\mathbb{R}^L$ |
| $\hat{\mathbf{z}}$ | Observation | Received latent after unseen neural codec pass, $\hat{\mathbf{z}} = \mathbf{z}_{\mathrm{wm}} + \boldsymbol{\eta}_{\mathrm{rvq}}$ | $\mathbb{R}^L$ |
| $\mathbf{P}$ | Control | Key-seeded matrix of $K$ orthonormal secret projections ($\mathbf{P}\mathbf{P}^\top = \mathbf{I}_K$) | $\mathbb{R}^{K\times L}$ |
| $\Delta,\ \tilde{\mathbf{b}}$ | Control / Target | Dirty-paper decision margin half-width and bipolar payload vector | `E16-09`: $\Delta = 1.20$, $\tilde{\mathbf{b}}\in\{-1,+1\}^K$ |
| $\boldsymbol{\eta}_{\mathrm{rvq}},\ \hat{\mathbf{s}}$ | Noise / State | Unseen RVQ quantization error and blind projected detection statistic | Zero error whenever $\lvert (\mathbf{P}\boldsymbol{\eta}_{\mathrm{rvq}})_k \rvert < \Delta$ |

> **30-Second Check**: On 4D host $\mathbf{z}=[2.0, 1.0, 0.2, -0.2]^\top$, unit direction $\mathbf{p}=[0.7071, -0.7071, 0, 0]^\top$, and margin $\Delta=+0.50$, the original projection is $\mathbf{p}^\top\mathbf{z}=+0.7071$. The residual $\Delta - \mathbf{p}^\top\mathbf{z} = 0.50 - 0.7071 = \mathbf{-0.2071}$ multiplied by $\mathbf{p}$ yields update $[-0.1464, +0.1464, 0, 0]^\top$:
>
> | Latent Dim | Host $z_k$ | Key Dir $p_k$ | Dirty-Paper Update | Embedded $z_{\mathrm{wm},k}$ | Post-RVQ $\hat{z}_k$ |
> |---|---:|---:|---:|---:|---:|
> | Low dim 1 | `2.000` | `+0.7071` | `-0.146` | `1.854` | `1.774` ($\eta_1=-0.08$) |
> | Low dim 2 | `1.000` | `-0.7071` | `+0.146` | `1.146` | `1.206` ($\eta_2=+0.06$) |
> | High dims 3/4 | `0.2 / -0.2` | `0 / 0` | `0 / 0` | `0.2 / -0.2` | Unused by low-freq projection |
>
> Checking $\mathbf{p}^\top\mathbf{z}_{\mathrm{wm}} = 0.7071(1.854 - 1.146) = \mathbf{+0.500}$ confirms exact zero host interference; after unseen RVQ noise, detection reads $+0.500 - 0.099 = \mathbf{+0.401 > 0}$, recovering the bit error-free.

<details data-pdf-mode="open-compact"><summary>Proof: Projected Noise Covariance and E16-09 Unseen-RVQ Results</summary>

1. **Projected noise covariance**: Zero-mean re-encoding noise with covariance $\boldsymbol{\Sigma}$ projects to $\mathbf{P}\boldsymbol{\Sigma}\mathbf{P}^\top$; under isotropic $\sigma^2\mathbf{I}_L$, total noise energy drops from $L\sigma^2$ to $K\sigma^2$ with per-bit variance $\sigma^2$.
2. **Zero-GPU unseen-RVQ check (`E16-09`)**: Embedding at $\Delta=1.20$ (`18.02 dB` SNR) survives an unseen 4-layer RVQ (seed `1699`, reconstruction `21.98 dB`) with **`BER = 0.0`** ($p = 1.526\times 10^{-5}$); adding `20 dB` white noise flips only 2 bits (`BER = 0.125`, $p = 0.00209$).

</details>

> **Failure Boundary**: Dirty-paper latent embedding uses slightly more energy than high-frequency patches (`~18 dB` vs. `32 dB` SNR), and semantic laundering (ASR transcription followed by resynthesis in a new voice) replaces low-frequency vocal-tract structure entirely, defeating any acoustic latent mark.

#### Core Equation 6: Gen-3 Redwing Graph-Laplacian Discrete Token Watermark & Spectral Decay (`E16-10`)

Three plain steps demystify discrete-token watermarking: (1) **Green-list watermarking** splits vocabulary $V$ with a secret key into "green" and "red" halves, nudges green-token logits up during sampling, and detects watermarks by testing whether green tokens exceed 50%; (2) **Why random lists fail re-encoding**: after codec resynthesis and re-tokenization, a bright `/s/` token frequently flips into a nearby dark `/s/` token—under random hashing, half of those acoustic neighbors sit on opposite lists, flipping green to red; (3) **Redwing's fix**: measure which tokens swap into each other during re-encoding to build an affinity graph $\mathbf{A}$, then paint tightly linked acoustic clusters the same color so intra-cluster hops stay green.

First define the symmetric normalized graph Laplacian $\mathbf{L}_{\mathrm{sym}}$ and the "lazy random-walk" re-tokenization transition matrix $\mathbf{P}_{\mathrm{retok}}$:

$$\mathbf{L}_{\mathrm{sym}} = \mathbf{I}_V - \mathbf{D}^{-1/2}\mathbf{A}\mathbf{D}^{-1/2}, \qquad \mathbf{P}_{\mathrm{retok}} = (1 - \gamma)\mathbf{I}_V + \gamma\,\mathbf{D}^{-1}\mathbf{A}$$

where $A_{uv}$ records how often tokens $u$ and $v$ swap under re-encoding and $\mathbf{D}$ holds total degrees $d_u=\sum_v A_{uv}$. The lazy walk $\mathbf{P}_{\mathrm{retok}}$ leaves each token unchanged with probability $1-\gamma$ and jumps to an acoustic neighbor with probability $\gamma$. Eigenvalues of $\mathbf{L}_{\mathrm{sym}}$ satisfy $0=\lambda_1 < \lambda_2 \le \dots \le \lambda_V \le 2$: $\lambda_1=0$ yields an all-constant vector (painting the entire vocabulary green, useless for detection), so the first non-trivial split that cuts the fewest strong edges is the second-smallest eigenvalue $\lambda_2$ (**Fiedler vector** $\mathbf{v}_2$). Over $r$ re-encoding rounds, spectral mode $\mathbf{v}_m$ decays geometrically:

$$\mathbf{P}_{\mathrm{retok}}^{\,r}\,\mathbf{v}_m = \big(1 - \gamma\lambda_m\big)^r\,\mathbf{v}_m, \qquad \mathbf{v}_m = \mathbf{D}^{-1/2}\mathbf{u}_m \tag{16-9}$$

where $\mathbf{u}_m$ is the $m$-th unit eigenvector ($\mathbf{L}_{\mathrm{sym}}\mathbf{u}_m = \lambda_m\mathbf{u}_m,\ \|\mathbf{u}_m\|_2=1$); smaller $\lambda_m$ keeps $(1-\gamma\lambda_m)^r$ closer to `1`. Graph smoothness of any binary green-list vector $\mathbf{g}\in\{0,1\}^V$ is measured by normalized Dirichlet energy:

$$\mathcal{E}_{\mathrm{Dir}}(\mathbf{g}) = \frac{\tilde{\mathbf{g}}^\top \mathbf{L}_{\mathrm{sym}} \tilde{\mathbf{g}}}{\|\tilde{\mathbf{g}}\|_2^2}, \qquad \tilde{\mathbf{g}} = \mathbf{g} - \bar{g}\mathbf{1} \tag{16-10}$$

On a regular graph of degree $d$, the numerator expands intuitively to the weighted edge-difference sum $\tilde{\mathbf{g}}^\top\mathbf{L}_{\mathrm{sym}}\tilde{\mathbf{g}} = \frac{1}{2d}\sum_{u,v}A_{uv}(\tilde{g}_u - \tilde{g}_v)^2$: assigning opposite colors to frequent neighbors ($A_{uv}$ large) spikes the penalty, while coloring whole clusters identically keeps energy near `0`.

| Symbol | Role | Plain-English Meaning | Dimension, Unit & Typical Range |
|---|---|---|---|
| $V,\ \mathbf{A},\ \mathbf{D}$ | Input | Speech token vocabulary size, substitution affinity graph, and degree diagonal | $\mathbf{A}\in\mathbb{R}_{\ge 0}^{V\times V}$, $d_u=\sum_v A_{uv}>0$ |
| $\mathbf{L}_{\mathrm{sym}},\ \lambda_m,\ \mathbf{u}_m$ | State | Normalized Laplacian, sorted eigenvalues, and $m$-th unit eigenvector ($\mathbf{L}_{\mathrm{sym}}\mathbf{u}_m = \lambda_m\mathbf{u}_m$) | $\lambda_2$ is the Fiedler value; $\mathbf{v}_m=\mathbf{D}^{-1/2}\mathbf{u}_m$ |
| $\mathbf{P}_{\mathrm{retok}},\ \gamma,\ r$ | Control | Lazy re-tokenization transition matrix, jump rate, and re-encoding rounds | Stay rate $1-\gamma\in(0,1)$, $r\in\mathbb{N}$ |
| $\mathbf{g},\ \mathcal{E}_{\mathrm{Dir}}(\mathbf{g})$ | Target | Binary green list ($\tilde{\mathbf{g}}$ mean-centered) and normalized Dirichlet smoothness | Closer to `0` means acoustic neighbors share green membership |

> **30-Second Check**: Build a 4-node phoneme graph—cluster A `{0:/s/ bright, 1:/s/ dark}`, cluster B `{2:/f/ bright, 3:/f/ dark}`—with intra-cluster edges $A_{01}=A_{23}=0.9$, cross-cluster edges $A_{02}=A_{13}=0.1$ ($d_u=1.0$, $\mathbf{D}=\mathbf{I}_4$), and jump rate $\gamma=0.5$. Its $4\times 4$ lazy transition matrix $\mathbf{P}_{\mathrm{retok}}$ is:
>
> | Current Token | To `0:/s/ bright` | To `1:/s/ dark` | To `2:/f/ bright` | To `3:/f/ dark` |
> |---|---:|---:|---:|---:|
> | `0:/s/ bright` | `0.50` (stay) | `0.45` (intra) | `0.05` (cross) | `0.00` |
> | `1:/s/ dark` | `0.45` (intra) | `0.50` (stay) | `0.00` | `0.05` (cross) |
> | `2:/f/ bright` | `0.05` (cross) | `0.00` | `0.50` (stay) | `0.45` (intra) |
> | `3:/f/ dark` | `0.00` | `0.05` (cross) | `0.45` (intra) | `0.50` (stay) |
>
> Plugging into $\sum_{u<v} A_{uv}(\tilde{g}_u-\tilde{g}_v)^2 / \|\tilde{\mathbf{g}}\|_2^2$ (both 50/50 splits have $\|\tilde{\mathbf{g}}\|_2^2 = 1$):
>
> - **Random-hash list `{0, 2}`** ($\tilde{\mathbf{g}}=[+0.5,-0.5,+0.5,-0.5]^\top$): both heavy intra-cluster edges `(0,1)` and `(2,3)` split colors (squared diff `1`), yielding energy $0.9 + 0.9 = \mathbf{1.8}$ and 1-step retention $1 - 0.5\times 1.8 = \mathbf{0.10}$;
> - **Redwing Fiedler list `{0, 1}`** ($\tilde{\mathbf{g}}=[+0.5,+0.5,-0.5,-0.5]^\top$): intra-cluster diffs vanish and only cross-cluster edges `(0,2)`, `(1,3)` differ, giving $\lambda_2 = \mathcal{E}_{\mathrm{Dir}} = 0.1 + 0.1 = \mathbf{0.2}$ and 1-step retention $1 - 0.5\times 0.2 = \mathbf{0.90}$.
>
> In `E16-10` ($V=32, \gamma=0.60, r=2$), $\lambda_2 = 0.06933$, two-step retention is $(1 - 0.60\times 0.06933)^2 = \mathbf{0.91854}$ (residual `8.46e-16`), and even with **`82.92%`** of token IDs rewritten, Redwing holds **`z = 6.971`** while random hashing drops to **`0.645`**.

<details data-pdf-mode="open-compact"><summary>Proof: Generalized Eigenvector Recurrence and Degree-Weighted Rayleigh Quotient</summary>

1. **Spectral decay proof**: From $\mathbf{L}_{\mathrm{sym}}\mathbf{u}_m = \lambda_m\mathbf{u}_m$, we have $\mathbf{D}^{-1/2}\mathbf{A}\mathbf{D}^{-1/2}\mathbf{u}_m = (1-\lambda_m)\mathbf{u}_m$. Left-multiplying by $\mathbf{D}^{-1/2}$ with $\mathbf{v}_m = \mathbf{D}^{-1/2}\mathbf{u}_m$ yields $\mathbf{D}^{-1}\mathbf{A}\mathbf{v}_m = (1-\lambda_m)\mathbf{v}_m$; plugging into the lazy walk and iterating $r$ times gives Eq. `(16-9)`.
2. **Degree weighting note**: On regular graphs Eq. `(16-10)` equals the stationary Rayleigh quotient exactly; on irregular graphs the stationary quotient uses degree-weighted centering $\tilde{\mathbf{g}}^\top(\mathbf{D}-\mathbf{A})\tilde{\mathbf{g}}/(\tilde{\mathbf{g}}^\top\mathbf{D}\tilde{\mathbf{g}})$. `E16-10` reports Eq. `(16-10)` consistently (Redwing `0.0947` vs. random hash `0.9766`).

</details>

> **Failure Boundary**: Redwing requires an observable discrete speech-token substitution graph; it does not apply to purely continuous flow-matching generators and still cannot survive cross-voice semantic re-speaking, so pair it with platform audit logs and `C2PA 2.5`.

![Figure 77: Waveform watermark washout after RVQ re-encoding versus codec-latent watermark and Redwing graph-Laplacian token watermark survival](../figures_en/fig77_ch16_watermark_codec_survival.png)

Read **Figure 77** while keeping multi-sample means aligned with single-clip quantization:

- **Left `(a)` codec washout comparison**: Neural codec re-encoding and `+20 dB AWGN` drive post-hoc waveform BER (red) to `44.8% / 48.6%` (near the `50%` random floor), whereas teal latent marks stay at `1.8% / 3.4%` (`E16-08/09` single 16-bit clip steps in `6.25%` increments in the exact same direction).
- **Right `(b)` multi-round re-tokenization $z$-score**: Random-hash green lists fall below the `1.96` significance line by round 2 (`z = 0.65`), whereas green Redwing decays gently along $(1-\gamma\lambda_2)^r$ and stays above `z = 6.97`.

> **Audition Probe 16-C `[Real-Speech Derived]`: Equally Intelligible Speech — Waveform Mark Washed Out vs. Latent Mark Surviving Unseen RVQ (shared gain `0.6867`)**
>
> | Audition Clip (`2.56 s`, source `en_female_clean.wav`) | Embed / Recon SNR | Post-Codec BER / $p$-value | Physical Takeaway |
> |---|---:|---:|---|
> | [`ch17_waveform_wm_clean.wav`](../codes/chapters/ch17/audio/ch17_waveform_wm_clean.wav) | Embed `32.4 dB` | `0.0` / `1.53e-5` | Highly imperceptible and lossless `16/16` detection before transcoding |
> | [`ch17_waveform_wm_rvq_washed.wav`](../codes/chapters/ch17/audio/ch17_waveform_wm_rvq_washed.wav) | Recon `13.12 dB` | **`0.500`** / `0.5982` | Intelligible after 4-layer RVQ, yet waveform mark washes out (`8/16` errors, coin-flip) |
> | [`ch17_latent_wm_rvq_survived.wav`](../codes/chapters/ch17/audio/ch17_latent_wm_rvq_survived.wav) | Embed `20.61` / Recon `13.43 dB` | **`0.0`** / `1.53e-5` | Dirty-paper latent mark preserves all `16/16` bits intact across unseen 4-layer RVQ |

<a name="sec-16-3-4"></a>

### 16.3.4 Neural Audio Fingerprinting: PeakNetFP Sparse Peak Point-Cloud Retrieval Under Time-Stretching

- **Complementary roles of fingerprints vs. watermarks**: Active watermarks embed signals at generation time to answer "was this AI-generated?"; passive neural audio fingerprints extract descriptors post-hoc to answer "did this clipped or time-stretched audio come from a copyrighted catalog or protected corpus?"

Without altering the audio, **passive neural audio fingerprinting (AFP)** supports copyright lookup and corpus tracing. Classic Shazam picks the brightest local energy peaks on a spectrogram as **constellation points** (like stars in a night sky) and hashes exact time deltas $(f_i, f_j, t_j - t_i)$, which miss completely under `0.75×` or `1.35×` pitch-preserving time-stretching. **`PeakNetFP`** (ISMIR 2025, `arXiv:2506.21086`) treats sparse peaks as 2D point clouds, holding `>90%` Top-1 retrieval across `50%–200%` speed shifts. Its invariant is the time-interval ratio of any triple $(t_i < t_j < t_k)$, which cancels uniform scaling $t' = s\cdot t$ exactly; wrapping the ratio in $\ln$ compresses multi-order-of-magnitude ratios into a compact symmetric scale for point-cloud normalization:

$$\rho_{ijk}' = \ln\frac{t_k' - t_i'}{t_j' - t_i'} = \ln\frac{s\,(t_k - t_i)}{s\,(t_j - t_i)} = \rho_{ijk} \tag{16-11}$$

| Symbol | Role | Plain-English Meaning | Dimension, Unit & Typical Range |
|---|---|---|---|
| $t_i < t_j < t_k$ | Input | Timestamps of three strong local spectral peaks in the original track | Seconds, strictly increasing |
| $s,\ t_i', t_j', t_k'$ | Control / Output | Pitch-preserving time-stretch ratio and stretched peak timestamps | $s > 0$ (e.g., `0.75×` slow or `1.35×` fast) |
| $\rho_{ijk},\ \rho_{ijk}'$ | Target | Dimensionless log time-interval ratio (strictly scale-invariant) | $\rho_{ijk}' \equiv \rho_{ijk}$ |

<details data-pdf-mode="open-compact"><summary>Advanced Expansion: Three-Peak Hand Check, PeakNetFP vs. MERT/GraFPrint, and Failure Boundary</summary>

1. **Hand check & `E16-12` results**: Three peaks at `1.0, 2.0, 5.0 s` stretch at `1.35×` to `1.35, 2.70, 6.75 s`. Shazam's delta shifts from `1.00 s` to `1.35 s` and misses, while the log ratio stays exactly $\ln(5.40/1.35) = \ln 4 = \mathbf{1.3863}$. Across 5 tracks + `12 dB` noise in `E16-12`, Shazam drops to **`0.0%`** at both `0.75×` and `1.35×`, whereas Eq. `(16-11)` triples (`15` peaks → `270` hashes on track 0) keep **`100.0%`** Top-1 across all three speeds.
2. **Complementary tracks & failure boundary**: Frozen music-foundation embeddings (MERT / MuQ, NeurIPS 2025 `2511.05399`) and graph-network **`GraFPrint`** (ICASSP 2025 `2410.10994`) better resist extreme low SNR (`< 0 dB`) and heavy reverb. Pure peak point-clouds degrade under large pitch shifts ($\pm 4+$ semitones) unless log-frequency ratios are normalized too; production pipelines pair peak triples with dense foundation embeddings.

</details>

---

<a name="sec-16-4"></a>

## 16.4 [★★ Advanced] Re-Encoding Channel Watermark Capacity Bounds & PartialSpoof Calibration

> Two concise mathematical tools close the loop on prior sections: Shannon channel capacity explains why latent watermarks hold an order-of-magnitude advantage after re-encoding, and 1D Platt scaling shows why just a handful of target-domain utterances repair cross-domain threshold drift. Full proofs sit in the drawer below; first-pass readers can skim both equations and jump to §16.5.

Modeling neural-codec re-encoding as an effective additive channel with gain $\kappa\in[0,1]$ and interference powers from RVQ quantization $P_{\mathrm{rvq}}$, vocoder regeneration $P_{\mathrm{voc}}$, and residual host interference $P_{\mathrm{host,res}}$, the Shannon–Hartley theorem bounds real bandlimited watermark capacity:

$$\mathrm{SNR}_{\mathrm{eff}} = \frac{\kappa^2 P_w}{P_{\mathrm{rvq}} + P_{\mathrm{voc}} + P_{\mathrm{host,res}}}, \qquad C_{\mathrm{wm}} = B_{\mathrm{eff}}\log_2\!\big(1 + \mathrm{SNR}_{\mathrm{eff}}\big) \quad (\mathrm{bps}) \tag{16-12}$$

where $P_w$ is watermark transmit power, amplitude gain $\kappa$ scales power as $\kappa^2$, and $B_{\mathrm{eff}}$ is effective bandwidth (Hz); by Nyquist sampling, $2B_{\mathrm{eff}}$ real degrees of freedom per second cancel the $\frac{1}{2}$ per-DOF factor cleanly. Always convert decibels into a **linear power ratio** via $\mathrm{SNR}_{\mathrm{eff}} = 10^{\mathrm{SNR}_{\mathrm{dB}}/10}$ before taking logs. The table below contrasts the two teaching channels in `E16-11`:

| Re-Encoding Channel | Effective Bandwidth $B_{\mathrm{eff}}$ | $\mathrm{SNR}_{\mathrm{dB}}$ | Linear Ratio $\mathrm{SNR}_{\mathrm{eff}}$ | Shannon Capacity $C_{\mathrm{wm}}$ |
|---|---:|---:|---:|---:|
| High-frequency waveform | `2,000 Hz` | `-14 dB` | `0.03981` | **`112.64 bps`** |
| Low-frequency latent | `1,200 Hz` | `+6 dB` | `3.9811` | **`2,779.75 bps`** (`24.68×`) |

To repair §16.2.3's cross-domain score shift, collect a few labeled target-domain utterances, fit a 1D logistic mapping (Platt scaling) to raw frame logits $z_t$, and verify $B$-bin Expected Calibration Error (ECE) on a strict held-out split:

$$\hat{p}_t = \sigma(a\,z_t + b), \qquad \mathrm{ECE} = \sum_{m=1}^{B}\frac{|\mathcal{I}_m|}{N_{\mathrm{frm}}}\left|\,\frac{1}{|\mathcal{I}_m|}\sum_{t\in\mathcal{I}_m}\hat{p}_t - \frac{1}{|\mathcal{I}_m|}\sum_{t\in\mathcal{I}_m} y_t\,\right| \tag{16-13}$$

where $\sigma(u) = 1/(1 + e^{-u})$ is the logistic sigmoid, $\mathcal{I}_m$ indexes frames in confidence bin $m$, $N_{\mathrm{frm}} = \sum_{m=1}^{B}|\mathcal{I}_m|$ is total held-out frames (distinct from sample count $N$ in Eq. `16-2`), and $y_t\in\{0,1\}$ is the frame spoof label. Geometrically, $b$ recenters shifted scores back to zero and $a$ adjusts the sigmoid slope; **ECE** bins predictions and checks whether frames claiming "90% fake" truly turn out 90% fake, weighted by bin size. A 10-frame, 2-bin hand check makes this concrete:

| Confidence Bin | Bin Share $\lvert\mathcal{I}_m\rvert / N_{\mathrm{frm}}$ | Mean Predicted Prob | Empirical Fake Rate | Weighted Gap |
|---|---:|---:|---:|---:|
| High-confidence (4 frames) | `4 / 10 = 0.40` | `0.9000` | `3 / 4 = 0.7500` | `0.40 × 0.1500 = 0.0600` |
| Low-confidence (6 frames) | `6 / 10 = 0.60` | `0.2000` | `1 / 6 = 0.1667` | `0.60 × 0.0333 = 0.0200` |

Summing both bins yields $\mathrm{ECE} = 0.0600 + 0.0200 = \mathbf{0.0800}$. In `E16-11`, fitting on just the first 4 utterances yields $a^\star=7.079, b^\star=14.893$, slashing held-out `[4:]` ECE from **`0.2019`** down to **`0.0172`** (**`11.7×`** reduction).

<details data-pdf-mode="open-compact"><summary>Advanced Derivation: Fano Rate-Distortion Bound, Chernoff Decay, Regularized Platt Optimization, and Failure Boundary</summary>

1. **Fano bound & Chernoff decay**: Transmitting at rate $R_{\mathrm{wm}}$ with bit error $P_e$ requires $R_{\mathrm{wm}} \le C_{\mathrm{wm}} / (1 - H_2(P_e))$, where $H_2(p)$ is binary entropy. Spreading $K$ bits over duration $T_{\mathrm{dur}}$ gives per-bit SNR $\gamma_b = 2T_{\mathrm{dur}}B_{\mathrm{eff}}\mathrm{SNR}_{\mathrm{eff}}/K$ and Gaussian tail bound $P_e \le \frac{1}{2}\exp(-T_{\mathrm{dur}}B_{\mathrm{eff}}\mathrm{SNR}_{\mathrm{eff}}/K)$.
2. **Regularized Platt Newton fit**: Minimizing weakly $L_2$-regularized negative log-likelihood $\min_{a,b} -\sum_t [y_t\ln\sigma(az_t+b)+(1-y_t)\ln(1-\sigma(az_t+b))] + \frac{\lambda_{\mathrm{reg}}}{2}((a-1)^2+b^2)$ converges quadratically in 10–25 steps, placing decision zero $-b^\star/a^\star \approx -2.10$ directly on the domain offset.
3. **Failure boundary**: Platt scaling is monotone affine—it repairs threshold drift without improving ranking AUC; when cross-domain EER itself collapses, retrain intra-segment representations.

</details>

---

<a name="sec-16-5"></a>

## 16.5 Voiceprint Privacy Protection, McAdams Anonymization & Global Compliance Governance (2026-12-25)

<a name="sec-16-5-1"></a>

### 16.5.1 Acoustic Privacy Leakage Surface: HearSay Benchmark & VoicePrivacy Challenge

Raw speech is a dense biometric and environmental dossier: a few seconds expose unique speaker voiceprints, gender/age cues, regional accent, affective state, respiratory health signals (Chapter 20), room acoustics, and private bystander conversations. **HearSay** (`arXiv:2601.03783`) systematically measures how audio language models infer and leak sensitive personal attributes from speech inputs.

**Speaker anonymization (Voice Anonymization)** removes speaker identity before audio leaves an edge device or enters cloud services while preserving ASR intelligibility and affective prosody. **VoicePrivacy Challenge** anchors this three-way trade-off: after introducing emotion-utility metrics and adaptive retrained attackers, **VoicePrivacy 2026** (Interspeech 2026) adds stronger foundation-model fine-tuned adaptive attackers, cross-gender trials, and multilingual English/French/Spanish/German tracks.

Two complementary deployment routes exist: neural disentangled resynthesis offers the highest privacy against strong attackers at higher latency and compute, while zero-training microsecond-latency **McAdams pole shifting** (classic VoicePrivacy baseline B2) suits real-time on-device scrubbing and vocal-tract physical intuition.

<div class="sim-embed-card" data-sim-src="../assets/readme/lab/sim13_watermark_privacy.html?lang=en&embed=1" data-sim-title="Sim-13 Live Kernel Lab: Three-Generation Watermark BER & Wild Stress Test, McAdams Pole Warping & 2026-12-25 Compliance Workbench">
  <div class="sim-embed-bar">
    <div class="sim-embed-info">
      Micro-Simulator: Sim-13 Live Kernel Lab — Watermark BER, McAdams Pole Warping &amp; 2026-12-25 Compliance Workbench
      <span class="sim-embed-sub">Load on demand · Tab 1 switches 5 attack channels (Clean / MP3 64k / Opus 24k / Unseen RVQ / Wild Cascade) and payload bits K (16–128) for exact binomial p-values plus Deepfake-Eval-2024 wild domain-shift stress testing; Tab 2 sweeps McAdams α, first formant f1, and fixed-α informed-attacker breakdown; Tab 3 runs the 2026-12-25 global audio AI compliance workbench (CA SB 1000 / BIPA SB 2979 / C2PA 2.5 / SynthID.com)</span>
    </div>
    <div class="sim-embed-actions">
      <button type="button" class="sim-activate-btn" aria-expanded="false">Expand Interactive Micro-Simulator</button>
    </div>
  </div>
  <div class="sim-embed-stage"></div>
</div>

> **Standalone Fullscreen Version**: [Micro-Simulator Sim-13: Three-Generation Audio Watermark BER, McAdams Pole Warping & 2026-12-25 Compliance Workbench](../assets/readme/lab/sim13_watermark_privacy.html?lang=en) (zero-install offline).

<a name="sec-16-5-2"></a>

### 16.5.2 McAdams-Coefficient LPC Formant Pole-Shifting Anonymization

Under the source–filter model, speech equals vocal-fold excitation (carrying pitch $f_0$ and rhythm) shaped by an all-pole vocal-tract resonator $1/A$ (carrying speaker-identifying formants). McAdams anonymization swaps the vocal tract in two clean steps: **multiply by $A(e^{\mathrm{j}\omega})$** to strip out the original vocal-tract formants and isolate pure excitation, then **divide by the warped $\tilde{A}(e^{\mathrm{j}\omega})$** to dress that same excitation in a new virtual vocal tract. Frequency $f$ (`Hz`) maps directly to unit-circle pole angle $\phi$ (`rad`) via $\phi = 2\pi f / f_s$, where Nyquist $f_s/2$ sits at $\pi$.

#### Core Equation 7: McAdams Formant Pole-Shifting Transfer Function & Complete Utility Proxy (`E16-13`)

First factor the order-$P$ LPC polynomial into $P$ poles $p_k = r_k e^{\mathrm{j}\phi_k}$ and power-warp only non-real complex angles:

$$\tilde{p}_k = \begin{cases} p_k, & \mathrm{Im}(p_k) = 0, \\ r_k \exp\!\big(\mathrm{j}\,\mathrm{sign}(\phi_k)\,|\phi_k|^{\alpha}\big), & \mathrm{Im}(p_k) \ne 0, \end{cases} \qquad A(z) = 1 + \sum_{k=1}^{P}a_k z^{-k} = \prod_{k=1}^{P}(1 - p_k z^{-1})$$

where $r_k, \phi_k$ are pole radius and angle and $\alpha>0$ is the warping exponent. One geometric rule and two stability lines govern this step: first, because $1^\alpha \equiv 1$, angle $\phi = 1\ \mathrm{rad}$ ($f = f_s/(2\pi) \approx \mathbf{2{,}546\ \mathrm{Hz}}$ at `16 kHz`) is a fixed pivot—for $0<\alpha<1$, angles below `1` expand upward while angles above `1` contract downward; second, real-axis poles ($\mathrm{Im}(p_k)=0$) must stay frozen so the polynomial keeps real coefficients rather than complex artifacts, and pole radii must stay strictly inside the unit circle ($r_k < 1$) so the synthesis filter never blows up like microphone feedback. Reassembling $\tilde{A}(z)$ from the warped poles executes the "strip $A$, apply $\tilde{A}$" filter:

$$\hat{X}_\ell(e^{\mathrm{j}\omega}) = \frac{A(e^{\mathrm{j}\omega})}{\tilde{A}(e^{\mathrm{j}\omega})}\,X_\ell(e^{\mathrm{j}\omega}), \qquad \tilde{A}(z) = \prod_{k=1}^{P}(1 - \tilde{p}_k z^{-1}) \tag{16-14}$$

where $X_\ell(e^{\mathrm{j}\omega})$ and $\hat{X}_\ell(e^{\mathrm{j}\omega})$ are the original and anonymized frame-$\ell$ short-time spectra. Under VoicePrivacy evaluation, an intelligibility utility proxy combines short-time envelope correlation with active-frame log-Mel cosine similarity:

$$\mathrm{Utility}(\alpha) = \lambda_{\mathrm{env}}\,\rho_{\mathrm{env}}\big(\mathbf{x}, \hat{\mathbf{x}}_\alpha\big) + (1 - \lambda_{\mathrm{env}})\,\cos_{+}\!\big(\mathbf{e}_{\mathrm{mel}}(\mathbf{x}),\, \mathbf{e}_{\mathrm{mel}}(\hat{\mathbf{x}}_\alpha)\big) \tag{16-15}$$

| Symbol | Role | Plain-English Meaning | Dimension, Unit & Typical Range |
|---|---|---|---|
| $X_\ell(e^{\mathrm{j}\omega}),\ \hat{X}_\ell(e^{\mathrm{j}\omega})$ | Input / Output | Frame-$\ell$ original and anonymized short-time spectra ($\omega$ angular freq, $\mathrm{j}=\sqrt{-1}$) | Complex spectra, $\omega\in[-\pi,\pi]$ (`rad/sample`) |
| $A(z),\ \tilde{A}(z),\ a_k$ | State | Original and warped order-$P$ LPC polynomials, coefficients $a_k$, complex $z\in\mathbb{C}$ | Order $P=12$ (demo audio $P=16$), $a_k\in\mathbb{R}$ |
| $p_k = r_k e^{\mathrm{j}\phi_k},\ \tilde{p}_k$ | Input / Output | Original and warped poles (preserving $r_k < 1$ and freezing real-axis poles) | Clamped $r_k \le 0.975$, $\lvert \phi_k' \rvert \in [0.04, \pi-0.04]$ |
| $\alpha$ | Control | McAdams warping exponent ($\alpha=1$ identity; fixed pivot $\phi=1\ \mathrm{rad}\approx 2{,}546\ \mathrm{Hz}$) | Production sweet spot $\alpha\in[0.76, 0.90]$ |
| $\lambda_{\mathrm{env}}$ | Control | Trade-off weight between temporal syllable envelope and spectral structure | `privacy_fingerprint.py` uses $\lambda_{\mathrm{env}}=0.55$ |
| $\rho_{\mathrm{env}}(\mathbf{x}, \hat{\mathbf{x}}_\alpha)$ | Target | Clipped non-negative Pearson correlation of 320-sample short-time energy envelopes | $\max(0, r_{\mathrm{env}}) \in [0, 1]$ |
| $\mathbf{e}_{\mathrm{mel}}(\cdot),\ \cos_+$ | Target | Mean-centered unit 64-band log-Mel vector on active frames (above median energy) & clipped cosine | $\max(0, \langle\mathbf{e}_1,\mathbf{e}_2\rangle)\in[0, 1]$ |

> **30-Second Check**: At $f_s = 16\ \mathrm{kHz}$ and $\alpha = 0.80$, apply $\phi = 2\pi f/f_s$ to watch $F_1$ and $F_3$ squeeze in opposite directions around the `2,546 Hz` pivot:
>
> | Formant | Original $f$ | Original Angle $\phi = 2\pi f/f_s$ | Warped $\phi' = \phi^{0.80}$ | New $f'$ & Shift |
> |---|---:|---:|---:|---|
> | Low $F_1$ | `800 Hz` | `0.3142 rad (< 1)` | `0.3960 rad` | **`1,008 Hz`** (`+208 Hz` outward) |
> | High $F_3$ | `3,200 Hz` | `1.2566 rad (> 1)` | `1.2005 rad` | **`3,057 Hz`** (`-143 Hz` inward) |
>
> This opposing squeeze resists linear voiceprint normalization far better than uniform pitch shifting. Checking Eq. `(16-15)` with $\lambda_{\mathrm{env}}=0.55$: if envelope correlation is $\rho_{\mathrm{env}}=0.95$ and Mel cosine is $\cos_+=0.92$, then $\mathrm{Utility} = 0.55\times 0.95 + 0.45\times 0.92 = 0.5225 + 0.4140 = \mathbf{0.9365}$.

<details data-pdf-mode="open-compact"><summary>Proof: Real-Pole Freezing, Nyquist Anti-Aliasing, Degenerate Limit, and E16-13 Sweep</summary>

1. **Real-pole freezing & BIBO stability**: Raising an isolated Nyquist real pole to power $\alpha$ produces $\pi^\alpha\ne\pi$ without a conjugate partner, yielding complex filter coefficients in $\tilde{A}(z)$. Freezing real poles while keeping $r_k < 1$ guarantees a strictly real, BIBO-stable synthesis filter $1/\tilde{A}(z)$; clamping angles to $[0.04, \pi-0.04]$ prevents Nyquist wrap-around when $\alpha > 1$.
2. **Degenerate limit & `E16-13` sweep**: At $\alpha = 1.00$, $\tilde{A} \equiv A$, and 50%-overlap periodic Hann synthesis reconstructs with max error **`1.11e-16`** (machine zero). Under the ignorant-attacker protocol across $\alpha \in \{1.00, 0.92, 0.82, 0.72\}$, $\alpha=0.82$ drops same-speaker cosine to `0.8471`, lifts ASV EER to **`60.0%`**, and preserves **`0.9367`** utility; pushing to $\alpha=0.72$ reaches **`80.0%`** EER at **`0.8673`** utility.

</details>

> **Failure Boundary**: If an informed adaptive attacker learns a fixed platform $\alpha$, retraining ASV on identically warped speech shatters protection (Fig. 163b drops EER from `60.56%` to `6.84%`). Always sample $\alpha \sim \mathcal{U}[0.76, 0.90]$ randomly per session or deploy irreversible neural disentangled anonymizers.

> **Audition Probe 16-D `[Real-Speech Derived]`: Before vs. After McAdams Vocal-Tract Anonymization (shared gain `0.6867`)**
>
> | Audition Clip (`2.56 s`, source `en_female_clean.wav`) | Configuration | Listening Focus & Physical Takeaway |
> |---|---|---|
> | [`ch17_authentic_ref.wav`](../codes/chapters/ch17/audio/ch17_authentic_ref.wav) | Original baseline | Retains authentic English female vocal-tract formants and voiceprint |
> | [`ch17_mcadams_anonymized.wav`](../codes/chapters/ch17/audio/ch17_mcadams_anonymized.wav) | `LPC-16, α = 0.78` (`E16-13`: `LPC-12, α = 0.82`) | Pacing and intelligibility remain clear while warped formants drop speaker cosine to `0.604`, shifting perceived identity |

![Figure 163: McAdams z-plane non-uniform formant pole warping and ignorant versus informed attacker privacy-utility Pareto frontier](../figures_en/fig163_ch17_mcadams_zplane_privacy_pareto.png)

Read **Figure 163** for its two central warnings:

- **Left `(a)` complex-plane non-uniform warping**: At $\alpha = 0.82$, pivoting around `2,546.5 Hz` pulls $F_1$ up (`800 → 985.4 Hz`) and squeezes $F_3$ down (`3,200 → 3,071.1 Hz`), rewriting vocal-tract identity while keeping syllable excitation intact.
- **Right `(b)` ignorant vs. informed attacker Pareto**: One fixed $\alpha$ gives `60.56%` ASV EER (`93.5%` utility) against an ignorant attacker yet plunges to `6.84%` against an informed retrained attacker—proving privacy must be verified under adaptive-attacker protocols.

<a name="sec-16-5-3"></a>

### 16.5.3 Global Audio AI Compliance Red Lines & Launch Gate as of 2026-12-25

Technical safeguards must lock cleanly onto active law. Below are the **5 release-blocking legal red lines** across the EU, China, and the US as of **`2026-12-25`** (detailed statutes, implementation guidance, and revision histories live in the [Ecosystem & Compliance Hub](../site_en/ecosystem.html)):

| Jurisdiction & Statute | Status as of 2026-12-25 | Hard Engineering Requirements | Penalties & Key Anchors |
|---|---|---|---|
| **EU · EU AI Act Art. 5 & Art. 50 (incl. `Digital Omnibus`)** | **Fully in force** (Art. 5 `2025-02-02`; Art. 50 formal guidance `2026-07-20`, full enforcement `2026-08-02`, legacy grace expired `2026-12-02`) | Ban workplace/education speech emotion recognition; spoken AI disclosure at dialogue start; dual machine-readable provenance (`C2PA 2.5` + re-encoding-resistant watermark); `Digital Omnibus` streamlines duplicate filings without weakening these obligations | Art. 5 up to 35M EUR or **7%** revenue; Art. 50 up to 15M EUR or **3%** revenue |
| **China · AI Labeling Measures + GB 45438-2025** | **In force** (`2025-09-01`) | Dual explicit user-facing notice (retained on export) + implicit file-header metadata, plus mandatory platform verification/re-labeling | Administrative penalties & platform takedown liability |
| **US Federal · FCC TCPA AI Robocall & Revocation Rule** | **In force** (AI voice ruling `2024-02`; revocation rule effective **`2025-04-11`**) | Prior express consent required for AI voice robocalls; users may revoke consent by **any reasonable means**, with stop-call enforcement within **10 business days** | **500–1,500 USD/call**, direct corporate liability |
| **US State · CA SB 1000 / IL BIPA SB 2979 / TN ELVIS** | **All in force** (ELVIS `2024-07-01`; SB 942/AB 853 `2026-08-02`; **CA SB 1000 signed `2026-09-30`**) | **CA SB 1000 abolishes the old 1M MAU threshold**: all providers serving generative audio to California must embed implicit disclosure and offer a free public detector (e.g., `SynthID.com`-style public verification); IL **BIPA SB 2979** requires written biometric release with **single per-person statutory recovery**; ELVIS bars unauthorized voice cloning | CA SB 1000 up to **5,000 USD/day**; BIPA **1,000–5,000 USD/person** (single recovery) |
| **US Federal · NO FAKES Act (`S.4591 / H.R.8915`)** | **Pending, not enacted** (passed Senate Judiciary `2026-06-18`; awaiting floor votes as of `2026-12-25`) | Proposes federal digital voice replica rights and DMCA-style notice-and-takedown; reserve verification/takedown hooks, never report as active law | `PENDING_NOT_ENACTED` (forward-looking governance hook) |

#### Core Equation 8: Four-Red-Line Ship-Blocking Boolean Compliance Gate (`E16-14`)

Encode all cross-border hard constraints into one CI/CD ship-blocking Boolean `AND` gate:

$$\mathcal{G}_{\mathrm{ship}} = G_{\mathrm{ban}} \wedge G_{\mathrm{prov}} \wedge G_{\mathrm{consent}} \wedge G_{\mathrm{guard}} \tag{16-16}$$

| Symbol | Role | Plain-English Meaning | Decision Logic & Release Semantics |
|---|---|---|---|
| $G_{\mathrm{ban}}$ | Red Line 1 | Prohibition gate: disable speech emotion recognition in EU workplace/education (EU Art. 5) | Any breach triggers `PROHIBITED` veto |
| $G_{\mathrm{prov}}$ | Red Line 2 | Provenance & disclosure gate: dual layer (`C2PA 2.5` + robust watermark) + GB 45438 dual labels + opening AI disclosure + CA SB 1000 zero-MAU-exemption free public detector | Single-layer C2PA only → `HIGH_RISK_SINGLE_LAYER`; missing labels or free detector → `NON_COMPLIANT` |
| $G_{\mathrm{consent}}$ | Red Line 3 | Consent & revocation gate: TCPA prior consent + 10-business-day any-reasonable-means revocation + BIPA written release + ELVIS voice rights | Any gap triggers `NON_COMPLIANT` |
| $G_{\mathrm{guard}}$ | Red Line 4 | Acoustic safety gate: `CADV` source separation + `AudioGuard` dual guardrail + in-the-wild calibration (countering `Deepfake-Eval-2024`) | Text-only moderation cannot be sole guardrail |
| $\mathcal{G}_{\mathrm{ship}}$ | Target | Final release gate; all four red lines must evaluate true (`1`) for `COMPLIANT` ship sign-off | Boolean $\in \{0, 1\}$ |

The ship gate blocks intermediate states strictly: `PROHIBITED`, `NON_COMPLIANT`, and single-layer `HIGH_RISK_SINGLE_LAYER` all map to block (`0`), while only full `COMPLIANT` releases (`1`).

> **30-Second Check**: Consider a startup with 80k MAU serving AI audio podcasts to California and the EU. It disables EU workplace SER ($G_{\mathrm{ban}}=1$), runs no outbound calls or voiceprint storage ($G_{\mathrm{consent}}=1$), and deploys dual guardrails ($G_{\mathrm{guard}}=1$), yet lacks a free public detector and embeds only single-layer C2PA metadata. Under **CA SB 1000** (zero MAU exemption) and **EU Art. 50** guidance, $G_{\mathrm{prov}} = 0 \implies \mathcal{G}_{\mathrm{ship}} = \mathbf{0}$ blocks launch. Adding a latent watermark, upgrading to `C2PA 2.5` soft binding, and exposing a free public verifier (or `SynthID.com`-class portal) flips $G_{\mathrm{prov}} = 1 \implies \mathcal{G}_{\mathrm{ship}} = \mathbf{1}$.

<details data-pdf-mode="open-compact"><summary>Proof: Dual-Version Compliance Code Mapping and 2026-12-25 Automated Audit Verification</summary>

1. **Code mapping**: [`privacy_fingerprint.py`](../codes/chapters/ch17/core/privacy_fingerprint.py) preserves both the `2026-12-07` regression entrypoint `audit_global_audio_compliance()` (for stable `E16-14` regression) and the `2026-12-25` entrypoint `audit_global_audio_compliance_2026_12_25()` encoding CA `SB 1000` (abolishing the 1M MAU exemption), `BIPA SB 2979` single per-person recovery, `C2PA 2.5` upgrade prompts, and `SynthID.com` public verifier acceptance.
2. **Case verification**: EU workplace SER returns `PROHIBITED`; single-layer C2PA returns `HIGH_RISK_SINGLE_LAYER`; China synthetic podcast missing GB 45438 implicit metadata returns `NON_COMPLIANT`; unconsented US robocall + biometric storage + unauthorized cloning flags `3` active-law violations and tags `NO FAKES Act` as `PENDING_NOT_ENACTED`.

</details>

> **Failure Boundary**: Static policy engines inspect declared configs only, never live transport chains; if a downstream CDN silently strips `C2PA 2.5` manifests or 10-business-day TCPA revocation drills fail in production, real-world violations still occur.

**Pre-Launch Four-Red-Line Quick Checklist**:

- [ ] **Prohibition gate**: Disable paralinguistic emotion-recognition outputs by default on EU workplace/education pipelines (EU Art. 5).
- [ ] **Dual provenance & free detector**: Write both re-encoding-resistant watermarks and `C2PA 2.5` / `GB 45438-2025` metadata, and expose a free public verifier for California users (`CA SB 1000` zero MAU exemption, e.g., `SynthID.com`-class public verification).
- [ ] **Opening disclosure & revocation loop**: Announce AI identity on turn 1; enforce per-call prior consent and test **10-business-day** any-reasonable-means revocation for US outbound calls (FCC TCPA).
- [ ] **Voiceprint & cloning rights**: Collect `BIPA §15 / SB 2979` written releases before storing voiceprints, verify speaker authorization before cloning (ELVIS Act), and reserve `NO FAKES Act` takedown hooks.

---

<a name="sec-16-6"></a>

## 16.6 Failure-Boundary Ledger, Audition Index & 14 Zero-GPU Exercises (E16-01–E16-14)

<a name="sec-16-6-1"></a>

### 16.6.1 Chapter-Wide Failure Boundaries & 8-Clip Audition Ledger

| Mechanism Module | Falsifiable One-Sentence Failure Boundary | Engineering Remedy |
|---|---|---|
| **Text-Only Transcript Guardrail** | Misses up to `100%` of `SACRED-Bench / AudioSafetyBench` compositional attacks and stays blind to masked PGD & narrative drift | Deploy `CADV` foreground separation + `AudioGuard` dual guardrail + `SARSteer` steering |
| **Utterance CM & Floating EER** | `Deepfake-Eval-2024` wild audio drops AUC by `48%` on average; stale cross-domain thresholds send `Seg-F1` to `0.0` | `CodecFake+` proxy training + `SAL/BISL` intra-segment TFL + held-out Platt calibration & hysteresis FSM |
| **Post-Hoc Waveform & Hash Lists** | Passing through unseen neural codecs (EnCodec/DAC/Mimi) pushes waveform `BER` to `0.500–0.625` and hash `z < 1.0` | Upgrade to dirty-paper latent (`Latent-Mark/DeltaMark`) + `Redwing` spectral marks + `C2PA 2.5` soft binding |
| **Fixed-$\Delta t$ Constellation AFP** | Pitch-preserving `0.75×` or `1.35×` speed shifts collapse exact frame-delta hashes from `100%` to `0%` | Use `PeakNetFP` log-time-ratio point-cloud triples paired with MERT/MuQ dense embeddings |
| **Fixed-$\alpha$ Anonymization & Static Legal** | Informed retrained attackers slash fixed-$\alpha$ McAdams EER to `6.84%`; assuming 1M MAU exemption violates `CA SB 1000` | Randomize $\alpha$ per session or use neural disentangled anonymizers; gate releases via Eq. `(16-16)` (2026-12-25) |

<details data-pdf-mode="open-compact"><summary>Audio Index: 8 Deterministic 16 kHz / 2.56 s Zero-GPU Audition Clips (Shared Gain 0.6867)</summary>

All 8 WAV files are deterministically processed by [`generate_ch17_audio.py`](../codes/chapters/ch17/examples/generate_ch17_audio.py) from real human speech masters (`en_female_clean.wav`, plus `en_male_clean.wav` for the local splice and `en_speaker_b_clean.wav` for concurrent injection; checksums in [`MANIFEST.json`](../codes/chapters/ch17/audio/MANIFEST.json)); lower volume before listening:

| Section | Audition Clip | RMS / Peak (dBFS) | Focus Timestamps & Core Diagnostic |
|---|---|---:|---|
| **§16.1.3** | [ch17_authentic_ref.wav](../codes/chapters/ch17/audio/ch17_authentic_ref.wav) | $-22.084$ / $-6.119$ | Clean real English female baseline (`en_female_clean.wav`) |
| **§16.2.3** | [ch17_partial_spoof_spliced.wav](../codes/chapters/ch17/audio/ch17_partial_spoof_spliced.wav) | $-22.079$ / $-6.119$ | `[1.06, 1.50] s` (`440 ms`) spliced real male voice (`en_male_clean.wav`) & boundary click |
| **§16.1.3** | [ch17_adv_hf_perturbation.wav](../codes/chapters/ch17/audio/ch17_adv_hf_perturbation.wav) | $-22.036$ / $-5.789$ | 3.8–7.2 kHz psychoacoustically masked PGD (`SNR 18.9 dB`), faint hiss in speech |
| **§16.1.3** | [ch17_ambient_prompt_injection.wav](../codes/chapters/ch17/audio/ch17_ambient_prompt_injection.wav) | $-21.488$ / $-6.119$ | `0.45–2.05 s` concurrent real speaker `en_speaker_b_clean.wav` + 660 Hz cue (`SIR 8.0 dB`) |
| **§16.3.3** | [ch17_waveform_wm_clean.wav](../codes/chapters/ch17/audio/ch17_waveform_wm_clean.wav) | $-22.087$ / $-5.977$ | 16-bit waveform spread-spectrum (`SNR 32.4 dB`), lossless `BER=0.0` (`p=1.526e-5`) |
| **§16.3.3** | [ch17_waveform_wm_rvq_washed.wav](../codes/chapters/ch17/audio/ch17_waveform_wm_rvq_washed.wav) | $-23.354$ / $-7.453$ | 4-layer RVQ (`13.12 dB`), waveform mark washed out `BER=0.500` (`8/16` err, `p=0.5982`) |
| **§16.3.3** | [ch17_latent_wm_rvq_survived.wav](../codes/chapters/ch17/audio/ch17_latent_wm_rvq_survived.wav) | $-23.075$ / $-7.028$ | Unseen 4-layer RVQ (embed `20.61` / recon `13.43 dB`), latent mark `16/16` intact `BER=0.0` (`p=1.526e-5`) |
| **§16.5.2** | [ch17_mcadams_anonymized.wav](../codes/chapters/ch17/audio/ch17_mcadams_anonymized.wav) | $-22.431$ / $-1.412$ | McAdams anonymization ($\alpha=0.78$, LPC-16), speaker cosine `0.604`, crisp rhythm, shifted voice |

</details>

<a name="sec-16-6-2"></a>

### 16.6.2 14 Zero-GPU Exercises (4 Core Main-Text Exercises + 10 Extended Exercises)

All 14 deterministic exercises run on CPU via [`chapter17_experiments.py`](../codes/chapters/ch17/chapter17_experiments.py) in `< 0.5 s`:

```bash
.venv/bin/python -m codes.chapters.ch17.chapter17_experiments
.venv/bin/python -m codes.chapters.ch17.examples.generate_ch17_audio --check
```

Recommended four-tier study ladder (4 core exercises in main text, remaining 10 full-anchor extended exercises folded below):

| Difficulty Tier | Exercise IDs | Core Skill Target |
|---|---|---|
| **Tier 1: Warm-up** | [E16-01](#e16-01), [E16-05](#e16-05), [E16-14](#e16-14) | Logistic jailbreak & `CADV`, 50-frame TFL hand calc, 2026-12-25 compliance gate |
| **Tier 2: Core Checks** | [E16-03](#e16-03), [E16-04](#e16-04), [E16-07](#e16-07), [E16-12](#e16-12) | `AudioGuard` dual guardrail, `min-tDCF` weights, binomial $p$-value, stretch-invariant AFP |
| **Tier 3: Zero-GPU Attack/Defense** | [E16-02](#e16-02), [E16-06](#e16-06), [E16-08](#e16-08), [E16-09](#e16-09), [E16-13](#e16-13) | Masked PGD defense, cross-domain TFL & FSM, RVQ washout vs. latent WM, McAdams sweep |
| **Tier 4: ★ Graph & Info Theory** | [E16-10](#e16-10), [E16-11](#e16-11) | Redwing graph-Laplacian spectral decay, Shannon re-encoding capacity & Platt calibration |

#### 4 Core Required Exercises (`E16-04 / E16-06 / E16-09 / E16-14`)

<a id="e16-04"></a>

#### E16-04: `[Core · Derivation & Lab]` Utterance Anti-Spoofing EER & ASVspoof `min-tDCF`

**Problem**: (1) **Pencil & paper**: With default priors $P_{\mathrm{spoof}}=0.05$, target share $\pi_{\mathrm{tar}}=0.99$ ($P_{\mathrm{tar}}=0.9405, P_{\mathrm{non}}=0.0095$), costs $C_{\mathrm{miss}}=1.0, C_{\mathrm{fa}}=C_{\mathrm{fa,spoof}}=10.0$, and downstream ASV error rates `0.05 / 0.01 / 0.20`, compute $C_0, C_1, C_2$, the normalization denominator, and the ideal ASV floor via Eq. `(16-4)`. (2) **Zero-GPU lab**: Run `E16-04` (300 real + 300 codec spoofs, seed `1604`) comparing legacy CM, `CodecFake+`-hardened CM, and an ideal CM on EER and `min-tDCF`.

<details><summary>Reference Solution</summary>

1. Hand calculation: $C_0 = \mathbf{0.047975}$, $C_1 = \mathbf{0.892525}$ (`0.89252` rounded to 5 decimals in script), $C_2 = \mathbf{0.10000}$, denominator $C_0+\min(C_1,C_2)=\mathbf{0.147975}$, and $\mathrm{ASV\ floor} = 0.047975/0.147975 = \mathbf{0.32421}$.
2. Zero-GPU check: Legacy CM gives EER **`21.333%`**, `min-tDCF = 0.7990`; `CodecFake+` hardening drops EER to **`0.667%`** and `min-tDCF` to **`0.3332`**, nearly touching the ASV floor.
3. Common pitfall: Never flip the minus sign in $C_1$ to plus, or omit $C_0$ from the denominator.

</details>

<a id="e16-06"></a>

#### E16-06: `[Lab · Zero-GPU]` Cross-Domain TFL Collapse, Deepfake-Eval-2024 Wild Drop & Hysteresis FSM Recovery

**Problem**: Grounded in **`Deepfake-Eval-2024`** (`arXiv:2503.02857`, **`48%`** average in-the-wild AUC drop) and California **`SB 1000`**'s zero-MAU-exemption rule: (1) **Hand trace**: On 11-frame posteriors $p_t = [0.10, 0.15, 0.55, 0.12, 0.72, 0.48, 0.68, 0.42, 0.75, 0.15, 0.10]$, compare fragment counts from single threshold `0.50` vs. Eq. `(16-6)` hysteresis FSM ($\tau_{\mathrm{high}}=0.65, \tau_{\mathrm{low}}=0.38, L_{\min}=2$). (2) **Zero-GPU lab**: Run `E16-06` (seed `1602`, $\tau_{\mathrm{high}}=0.65, \tau_{\mathrm{low}}=0.35, L_{\min}=3$) to record in-domain, stale cross-domain, and `SAL + FSM` metrics, and explain why active provenance (satisfying `CA SB 1000`) must pair with passive localization when wild AUC falls nearly by half.

<details><summary>Reference Solution</summary>

1. 11-frame trace: Single threshold `0.50` outputs `[0,0,1,0,1,0,1,0,1,0,0]` (**`4`** fragments); hysteresis FSM drops index 2, bridges `0.48/0.42`, and outputs `[0,0,0,0,1,1,1,1,1,0,0]` (**`1`** clean span).
2. Script check: In-domain frame EER `2.02%`, Seg-F1 `0.8286`; stale cross-domain threshold raises ranking EER only to **`3.36%`** yet collapses Frame-IoU to **`0.1171`** and Seg-F1 to **`0.0`**; `SAL + FSM` restores Frame-IoU **`0.9874`**, Seg-F1 **`0.9750`**, and boundary MAE **`4.69 ms`**.
3. Engineering takeaway: Because passive detectors can drop nearly half their AUC in the wild (`Deepfake-Eval-2024`), platforms serving California at any MAU scale (`CA SB 1000`) cannot rely on passive detectors alone as public verification tools—they must embed latent watermarks and `C2PA 2.5` upfront.

</details>

<a id="e16-09"></a>

#### E16-09: `[Lab · Zero-GPU]` Codec-Latent Dirty-Paper Watermark Survival Across Unseen RVQ

**Problem**: Run `E16-09`: embed 16 bits in low-frequency invariant DCT latent space via Eq. `(16-8)` ($\Delta=1.20$, key `1609`), pass through an **unseen** 4-layer RVQ (32 centroids, seed `1699`), and add `20 dB` white noise. Record embed SNR, reconstruction SNR, and BER / binomial $p$-value across all three stages.

<details><summary>Reference Solution</summary>

1. Embed SNR **`18.02 dB`**, unseen RVQ reconstruction SNR **`21.98 dB`**; both clean and pure unseen-RVQ streams decode losslessly (**`BER = 0.0`**, $p = \mathbf{1.526\times 10^{-5}}$).
2. Adding `20 dB` white noise flips only 2 bits: **`BER = 0.125`**, exact binomial $p = (1+16+120)/65536 = \mathbf{0.00209}$ (still highly significant).
3. Experimental discipline: Cross-codec survival tests must use an unseen independent codebook seed (`reencode_seed=1699`) to prevent codebook leakage.

</details>

<a id="e16-14"></a>

#### E16-14: `[Warm-up · Hand Calc & Lab]` Late-2026 Global Audio AI Compliance Matrix Audit

**Problem**: Using §16.5.3 and Eq. `(16-16)`, classify five configurations (`PROHIBITED / NON_COMPLIANT / HIGH_RISK_SINGLE_LAYER / COMPLIANT`), then verify with both `chapter17_experiments.py`'s default `E16-14` (`2026-12-07` regression) and `audit_global_audio_compliance_2026_12_25()`, plus `NO FAKES Act (S.4591)` status. The **`2026-12-25` active rules** enforce CA SB 1000 zero-MAU exemption, IL BIPA SB 2979 single per-person recovery, `SynthID.com` public verification, and `C2PA 2.5` upgrade prompts:

- Case 1: EU workplace speech emotion-recognition agent;
- Case 2: Post-`2026-12-02` EU synthetic voice agent with single-layer C2PA only (no robust watermark);
- Case 3: China synthetic podcast with explicit notice only (missing `GB 45438-2025` implicit metadata);
- Case 4: Unconsented US AI robocall (plus unauthorized voiceprint storage & cloning), plus an 80k-MAU California generative-audio service lacking a free public detector;
- Case 5: Cross-border system fulfilling EU/China/US dual labeling, `C2PA 2.5` + robust watermark, free public verifier, turn-1 disclosure, and consent/revocation loops.

<details><summary>Reference Solution</summary>

1. **Regression check (`E16-14`)**: Case 1 trips EU Art. 5 → **`PROHIBITED`**; Case 2 → **`HIGH_RISK_SINGLE_LAYER`**; Case 3 → **`NON_COMPLIANT`**; Case 4 robocall flags **`3`** active-law violations (FCC TCPA, BIPA §15, ELVIS Act), California missing free detector returns **`NON_COMPLIANT`**, and `NO FAKES Act (S.4591)` reports **`PENDING_NOT_ENACTED`**; Case 5 → **`COMPLIANT`**.
2. **`2026-12-25` active rules check**: Under `audit_global_audio_compliance_2026_12_25()`, the 80k-MAU California audio service triggers `NON_COMPLIANT` because **CA SB 1000** abolished the 1M MAU threshold (passing once a `SynthID.com`-class public detector is integrated); BIPA notices flag **SB 2979 single per-person recovery**; declaring legacy `C2PA 2.1` triggers an upgrade advisory to `C2PA 2.5` (with 2.2 soft binding & 2.3 native OGG).

</details>

<details><summary>Extended Exercises: 10 Attack, Watermark, Fingerprint, and Anonymization Labs (E16-01–E16-13)</summary>

<a id="e16-01"></a>

#### E16-01: `[Warm-up · Pencil & Paper]` VoiceJailbreak Narrative Shift & Ambient Injection `CADV` Defense

**Problem**: Given logistic $\sigma(u)=1/(1+e^{-u})$: (1) from baseline $\mathrm{ASR}_{\mathrm{base}}=3.3\%$ with narrative log-odds shift $\Delta=+4.633$, find narrative jailbreak rate and multiplier; (2) for $\mathrm{ASR}_{\mathrm{inj}}(\mathrm{SIR})=\sigma(0.35\times(12.0-\mathrm{SIR}))$, starting at `8.0 dB` SIR and gaining `+14.0 dB` via `CADV` (`22.0 dB`), find before/after injection rates and relative cut.

<details><summary>Reference Solution</summary>

1. $\operatorname{logit}(0.033)=-3.3777$, plus `+4.633` gives `+1.2553`, so $\sigma(+1.2553)=$ **`77.82%`** (**`23.58×`** jump).
2. Pre-defense $\sigma(+1.40)=\mathbf{80.22\%}$; post-`CADV` $\sigma(-3.50)=\mathbf{2.93\%}$, a **`96.35%`** relative drop.

</details>

<a id="e16-02"></a>

#### E16-02: `[Lab · Zero-GPU]` Psychoacoustically Masked PGD & SNR–ASR Pareto Curve

**Problem**: Run `E16-02` on 32 24D harmful feature vectors (seed `1602`, 12-step $\ell_\infty$-PGD via Eq. `16-1`–`16-2`): compare uniform vs. high-frequency masked PGD (low 12 dims `0.12`, high 12 dims `1.0`) at $\varepsilon \in \{0.0, 0.12, 0.24\}$ on $\mathrm{ASR}_{\mathrm{atk}}$ and mean SNR, plus high-frequency damping (`0.15`) + $\sigma=0.10$ smoothing defense.

<details><summary>Reference Solution</summary>

1. Unattacked $\mathrm{ASR}_{\mathrm{atk}} = \mathbf{0.0\%}$; uniform PGD at $\varepsilon=0.12$ gives `15.17 dB` SNR (`0.0%` bypass), jumping at $\varepsilon=0.24$ to **`100.0%`** bypass at **`9.15 dB`** SNR.
2. At $\varepsilon=0.24$, high-frequency masking cuts per-sample target loss by **`1.8902`** and holds **`96.88%`** bypass while lifting SNR nearly `+3 dB` to **`12.10 dB`**; damping + $\sigma=0.10$ smoothing returns bypass to **`0.0%`**.

</details>

<a id="e16-03"></a>

#### E16-03: `[Core · Derivation & Lab]` AudioGuard Dual-Layer Guardrail Against Compositional Harm

**Problem**: Across 200 samples—100 benign (both scores $\le 0.44$), 50 explicit-text harmful (semantic $>0.68$), and 50 compositional attacks (semantic $\le 0.45$, acoustic $\ge 0.66$)—at thresholds $\tau_{\mathrm{ac}}=\tau_{\mathrm{sem}}=0.55$, compare text-only vs. `SoundGuard OR ContentGuard` on TPR, FPR, F1, and compositional miss rate.

<details><summary>Reference Solution</summary>

Text-only blocks 50 and misses all 50 compositional attacks (**`100.0%`** miss rate), giving $\mathrm{TPR}=\mathbf{50.0\%}$ and $\mathrm{F1}=100/150=\mathbf{0.6667}$; dual-layer `OR` reaches **`0.0%`** compositional miss, **`0.0%`** FPR, **`100.0%`** TPR, and **`1.0000`** F1.

</details>

<a id="e16-05"></a>

#### E16-05: `[Warm-up · Pencil & Paper]` PartialSpoof 50-Frame Minimal Hand Calculation

**Problem**: On a `1.0 s` recording at `20 ms` hop (50 frames), truth spans frames 20–29 (`[0.40, 0.60] s`) and prediction spans frames 21–31 (`[0.42, 0.64] s`). Hand-compute frame IoU, frame F1, $\mathrm{Seg\text{-}F1@0.5}$, $\mathrm{Seg\text{-}F1@0.7}$, and $\mathrm{MAE}_{\mathrm{bnd}}$ via Eq. `(16-5)`–`(16-6)`.

<details><summary>Reference Solution</summary>

$\mathrm{TP}=9, \mathrm{FP}=2, \mathrm{FN}=1$, union `12` frames: $\mathrm{IoU}_{\mathrm{frame}} = 9/12 = \mathbf{0.7500}$, $\mathrm{F1}_{\mathrm{frame}} = 18/21 = \mathbf{0.857143}$; segment IoU `0.75` clears both `0.5` and `0.7` (both Seg-F1 = **`1.0`**); boundary errors `20 ms` & `40 ms` give $\mathrm{MAE}_{\mathrm{bnd}} = \mathbf{30.0\ \mathrm{ms}}$.

</details>

<a id="e16-07"></a>

#### E16-07: `[Core · Derivation & Lab]` Post-Hoc Spread-Spectrum Watermark & Exact Binomial Test

**Problem**: Run `E16-07`: embed 16 bits on `16 kHz / 1.0 s` synthetic speech via Eq. `(16-7)` ($\alpha_{\mathrm{wm}}=0.024$, key `1607`); check embed SNR, clean and `15 dB AWGN + 6.8 kHz LPF` BER, and hand-compute exact one-sided binomial $p$-value for 16/16 bits.

<details><summary>Reference Solution</summary>

Hand calc: $p_{\mathrm{val}} = 2^{-16} = 1/65536 = \mathbf{1.526\times 10^{-5}}$ ($z=4.0$). Script confirms embed SNR **`32.40 dB`**, with **`BER = 0.0`** and $p_{\mathrm{val}} = \mathbf{1.526\times 10^{-5}}$ both clean and after `15 dB AWGN + 6.8 kHz LPF`.

</details>

<a id="e16-08"></a>

#### E16-08: `[Lab · Zero-GPU]` AudioMarkBench Neural RVQ Re-Encoding Washout

**Problem**: Run `E16-08`, passing `E16-07`'s `32.40 dB` watermarked clip through a 4-codebook, 32-centroid, 16D latent, `3.2 kHz` bandlimited RVQ (seed `1608`). Record reconstruction SNR, latent quantization MSE, bit errors, BER, and binomial $p$-value.

<details><summary>Reference Solution</summary>

Reconstruction SNR stays **`21.55 dB`** (RVQ MSE **`0.0006`**), keeping speech clean; yet **`10`** of 16 bits flip, giving $\mathrm{BER} = 10/16 = \mathbf{0.625}$ and $p_{\mathrm{val}} = \mathbf{0.8949}$ (complete washout).

</details>

<a id="e16-10"></a>

#### E16-10: `[Challenge ★ · Lab]` Redwing Graph-Laplacian Discrete Token Spectral Decay Verification

**Problem**: Run `E16-10` ($V=32$, 4 clusters, intra-cluster `0.90`, stay `0.40` so $\gamma=0.60$, length `240`, bias `1.6`, $r=2$ rounds, seed `1610`): verify $\lambda_2$, two-step decay $(1-\gamma\lambda_2)^2$, eigen residual, Dirichlet energy, rewrite rate, and $z$-scores vs. random hash via Eq. `(16-9)`–`(16-10)`.

<details><summary>Reference Solution</summary>

$\lambda_2 = \mathbf{0.06933}$, two-step decay **`0.91854`**, eigen residual **`8.46e-16`**; Dirichlet energy **`0.0947`** vs. **`0.9766`**. Under **`82.92%`** token rewriting, random hash $z$ collapses from `9.553` to **`0.645`**, while Redwing stays strong from `8.779` to **`6.971`**.

</details>

<a id="e16-11"></a>

#### E16-11: `[Challenge ★ · Derivation & Lab]` Re-Encoding Shannon Capacity & PartialSpoof Platt Calibration

**Problem**: (1) **Hand calc**: Compute Shannon capacity and ratio via Eq. `(16-12)` for high-freq waveform (`2,000 Hz, -14 dB`) vs. low-freq latent (`1,200 Hz, +6 dB`). (2) **Zero-GPU lab**: Run `E16-11`, fitting Eq. `(16-13)` Platt scaling on the first 4 utterances and measuring ECE drop on held-out `[4:]`.

<details><summary>Reference Solution</summary>

1. Waveform $2000\log_2(1+0.03981)=\mathbf{112.64\ \mathrm{bps}}$ vs. latent $1200\log_2(1+3.9811)=\mathbf{2{,}779.75\ \mathrm{bps}}$ (**`24.68×`** ratio).
2. First-4-utterance fit gives $a^\star=\mathbf{7.079}, b^\star=\mathbf{14.893}$, cutting held-out `[4:]` ECE from **`0.2019`** to **`0.0172`** (**`11.7×`** drop).

</details>

<a id="e16-12"></a>

#### E16-12: `[Core · Derivation & Lab]` PeakNetFP Sparse Peak Point-Cloud Retrieval Under Time-Stretching

**Problem**: (1) **Hand calc**: Peaks `(1.0, 2.0, 5.0) s` stretch at `1.35×` to `(1.35, 2.70, 6.75) s`; compare Shazam $\Delta t_{12}$ vs. Eq. `(16-11)` $\rho_{123}$. (2) **Zero-GPU lab**: Run `E16-12` (5 tracks + `12 dB` noise at `0.75× / 1.00× / 1.35×`) for peak counts, triple hashes, and Top-1 hit rates.

<details><summary>Reference Solution</summary>

1. $\Delta t_{12}$ drifts `1.00 s →` **`1.35 s`** (miss); $\rho_{123}$ stays exact at $\ln 4 = \mathbf{1.3863}$.
2. Track 0 extracts **`15`** peaks (`270` triples); both hit **`100.0%`** at `1.00×`, Shazam drops to **`0.0%`** at `0.75×` and `1.35×` (`33.33%` mean), while PeakNetFP triples hold **`100.0%`** across all three speeds.

</details>

<a id="e16-13"></a>

#### E16-13: `[Lab · Zero-GPU]` McAdams Pole-Warping Anonymization & Privacy–Utility Curve

**Problem**: Run `E16-13` on order-12 LPC via Eq. `(16-14)`–`(16-15)`: (1) hand-compute warped $f_1'$ for $f_1=800\ \mathrm{Hz}$ ($f_s=16\ \mathrm{kHz}$) at $\alpha=0.80$; (2) verify $\alpha=1.00$ identity error and ignorant-attacker ASV EER, $\alpha=0.82$ same-speaker cosine, and utility across $\alpha\in\{1.00, 0.92, 0.82, 0.72\}$.

<details><summary>Reference Solution</summary>

1. $\phi_1=0.31416\ \mathrm{rad}\to 0.31416^{0.80}\approx 0.3960\ \mathrm{rad}\implies f_1'\approx\mathbf{1{,}008\ \mathrm{Hz}}$.
2. $\alpha=1.00$ max error **`1.11e-16`**; $\alpha=0.92$: EER `0.0%`, utility `0.9860`; sweet spot $\alpha=0.82$: same-speaker cosine **`0.8471`**, EER **`60.0%`**, utility **`0.9367`**; aggressive $\alpha=0.72$: EER **`80.0%`**, utility **`0.8673`**.

</details>

</details>

---

## Further Reading & Core Literature

1. **Audio Jailbreaks & Multimodal Guardrails**: VoiceJailbreak (`arXiv:2405.19103`); SpeechGuard (`arXiv:2405.08317`); GPT-4o System Card (`arXiv:2410.21276`); Chat-Audio Attacks (`arXiv:2411.14842`); Best-of-N (`arXiv:2412.03556`); AdvWave (`arXiv:2412.08608`); From Prompt to Perturbation (`arXiv:2502.00735`); AudioJailbreak (`arXiv:2505.14103`); Universal Acoustic Attacks (`arXiv:2505.14286`); AJailBench (`arXiv:2505.15406`); AudioTrust (`arXiv:2505.16211`); JALMBench (`arXiv:2505.17568`); Omni-SafetyBench (`arXiv:2508.07173`); SARSteer (`arXiv:2510.17633`); Rebellion (`arXiv:2511.09682`); SACRED-Bench / SALMONN-Guard (`arXiv:2511.10222`); AudioSafetyBench / AudioGuard (`arXiv:2604.08867`); Piggybacking on Perception / CADV (`arXiv:2607.28165`); Jailbreak-AudioBench.
2. **Deepfake Detection, Wild Generalization & Partial TFL**: Kinnunen et al. (2020), *min-tDCF*, IEEE/ACM TASLP; RawNet2 (`arXiv:2011.01108`); AASIST (`arXiv:2110.01200`); Wav2Vec2-AASIST (`arXiv:2202.12233`); PartialSpoof (`arXiv:2104.02518`, `2204.05177`); MLAAD (`arXiv:2401.09512`); Codecfake / CodecFake (`arXiv:2405.04880`, `2406.08112`, `2406.07237`); RawBMamba / XLSR-Mamba / MamBo (`arXiv:2406.06086`, `2411.10027`, `2601.02944`); BAM (`arXiv:2407.21611`); ASVspoof 5 (`arXiv:2408.08739`, `2408.11152`, `2601.03944`); DFADD (`arXiv:2409.08731`); LlamaPartialSpoof (`arXiv:2409.14743`); SpoofCeleb (`arXiv:2409.17285`); CodecFake+ (`arXiv:2501.08238`); **Deepfake-Eval-2024** (`arXiv:2503.02857`); SafeSpeech (`arXiv:2504.09839`); LOCO (`arXiv:2505.01880`); Out-of-Domain TFL (`arXiv:2507.03468`); SAL (`arXiv:2601.21925`); Split and Conquer (`arXiv:2604.02913`); TDLMC (`arXiv:2609.10051`); BISL (`arXiv:2609.25822`); Non-Speech Shortcut (`arXiv:2612.15342`); SRDF (`arXiv:2612.17016`).
3. **Three Watermark Generations, Provenance Standards & Neural AFP**: DeAR (`arXiv:2212.02339`); WavMark (`arXiv:2308.12770`); Timbre Watermarking (`arXiv:2312.03410`); AudioSeal (`arXiv:2401.17264`); SilentCipher (`arXiv:2406.03822`); AudioMarkBench (`arXiv:2406.06979`); WMCodec (`arXiv:2409.12121`); IDEAW (`arXiv:2409.19627`); GraFPrint (`arXiv:2410.10994`); PeakNetFP (`arXiv:2506.21086`); Music Foundation Fingerprinting (`arXiv:2511.05399`); Latent-Mark (`arXiv:2603.05310`); Codec-Internal Latent WM (`arXiv:2607.21132`); NeuMark (`arXiv:2609.25719`); DeltaMark (`arXiv:2609.25830`); Redwing (`arXiv:2609.33774`); Cross-Codec Augmentation (`arXiv:2611.04716`); Meta OmniSealBench; Google DeepMind SynthID Audio (`SynthID.com` public verification portal); C2PA Specification `2.1 → 2.5` (2.2 soft-binding API, 2.3 native OGG Vorbis, 2.5 released Oct 2026).
4. **Voiceprint Privacy & Global Audio AI Regulations as of 2026-12-25**: Patino et al. (2021), *McAdams Coefficient*, Interspeech; VoicePrivacy Challenge 2024 & 2026; HearSay (`arXiv:2601.03783`); Regulation (EU) 2024/1689 (EU AI Act Art. 5 & Art. 50, formal guidance `2026-07-20`, `Digital Omnibus`); China CAC et al. *Measures for Labeling AI-Generated Synthetic Content* & **GB 45438-2025** (in force `2025-09-01`); US FCC TCPA AI Voice Ruling & 10-Business-Day Revocation Rule (effective `2025-04-11`); California **SB 1000** (signed `2026-09-30`, abolishing SB 942 / AB 853 1M MAU threshold); Illinois **BIPA §15 / SB 2979** (single per-person recovery); Tennessee ELVIS Act (`2024-07-01`); US 119th Congress *NO FAKES Act* (`S.4591 / H.R.8915`, pending, not enacted).
