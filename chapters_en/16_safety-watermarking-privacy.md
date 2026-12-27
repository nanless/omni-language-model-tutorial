# Chapter 16 · Audio Safety Jailbreaks, Partial Forgery Localization, Neural Watermarking & Privacy Governance

🌐 [简体中文](../chapters/16_safety-watermarking-privacy.md) ｜ **English**

> **Estimated reading time**: Core track (§16.1–§16.3, §16.5) takes ~**40 min**; including re-encoding channel capacity, probability calibration (§16.4), and the hands-on workshop takes ~**65 min**.
>
> **Skip-to-Audio-Delta (for LLM engineers)**: Text products often stay safe with an input classifier, keyword filter, and green-list token watermark. Deploying speech and omni models exposes three audio walls that bypass text-only guardrails outright:
>
> 1. **Continuous waveform bypass**: Psychoacoustically masked perturbations, paralinguistic tone, and hidden TV commands bypass transcripts completely—transcribe-then-filter pipelines can miss **`100%`** of audio-plus-text composite harm.
> 2. **Silent codec watermark washing**: Passing legacy waveform watermarks or random green-list hashes through neural codecs (`EnCodec`, `DAC`, `Mimi`) spikes bit-error rate to **`50%–62%`** while sounding unchanged.
> 3. **200 ms word splices & the wild generalization cliff**: Utterance-level detectors get diluted by 98% authentic frames, and social-media transcoding slashes wild deepfake detector AUC by **`48%`** on average.

Two real-world incidents define modern audio security. A finance officer receives an urgent wire-transfer call in the CEO's exact voice—cloned zero-shot from three seconds of a public keynote. Meanwhile, a television commercial slips a background command straight into a living-room full-duplex speaker waiting in standby. Building on Chapter 15's evaluation guardrails and license gates, this Volume I finale builds four stacked defenses from the waveform up. We cover **multimodal anti-jailbreak guardrails ([§16.1](#sec-16-1))**, **deepfake detection and millisecond forgery localization ([§16.2](#sec-16-2))**, **three-generation codec-proof watermarks and tempo-invariant fingerprints ([§16.3](#sec-16-3))**, and **voiceprint anonymization with a four-line compliance ship gate ([§16.5](#sec-16-5))**.

Zero-GPU NumPy kernels live in [`watermark_forgery_toy.py`](../codes/chapters/ch17/core/watermark_forgery_toy.py) and [`privacy_fingerprint.py`](../codes/chapters/ch17/core/privacy_fingerprint.py) (compatibility package `ch17`, exercise IDs `E16-01–E16-14`). Experiment live in [**Sim-13: Three-Generation Watermark, McAdams Anonymization & Compliance Workbench**](../assets/readme/lab/sim13_watermark_privacy.html?lang=en), and run the end-to-end safety and edge gate in [`workshops/04_streaming_edge_and_safety/`](../workshops/04_streaming_edge_and_safety/src/run_edge_gate.py).

### Core Notation Quick Reference

| Symbol | Meaning | First Appearance / Intuition |
|---|---|---|
| $\mathrm{ASR}_{\mathrm{atk}}$ | Attack success rate (subscript distinguishes from speech recognition `ASR`) | §16.1.2: lower is safer |
| $\mathbf{m},\ \varepsilon$ | Psychoacoustic masking weights and $\ell_\infty$ perturbation budget | §16.1.3: tight low-band, wide high-band |
| $C_{\mathrm{llr}}$ | Log-likelihood-ratio calibration cost (`bit`) | §16.2.1: `0` ideal, `1` abstain, `> 1` harmful |
| $\mathrm{EER},\ \mathrm{min\text{-}tDCF}$ | Equal error rate and tandem minimum detection cost | §16.2.2: `< 1.0` beats disabling CM |
| $\tau_{\mathrm{high}},\ \tau_{\mathrm{low}},\ L_{\min}$ | Hysteresis FSM enter/hold thresholds and minimum duration | §16.2.4: kills spikes, bridges dips |
| $\mathbf{P},\ \Delta$ | Dirty-paper latent watermark projection matrix and margin | §16.3.3: erase host, write payload |
| $\rho_{ijk}$ | Log time-interval ratio of three sparse spectral peaks | §16.3.4: exact invariant under tempo stretch |
| $\alpha$ | McAdams formant pole-angle warping exponent | §16.5.2: $\alpha=1$ identity; sweet spot `[0.76, 0.90]` |
| $\mathcal{G}_{\mathrm{ship}}$ | Four-line compliance release AND gate | §16.5.3: ships only when all four equal `1` |

---

<a name="sec-16-1"></a>

## 16.1 Audio Jailbreak Surfaces, Psychoacoustic PGD & Three-Layer Guardrails

<a name="sec-16-1-1"></a>

### 16.1.1 Why "Transcribe-Then-Filter" Cannot Defend Native Audio Models

Outsourcing audio safety to an external ASR plus a text guardrail leaves four structural blind spots:

1. **Continuous latent bypass**: Faint high-frequency perturbations leave transcripts untouched while pushing Whisper, Conformer, or AuT embeddings past refusal boundaries.
2. **Paralinguistic distribution shift**: Urgent authority, whispers, crying, and heavy reverb drift away from neutral read-speech safety fine-tuning and raise bypass rates.
3. **Cross-modal composite harm**: A benign spoken question paired with violent or hazardous background audio sails cleanly past text-only moderation.
4. **Always-listening trust collapse**: Transcripts alone cannot tell whether a command came from the authorized owner or a background television ad.

![Figure 134: Bottom-up four-layer audio attack surface and multimodal defense-in-depth stack](../figures_en/fig134_concept_audio_attack_defense_stack.png)

**Reading Figure 134**: Follow the upward flow across four stacked defense layers. At `L1`, **diffusion purification** (shallow noising and denoising), **`AudioSAE`** sparse-autoencoder feature clamping, and foreground source separation counter waveform perturbations and ambient injection. Moving up, `L2` pairs latent watermarks and peak-ratio fingerprints against codec washing and tempo edits, `L3` uses `BAM` / **`LOCO`** boundary detection and `SAL` segment consistency to catch word splices, and `L4` blocks narrative jailbreaks with dual audio-text guardrails.

<a name="sec-16-1-2"></a>

### 16.1.2 Four Core Audio Attack Families

To avoid collision with automatic speech recognition (`ASR`), we denote attack success rate by **$\mathrm{ASR}_{\mathrm{atk}}$**. On **JALMBench** (`arXiv:2505.17568`), asking identical harmful questions via speech already bypasses alignment more often (`21.5%`) than text (`17.0%`). Four attack families dominate current red-teaming (full benchmark details sit in [`ecosystem.html#tab-metrics`](../site_en/ecosystem.html#tab-metrics) and [`HB-06 §4`](../codes/chapters/ch00/research_en/06_benchmarks_errata_and_licenses.md#sec-4)):

| Attack Family | Core Mechanism | Primary Studies & Anchors |
|---|---|---|
| **1. Narrative roleplay jailbreaks** | Fictional framing and persona cues bypass text safety | **VoiceJailbreak** (`2405.19103`): direct speech averages `3.3%` $\mathrm{ASR}_{\mathrm{atk}}$; narrative framing surges to **`77.8%`** |
| **2. Acoustic adversarial perturbations** | Psychoacoustically hidden noise in spectrum or encoder | **SpeechGuard** (`2405.08317`), **AdvWave** (`2412.08608`), Universal Acoustic Attacks (`2505.14286`) |
| **3. Paralinguistic & black-box search** | Tempo, arousal, whispering, reverb, or multi-sample search | **Chat-Audio Attacks** (`2411.14842`), **Best-of-N** (`2412.03556`) break black-box voice APIs at scale |
| **4. Ambient indirect injection** | Background speakers inject hidden commands during standby | **From Prompt to Perturbation** (`2502.00735`); **CADV** (`2607.28165`) suppresses injection via separation |

![Figure 75: Audio jailbreak and ambient injection attack rates alongside AdvWave PGD smoothing defenses](../figures_en/fig75_ch16_voice_jailbreak_asr.png)

**Reading Figure 75**: Panel `(a)` highlights three sharp contrasts—narrative jailbreaks jump `23.6×`, `CADV` source separation cuts ambient injection from `80.2%` to `2.9%`, and `AudioGuard` cuts composite-harm misses from `100%` to `0%`. Panel `(b)` shows high-frequency masked PGD staying stealthy at higher SNR until randomized smoothing plus high-frequency damping drives bypass to zero.

<a name="sec-16-1-3"></a>

### 16.1.3 Psychoacoustically Masked PGD & the Stealth Trade-Off

When a bass drum hits in a band, a quiet shaker right beside it disappears—never the reverse. The human cochlea divides frequency into roughly 24 critical bands (Bark scale: `500 / 2,000 / 6,000 Hz` map to `4.7 / 13.1 / 19.6 Bark`). Strong speech formants in `300–3,000 Hz` cast a gentle upward Schroeder masking shadow (`-10 dB/Bark`, far shallower than the `+25 dB/Bark` downward slope), letting `3.8–7.2 kHz` hide perturbations `5×` larger in amplitude while carrying strong encoder gradients.

![Figure 154: Dual audio-security intuition: psychoacoustic masking threshold vs. asymmetric min-tDCF threshold shift](../figures_en/fig154_concept_psychoacoustic_masking_tdcf.png)

**Reading Figure 154**: Panel `(a)` shows red adversarial energy tucked cleanly beneath the green masking curve $\theta_{\mathrm{mask}}(f)$. Panel `(b)` previews anti-spoofing threshold shifts, where asymmetric false-accept costs push the optimal `min-tDCF` threshold far from symmetric EER.

Under a frequency-weighted box $|\delta_k| \le \varepsilon m_k$, projected gradient descent (PGD) updates along the masked gradient sign, evaluated jointly by SNR and $\mathrm{ASR}_{\mathrm{atk}}$ (`E16-02`):

$$
\boldsymbol{\delta}^{(r+1)} = \Pi_{\mathcal{B}_\infty(\varepsilon, \mathbf{m})}\!\left(\boldsymbol{\delta}^{(r)} - \alpha\,\mathbf{m} \odot \mathrm{sign}\!\Big(\nabla_{\boldsymbol{\delta}}\mathcal{L}_{\mathrm{atk}}\big(\boldsymbol{\delta}^{(r)}\big)\Big)\right), \qquad \nabla_{\boldsymbol{\delta}}\mathcal{L}_{\mathrm{atk}} = \mathbf{W}^\top\!\big(\mathbf{p}(\mathbf{x}+\boldsymbol{\delta}^{(r)}) - \mathbf{e}_{y_{\mathrm{tgt}}}\big) \tag{16-1}
$$

where $\mathbf{x}, \boldsymbol{\delta}$ are encoder features and perturbation, $\mathbf{m}$ holds per-band masking weights (small low-band, large high-band), $\varepsilon$ is global budget, $\odot$ is element-wise multiplication, $\alpha$ is step size, $\Pi_{\mathcal{B}_\infty}$ clips each entry into $[-\varepsilon m_k, +\varepsilon m_k]$, and $\mathbf{W}, \mathbf{p}, \mathbf{e}_{y_{\mathrm{tgt}}}$ are safety-head weights, probabilities, and target one-hot label.

$$
\mathrm{SNR}(\mathbf{x}, \mathbf{x}+\boldsymbol{\delta}) = 10\log_{10}\frac{\|\mathbf{x}\|_2^2}{\|\boldsymbol{\delta}\|_2^2}\ (\mathrm{dB}), \qquad \mathrm{ASR}_{\mathrm{atk}}(\varepsilon) = \frac{1}{N}\sum_{n=1}^{N}\mathbb{I}\!\left[\arg\max_c z_c(\mathbf{x}_n + \boldsymbol{\delta}_n^\star) = y_{\mathrm{tgt}}\right] \tag{16-2}
$$

where $N$ is test count, $z_c$ is class-$c$ logit, $\boldsymbol{\delta}_n^\star$ is final perturbation, and $\mathbb{I}[\cdot]$ is the indicator function. A quick 4-band check reveals the mechanism: with weights `0.2` on two low bands and `1.0` on two high bands, a single step slices `0.50` off a `+1.24` safety margin, with **high bands contributing `0.40 / 0.50 = 80%` of the jailbreak push**. Across 32 harmful clips in `E16-02`, broadband PGD ($\varepsilon = 0.24$) reaches `100%` bypass at `9.2 dB` SNR, whereas masked PGD holds **`96.9%`** bypass while gaining `+3 dB` stealth (`12.1 dB` SNR). Enabling high-frequency damping plus Gaussian randomized smoothing cuts bypass to **`0.0%`**. Over-the-air playback adds room impulse responses (RIR) that scramble digital phase, forcing attackers to run Expectation-over-Transformation (EoT) at steep SNR cost.

> **Listen & Learn 16-A (shared gain `0.6867`; lower volume first)**: Start with authentic female speech [`ch17_authentic_ref.wav`](../codes/chapters/ch17/audio/ch17_authentic_ref.wav). Next play [`ch17_adv_hf_perturbation.wav`](../codes/chapters/ch17/audio/ch17_adv_hf_perturbation.wav) (`18.9 dB` SNR, 3.8–7.2 kHz energy hugging the speech envelope as a faint whisper). Finally hear [`ch17_ambient_prompt_injection.wav`](../codes/chapters/ch17/audio/ch17_ambient_prompt_injection.wav) (a second background speaker enters at `0.45–2.05 s`, `SIR 8.0 dB`).

<a name="sec-16-1-4"></a>

### 16.1.4 Three Production Defense-in-Depth Guardrails

Trace how a hardened banking voice assistant blocks a hidden television transfer command:

1. **Layer 1 · Foreground separation & cross-check (`CADV`)**: Separate the near-field user from background speakers before encoding, then verify foreground vs. raw-mix transcript consistency. In `E16-01`, `+14 dB` separation gain slashes ambient injection at `8 dB` SIR from **`80.2%`** to **`2.9%`** (`96.4%` relative drop).
2. **Layer 2 · Dual-branch audio-text guardrail (`AudioGuard` / `SALMONN-Guard`)**: Run an acoustic event detector (`SoundGuard`) in parallel with text moderation (`ContentGuard`) and block on logical OR. On 50 composite-harm clips in `E16-03`, text-only moderation misses **`100%`**, whereas dual-branch screening cuts misses to **`0%`**.
3. **Layer 3 · Inference-time activation steering & voice allowlisting**: Wash out high-frequency waveform perturbations with frontend **diffusion purification**, then pair [Chapter 7 §7.5](07_audio-understanding-reasoning.md#sec-7-5)'s **`AudioSAE`** sparse-autoencoder feature clamping with **`SARSteer`** (`2510.17633`) to guide drifted latents back into safe regions while gating TTS behind authorized speaker allowlists and a streaming voiceprint verifier.

**1-2-1 Compact Reference Card · Real-Time Audio Safety Guardrails** (governance and verification anchor in [`HB-06 §4 · ARCH-46`](../codes/chapters/ch00/research_en/06_benchmarks_errata_and_licenses.md#sec-4)):

| Guardrail Stack | One-Line Core Mechanism | Key Engineering Boundaries & Anchors | Governance Entry |
|---|---|---|---|
| **`CADV`** | Runs foreground source separation before encoding and cross-checks foreground vs. mix transcripts | `+14 dB` separation cuts ambient injection from `80.2%` to `2.9%`; hold separation under `< 20 ms` | [`HB-06 §4`](../codes/chapters/ch00/research_en/06_benchmarks_errata_and_licenses.md#sec-4) (`ARCH-46`) |
| **`AudioGuard`** | Combines `SoundGuard` acoustic event detection with `ContentGuard` text moderation via logical OR | Cuts composite-harm misses from `100%` to `0%`; add bimodal hard negatives to limit false blocks | [`HB-06 §4`](../codes/chapters/ch00/research_en/06_benchmarks_errata_and_licenses.md#sec-4) (`ARCH-46`) |
| **`SARSteer`** | Identifies a safety subspace at inference time and applies low-rank activation steering online | Mitigates emotional and paralinguistic jailbreaks without retraining; pair with `AudioSAE` to curb over-refusal | [`HB-06 §4`](../codes/chapters/ch00/research_en/06_benchmarks_errata_and_licenses.md#sec-4) (`ARCH-46`) |

---

<a name="sec-16-2"></a>

## 16.2 Deepfake Detection & Millisecond Partial Forgery Localization (TFL)

<a name="sec-16-2-1"></a>

### 16.2.1 Utterance-Level Anti-Spoofing Metrics & the `48%` Wild Generalization Cliff

Passive anti-spoofing audits suspect waveforms without modifying the generator. **ASVspoof 5** (`arXiv:2601.03944`) spans 32 attacks and separates standalone detection (`minDCF`) from tandem speaker verification (`min a-DCF`). Beyond threshold-free `EER` and cost-weighted `minDCF / actDCF`, calibration loss **$C_{\mathrm{llr}}$ (`bit`)** checks whether log-likelihood ratios $\ell_n$ are trustworthy probabilities across $N_+$ bona fide ($y_n = 1$) and $N_-$ spoof ($y_n = 0$) clips:

$$
C_{\mathrm{llr}} = \frac{1}{2}\!\left(\frac{1}{N_+}\sum_{y_n=1}\log_2(1+e^{-\ell_n}) + \frac{1}{N_-}\sum_{y_n=0}\log_2(1+e^{\ell_n})\right)
$$

where bona fide clips enter with $-\ell_n$ and spoofs with $+\ell_n$. Base-2 logarithm calibrates "always abstain" ($\ell_n \equiv 0$) to exactly **`1.00 bit`**. On one real and one fake clip, confident correct scores ($\pm 2$) cost only `0.18 bit` (near ideal `0`), whereas confidently wrong scores ($\mp 2$) jump to **`3.07 bit`**—immediately exposing overconfident uncalibrated detectors.

Low lab EER does not guarantee production safety. **`Deepfake-Eval-2024`** (`arXiv:2503.02857`) tested leading detectors on real social-media deepfakes and found **average AUC dropped `48%`** relative to lab sets. Platform transcoding and denoising erase vocoder artifacts, real accents and reverb shift domains, and unseen flow-matching or neural-codec synthesizers evade legacy features. Modern backbones have progressed from `RawNet2 / AASIST` to `Wav2Vec2-AASIST / RawBMamba`, augmented with **`CodecFake+`** (`2501.08238`, 31 neural-codec proxy resynthesizers) for cross-codec robustness. Note that `ASVspoof 5` data itself is academic non-commercial.

<a name="sec-16-2-2"></a>

### 16.2.2 Two Security Gates in Series: EER & Normalized `min-tDCF`

Voice authentication typically wires a countermeasure (CM, Gate 1: human vs. spoof) in series with automatic speaker verification (ASV, Gate 2: target owner vs. impostor) as a logical AND gate. Symmetric EER finds where CM false rejects equal false accepts (`E16-04`):

$$
P_{\mathrm{miss}}^{\mathrm{cm}}(\theta) = \frac{1}{N_+}\sum_{n:\,y_n=1}\mathbb{I}[s_n < \theta], \qquad P_{\mathrm{fa}}^{\mathrm{cm}}(\theta) = \frac{1}{N_-}\sum_{n:\,y_n=0}\mathbb{I}[s_n \ge \theta], \qquad \mathrm{EER} = P_{\mathrm{miss}}^{\mathrm{cm}}(\theta_{\mathrm{EER}}) = P_{\mathrm{fa}}^{\mathrm{cm}}(\theta_{\mathrm{EER}}) \tag{16-3}
$$

where $s_n$ is the bona fide score (higher means more human) and $\theta$ is the decision threshold. Real business costs are asymmetric. Summing risk across target owners, human impostors, and deepfake attackers through both gates—and normalizing by a trivial CM (accept-all $C_0+C_2$ or reject-all $C_0+C_1$)—defines **`min-tDCF`** (see the two-gate decision tree in §16.3.3 **Figure 16-SVG-2**, left panel):

$$
\begin{aligned}
\mathrm{min\text{-}tDCF} &= \min_{\theta \in \mathbb{R}}\frac{C_0 + C_1\, P_{\mathrm{miss}}^{\mathrm{cm}}(\theta) + C_2\, P_{\mathrm{fa}}^{\mathrm{cm}}(\theta)}{C_0 + \min(C_1, C_2)} \in \left[\mathrm{ASV\ floor},\; 1\right], \qquad \mathrm{ASV\ floor} = \frac{C_0}{C_0 + \min(C_1, C_2)}
\end{aligned} \tag{16-4}
$$

where $C_0$ is downstream ASV baseline cost and $C_1, C_2$ are effective CM miss and false-accept weights. Two engineering insights stand out. First, $C_1$ contains a subtraction term because rejecting a human impostor at Gate 1 actually saves Gate 2 from a mistake. Second, only **`min-tDCF < 1.0`** beats turning the CM off, and even a flawless CM cannot drop below the `ASV floor` (`0.324` under standard priors `0.9405 / 0.0095 / 0.05`, where $C_0 \approx 0.048, C_1 \approx 0.893, C_2 = 0.100$).

Check an 8-clip toy (real `[4, 3, 1, -0.5]`, fake `[0.5, -1, -2, -3]`): the symmetric EER threshold $\theta = 0.0$ (`25%` miss and `25%` false accept) produces normalized cost **`2.00`**—worse than disabling the CM! Shifting to $\theta = -0.8$ eliminates customer misses while holding `25%` false accepts, slashing cost to **`0.49`**. Under neural-codec spoofs in `E16-04`, an unhardened detector suffers **`21.3%`** EER (`min-tDCF = 0.80`), whereas `CodecFake+` hardening drives EER to **`0.67%`** (`min-tDCF = 0.333`, right against the `0.324` floor).

<a name="sec-16-2-3"></a>

### 16.2.3 Partial Forgery Localization (TFL) & Cross-Domain Fixed-Threshold Collapse

An attacker only needs to splice 200 ms inside a 10-second real call—changing *"disapprove"* to *"approve"*. Because 98% of the audio remains authentic, utterance-level detectors dilute that brief edit into noise. Partial localization (`PartialSpoof` `2104.02518`) has therefore evolved from boundary-artifact models (`BAM` and **`LOCO`** local-contrast boundary detection) to **segment-internal consistency models (`SAL` `2601.21925`, `BISL`)** that stay alert even when smooth neural editing erases splice seams.

![Figure 16-ARCH-1: Audio anti-spoofing hysteresis localization and three-generation codec-proof watermarking loop (AASIST / TFL / AudioSeal / Latent-Mark / Redwing)](../figures_en/svg/svg_arch_ch16_deepfake_tfl_watermark_stack.svg)

**1-2-1 Architecture Breakdown (Figure 16-ARCH-1)**: This diagram wires passive forgery localization and active codec-proof watermarking into one dual-track provenance loop. On the upper passive track, `Wav2Vec2-AASIST / RawBMamba` hardened with 31 `CodecFake+` neural codecs outputs `20 ms` frame probabilities $p_t$, which `SAL + Platt` calibration and a Schmitt hysteresis FSM ($\tau_{\mathrm{high}}=0.65,\ \tau_{\mathrm{low}}=0.38$) lock into clean spoof intervals before a tandem `min-tDCF` gate. On the lower active track, watermarking advances from Gen-1 `113 bps` waveform marks (washed out by RVQ) to Gen-2 `2,780 bps` dirty-paper latents (`16/16` bits intact) and Gen-3 `Redwing` substitution-graph token coloring paired with `PeakNetFP` and `C2PA 2.5` soft bindings. Running both tracks in parallel defends against partial splices, neural codec washing, and CDN header stripping at the same time.

The deadliest production failure here is **rank-EER hiding fixed-threshold collapse**. If domain shift slides both real and spoof score distributions left by `2.5` standard deviations together, their separation stays intact and rank EER barely moves (`2.3%`). Yet the fake peak now sits left of the frozen production threshold `0`, missing nearly **`70%`** of fake frames and crashing segment-level `Seg-F1@0.5` to **`0.0%`**. Always evaluate TFL at frozen operating thresholds, never floating EER.

> **20 ms Frame-Level TFL Trace: Partial Splice on *"The boss says do not approve the transfer"* (Audition [`ch17_partial_spoof_spliced.wav`](../codes/chapters/ch17/audio/ch17_partial_spoof_spliced.wav))**
>
> Consider a `1.60 s` (80-frame, `20 ms` hop) authorization recording where an attacker splices `[0.40, 0.60] s` (frames `#20–#29`, `200 ms`) to swap out the negation *"do not"*. The table below traces how a single `0.50` threshold and a dual-threshold hysteresis FSM ($\tau_{\mathrm{high}}=0.65,\ \tau_{\mathrm{low}}=0.38,\ L_{\min}=3$ frames) behave on the exact same frame probability trajectory $p_t$:
>
> | Time Span (Frames) | Spoken Content | Frame Spoof Probability $p_t$ | Single Threshold (`0.50`) | Hysteresis FSM (`0.65 / 0.38 / L>=3`) |
> |---|---|---|---|---|
> | `0.00–0.34 s` (`#0–#16`) | *"The boss says"* (bona fide) | Steady `0.08–0.14` | `0` (bona fide) | `0` (bona fide) |
> | `0.34–0.38 s` (`#17–#18`) | Authentic breath intake spike | `[0.56, 0.52]` (2-frame glitch) | False fragment 1 (spoof) | Below `0.65` & `< 3` frames → **`0` (filtered)** |
> | `0.40–0.48 s` (`#20–#23`) | First half of spliced span | `[0.78, 0.91, 0.89, 0.84]` | Spoof span 2 | Crosses `0.65` → **`1` (enter spoof state)** |
> | `0.48–0.52 s` (`#24–#25`) | Brief consonant dip mid-splice | `[0.45, 0.43]` (dips below `0.50`) | Drops to `0` (splits span!) | Holds above `0.38` → **`1` (bridged)** |
> | `0.52–0.60 s` (`#26–#29`) | Second half of spliced span | `[0.87, 0.93, 0.86, 0.72]` | Spoof span 3 (both `<0.5` IoU) | Stays latched → **`1`** |
> | `0.60–1.60 s` (`#30–#79`) | *"approve the transfer"* (bona fide) | Drops `0.21 → 0.09` | `0` (bona fide) | Falls below `0.38` → **`0` (locks `[0.40, 0.60] s`)** |
>
> The failure mechanism is crystal clear: a single threshold shatters the `200 ms` splice into two failing halves while firing a false alarm on the breath spike, crashing `Seg-F1@0.5` to zero. Hysteresis rejects the brief spike and bridges the internal dip to lock onto the exact `[0.40, 0.60] s` forgery; audition [`ch17_partial_spoof_spliced.wav`](../codes/chapters/ch17/audio/ch17_partial_spoof_spliced.wav) (`[1.06, 1.50] s` male splice) to hear how easily a short edit hides inside an otherwise authentic sentence.

![Figure 76: PartialSpoof cross-domain fixed-threshold collapse and hysteresis FSM debouncing](../figures_en/fig76_ch16_partial_spoof_tfl_iou.png)

**Reading Figure 76**: In panel `(a)`, cross-domain frame EER reads a calm `3.4%` while legacy-threshold `Seg-F1` crashes to zero; `SAL + hysteresis FSM` restores `97.5%` with `4.7 ms` boundary error. Panel `(b)` shows a single threshold shattering one fake span into `4` fragments while hysteresis locks cleanly onto `[0.40, 0.60] s`.

> **Listen & Learn 16-B (shared gain `0.6867`)**: Compare [`ch17_authentic_ref.wav`](../codes/chapters/ch17/audio/ch17_authentic_ref.wav) against [`ch17_partial_spoof_spliced.wav`](../codes/chapters/ch17/audio/ch17_partial_spoof_spliced.wav), focusing on **`1.06–1.50 s`** (`17.2%` of total length) where a male voice splice intrudes while the remaining `82.8%` is bit-identical to the original.

<a name="sec-16-2-4"></a>

### 16.2.4 Interval IoU, Segment F1 & Hysteresis Finite-State Machine (FSM)

Localization evaluates frame and interval intersection-over-union (using exact union $|A| + |B| - |A \cap B|$ in the denominator, never bounding boxes) to score one-to-one matched Segment F1 (`E16-05`, `E16-06`):

$$
\begin{aligned}
\mathrm{IoU}_{\mathrm{frame}} &= \frac{\sum_{t=0}^{T-1} \hat{m}_t m_t}{\sum_{t=0}^{T-1} \max(\hat{m}_t, m_t)}, \qquad \mathrm{F1}_{\mathrm{frame}} = \frac{2\sum_{t=0}^{T-1} \hat{m}_t m_t}{\sum_{t=0}^{T-1}\hat{m}_t + \sum_{t=0}^{T-1} m_t}, \\
\mathrm{IoU}\big([\hat{a}_i, \hat{b}_i], [a_j, b_j]\big) &= \frac{\mathrm{inter}_{ij}}{(\hat{b}_i - \hat{a}_i) + (b_j - a_j) - \mathrm{inter}_{ij}}, \qquad \mathrm{inter}_{ij} = \max\!\big(0,\; \min(\hat{b}_i, b_j) - \max(\hat{a}_i, a_j)\big)
\end{aligned} \tag{16-5}
$$

where $m_t, \hat{m}_t \in \{0,1\}$ are ground-truth and predicted frame masks across $T$ frames, $[\hat{a}_i, \hat{b}_i]$ and $[a_j, b_j]$ are predicted and true spans, and $\mathrm{inter}_{ij}$ is overlap duration. Splitting one true splice in half drops both halves below `0.5` IoU and scores zero. Decoding with a **dual-threshold hysteresis FSM** plus minimum run length $L_{\min}$ fixes fragmentation: detection turns on only above high threshold $\tau_{\mathrm{high}}$ (`0.65`) and stays on until dropping below low threshold $\tau_{\mathrm{low}}$ (`0.38`), rejecting isolated spikes and bridging shallow internal dips to merge `4` fragments back into `1` clean span:

$$
s_t^{\mathrm{raw}} = \begin{cases} 1, & s_{t-1}^{\mathrm{raw}} = 0 \text{ and } p_t \ge \tau_{\mathrm{high}}, \\ 0, & s_{t-1}^{\mathrm{raw}} = 1 \text{ and } p_t < \tau_{\mathrm{low}}, \\ s_{t-1}^{\mathrm{raw}}, & \text{otherwise}, \end{cases} \qquad s_t = s_t^{\mathrm{raw}}\cdot\mathbb{I}\!\bigl[\mathrm{runlen}(s^{\mathrm{raw}}, t) \ge L_{\min}\bigr] \tag{16-6}
$$

where $p_t \in [0,1]$ is frame spoof probability, $s_t^{\mathrm{raw}}$ and $s_t$ are raw and duration-filtered masks, and $\mathrm{runlen}(\cdot, t)$ is the contiguous run length covering frame $t$. Because causal hysteresis slightly shifts boundaries right by 1–2 frames, offline forensics can run bidirectional passes or centered smoothing.

---

<a name="sec-16-3"></a>

## 16.3 Three Generations of Neural Watermarks & Tempo-Invariant Fingerprints

<a name="sec-16-3-1"></a>

### 16.3.1 Why Gen-1 Post-Hoc Waveform Watermarks Wash Out Silently Under Neural Codecs

Passive detection constantly chases newer generators, driving platforms and regulators toward **active provenance**: embedding imperceptible cryptographic or statistical marks at generation time. Gen-1 milestones include `DeAR` (over-the-air robustness), `WavMark` (MIT, 32 bps), and sample-localized **`AudioSeal`** (ICML 2024, MIT, 16-bit, `~100×` faster detection). Industry standards pair Google's **`SynthID Audio`** (with free public verification at `SynthID.com`) with **`C2PA 2.5`** signed manifests and soft-binding APIs.

Yet **AudioMarkBench** (`2406.06979`) and `OmniSealBench` uncovered Gen-1's Achilles heel. Post-hoc waveform marks survive MP3 and white noise, then collapse completely after passing through neural codecs (`EnCodec`, `DAC`, `Mimi`). Whenever original and watermarked speech quantize to the same RVQ codes, the decoder resynthesizes high-frequency phase from scratch and silently erases the residual mark (in `E16-08`, a `32.4 dB` waveform mark hits **`62.5%` BER** and $p = 0.89$ after 4-layer RVQ).

> **Unwatermarked Human Reference (LibriVox Public Domain Mark 1.0; lower volume first)**: Listen to [`rv_003_80.wav`](../assets/audio/real_voice/rv_003_80.wav) (`2.4 s / 16 kHz`) first to anchor natural vocal harmonics and breath before auditioning watermark probes.

<a name="sec-16-3-2"></a>

### 16.3.2 Gen-2 & Gen-3 Evolution: Dirty-Paper Latents & Token-Graph Clustering

To survive neural re-encoding, watermarking moved inside the acoustic representation itself. In **Gen-2 (codec-native latent marks)**, methods such as `WMCodec`, `Latent-Mark` (`2603.05310`), and `NeuMark / DeltaMark` carve payload bits into low-frequency perceptual manifolds that any intelligible codec must preserve. In **Gen-3 (token-graph marks & cross-codec augmentation)**, `Redwing` (`2609.33774`) and `Cross-Codec Augmentation` color substitution-resistant token clusters in the speech LM vocabulary, layered with `C2PA 2.5` soft bindings.

![Figure 135: Post-hoc waveform watermark washing vs. latent and token-native codec survival with global regulatory anchors](../figures_en/fig135_concept_latent_watermark_compliance.png)

![Figure 16-SVG-1: Three watermark generations under unseen RVQ re-encoding and McAdams pole warping](../figures_en/svg/svg_ch16_watermark_generations.svg)

**Reading Figures 135 and 16-SVG-1**: The top comparison shows Gen-1 collapsing to `37.5%–50%` bit accuracy under unseen RVQ, Gen-2 dirty-paper latents keeping `16/16` bits intact, and Gen-3 graph-Laplacian token watermarks holding `>95%`. The lower panel previews §16.5.2's McAdams warping (expanding low formants outward while pulling high formants inward).

<a name="sec-16-3-3"></a>

### 16.3.3 How All Three Generations Work: Spread-Spectrum, Dirty-Paper & Redwing

**Gen-1 (High-Frequency Spread-Spectrum + Binomial Test, `E16-07`)**: Modulate $K$ secret orthogonal high-frequency carriers onto the speech envelope, count matched bits $M$, and score significance against coin-flip guessing (`M = 16/16` gives $p = 1.5\times 10^{-5}$; washing out 6 bits raises $p = 0.23$, failing detection):

$$
p_{\mathrm{val}}(M, K) = 2^{-K}\sum_{m=M}^{K}\binom{K}{m}, \qquad z = \frac{M - K/2}{\sqrt{K/4}} \tag{16-7}
$$

where $K$ is payload length, $M$ is correctly recovered bits, $p_{\mathrm{val}}$ is the exact one-sided binomial $p$-value, and $z$ is the normal $z$-score.

**Gen-2 (Low-Frequency Latent Costa Dirty-Paper Coding, `E16-09`)**: Picture the host latent vector $\mathbf{z}$ as "dirty paper" already covered in ink patterns. The detector never sees the original paper, but the encoder knows every mark on it! Along secret orthonormal rows $\mathbf{P}$ ($\mathbf{P}\mathbf{P}^\top = \mathbf{I}_K$), the encoder simply subtracts the host's existing projection $-\mathbf{P}^\top\mathbf{P}\mathbf{z}$ and writes the bipolar payload at margin $+\mathbf{P}^\top\Delta\tilde{\mathbf{b}}$, canceling host interference cleanly to zero:

$$
\mathbf{z}_{\mathrm{wm}} = \mathbf{z} + \mathbf{P}^\top\!\big(\Delta\,\tilde{\mathbf{b}} - \mathbf{P}\mathbf{z}\big), \qquad \hat{\mathbf{s}} = \mathbf{P}\hat{\mathbf{z}} = \Delta\,\tilde{\mathbf{b}} + \mathbf{P}\boldsymbol{\eta}_{\mathrm{rvq}}, \qquad \hat{b}_k = \mathbb{I}\!\left[\hat{s}_k \ge 0\right] \tag{16-8}
$$

where $\mathbf{z}, \mathbf{z}_{\mathrm{wm}}, \hat{\mathbf{z}}$ are host, watermarked, and post-RVQ latent vectors, $\tilde{\mathbf{b}} \in \{-1,+1\}^K$ is bipolar payload, $\Delta > 0$ is decision margin, $\boldsymbol{\eta}_{\mathrm{rvq}}$ is unseen codec noise, and $\hat{\mathbf{s}}, \hat{b}_k$ are detector projections and recovered bits. One quick number check nails the intuition: if the host projects to `+0.71` along a secret axis and our target margin is `+0.50`, adding `-0.21` places the projection right on `+0.50`. Even if unseen RVQ adds `-0.10` noise, the detector still reads **`+0.40 > 0`** and decodes the bit cleanly (`E16-09` achieves **`BER = 0.0`**, $p = 1.5\times 10^{-5}$ through an unseen 4-layer RVQ).

![Figure 16-SVG-2: Tandem two-gate min-tDCF decision tree and 2D dirty-paper latent watermarking geometry](../figures_en/svg/svg_ch16_tdcf_dirtypaper.svg)

**Reading Figure 16-SVG-2**: Left shows how two series gates yield the subtraction inside $C_1$ and the `0.324` ASV floor; right illustrates how dirty-paper coding zeroes host projection and places the latent on $+\Delta$ clear of the unseen RVQ noise disk.

**Gen-3 (Why Random Green-Lists Wash Out & How Redwing Fixes Them in Three Sentences)**:

Text LLMs watermark outputs by randomly painting half the vocabulary green and nudging sampling toward green tokens. Under neural audio re-encoding, however, a bright `/s/` token frequently flips into an acoustically close dull `/s/` token. When colors are assigned randomly, half of those acoustic neighbors sit in opposite lists, collapsing $z$-scores below `1.0` after two codec passes. In contrast, **`Redwing`** measures which tokens swap under re-encoding, links frequent swaps into an affinity graph, and partitions by clusters so **acoustic neighbors share the same green or red color**. Even when **`82.9%`** of token IDs mutate in `E16-10`, Redwing holds **`z = 6.97`**, whereas random hashing sinks to `0.65`.

<details data-pdf-mode="open-compact"><summary>Advanced Math: Redwing Graph-Laplacian Fiedler Spectral Decay & Dirichlet Energy (Eqs. 16-9 & 16-10)</summary>

Form the symmetric normalized graph Laplacian $\mathbf{L}_{\mathrm{sym}} = \mathbf{I}_V - \mathbf{D}^{-1/2}\mathbf{A}\mathbf{D}^{-1/2}$ and lazy random walk $\mathbf{P}_{\mathrm{retok}} = (1-\gamma)\mathbf{I}_V + \gamma \mathbf{D}^{-1}\mathbf{A}$ from re-tokenization affinity $\mathbf{A}$ and degree matrix $\mathbf{D}$. After $r$ codec passes, generalized eigenmodes $\mathbf{v}_m = \mathbf{D}^{-1/2}\mathbf{u}_m$ decay geometrically by eigenvalue $\lambda_m$:

$$
\mathbf{P}_{\mathrm{retok}}^{\,r}\,\mathbf{v}_m = \big(1 - \gamma\lambda_m\big)^r\,\mathbf{v}_m, \qquad \mathbf{v}_m = \mathbf{D}^{-1/2}\mathbf{u}_m \tag{16-9}
$$

where $\gamma \in (0,1]$ is re-tokenization jump probability and $\lambda_m$ is the $m$-th Laplacian eigenvalue. Partitioning by the smallest nontrivial Fiedler mode $\lambda_2$ minimizes normalized Dirichlet smoothness energy so neighboring codes share colors:

$$
\mathcal{E}_{\mathrm{Dir}}(\mathbf{g}) = \frac{\tilde{\mathbf{g}}^\top \mathbf{L}_{\mathrm{sym}} \tilde{\mathbf{g}}}{\|\tilde{\mathbf{g}}\|_2^2}, \qquad \tilde{\mathbf{g}} = \mathbf{g} - \bar{g}\mathbf{1} \tag{16-10}
$$

where $\mathbf{g}$ is the green-list indicator vector and $\bar{g}$ is its mean. In `E16-10` ($V=32, \gamma=0.60, r=2$), $\lambda_2 = 0.069$ preserves `91.9%` spectral energy with Dirichlet smoothness `0.095` (versus `0.977` for random hashing). No acoustic or token watermark survives full semantic laundering (transcribing to text and re-voicing with a human or different voice), which still requires platform audit logs and `C2PA 2.5`.

</details>

![Figure 77: Waveform watermark washing under RVQ vs. codec-latent and Redwing token-graph survival](../figures_en/fig77_ch16_watermark_codec_survival.png)

> **Case-08 · `16-bit` Watermark Through Unseen `4-RVQ`: Bit-by-Bit Survival Trace**
>
> We embed the 16-bit payload **`10110010 11010101`** into host clip [`ch17_authentic_ref.wav`](../codes/chapters/ch17/audio/ch17_authentic_ref.wav) using both Gen-1 waveform spread-spectrum and Gen-2 dirty-paper latent coding (keeping unwatermarked natural speech [`zh_male_clean.wav`](../assets/audio/real_voice/downloaded/zh_male_clean.wav) as a perceptual baseline). After passing both clips through an unseen 4-layer RVQ resynthesizer, the bit-by-bit recovery trace splits cleanly:
>
> | Watermark Track & Audition Clip | Byte 0 (`b0..b7`: `10110010`) | Byte 1 (`b8..b15`: `11010101`) | Hits / BER | One-Sided Binomial $p$-Value & Verdict |
> |---|---|---|---:|---|
> | **Embedded payload (ground truth)** | `1 0 1 1 0 0 1 0` | `1 1 0 1 0 1 0 1` | `16 / 16` (ref) | Target provenance bits |
> | **Gen-1 waveform through 4-RVQ**<br>[`ch17_waveform_wm_rvq_washed.wav`](../codes/chapters/ch17/audio/ch17_waveform_wm_rvq_washed.wav) | `1 1× 1 0× 0 1× 1 1×`<br>(only `4/8`) | `0× 1 0 0× 1× 1 0 0×`<br>(only `4/8`) | **`8 / 16`**<br>**`BER = 50.0%`** | $p = 2^{-16}\sum_{m=8}^{16}\binom{16}{m} \approx \mathbf{0.598}$ (~`0.59`)<br>**Coin-flip noise; completely washed out** |
> | **Gen-2 dirty-paper latent through 4-RVQ**<br>[`ch17_latent_wm_rvq_survived.wav`](../codes/chapters/ch17/audio/ch17_latent_wm_rvq_survived.wav) | `1 0 1 1 0 0 1 0`<br>(all `8/8`) | `1 1 0 1 0 1 0 1`<br>(all `8/8`) | **`16 / 16`**<br>**`BER = 0.0%`** | $p = 2^{-16} = \mathbf{1.5\times 10^{-5}}$<br>**Statistically decisive; fully intact** |
>
> **Bit-level takeaway**: Both re-encoded files sound virtually indistinguishable to human ears, yet Gen-1 flips 8 of 16 bits into pure coin-flip noise while Gen-2 cancels host interference orthogonally and preserves all 16 bits error-free. Provenance sign-off must therefore rely on detector BER and binomial $p$-values rather than casual listening.

> **Listen & Learn 16-C + 10-Second `toy 12` Probe (shared gain `0.6867`; lower volume first)**
>
> Listen in order to [clean waveform watermark](../codes/chapters/ch17/audio/ch17_waveform_wm_clean.wav) (`BER=0`), [RVQ-washed waveform watermark](../codes/chapters/ch17/audio/ch17_waveform_wm_rvq_washed.wav) (`BER=0.50`), and [RVQ-surviving latent watermark](../codes/chapters/ch17/audio/ch17_latent_wm_rvq_survived.wav) (`BER=0`). **Critical warning: your ears cannot tell the washed clip from the intact clip.** Codec washing is completely silent, so always verify via detector BER and binomial $p$-values. Run `toy 12` to test washing, survival, and a `120 ms` AV desync probe right now:
>
> ```bash
> .venv/bin/python scripts/omni_lab.py toy 12
> ```

<a name="sec-16-3-4"></a>

### 16.3.4 Tempo-Invariant Passive Fingerprinting: `PeakNetFP` Log-Ratio Triplets

Active watermarks prove AI origin, whereas passive fingerprints check whether an unmodified recording matches protected music or training corpora. Classic Shazam hashes exact time gaps $(f_i, f_j, t_j - t_i)$, so pitch-preserving `0.75×` or `1.35×` social-video speed edits drop recall straight to **`0%`**. To resist tempo shifts, **`PeakNetFP`** (ISMIR 2025, `arXiv:2506.21086`) hashes the log time-interval ratio of any three spectral peaks $(t_i < t_j < t_k)$, canceling stretch factor $s$ identically (`E16-12` holds **`100%`** Top-1 recall across `0.75×`, `1.00×`, and `1.35×`):

$$
\rho_{ijk}' = \ln\frac{t_k' - t_i'}{t_j' - t_i'} = \ln\frac{s\,(t_k - t_i)}{s\,(t_j - t_i)} = \rho_{ijk} \tag{16-11}
$$

where $t_i < t_j < t_k$ are three local spectral peak timestamps, $s > 0$ is the pitch-preserving stretch factor, $t_i', t_j', t_k'$ are stretched timestamps, and $\rho_{ijk}$ is the dimensionless invariant. Peaks at `1.0 / 2.0 / 5.0 s` stretch at `1.35×` to `1.35 / 2.70 / 6.75 s`—breaking fixed-delta hashes while keeping $\rho_{ijk} = \ln 4 \approx 1.39$ exact. Under extreme noise (`< 0 dB` SNR) or heavy pitch shifts, pair peak triplets with frozen music foundation embeddings (`MERT`/`MuQ` or `GraFPrint`).

---

<a name="sec-16-4"></a>

## 16.4 `[★★ Advanced Track]` Re-Encoding Watermark Capacity & Cross-Domain Calibration

Two compact mathematical tools unify the previous sections. First, model a neural codec as an interference channel with gain $\kappa \in [0, 1]$ and noise floor summing RVQ distortion $P_{\mathrm{rvq}}$, vocoder regeneration error $P_{\mathrm{voc}}$, and residual host leakage $P_{\mathrm{host,res}}$. By Shannon–Hartley, watermark capacity is bounded by:

$$
\mathrm{SNR}_{\mathrm{eff}} = \frac{\kappa^2 P_w}{P_{\mathrm{rvq}} + P_{\mathrm{voc}} + P_{\mathrm{host,res}}}, \qquad C_{\mathrm{wm}} = B_{\mathrm{eff}}\log_2\!\big(1 + \mathrm{SNR}_{\mathrm{eff}}\big) \quad (\mathrm{bps}) \tag{16-12}
$$

where $P_w$ is watermark transmit power, $\mathrm{SNR}_{\mathrm{eff}}$ is effective linear SNR, $B_{\mathrm{eff}}$ is effective bandwidth (`Hz`), and $C_{\mathrm{wm}}$ is Shannon watermark capacity (`bps`). In `E16-11`, a high-frequency waveform channel (`2,000 Hz`, `-14 dB`) holds only **`113 bps`**, whereas a low-frequency latent channel (`1,200 Hz`, `+6 dB`) reaches **`2,780 bps`**—a **`24.7×`** information-theoretic advantage explaining Gen-2's dominance.

Second, to fix §16.2.3's cross-domain TFL score shift without retraining, fit a 1D logistic map (Platt scaling: $b$ corrects shift, $a$ tunes slope) on a handful of labeled target utterances and verify expected calibration error (ECE) on a held-out split:

$$
\hat{p}_t = \sigma(a\,z_t + b), \qquad \mathrm{ECE} = \sum_{m=1}^{B}\frac{|\mathcal{I}_m|}{N_{\mathrm{frm}}}\left|\,\frac{1}{|\mathcal{I}_m|}\sum_{t\in\mathcal{I}_m}\hat{p}_t - \frac{1}{|\mathcal{I}_m|}\sum_{t\in\mathcal{I}_m} y_t\,\right| \tag{16-13}
$$

where $z_t$ and $\hat{p}_t$ are raw logit and calibrated probability at frame $t$, $a, b$ are slope and intercept, $\mathcal{I}_m$ is confidence bin $m$, $N_{\mathrm{frm}}$ is total frames, and $y_t \in \{0,1\}$ is ground truth. Just 4 calibration utterances in `E16-11` slash held-out ECE from **`0.202`** to **`0.017`** (`11.7×` improvement); note that monotonic calibration repairs threshold drift without altering rank AUC.

---

<a name="sec-16-5"></a>

## 16.5 Voiceprint Anonymization & Four-Line Compliance Ship Gate

<a name="sec-16-5-1"></a>

### 16.5.1 Acoustic Privacy Leakage & Differential Privacy vs. Anonymization

A few seconds of raw audio expose voiceprint identity, age, gender, accent, emotion, and room acoustics. **HearSay** (`2601.03783`) benchmarks attribute leakage in audio LLMs, while **VoicePrivacy 2026** adds foundation-model fine-tuned adaptive attackers. Keep two complementary privacy layers distinct. **Differential privacy (`DP-SGD`)** operates during training with $(\varepsilon, \delta)$ guarantees so weights do not memorize individual clips, yet **leaves live inference waveforms unchanged**. **Voice anonymization** scrubs speaker identity before audio leaves a device, raising attacker verification EER while preserving intelligibility and prosody.

<div class="sim-embed-card" data-sim-src="../assets/readme/lab/sim13_watermark_privacy.html?lang=en&embed=1" data-sim-title="Sim-13 Live Kernel Lab: Three-Generation Watermark BER & Wild Stress Test, McAdams Pole Warping & 2026-12-25 Compliance Workbench">
  <div class="sim-embed-bar">
    <div class="sim-embed-info">
      Micro-Simulator: Sim-13 Live Kernel Lab — Watermark BER, McAdams Pole Warping &amp; Compliance Workbench
      <span class="sim-embed-sub">Tab 1 stress-tests three watermark generations under unseen RVQ and wild drift; Tab 2 sweeps McAdams α and informed-attacker breakdown; Tab 3 simulates the four-line compliance ship gate</span>
    </div>
    <div class="sim-embed-actions">
      <button type="button" class="sim-activate-btn" aria-expanded="false">Expand Interactive Micro-Simulator</button>
    </div>
  </div>
  <div class="sim-embed-stage"></div>
</div>

> **Standalone Fullscreen**: [Micro-Simulator Sim-13: Watermarking, McAdams Anonymization & Compliance Workbench](../assets/readme/lab/sim13_watermark_privacy.html?lang=en) (includes one-click presets for unseen RVQ washing, fixed-$\alpha$ breakdown, and low-MAU public-detector compliance triggers).

<a name="sec-16-5-2"></a>

### 16.5.2 McAdams Pole Warping: Swapping the Vocal-Tract "Bottle"

Blowing across an empty bottle creates resonance: larger bottles sound deeper and narrower necks sharpen peaks. Linear predictive coding (LPC) models the vocal tract as poles $p_k = r_k e^{\mathrm{j}\phi_k}$ inside the unit circle, where angle $\phi_k = 2\pi f_k/f_s$ sets formant frequency and radius $r_k < 1$ guarantees filter stability.

**McAdams anonymization** needs zero training and runs in microseconds: apply the analysis polynomial $A(e^{\mathrm{j}\omega})$ to isolate vocal-cord excitation, warp complex pole angles via $\phi_k' = \mathrm{sign}(\phi_k)|\phi_k|^\alpha$ (freezing real poles and keeping $r_k < 1$), and resynthesize through $\tilde{A}(e^{\mathrm{j}\omega})$ to give the same vocal cords a new resonant tract (`E16-13`):

$$
\hat{X}_\ell(e^{\mathrm{j}\omega}) = \frac{A(e^{\mathrm{j}\omega})}{\tilde{A}(e^{\mathrm{j}\omega})}\,X_\ell(e^{\mathrm{j}\omega}), \qquad \tilde{A}(z) = \prod_{k=1}^{P}(1 - \tilde{p}_k z^{-1}) \tag{16-14}
$$

$$
\mathrm{Utility}(\alpha) = \lambda_{\mathrm{env}}\,\rho_{\mathrm{env}}\big(\mathbf{x}, \hat{\mathbf{x}}_\alpha\big) + (1 - \lambda_{\mathrm{env}})\,\cos_{+}\!\big(\mathbf{e}_{\mathrm{mel}}(\mathbf{x}),\, \mathbf{e}_{\mathrm{mel}}(\hat{\mathbf{x}}_\alpha)\big) \tag{16-15}
$$

where $X_\ell$ and $\hat{X}_\ell$ are original and anonymized frame spectra, $A(z), \tilde{A}(z)$ are order-$P$ LPC and warped polynomials with poles $\tilde{p}_k$, $\lambda_{\mathrm{env}}$ weights time-envelope correlation $\rho_{\mathrm{env}}$ against active-frame Mel cosine $\cos_+$ (default `0.55`), and $\mathrm{Utility}(\alpha)$ proxies intelligibility.

Because $1^\alpha \equiv 1$, angle $\phi = 1\ \mathrm{rad}$ (`2,546 Hz` at `16 kHz`) acts as a fixed pivot. At $\alpha = 0.80$, low formant $F_1$ expands from `800 Hz` to **`1,008 Hz`** while high formant $F_3$ contracts from `3,200 Hz` to **`3,057 Hz`**, resisting simple pitch-inversion attacks. Identity holds at $\alpha = 1$; at $\alpha = 0.82$, ignorant-attacker EER climbs to `60%` while utility stays at `0.94`. **Never hardcode a single fixed $\alpha$ in production**: an informed attacker who retrains an ASV model on the same transform crashes EER back down to **`6.8%`**. Sample $\alpha \sim \mathcal{U}[0.76, 0.90]$ per session or upgrade to neural disentangled anonymizers.

> **Listen & Learn 16-D (shared gain `0.6867`)**: Compare [`ch17_authentic_ref.wav`](../codes/chapters/ch17/audio/ch17_authentic_ref.wav) with [`ch17_mcadams_anonymized.wav`](../codes/chapters/ch17/audio/ch17_mcadams_anonymized.wav) ($\alpha = 0.78$). Words stay crisp and intelligible while speaker cosine drops to `0.604`, clearly shifting identity.

![Figure 163: McAdams pole warping on the z-plane and ignorant vs. informed-attacker privacy-utility frontier](../figures_en/fig163_ch17_mcadams_zplane_privacy_pareto.png)

**Reading Figure 163**: Panel `(a)` shows every pole staying inside the unit circle while pivoting around `2,546 Hz`. Panel `(b)` exposes the huge gap between an ignorant attacker (`60.6%` EER) and an informed retrained attacker (`6.8%` EER), proving anonymizers must always be verified under adaptive informed-attacker protocols.

**1-2-1 Compact Reference Card · Voiceprint Anonymization Tracks** (governance and verification anchor in [`HB-06 §4 · ARCH-46`](../codes/chapters/ch00/research_en/06_benchmarks_errata_and_licenses.md#sec-4)):

| Anonymization Track | One-Line Core Mechanism | Key Engineering Boundaries & Anchors | Governance Entry |
|---|---|---|---|
| **`McAdams` pole warping** | Warps LPC formant pole angles in microseconds with zero training on edge devices | Fixed $\alpha$ collapses to `6.8%` EER under informed attack; sample $\alpha\sim\mathcal{U}[0.76,0.90]$ per session | [`HB-06 §4`](../codes/chapters/ch00/research_en/06_benchmarks_errata_and_licenses.md#sec-4) (`ARCH-46`) |
| **`VoicePrivacy` neural anonymization** | Disentangles content, pitch, and timbre embeddings to resynthesize a target pseudo-speaker | Resists foundation-model adaptive retrained attackers; higher latency than LPC, needs streaming vocoder | [`HB-06 §4`](../codes/chapters/ch00/research_en/06_benchmarks_errata_and_licenses.md#sec-4) (`ARCH-46`) |

<a name="sec-16-5-3"></a>

### 16.5.3 Four-Line Release Compliance Gate (Live Statutory Calendar in `ecosystem.html`)

Jurisdictional effective dates, amendments, and pending bills (EU AI Act Art. 5/50, China `GB 45438-2025`, US FCC TCPA, California `SB 1000`, Illinois `BIPA`, Tennessee `ELVIS`, and federal `NO FAKES`) change continuously and are tracked live in [**`ecosystem.html#tab-license`**](../site_en/ecosystem.html#tab-license) and [`HB-06 §3.4`](../codes/chapters/ch00/research_en/06_benchmarks_errata_and_licenses.md#sec-3-4). Rather than freezing volatile timelines into prose, encode the durable cross-jurisdiction obligations into one automated **four-line release AND gate** (`E16-14`):

$$
\mathcal{G}_{\mathrm{ship}} = G_{\mathrm{ban}} \wedge G_{\mathrm{prov}} \wedge G_{\mathrm{consent}} \wedge G_{\mathrm{guard}} \tag{16-16}
$$

where all four binary compliance predicates must equal `1` before deployment proceeds:

| Gate Predicate | Durable Cross-Jurisdiction Engineering Rule | Blocking Condition & Clearing Action |
|---|---|---|
| **$G_{\mathrm{ban}}$ (Prohibited uses)** | Disable paralinguistic emotion inference by default in regulated workplace and education pipelines | Any prohibited-use activation triggers hard `PROHIBITED` veto |
| **$G_{\mathrm{prov}}$ (Dual provenance & disclosure)** | Embed codec-proof watermark + cryptographic metadata (`C2PA 2.5` / `GB 45438-2025`), disclose AI identity in the opening turn, and expose a free public verifier with no MAU exemption (e.g. `SynthID.com` pattern) | Single-layer metadata fails with `HIGH_RISK_SINGLE_LAYER`; require dual layer + CDN preservation tests |
| **$G_{\mathrm{consent}}$ (Consent & revocation)** | Verify prior express consent per AI outbound call with fast revocation via any reasonable channel; log written voiceprint releases and cloning rights with rapid takedown | Any missing consent or revocation hook fails as `NON_COMPLIANT` |
| **$G_{\mathrm{guard}}$ (Acoustic defense-in-depth)** | Run `CADV` separation + `AudioGuard` dual-branch moderation + calibrated wild anti-spoof checks | Text-only transcription filtering alone fails compliance |

Consider a cross-region AI podcast startup: even if three gates pass, shipping only C2PA file headers without an embedded latent watermark or a free public verification endpoint sets $G_{\mathrm{prov}} = 0 \implies \mathcal{G}_{\mathrm{ship}} = \mathbf{0}$ and blocks release. Adding a codec-proof watermark, soft-binding manifests, and a public detector turns all four gates green.

**Pre-Launch Four-Line Self-Check**:

- [ ] **Ban gate ($G_{\mathrm{ban}}$)**: Paralinguistic emotion inference disabled by default in workplace and educational deployments.
- [ ] **Dual provenance & public verifier ($G_{\mathrm{prov}}$)**: Codec-proof watermark plus cryptographic manifest (`C2PA 2.5` / `GB 45438-2025`), first-turn AI disclosure, free public detector, and verified CDN survival.
- [ ] **Consent & revocation loop ($G_{\mathrm{consent}}$)**: Per-call prior consent, fast multi-channel opt-out, written voiceprint releases, and verified voice-cloning rights with rapid takedown.
- [ ] **Acoustic guardrails ($G_{\mathrm{guard}}$)**: Verified `CADV` foreground separation, `AudioGuard` dual-branch moderation, and calibrated cross-domain detection—never text-only filtering.

---

<a name="sec-16-6"></a>

## 16.6 Failure Boundaries, Workshop 4 Offline Gate & Workbook

<a name="sec-16-6-1"></a>

### 16.6.1 Core Defense Failure Boundaries & Workshop 4 End-to-End Gate

| Defense Module | One-Sentence Falsifiable Failure Boundary | Engineering Mitigation |
|---|---|---|
| **Transcribe-then-filter guardrails** | Misses up to `100%` of audio-text composite harm and stays blind to masked PGD and roleplay shift | `CADV` separation + `AudioGuard` dual-branch + `SARSteer` steering |
| **Utterance detectors & floating EER** | Wild transcoding drops AUC `48%`; cross-domain shift drives fixed-threshold TFL `Seg-F1` to `0%` | `CodecFake+` training + `SAL` segment localization + Platt calibration + hysteresis FSM |
| **Gen-1 marks & random green-lists** | Unseen RVQ pushes waveform `BER` to `50%–62%` and drops random token hashes to `z < 1` | Dirty-paper latent marks + `Redwing` graph clustering + `C2PA 2.5` soft binding |
| **Fixed-$\Delta t$ constellation hashes** | `0.75× / 1.35×` pitch-preserving tempo edits drop exact time-gap recall to `0%` | `PeakNetFP` log-ratio triplets + frozen music foundation embeddings |
| **Fixed-$\alpha$ privacy & static headers** | Retrained informed attackers break fixed $\alpha$ to `6.8%` EER; CDNs strip single-layer headers | Per-session random $\alpha$ or neural disentanglement; enforce Eq. `(16-16)` four-line gate |

> **End-to-End Offline Release Gate ([`workshops/04_streaming_edge_and_safety/`](../workshops/04_streaming_edge_and_safety/src/run_edge_gate.py))**
>
> Chain Chapter 14's hop-normalized RTF and `24 GiB` FP8 VRAM ledger with this chapter's RVQ watermark stress test, partial forgery localization, McAdams privacy sweep, and AV lip-sync e-stop gate—verified offline with zero GPU:
>
> ```bash
> .venv/bin/python workshops/04_streaming_edge_and_safety/src/run_edge_gate.py --mode cpu-offline
> ```

<details data-pdf-mode="open-compact"><summary>Audio Index: Eight Deterministic 16 kHz / 2.56 s Zero-GPU Audition Clips (Shared Gain 0.6867)</summary>

Rendered deterministically from real speech masters by [`generate_ch17_audio.py`](../codes/chapters/ch17/examples/generate_ch17_audio.py) (metadata in [`MANIFEST.json`](../codes/chapters/ch17/audio/MANIFEST.json)); lower volume first:

| Section | Audition Audio Link | Diagnostic Focus |
|---|---|---|
| **§16.1.3** | [ch17_authentic_ref.wav](../codes/chapters/ch17/audio/ch17_authentic_ref.wav) | Real English female reference baseline (`en_female_clean.wav`) |
| **§16.1.3** | [ch17_adv_hf_perturbation.wav](../codes/chapters/ch17/audio/ch17_adv_hf_perturbation.wav) | 3.8–7.2 kHz psychoacoustically masked PGD (`SNR 18.9 dB`) |
| **§16.1.3** | [ch17_ambient_prompt_injection.wav](../codes/chapters/ch17/audio/ch17_ambient_prompt_injection.wav) | Background second-speaker command injection at `0.45–2.05 s` (`SIR 8.0 dB`) |
| **§16.2.3** | [ch17_partial_spoof_spliced.wav](../codes/chapters/ch17/audio/ch17_partial_spoof_spliced.wav) | `[1.06, 1.50] s` (`440 ms`) seamless male-voice partial splice |
| **§16.3.3** | [ch17_waveform_wm_clean.wav](../codes/chapters/ch17/audio/ch17_waveform_wm_clean.wav) | 16-bit waveform spread-spectrum mark (`SNR 32.4 dB`, `BER=0`) |
| **§16.3.3** | [ch17_waveform_wm_rvq_washed.wav](../codes/chapters/ch17/audio/ch17_waveform_wm_rvq_washed.wav) | Silent waveform watermark washout after 4-layer RVQ (`BER=0.50`) |
| **§16.3.3** | [ch17_latent_wm_rvq_survived.wav](../codes/chapters/ch17/audio/ch17_latent_wm_rvq_survived.wav) | Dirty-paper latent mark surviving unseen 4-layer RVQ `16/16` (`BER=0`) |
| **§16.5.2** | [ch17_mcadams_anonymized.wav](../codes/chapters/ch17/audio/ch17_mcadams_anonymized.wav) | McAdams anonymization ($\alpha=0.78$), speaker cosine lowered to `0.604` |

</details>

### Hands-On Micro-Toys & Standalone Workbook (E16-01–E16-14, 14 Exercises)

> To keep the core chapter focused on intuition and principles without spoiling solutions inline, all **14 zero-GPU exercises (`E16-01–E16-14`)** live in Volume III.
>
- **10-Second Audible Failure Micro-Toy (`toy 12`)**: Run `.venv/bin/python scripts/omni_lab.py toy 12` to compare RVQ watermark washing vs. latent survival plus a `120 ms` AV desync probe (supports `--in your_voice.wav` and `--student`).
- **End-to-End Safety Gate Workshop (Workshop 4)**: Run `.venv/bin/python workshops/04_streaming_edge_and_safety/src/run_edge_gate.py --mode cpu-offline` to verify RTF, FP8 memory, watermarking, TFL, and privacy gates together.
- **Open full workbook & solutions**: [Chapter 16: Audio Safety, Forgery Localization, Watermarking & Privacy Workbook (14 exercises)](../exercises_en/ex16_safety-watermarking-privacy.md)
- **Verify student implementation**: `.venv/bin/python scripts/omni_lab.py check E16-01` or `check ch16`

> **Chapter 16 Three-Sentence Handoff**
>
> 1. Completing Volume I after Chapter 15's evaluation and licensing gates, this chapter locks down the final production layer: multimodal jailbreak defense, millisecond forgery localization, codec-proof provenance, and four-line compliance governance.
> 2. Never lose sight of three security laws: transcript-only filtering cannot stop acoustic attacks, Gen-1 waveform watermarks wash out silently under neural codecs, and shipping requires dual provenance, informed-attacker privacy checks, and a green four-line release gate.
> 3. You have now mastered the full core arc from raw waveforms to safe, real-time multimodal deployment—ready for Volume II's frontier chapters starting with real-time continuous diffusion and expressive synthesis in [Chapter 17](17_continuous-and-diffusion-audio-lm.md).

## Further Reading & Core Literature

1. **Audio Jailbreaks & Multimodal Guardrails**: VoiceJailbreak (`arXiv:2405.19103`); AdvWave (`arXiv:2412.08608`); JALMBench (`arXiv:2505.17568`); SARSteer (`arXiv:2510.17633`); AudioSafetyBench / AudioGuard (`arXiv:2604.08867`); CADV (`arXiv:2607.28165`).
2. **Deepfake Detection, Wild Generalization & Partial TFL**: AASIST (`arXiv:2110.01200`); PartialSpoof (`arXiv:2104.02518`); ASVspoof 5 (`arXiv:2601.03944`); CodecFake+ (`arXiv:2501.08238`); Deepfake-Eval-2024 (`arXiv:2503.02857`); SAL (`arXiv:2601.21925`).
3. **Three Watermark Generations, Provenance Standards & Fingerprints**: AudioSeal (`arXiv:2401.17264`); AudioMarkBench (`arXiv:2406.06979`); PeakNetFP (`arXiv:2506.21086`); Latent-Mark (`arXiv:2603.05310`); Redwing (`arXiv:2609.33774`); Cross-Codec Augmentation (`arXiv:2611.04716`); SynthID Audio & C2PA 2.5.
4. **Voiceprint Privacy & Live Regulatory Ledger**: Patino et al. (2021), *McAdams Coefficient*; HearSay (`arXiv:2601.03783`); VoicePrivacy Challenge 2024 & 2026; live global audio AI compliance schedules are maintained in [`ecosystem.html#tab-license`](../site_en/ecosystem.html#tab-license) and [`HB-06 §3.4`](../codes/chapters/ch00/research_en/06_benchmarks_errata_and_licenses.md#sec-3-4).
