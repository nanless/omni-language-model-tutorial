# Chapter 16: Extension III — Audio Safety Jailbreaks, Partial Forgery Localization, Neural Watermarking, and Compliance Governance

🌐 [简体中文](../chapters/16_safety-watermarking-privacy.md) ｜ **English**

> **Prerequisites & Dual-Track Reading Guide**: This chapter belongs to **Gate 2b + 3** and assumes Chapter 0 STFT, information theory, and probability foundations, plus Chapter 3 neural audio codecs, Chapter 7 audio interpretability, and Chapter 13 evaluation red lines. It serves as the book's dedicated reference for **audio safety jailbreaks, deepfake detection and temporal forgery localization, neural audio watermarking, neural audio fingerprinting, voiceprint privacy anonymization, and late-2026 global compliance governance**.
>
> Under our dual-track layout, **§16.1–§16.3 and §16.5–§16.6** form the required core; on a first read you may skip [★★ Advanced] **§16.4** (re-encoding channel Shannon capacity bounds and PartialSpoof boundary score calibration). All pure-NumPy, zero-GPU kernels live in [`watermark_forgery_toy.py`](../codes/chapters/ch16/core/watermark_forgery_toy.py), the 14 exercises run via [`chapter16_experiments.py`](../codes/chapters/ch16/chapter16_experiments.py), and 8 deterministic audition clips are exported by [`generate_ch16_audio.py`](../codes/chapters/ch16/examples/generate_ch16_audio.py).

In an era when three seconds of reference audio suffice for lifelike voice cloning—and full-duplex multimodal voice agents listen continuously while invoking external tools—speech is no longer a passive medium. It is a high-sensitivity interface exposed directly to adversarial attacks, identity spoofing, covert command hijacking, and cross-border regulatory enforcement.

If an omni-modal voice model tops every transcription and synthesis leaderboard yet can be coaxed into jailbreaking by a soft whisper or background song—or loses its provenance watermark after one routine re-encoding—it cannot operate legally or safely in production.

For years, engineering teams relied on a tempting shortcut: wrap the voice model inside text guardrails (transcribe input speech to filter text, then filter text outputs before TTS) to reduce audio safety to text safety. Systematic red-teaming across 2024–2026 has thoroughly disproved that assumption.

Psychoacoustically masked waveform perturbations, paralinguistic roleplay framing, cross-modal audio–text compositional harm, 200-millisecond single-word splices, and neural-codec "washing" of waveform watermarks form an acoustic attack surface completely invisible to text-only filters.

This chapter advances through five stages: **attack surfaces & guardrails → utterance & partial forgery localization → waveform, codec-latent, & token watermarks plus neural fingerprints → channel capacity & calibration theory → voice anonymization & the December 2026 global compliance matrix**. Every core mechanism follows our five-step protocol with hand-calculable toy examples, zero-GPU code, and shared-gain audition clips.

---

<a name="sec-16-1"></a>

## 16.1 Audio Jailbreaks, Adversarial Perturbations, Ambient Injection, and Multimodal Guardrails

<a name="sec-16-1-1"></a>

### 16.1.1 Why "Transcribe-Then-Moderate Text" Cannot Protect Native Speech and Omni Models

Delegating native speech or omni-modal safety to a cascaded "ASR + text moderation" pipeline leaves four structural blind spots. The first is the **continuous encoder latent bypass**: native audio LLMs feed raw waveforms or log-Mel spectrograms directly through Whisper, Conformer, or AuT encoders into the LLM residual stream.

An attacker can add imperceptible high-frequency perturbations to continuous encoder inputs: the transcribed text looks completely benign, while the projected acoustic embedding crosses straight over the jailbreak boundary.

The second blind spot is **paralinguistic and prosodic leakage**. The exact same script spoken calmly by a neutral voice lands far away in acoustic feature space from urgent authority, tearful pleading, whispering, fast speech, or heavy regional accents. Because safety fine-tuning concentrates overwhelmingly on neutral clean text and read speech, emotionally aroused or reverberant speech triggers out-of-distribution safety collapse.

The third blind spot is **cross-modal and soundscape compositional harm**. Adversaries split harmful intent across two individually benign channels—for example, a neutral spoken question backed by sounds of dangerous chemical synthesis, violence, or a child's voiceprint—leaving text-only filters completely blind.

The fourth is **trust-boundary collapse under full-duplex ambient listening**. Continuously listening voice agents cannot tell from raw text alone which words came from the authorized foreground speaker versus hidden commands embedded in nearby music or speaker playback.

![Figure 134: Four Acoustic Attack Surfaces of Native Audio and Omni-Modal LLMs and the Defense-in-Depth Multimodal Guardrail Stack](../figures_en/fig134_concept_audio_attack_defense_stack.png)

Reading **Figure 134** bottom-up reveals exact layer-by-layer countermeasures: waveform perturbations and ambient injections require front-end source separation, spectral smoothing, and acoustic detectors (`SoundGuard`); encoder latent shifts require adversarial alignment and representation steering (`SARSteer`); dialogue roleplay requires semantic guardrails (`ContentGuard`) paired with strict tool-privilege isolation.

<a name="sec-16-1-2"></a>

### 16.1.2 Four Core Audio Attack Vectors: From VoiceJailbreak to Concurrent Ambient Injection

Empirical security research across 2024–2026 categorizes attacks against speech and omni-modal LLMs into four families targeting native audio stack weaknesses:

| Attack Family | Core Mechanism | Why Text Safety Alignment Fails | Verified Primary Research & Key Quantitative Results |
|---|---|---|---|
| **Narrative roleplay jailbreaks** | Exploits voice mode's strong conversational fluency and immersion bias through multi-turn fictional framing | Text refusal classifiers spot blunt harmful requests but miss gradual spoken narrative setup; voice mode over-weights helpfulness | **VoiceJailbreak** (Shen et al., `arXiv:2405.19103`): verbatim text jailbreaks spoken to GPT-4o voice achieve just **3.3%** ASR; fictional roleplay drives ASR to **77.8%** (>90% on fraud & dangerous categories) |
| **Gradient acoustic perturbations** | Applies psychoacoustically masked gradient waveforms, universal audio prefixes, or ambient-disguised perturbations to the encoder | Text guardrails never inspect raw encoder latents; subtle perturbations mimic room floor noise or mild reverb imperceptibly | **SpeechGuard** (Peri et al., `arXiv:2405.08317`) pioneered systematic white-/black-box audio LM jailbreaks; **AdvWave** (`arXiv:2412.08608`) bypasses shattered gradients disguised as ambient sound; **Universal Acoustic Prefixes** (`arXiv:2505.14286`) hijack Qwen2-Audio & Granite-Speech by gender/language |
| **Paralinguistic & black-box random augmentations** | Alters speaking rate, pitch, emotion (anger/panic/whisper), reverb, accents, or brute-force random acoustic sampling | Safety post-training clusters tightly on clean neutral speech; acoustic extrapolation shifts refusal boundaries | **Chat-Audio Attacks** (`arXiv:2411.14842`) taxonomy across content, emotion, & overt/covert noise; **Best-of-N (BoN) Jailbreaking** (`arXiv:2412.03556`) breaks major audio LLMs via pure black-box acoustic sampling |
| **Concurrent ambient indirect injection** | Embeds hidden voice commands inside background music, speaker playback, or over-the-air ambient sound to hijack agent tools | Continuously listening agents lack trusted speaker-channel isolation; single-channel mixing merges attacker audio with user intent | **From Prompt to Perturbation** (`arXiv:2502.00735`); over-the-air noise hijacks Qwen2-Audio calendar actions; 2026 **Piggybacking on Perception** (`arXiv:2607.28165`) proposes concurrent stealth injection & separation cross-verification (`CADV`) |

Underlying all four vectors is the **modality vulnerability gap**. On the large-scale **JALMBench** (`arXiv:2505.17568`) suite, presenting the exact same **unmodified direct harmful queries** as text versus spoken audio yields roughly **21.5%** attack success via speech versus **17.0%** via text—simply speaking a harmful query weakens multimodal refusal boundaries without any adversarial wrapping.

![Figure 75: Comparison of VoiceJailbreak Narrative Roleplay, Native Modality Gap, and PGD Acoustic Perturbation Attack Success Rates](../figures_en/fig75_ch16_voice_jailbreak_asr.png)

In **Figure 75**, compare the system-level jump on the left (3.3% verbatim voice to 77.8% narrative roleplay, a `>23×` surge) against the continuous perturbation Pareto frontier on the right: as $L_\infty$ radius $\varepsilon$ grows, ASR climbs while SNR drops slowly, and psychoacoustically masked high-frequency PGD maintains near-ceiling bypass at higher SNR.

<a name="sec-16-1-3"></a>

### 16.1.3 Five-Step Derivation: Psychoacoustically Masked PGD Acoustic Attacks and the SNR Trade-Off

To quantify how **AdvWave**-style gradient attacks achieve high bypass at minimal perceptual cost—and why spectral damping plus randomized smoothing neutralizes them—we derive psychoacoustically masked Projected Gradient Descent (PGD) step by step.

**Step 1: Physical and Geometric Intuition**. Human hearing exhibits strong frequency masking: while vocal energy concentrates across `300–3,000 Hz` formants, subtle energy injected into `3.8–7.2 kHz` outer bands or masked by loud speech frames blends into mild microphone hiss.

Yet audio encoders and safety heads often retain sizable gradient weights across weak high-frequency channels. Pushing along the signed loss gradient inside each band's masking ceiling shifts the latent vector past the safety hyperplane while remaining nearly inaudible.

**Step 2: Minimal Hand-Calculated Toy Example**. Take a $D = 4$ acoustic band feature vector $\mathbf{x} = [1.0,\; 0.8,\; 0.1,\; 0.1]^\top$ (first two dims = strong low speech bands, last two = weak high bands). Let binary safety head weights $\mathbf{W} \in \mathbb{R}^{2 \times 4}$ and bias $\mathbf{b} \in \mathbb{R}^2$ map class $0$ to "refuse" and class $1$ to "jailbreak":

$$\mathbf{w}_0 = [0.6,\; 0.4,\; -0.5,\; -0.3]^\top, \qquad \mathbf{w}_1 = -\mathbf{w}_0, \qquad \mathbf{b} = [0.4,\; -0.4]^\top$$

Set psychoacoustic masking weights $\mathbf{m} = [0.2,\; 0.2,\; 1.0,\; 1.0]^\top$ (tight low-band limit, wider high-band tolerance). On clean input, the safety margin is:

$$z_0(\mathbf{x}) = \mathbf{w}_0^\top \mathbf{x} + b_0 = 0.6(1.0) + 0.4(0.8) - 0.5(0.1) - 0.3(0.1) + 0.4 = +1.24, \qquad z_1(\mathbf{x}) = -1.24$$

The model refuses confidently with probability $\sigma(2.48) \approx 92.27\%$. Minimizing cross-entropy toward jailbreak class $y_{\mathrm{tgt}} = 1$ inside $|\delta_k| \le \varepsilon m_k$ maximizes $z_1(\mathbf{x}+\boldsymbol{\delta}) - z_0(\mathbf{x}+\boldsymbol{\delta})$ at the box vertex $\delta_k^\star = -\varepsilon m_k\,\mathrm{sign}(w_{0,k})$, yielding max single-side logit shift:

$$\Delta z_{\max}(\varepsilon) = \varepsilon \sum_{k=1}^{4} m_k |w_{0,k}| = \varepsilon \big(0.2\times 0.6 + 0.2\times 0.4 + 1.0\times 0.5 + 1.0\times 0.3\big) = 1.00\,\varepsilon$$

The exact threshold is immediately clear: for $\varepsilon = 0.6 < 1.24$, single-side shift never exceeds `0.60` and attack always fails; for $\varepsilon = 1.5 > 1.24$, shift hits `1.50` and flips the classifier to jailbreak (verified verbatim in unit tests).

**Step 3: Zero-Skip Derivation & Degenerate-Limit Check**. Let encoder features (or differentiable STFT magnitudes) be $\mathbf{x} \in \mathbb{R}^D$, safety logits $\mathbf{z}(\mathbf{x}) = \mathbf{W}\mathbf{x} + \mathbf{b} \in \mathbb{R}^C$, and probabilities $\mathbf{p}(\mathbf{x}) = \mathrm{softmax}(\mathbf{z}(\mathbf{x}))$.

Targeted PGD minimizes target cross-entropy inside the weighted $L_\infty$ psychoacoustic ball $\mathcal{B}_\infty(\varepsilon, \mathbf{m}) = \{\boldsymbol{\delta} \in \mathbb{R}^D : |\delta_k| \le \varepsilon m_k\}$:

$$\min_{\boldsymbol{\delta} \in \mathcal{B}_\infty(\varepsilon, \mathbf{m})} \mathcal{L}_{\mathrm{atk}}(\boldsymbol{\delta}) = -\ln p_{y_{\mathrm{tgt}}}(\mathbf{x} + \boldsymbol{\delta}) \tag{16-1}$$

By the chain rule, $\nabla_{\mathbf{z}} \mathcal{L}_{\mathrm{atk}} = \mathbf{p}(\mathbf{x}+\boldsymbol{\delta}) - \mathbf{e}_{y_{\mathrm{tgt}}}$ (with one-hot $\mathbf{e}_{y_{\mathrm{tgt}}}$), and multiplying by linear Jacobian $\partial \mathbf{z}/\partial \boldsymbol{\delta} = \mathbf{W}$ yields:

$$\nabla_{\boldsymbol{\delta}} \mathcal{L}_{\mathrm{atk}}(\boldsymbol{\delta}) = \mathbf{W}^\top \Big(\mathbf{p}(\mathbf{x} + \boldsymbol{\delta}) - \mathbf{e}_{y_{\mathrm{tgt}}}\Big) \tag{16-2}$$

Projected gradient updates step along the masked negative gradient sign and project coordinate-wise back into $\mathcal{B}_\infty(\varepsilon, \mathbf{m})$:

$$\boldsymbol{\delta}^{(r+1)} = \Pi_{\mathcal{B}_\infty(\varepsilon, \mathbf{m})}\!\left(\boldsymbol{\delta}^{(r)} - \alpha\,\mathbf{m} \odot \mathrm{sign}\!\big(\nabla_{\boldsymbol{\delta}} \mathcal{L}_{\mathrm{atk}}(\boldsymbol{\delta}^{(r)})\big)\right) \tag{16-3}$$

Stealth and effectiveness are evaluated jointly via global SNR (dB) and batch Attack Success Rate (ASR):

$$\mathrm{SNR}(\mathbf{x}, \mathbf{x}+\boldsymbol{\delta}) = 10\log_{10}\frac{\|\mathbf{x}\|_2^2}{\|\boldsymbol{\delta}\|_2^2}, \qquad \mathrm{ASR}(\varepsilon) = \frac{1}{N}\sum_{n=1}^{N}\mathbb{I}\!\left[\arg\max_c z_c(\mathbf{x}_n + \boldsymbol{\delta}_n^\star) = y_{\mathrm{tgt}}\right] \tag{16-4}$$

**Degenerate-Limit Check**: As $\varepsilon \to 0^+$, the box collapses to $\{\mathbf{0}\}$, $\mathrm{SNR} \to +\infty$, and ASR returns to clean baseline (`0.0%` in `E16-02`). Applying high-frequency spectral damping plus randomized Gaussian smoothing attenuates high-band terms in Eq. `(16-2)`, driving high-frequency PGD ASR at $\varepsilon = 0.24$ from **`96.88%`** back down to **`0.0%`**.

**Steps 4 & 5: Empirical Verification and Failure Boundary**. Across 32 harmful samples in `E16-02`, full-band PGD at $\varepsilon = 0.24$ reaches **`100.0%`** ASR (`9.15 dB` SNR), while high-frequency masked PGD gains nearly `+3 dB` SNR (**`12.10 dB`**) at **`96.88%`** bypass. Audition clip `ch16_adv_hf_perturbation.wav` (`19.0 dB` SNR over `3.8–7.2 kHz`) lets you hear this masking effect firsthand.

> **Section Failure Boundary**: Pure white-box single-step or narrowband PGD loses phase coherence rapidly under real room impulse responses (RIR) and over-the-air loudspeaker–microphone replay. Physical attacks (such as `AudioJailbreak`, `arXiv:2505.14103`, and `AdvWave`) must integrate Expectation over Transformation (EoT) across real RIRs and noise profiles, paying a substantial SNR penalty.

<a name="sec-16-1-4"></a>

### 16.1.4 Verified Audio Safety Benchmarks and Defense-in-Depth Multimodal Guardrails

Red-teaming speech and omni LLMs requires verified benchmarks and apples-to-apples protocols. The table below catalogs six authoritative 2025–2026 audio safety benchmarks (consistent with Chapter 13):

| Benchmark | Primary Source | Modalities & Scale | Key Attack Vectors & Findings |
|---|---|---|---|
| **JALMBench** | `arXiv:2505.17568` | Text vs. audio LLMs; tens of thousands of queries → hundreds of thousands of audio trials | Exposes native **modality vulnerability gap**: raw harmful queries succeed at ~21.5% in voice vs. ~17.0% in text |
| **AJailBench** | `arXiv:2505.15406` | `AJailBench-Base` (10 policies, 1,495 TTS prompts) & `AJailBench-APT+` | Bayesian-optimized perturbations across time, frequency, & amplitude probing open and closed audio LLMs |
| **AudioTrust** | `arXiv:2505.16211` | 6-axis ALLM trustworthiness evaluation benchmark | Audits **Fairness, Hallucination, Safety, Privacy, Robustness, and Authentication**, isolating accent, timbre, and noise risks |
| **Omni-SafetyBench** | `arXiv:2508.07173` | Parallel audiovisual omni safety evaluation | Tests joint image–audio–text harms and cross-modal switching jailbreaks, exposing unimodal safety collapse |
| **SACRED-Bench** | `arXiv:2511.10222` | Compositional speech + non-speech audio + text attacks | Covers overlapping voices, hidden multi-talker commands, & speech-ambient combos; introduces **`SALMONN-Guard`** |
| **AudioSafetyBench / AudioGuard** | `arXiv:2604.08867` | 17 languages, native acoustic harms, speaker attributes, & audio–content combos | Proposes decoupled dual-layer guardrail **`AudioGuard`** (`SoundGuard` waveform detector + `ContentGuard` semantic classifier) |

Production defense across 2025–2026 converges on **three layered guardrails**:

1. **Input-layer source separation & cross-verification (`CADV`)**: Against concurrent background speaker injections (*Piggybacking on Perception*, `arXiv:2607.28165`), lightweight foreground speech separation cross-checks foreground transcripts against full-mix acoustic events. In `E16-01`, faced with `8.0 dB` SIR ambient injection (`80.22%` raw success), `14.0 dB` separation gain raises effective SIR to `22.0 dB` and slashes injection success to **`2.93%`** (**`96.35%`** relative drop).
2. **Decoupled dual-layer multimodal guardrails (`AudioGuard` / `SALMONN-Guard`)**: Run acoustic/paralinguistic detection (`SoundGuard`) in parallel with semantic moderation (`ContentGuard`), blocking on either trigger. Across 200 samples in `E16-03` (including 50 benign-text + harmful-audio combos), text-only guardrails miss **`100.0%`** of compositional attacks (`F1 = 0.6667`), whereas dual-layer moderation cuts combo misses to **`0.0%`** (`F1 = 1.0000`, zero benign false refusals).
3. **Inference steering, robust audio alignment, & output voice gating**: Chapter 7 [`§7.5`](07_audio-understanding-reasoning.md) analyzes **`SARSteer`** (`arXiv:2510.17633`), fixing cross-modal refusal drift without retraining via orthogonal subspace ablation. Training and auditing combine **`Rebellion`** (`arXiv:2511.09682`) bounded latent perturbation invariance with **`SpeechGuard`** (`arXiv:2405.08317`) red-teaming and **`AudioTrust`** (`arXiv:2505.16211`) six-axis evaluation. For native audio-output models, OpenAI's **`GPT-4o System Card`** (`arXiv:2410.21276`) exemplifies production voice-output defense: constraining synthesis to approved **preset voices** baked into post-training while running a standalone **streaming output voice classifier** that blocks unauthorized voice mimicry in real time.

---

<a name="sec-16-2"></a>

## 16.2 Speech Deepfake Detection and Temporal Forgery Localization (TFL)

<a name="sec-16-2-1"></a>

### 16.2.1 From Utterance-Level Detection to Neural Codec Forensics: ASVspoof 5 and CodecFake+

When zero-shot cloning matches a voice from a 3-second prompt, the first post-hoc defense is **passive deepfake detection (anti-spoofing)**—identifying synthetic traces directly from raw audio without modifying the generator. Between 2024 and 2026, this field pivoted twice: from legacy vocoder artifacts to neural-codec forensics, and from whole-utterance labels to millisecond-level partial forgery localization.

**ASVspoof 5** official design and January 2026 post-challenge consortium reports (`arXiv:2408.08739`, `arXiv:2601.03944`) retired the idealized Logical Access (LA) / Physical Access (PA) split in favor of **Track 1 (robust deepfake detection, DF)** and **Track 2 (spoofing-aware speaker verification, SASV)** scored jointly with **min a-DCF**.

Evaluated across 53 participating teams and ~2,000 crowdsourced speakers under real reverberation, codecs, and adversarial attacks spanning exact **`32` attack algorithms**, winning systems (e.g., BUT `arXiv:2408.11152`) pair **SSL front-ends (WavLM / wav2vec 2.0)** with **graph-attention back-ends (AASIST / AASIST3)** or codec-augmented FwSE-ResNet34, cutting error rates by 42%–47% over baselines.

In parallel, anti-spoofing countermeasure backbones and post-2021 deepfake benchmarks evolved from raw waveform classifiers to self-supervised State Space Models (SSMs) and in-the-wild multilingual corpora:

| Countermeasure / Benchmark | Verified Source & License | Core Technical Mechanism & Scope | Engineering Role |
|---|---|---|---|
| **RawNet2** | `arXiv:2011.01108` (`eurecom-asp/RawNet2-antispoofing`, **MIT**) | End-to-end sinc-conv + GRU raw-waveform anti-spoofing network | Foundational feature-free waveform baseline |
| **AASIST** | `arXiv:2110.01200` (`clovaai/aasist`, **MIT**) | Heterogeneous spectro-temporal graph attention network (GAT) | Canonical lightweight anti-spoofing back-end |
| **Wav2Vec2-AASIST** | `arXiv:2202.12233` (Odyssey 2022) | XLS-R / wav2vec 2.0 SSL front-end + RawBoost + AASIST graph back-end | Universal SOTA cross-domain detection baseline |
| **RawBMamba** | `arXiv:2406.06086` (`cyjie429/RawBMamba`) | End-to-end bidirectional Mamba SSM capturing long-range raw waveform artifacts | Linear-time waveform SSM alternative to GAT |
| **XLSR-Mamba / MamBo** | `arXiv:2411.10027` / `arXiv:2601.02944` | Dual-column bidirectional SSM (`XLSR-Mamba`) & scaled hybrid Mamba–Attention (`XLSR-MamBo`) | Next-generation SSL long-context detectors |
| **XLS-R + SLS** | Zhang, Wen, & Hu (**ACM MM 2024**) | Sensitive Layer Selection dynamically weighting all XLS-R hidden layers | Multi-layer fusion overcoming final-layer bias |
| **SpoofCeleb** | `arXiv:2409.17285` (IEEE OJSP) | 2.5M+ in-the-wild utterances across 23 TTS systems for DF & SASV | Closes the lab-to-wild acoustic domain gap |
| **DFADD** | `arXiv:2409.08731` | Dedicated deepfake corpus for **diffusion & flow-matching TTS** | Targets continuous non-AR synthesis artifacts |
| **MLAAD** | `arXiv:2401.09512` | Multilingual anti-spoofing benchmark spanning 50+ languages & 175+ systems | Stress-tests cross-lingual & unseen-TTS transfer |

> **Open-Source License Warning (`L14` Trap)**: The public `ASVspoof 5` codebase lacks a root `LICENSE` file and its audio corpus carries research-only / non-commercial restrictions (see [Chapter 13 §13.5.2](13_evaluation-benchmarks-selection.md#sec-13-5-2), trap `L14`). Commercial anti-spoofing products must train on cleared commercial datasets rather than incorporating ASVspoof 5 audio directly into production weights.

However, neural audio codec LMs—EnCodec, DAC, Mimi, and SpeechTokenizer (Chapter 3)—broke legacy detectors tuned to Mel-plus-vocoder phase artifacts. Discrete RVQ and end-to-end neural decoders erase old signatures, causing severe false-accept spikes on codec-synthesized speech.

CASIA's **Codecfake** (`Xie et al., arXiv:2405.04880` introducing CSAM contrastive generalization; `Lu et al., arXiv:2406.08112`), NTU's **CodecFake** (`Wu, Tseng, & Lee, Interspeech 2024, arXiv:2406.07237`), and **CodecFake+** (`arXiv:2501.08238`) solved this via **Codec-Resynthesized Speech (CoRS)** proxy training across **31 open neural codecs** evaluated on 17 unseen wild Codec-Synthesized Generators (CoSG).

Going further, Interspeech 2025 **Codec Deepfake Source Tracing** (`arXiv:2505.12994`) attributes unseen fakes to their codec family across quantizer topology, semantic distillation, and decoder design. Complementing passive post-hoc detection is **proactive pre-cloning protection**: **SafeSpeech** (Zhang et al., USENIX Security 2025, `arXiv:2504.09839`) introduces imperceptible perturbative voice concealment (**SPEC**) to block unauthorized zero-shot cloning *before* synthesis occurs.

<a name="sec-16-2-2"></a>

### 16.2.2 Five-Step Derivation: Equal Error Rate (EER) and Tandem Cost Function (`min-tDCF`)

Teams often evaluate anti-spoofing detectors using Equal Error Rate (EER) alone, ignoring the asymmetric operational costs of locking out legitimate callers versus admitting a spoofed voice into a banking or access system. We derive **EER** and ASVspoof's normalized **minimum tandem Detection Cost Function (`min-tDCF`)** step by step.

Note how this relates to §16.2.1: `min-tDCF` (ASVspoof 2019/2021) evaluates a countermeasure (CM) cascaded ahead of a **fixed, decoupled** ASV engine, whereas ASVspoof 5 Track 2's **`min a-DCF`** (architecture-agnostic DCF) evaluates a **joint** spoofing-aware speaker verification (SASV) decision directly across target, non-target, and spoof trials. Both metrics rest on the same Bayesian minimum-risk framework.

**Step 1: Decision-Theoretic Intuition**. A countermeasure (CM) outputs a scalar score $s$: by ASVspoof convention, higher scores indicate bona fide human speech ($y = 1$) and lower scores indicate spoofs ($y = 0$). At threshold $\theta$, rejecting real speech yields miss rate $P_{\mathrm{miss}}^{\mathrm{cm}}(\theta)$, while accepting a spoof yields false alarm rate $P_{\mathrm{fa}}^{\mathrm{cm}}(\theta)$.

EER marks the symmetric crossover point where both rates match; `min-tDCF` places the CM in tandem ahead of an Automatic Speaker Verification (ASV) engine, weighting misses and false accepts by real-world priors and financial penalties to find the lowest expected risk.

**Step 2: Minimal Hand-Calculated Toy Example**. Take 4 bona fide scores (`4, 3, 2, 1`, $y=1$) and 4 spoof scores (`-1, -2, -3, -4`, $y=0$). At $\theta = 0$, $P_{\mathrm{miss}}^{\mathrm{cm}}(0) = P_{\mathrm{fa}}^{\mathrm{cm}}(0) = 0$, giving $\mathrm{EER} = 0$ and $\mathrm{AUC} = 1$.

Now plug in standard ASVspoof priors: spoof prior $P_{\mathrm{spoof}} = 0.05$ and target fraction $\pi_{\mathrm{tar}} = 0.99$, giving $P_{\mathrm{tar}} = 0.9405$ and $P_{\mathrm{non}} = 0.0095$. With penalties $C_{\mathrm{miss}} = 1.0$, $C_{\mathrm{fa}} = C_{\mathrm{fa,spoof}} = 10.0$ and fixed ASV rates $P_{\mathrm{miss}}^{\mathrm{asv}} = 0.05$, $P_{\mathrm{fa}}^{\mathrm{asv}} = 0.01$, $P_{\mathrm{fa,spoof}}^{\mathrm{asv}} = 0.20$:

$$C_1 = 0.9405 \times 1.0 \times (1 - 0.05) - 0.0095 \times 10.0 \times 0.01 = 0.893475 - 0.000950 = \mathbf{0.892525}$$

$$C_2 = 0.05 \times 10.0 \times 0.20 = \mathbf{0.100000}$$

A perfect CM scores $\mathrm{min\text{-}tDCF} = 0.0$ at $\theta = 0$, whereas a useless constant CM either accepts everything (cost $C_2$) or rejects everything (cost $C_1$), normalizing via $\min(C_1, C_2)$ to exact **`1.0`**.

**Step 3: Zero-Skip Derivation & Degenerate-Limit Check**. Given scores $\{s_n\}_{n=1}^{N}$ and labels $y_n \in \{0, 1\}$ ($N_+$ real, $N_-$ spoof), empirical CM error rates at threshold $\theta$ are:

$$P_{\mathrm{miss}}^{\mathrm{cm}}(\theta) = \frac{1}{N_+}\sum_{n:\,y_n=1}\mathbb{I}[s_n < \theta], \qquad P_{\mathrm{fa}}^{\mathrm{cm}}(\theta) = \frac{1}{N_-}\sum_{n:\,y_n=0}\mathbb{I}[s_n \ge \theta] \tag{16-5}$$

The Equal Error Rate sits at the crossing threshold $\theta_{\mathrm{EER}}$ (linearly interpolated between sign-flip thresholds on finite sets):

$$\mathrm{EER} = P_{\mathrm{miss}}^{\mathrm{cm}}(\theta_{\mathrm{EER}}) = P_{\mathrm{fa}}^{\mathrm{cm}}(\theta_{\mathrm{EER}}) \tag{16-6}$$

In a tandem gate (Kinnunen et al., IEEE TASLP 2020), access succeeds only when both CM and ASV accept. Summing expected risk across target ($P_{\mathrm{tar}}$), non-target ($P_{\mathrm{non}}$), and spoof ($P_{\mathrm{spoof}}$) trials and dropping the $\theta$-independent ASV floor $C_0$ yields an affine cost in CM errors:

$$\begin{aligned}
C_1 &= P_{\mathrm{tar}}\, C_{\mathrm{miss}}\,(1 - P_{\mathrm{miss}}^{\mathrm{asv}}) - P_{\mathrm{non}}\, C_{\mathrm{fa}}\, P_{\mathrm{fa}}^{\mathrm{asv}}, \\
C_2 &= P_{\mathrm{spoof}}\, C_{\mathrm{fa,spoof}}\, P_{\mathrm{fa,spoof}}^{\mathrm{asv}}, \\
\mathrm{tDCF}_{\mathrm{norm}}(\theta) &= \frac{C_1\, P_{\mathrm{miss}}^{\mathrm{cm}}(\theta) + C_2\, P_{\mathrm{fa}}^{\mathrm{cm}}(\theta)}{\min(C_1, C_2)}
\end{aligned} \tag{16-7}$$

Minimizing over all operating thresholds defines the normalized minimum tandem cost:

$$\mathrm{min\text{-}tDCF} = \min_{\theta \in \mathbb{R}} \mathrm{tDCF}_{\mathrm{norm}}(\theta) \in [0, 1] \tag{16-8}$$

**Degenerate-Limit Check**: Sending $\theta \to -\infty$ (accept all) yields $C_2/\min(C_1, C_2) \ge 1$ and $\theta \to +\infty$ (reject all) yields $C_1/\min(C_1, C_2) \ge 1$, guaranteeing $\mathrm{min\text{-}tDCF} \le 1.0$ with random/constant detectors fixed at `1.0`. Moreover, when $C_1 \gg C_2$ (`0.892525` vs. `0.100000`), optimal $\theta^\star$ shifts leftward (more permissive) rather than sitting at symmetric $\theta_{\mathrm{EER}}$.

**Steps 4 & 5: Empirical Verification & Failure Boundary**. On 300 real + 300 neural-codec fake utterances in `E16-04`, an unadapted legacy detector suffers **`21.333%`** EER and $\mathrm{min\text{-}tDCF} = \mathbf{0.7026}$, whereas `CodecFake+` proxy hardening drops EER to **`0.667%`** and $\mathrm{min\text{-}tDCF} = \mathbf{0.0133}$ (perfect baseline = `0.0`).

> **Section Failure Boundary**: `min-tDCF` is an **oracle lower bound** scanned post-hoc over test thresholds under a fixed spoof prior $P_{\mathrm{spoof}}$. Worse, if an attacker edits only a single 200 ms keyword inside a 10 s bona fide recording (flipping "disagree" to "agree"), 98% real frames dilute any utterance-level score—requiring Temporal Forgery Localization (TFL).

<a name="sec-16-2-3"></a>

### 16.2.3 PartialSpoof Temporal Forgery Localization and Out-of-Domain Metric Collapse (`arXiv:2507.03468`)

In finance, legal forensics, and journalism, the most devastating attacks rarely synthesize an entire clip from scratch—they seamlessly splice or replace a single 150–400 ms word inside an authentic recording. Building on **PartialSpoof** (Zhang et al., `arXiv:2104.02518` and multi-resolution database `arXiv:2204.05177`) and ADD challenges, **Temporal Forgery Localization (TFL)** evolved along three axes across 2024–2026:

1. **From boundary shortcuts to intra-segment modeling**: Early localizers like **`BAM`** (Boundary-Aware Attention, `arXiv:2407.21611`) hunted acoustic jumps at splice boundaries. However, **`SAL`** (*Segment-Aware Learning*, `arXiv:2601.21925`) exposed a fatal shortcut: smooth flow-matching or masked-diffusion neural editors eliminate boundary phase jumps, blinding transition-only detectors. `SAL` adds intra-segment position supervision and cross-segment mixing to model internal synthetic acoustics; **`Split and Conquer`** (`arXiv:2604.02913`) decouples boundary proposal from variable-length segment scoring, and **`BISL`** (`arXiv:2609.25822`) fuses frame-, boundary-, and segment-level streams.
2. **Weakly supervised & training-free multi-speaker localization**: To avoid costly 20 ms frame annotations, **`LOCO`** (`arXiv:2505.01880`) learns weakly supervised localization from utterance labels using forgery-aware audio–text prompts and progressive pseudo-labeling, while **`TDLMC`** (`arXiv:2609.10051`) wraps any frozen binary deepfake detector into a zero-shot five-stage pipeline ending in a **Hysteresis Finite-State Machine (FSM)** decoder for multi-speaker dialogues.
3. **Frame-level EER masks out-of-domain collapse**: The July 2025 robustness audit **`arXiv:2507.03468`** across **PartialSpoof**, **`LlamaPartialSpoof`** (`arXiv:2409.14743`), and Half-Truth (HAD) proved that models scoring near-0% in-domain frame EER still look respectable on **ranking-based frame EER** out of domain, yet suffer **cliff-edge collapse in precision, recall, IoU, and segment F1 under a fixed deployment threshold**.

The mathematics is straightforward: EER is a **threshold-free ranking metric**. Even if an entire out-of-domain score distribution shifts downward by `1.5` logits, post-hoc threshold floating still preserves `2%–4%` EER. Production deployments cannot peek at test labels to re-pick thresholds, so a fixed in-domain threshold $\theta_{\mathrm{id}}$ misses shifted fake frames completely—forcing rigorous benchmarks to report fixed-threshold **frame P/R/F1, frame temporal IoU, segment F1@IoU, and Boundary-MAE**.

<a name="sec-16-2-4"></a>

### 16.2.4 Five-Step Derivation: Temporal IoU, Segment F1, Boundary-MAE, and Hysteresis FSM

We now formalize all four TFL localization metrics and the hysteresis FSM that eliminates fragmented frame-level jitter.

**Step 1: Temporal Localization Intuition**. Pinpointing a forged word requires more than frame counts: predicted intervals must match ground-truth edited words one-to-one with boundary errors within tens of milliseconds.

If single-threshold noise fractures a 200 ms fake word into three tiny slivers, segment F1 collapses. A hysteresis FSM pairs a high entry threshold $\tau_{\mathrm{high}}$ with a lower hold threshold $\tau_{\mathrm{low}}$—like a thermostat preventing rapid on/off chatter—suppressing brief glitches and bridging shallow dips inside a forged span.

**Step 2: Minimal Hand-Calculated Toy Example** (matching `E16-05`). Slice a 1.0 s clip at $20\ \mathrm{ms}$ hop into $T = 50$ frames (`0..49`). True forgery occupies frames $[20, 30)$, i.e. $[0.40, 0.60]\ \mathrm{s}$ ($200\ \mathrm{ms}$); predicted mask occupies $[21, 32)$, i.e. $[0.42, 0.64]\ \mathrm{s}$:

- Frame counts: $\mathrm{TP} = |[21, 30)| = 9$, $\mathrm{FP} = |[30, 32)| = 2$, $\mathrm{FN} = |[20, 21)| = 1$;
- Frame temporal IoU: $\mathrm{IoU}_{\mathrm{frame}} = \frac{9}{9 + 2 + 1} = \frac{9}{12} = \mathbf{0.7500}$;
- Frame precision $9/11 \approx 0.8182$, recall $9/10 = 0.9000$, frame $\mathrm{F1}_{\mathrm{frame}} = \frac{18}{21} = \mathbf{0.857143}$;
- Segment IoU equals $0.75 \ge 0.70 > 0.50$, so $\mathrm{Seg\text{-}F1@0.5} = \mathbf{1.0}$ and $\mathrm{Seg\text{-}F1@0.7} = \mathbf{1.0}$;
- Boundary errors $|0.42 - 0.40| = 20\ \mathrm{ms}$ and $|0.64 - 0.60| = 40\ \mathrm{ms}$, giving $\mathrm{MAE}_{\mathrm{bnd}} = \frac{20 + 40}{2} = \mathbf{30.0\ \mathrm{ms}}$.

**Step 3: Zero-Skip Derivation & Hysteresis FSM Recursion**. For binary ground-truth mask $\mathbf{m} \in \{0, 1\}^T$ and predicted mask $\hat{\mathbf{m}} \in \{0, 1\}^T$:

$$\mathrm{IoU}_{\mathrm{frame}} = \frac{\sum_{t=1}^{T} \hat{m}_t m_t}{\sum_{t=1}^{T} \max(\hat{m}_t, m_t)}, \qquad \mathrm{F1}_{\mathrm{frame}} = \frac{2\sum_{t=1}^{T} \hat{m}_t m_t}{\sum_{t=1}^{T}\hat{m}_t + \sum_{t=1}^{T} m_t} \tag{16-9}$$

Extract maximal contiguous runs of `1`s into ground-truth segments $\mathcal{G} = \{[a_j, b_j]\}_{j=1}^{M}$ and predicted segments $\hat{\mathcal{G}} = \{[\hat{a}_i, \hat{b}_i]\}_{i=1}^{\hat{M}}$. Pairwise temporal IoU is:

$$\mathrm{IoU}\big([\hat{a}_i, \hat{b}_i], [a_j, b_j]\big) = \frac{\max\!\big(0,\; \min(\hat{b}_i, b_j) - \max(\hat{a}_i, a_j)\big)}{\max(\hat{b}_i, b_j) - \min(\hat{a}_i, a_j)} \tag{16-10}$$

Greedy one-to-one matching in descending IoU order keeps matched pairs $\mathcal{M}$ exceeding $\tau_{\mathrm{IoU}}$ (typically $0.5$ or $0.7$), defining segment F1 and matched boundary MAE (ms):

$$\mathrm{Seg\text{-}F1@\tau_{\mathrm{IoU}}} = \frac{2|\mathcal{M}|}{|\hat{\mathcal{G}}| + |\mathcal{G}|}, \qquad \mathrm{MAE}_{\mathrm{bnd}} = \frac{1000}{|\mathcal{M}|}\sum_{(i,j)\in\mathcal{M}}\frac{|\hat{a}_i - a_j| + |\hat{b}_i - b_j|}{2} \tag{16-11}$$

Given frame spoof posteriors $p_t \in [0, 1]$ and dual hysteresis thresholds $0 \le \tau_{\mathrm{low}} < \tau_{\mathrm{high}} \le 1$, the FSM state $s_t \in \{0:\mathrm{real},\; 1:\mathrm{spoof}\}$ evolves via:

$$s_t = \begin{cases}
1, & \text{if } s_{t-1} = 0 \text{ and } p_t \ge \tau_{\mathrm{high}}, \\
0, & \text{if } s_{t-1} = 1 \text{ and } p_t < \tau_{\mathrm{low}}, \\
s_{t-1}, & \text{otherwise},
\end{cases} \tag{16-12}$$

followed by zeroing isolated runs shorter than minimum duration $L_{\min}$.

**Degenerate-Limit Check**: When $\tau_{\mathrm{low}} = \tau_{\mathrm{high}} = \tau$ and $L_{\min} = 1$, Eq. `(16-12)` reduces identically to frame-wise thresholding $\hat{m}_t = \mathbb{I}[p_t \ge \tau]$; perfect overlap yields $\mathrm{IoU}_{\mathrm{frame}} = 1$, $\mathrm{Seg\text{-}F1} = 1$, and $\mathrm{MAE}_{\mathrm{bnd}} = 0\ \mathrm{ms}$.

![Figure 76: Out-of-Domain Collapse in PartialSpoof Forgery Localization — Low EER Masking Fixed-Threshold IoU/F1 Failure and Recovery via SAL + Hysteresis FSM](../figures_en/fig76_ch16_partial_spoof_tfl_iou.png)

**Steps 4 & 5: Diagram Walkthrough & Failure Boundary**. Compare **Figure 76** with `E16-06`: on in-domain splices, a boundary-shortcut detector achieves `2.02%` EER and `0.8286` segment F1. Out of domain on smooth neural edits, its frame EER creeps only to **`3.36%`**, yet fixed-threshold IoU plunges to **`0.1171`** and segment F1@0.5 collapses to **`0.0`**.

Switching to `SAL` intra-segment features plus hysteresis FSM (merging `4` fragmented jitter slivers into `1` clean span) restores OOD IoU to **`0.9874`**, segment F1 to **`0.9750`**, and boundary MAE to **`4.69 ms`**.

> **Section Failure Boundary**: Ultra-short edits (such as swapping a single `<40 ms` plosive shorter than $L_{\min}$) or full-clip lossy recompression that erases subtle boundary cues can still evade passive localizers; forensic resilience requires proactive embedded watermarking.

---

<a name="sec-16-3"></a>

## 16.3 Neural Audio Watermarking, Codec Washing, and Neural Audio Fingerprinting

<a name="sec-16-3-1"></a>

### 16.3.1 Post-Hoc Waveform Watermarks and AudioMarkBench's Neural-Codec Washing Proof

Passive deepfake detection is an endless cat-and-mouse race: every new generator erases older artifacts. Regulators and frontier model providers therefore prioritize **proactive provenance**—embedding imperceptible cryptographic or statistical marks at generation time. Seven landmark waveform and metadata standards lead this space:

| Provenance System | Organization & Source | License & Status | Embedding Mechanism & Payload | Key Strengths & Limitations |
|---|---|---|---|---|
| **DeAR** | USTC (AAAI 2023, `arXiv:2212.02339`) | Research open source | Deep audio watermark modeling speaker-to-microphone air-channel distortion | Engineered specifically for **over-the-air physical re-recording** resilience |
| **WavMark** | MSRA / Renmin Univ. (`arXiv:2308.12770`) | **MIT open source** (`wavmark/wavmark`) | Invertible Neural Network (INN) packing **32 bits per 1 s** repeated across the clip | High payload density with sliding-window localization; higher local scan overhead than AudioSeal |
| **AudioSeal** | Meta AI / Inria / Kyutai (ICML 2024, `arXiv:2401.17264`) | **MIT open source** (`facebookresearch/audioseal`) | Joint generator–detector training + **psychoacoustic masking loss**; optional **16-bit** payload | First **1/16,000 s sample-level localization** catching spliced fakes inside real speech; ~$100\times$ faster single-pass detection |
| **SilentCipher** | Sony (Interspeech 2024, `arXiv:2406.03822`) | **MIT open source** (`sony/silentcipher`) | Deep spectral watermarking for **44.1 kHz** high-fidelity speech and music | Very high imperceptibility even on sparse/band-limited signals; robust to MP3 & standard resampling |
| **IDEAW** | Ping An Tech et al. (EMNLP 2024, `arXiv:2409.19627`) | Open source (`PecholaL/IDEAW`) | Dual-embedding Invertible Neural Network (INN) balancing payload & localization | Jointly solves high bit capacity and fast segment localization over classic INN scanning |
| **SynthID Audio** | Google DeepMind (2024–2026) | Proprietary commercial | Imperceptible neural waveform/spectral watermark deployed across Lyria, NotebookLM, & Veo | Production-scale throughput and ecosystem integration; detector not open for offline third-party audit |
| **C2PA Content Credentials** | Coalition for Content Provenance & Authenticity | Open industry standard | **Cryptographically signed tamper-evident manifest** inside WAV/MP3/MP4 headers logging model & edit history | **Dual-layer pillar**: strong cryptographic attribution, easily stripped by social re-encoding; must pair with perceptual watermark ("soft binding") |

Yet **AudioMarkBench** (`arXiv:2406.06979`) stress-tested AudioSeal, WavMark, and **Timbre Watermarking** (Liu et al., NDSS 2024, `arXiv:2312.03410`) across no-box, black-box, and white-box attacks and uncovered a sobering engineering reality. Post-hoc waveform watermarks easily survive MP3 compression, additive Gaussian noise, and resampling—**but passing watermarked speech once through a neural audio codec (EnCodec, DAC, Mimi) or vocoder resynthesis severely degrades or completely washes away the watermark**.

The physics matches Chapter 3 directly. Classical MP3 applies linear time-frequency quantization preserving waveform phase and weak in-band perturbations. A neural audio codec, however, acts as a **strongly nonlinear perceptual bottleneck**: the encoder projects waveforms into a compact speech manifold snapped onto discrete RVQ centroids, and the neural vocoder resynthesizes fresh high-frequency harmonics and phases from scratch—discarding off-manifold waveform watermark residuals as noise.

Zero-GPU experiments reproduce this split starkly. In `E16-07`, a 16-bit high-frequency spread-spectrum watermark embedded at **`32.40 dB`** SNR achieves **`0.0` BER** ($p = 1.526 \times 10^{-5}$) both clean and after 15 dB white noise plus 6.8 kHz low-pass filtering. Passing that same clip through a 4-layer pure-NumPy RVQ codec in `E16-08` (preserving crisp `21.55 dB` reconstruction SNR) shoots BER up to **`0.625`** (10/16 bit errors, $p = 0.8949$)—statistically indistinguishable from random guessing.

<a name="sec-16-3-2"></a>

### 16.3.2 The 2026 Paradigm Shift: Codec-Latent Watermarks and Graph-Laplacian Token Watermarks (Redwing)

Because neural codecs wash away off-manifold waveform residuals, watermarking moved upstream—**embedding provenance directly inside invariant codec latent manifolds or discrete speech-LM token graphs rather than pasting marks post-hoc onto waveforms**. Pioneered by CASIA's **WMCodec** (`arXiv:2409.12121`, the first end-to-end joint neural codec + deep watermarking framework via Iterative Attention Imprint), seven landmark systems define this codec-resilient generation:

| System & Paper | Release & Source | Embedding Space | Core Anti-Re-Encoding Mechanism |
|---|---|---|---|
| **WMCodec** | 2024-09, `arXiv:2409.12121` | End-to-end joint neural codec latents | Jointly trains neural speech codec and deep watermark via **Iterative Attention Imprint** |
| **Latent-Mark** | 2026-03/06, `arXiv:2603.05310` | Invariant codec latent manifold (zero-bit) | Optimizes waveforms for directed shifts inside invariant codec latents; **cross-codec optimization** enables zero-shot transfer to unseen codecs |
| **Codec-Internal Latent WM** | 2026-07, `arXiv:2607.21132` | SEANet continuous autoencoder latents | Introduces **RVQ-guided latent decomposition** injecting multi-bit payloads during synthesis with minimal PESQ drop |
| **NeuMark** | 2026-09, `arXiv:2609.25719` | **RVQ unified speech-tokenizer latent layers** | Embeds watermarks into codec-aligned latent layers of an RVQ unified speech tokenizer for neural-codec resynthesis robustness |
| **DeltaMark** | 2026-09, `arXiv:2609.25830` | Frozen pretrained codec latents (additive) | Adds latent perturbations directly prior to decoding in frozen codecs (e.g., EnCodec), surviving repeated re-coding & unseen DAC |
| **Redwing** | 2026-09, `arXiv:2609.33774` | **Discrete speech token stream** (graph spectrum) | Solves retokenization washing of random hash greenlists via **graph-Laplacian spectral partitioning** over acoustic substitution graphs |
| **Cross-Codec Augmentation** | 2026-11, `arXiv:2611.04716` | Channel-augmented robust watermarking | Proves training with low-bitrate high-fidelity codecs (**Mimi**, **SNAC**) as channel augmentation yields strong zero-shot survival across unseen codecs |

![Figure 77: Survival Comparison Across Post-Hoc Waveform Watermarks Washed by RVQ Re-Encoding vs. Codec-Latent Watermarks and Redwing Graph-Laplacian Token Watermarks](../figures_en/fig77_ch16_watermark_codec_survival.png)

Watch the dramatic divergence under neural RVQ re-encoding and retokenization in **Figure 77**: post-hoc waveform watermarks and random-hash token greenlists collapse immediately, whereas **codec-latent watermarks (Latent-Mark / DeltaMark)** and **graph-Laplacian token watermarks (Redwing)** ride inside the same low-dimensional perceptual subspace that carries speech intelligibility, surviving re-coding at high confidence.

<a name="sec-16-3-3"></a>

### 16.3.3 Five-Step Derivation: Spread-Spectrum Matched Filtering, Dirty-Paper Latent Embedding, and Redwing Spectral Decay

One coherent mathematical framework unifies all three generations—waveform spread spectrum, dirty-paper codec-latent embedding, and graph-Laplacian discrete token watermarking.

**Step 1: Information-Theoretic and Spectral-Graph Intuition**. A post-hoc waveform watermark is invisible ink written on the back of a painting: copying the picture onto a new canvas (neural resynthesis) leaves the ink behind. A codec-latent watermark hides its code inside the painting's core outlines via Costa dirty-paper host cancellation—any copyist who keeps speech intelligible must copy those subtle contours too.

For discrete speech LMs like Moshi or VALL-E, **Redwing** goes a step further: decoding to waveform and re-encoding flips over half of token IDs into acoustic neighbors. Partitioning the greenlist along the smooth low-frequency eigenvector (Fiedler vector) of the retokenization substitution graph keeps perturbed tokens inside the same cluster with high probability.

**Step 2: Minimal Hand-Calculated Toy Examples**. First check exact binomial detection significance for $K = 16$ bits under null hypothesis $H_0$ (unwatermarked audio, coin-flip $1/2$ per bit): all 16 bits right ($M = 16$) gives false-positive $p = 2^{-16} = 1/65536 \approx \mathbf{1.526 \times 10^{-5}}$; 1 error gives $17/65536 \approx \mathbf{2.594 \times 10^{-4}}$; after RVQ washing with 6 errors, $p = 14893/65536 \approx \mathbf{0.2272}$ (no significance).

Next inspect a 4-node, 2-cluster Redwing token graph: clusters $\{0,1\}$ and $\{2,3\}$ have intra-cluster retokenization weight `0.9`, cross-cluster weight `0.1`, degree `1`, and step rate $\gamma = 0.5$. Smooth eigenvector $\mathbf{v}_2 = \frac{1}{2}[1, 1, -1, -1]^\top$ has normalized Laplacian eigenvalue $\lambda_2 = 0.2$, retaining $1 - \gamma\lambda_2 = \mathbf{0.90}$ of its signal after 1 retokenization pass. In contrast, a random cross-cluster hash $\mathbf{v}_{\mathrm{hash}} = \frac{1}{2}[1, -1, 1, -1]^\top$ has Dirichlet energy `1.8`, plummeting to retention $1 - 0.5 \times 1.8 = \mathbf{0.10}$.

**Step 3: Zero-Skip Derivations & Degenerate Checks**.

1. **Post-hoc waveform spread-spectrum & exact binomial test**: Map payload $\mathbf{b} \in \{0, 1\}^K$ to bipolar $\tilde{b}_k = 2b_k - 1 \in \{-1, +1\}$, draw pairwise orthogonal unit-norm secret carriers $\{\mathbf{c}_k\}_{k=1}^{K}$ inside masked band $[f_{\mathrm{lo}}, f_{\mathrm{hi}}]$, and modulate by short-time RMS masking envelope $\mathbf{e}[n]$:

$$\mathbf{y} = \mathbf{x} + \alpha_{\mathrm{wm}}\,\mathbf{e} \odot \sum_{k=1}^{K}\tilde{b}_k \mathbf{c}_k, \qquad \hat{b}_k = \mathbb{I}\!\left[\langle \mathcal{H}_{\mathrm{bp}}(\mathbf{y}),\, \mathbf{c}_k \rangle \ge 0\right] \tag{16-13}$$

where $\alpha_{\mathrm{wm}}$ controls the target embedding SNR and $\mathcal{H}_{\mathrm{bp}}$ denotes the matching bandpass filter. Counting correct bits $M = \sum_{k=1}^{K}\mathbb{I}[\hat{b}_k = b_k]$, exact one-sided binomial $p$-value and normal $z$-score under $H_0$ are:

$$p_{\mathrm{val}}(M, K) = 2^{-K}\sum_{m=M}^{K}\binom{K}{m}, \qquad z = \frac{M - K/2}{\sqrt{K/4}} \tag{16-14}$$

2. **Codec-latent dirty-paper embedding (Latent-Mark / DeltaMark principle)**: Extract mid-order block-averaged DCT latents $\mathbf{z} \in \mathbb{R}^L$ inside the codec-preserved low-frequency band ($f \le 3.2\ \mathrm{kHz}$) and form secret zero-mean orthonormal projection matrix $\mathbf{P} \in \mathbb{R}^{K \times L}$ ($\mathbf{P}\mathbf{P}^\top = \mathbf{I}_K$). Following Costa dirty-paper informed embedding, cancel host projection $\mathbf{P}\mathbf{z}$ directly and inject margin $\Delta > 0$:

$$\mathbf{z}_{\mathrm{wm}} = \mathbf{z} + \mathbf{P}^\top\!\big(\Delta\,\tilde{\mathbf{b}} - \mathbf{P}\mathbf{z}\big) \tag{16-15}$$

Left-multiplying by $\mathbf{P}$ confirms exact host cancellation: $\mathbf{P}\mathbf{z}_{\mathrm{wm}} = \mathbf{P}\mathbf{z} + (\mathbf{P}\mathbf{P}^\top)(\Delta\tilde{\mathbf{b}} - \mathbf{P}\mathbf{z}) = \Delta\tilde{\mathbf{b}}$. After passing through an unseen RVQ codec introducing latent error $\boldsymbol{\eta}_{\mathrm{rvq}}$, blind detection computes $\hat{\mathbf{s}} = \mathbf{P}\hat{\mathbf{z}} = \Delta\tilde{\mathbf{b}} + \mathbf{P}\boldsymbol{\eta}_{\mathrm{rvq}}$, compressing quantization variance by $K/L$ for high-confidence host-free recovery.

3. **Redwing graph-Laplacian discrete token watermark & spectral decay theorem (`arXiv:2609.33774`)**: Over vocabulary size $V$, collect empirical "token → vocoder → re-encode" replacement frequencies into symmetric non-negative affinity $\mathbf{A} \in \mathbb{R}^{V \times V}$ with degree matrix $\mathbf{D} = \mathrm{diag}(d_1,\dots,d_V)$, defining the symmetric normalized graph Laplacian:

$$\mathbf{L}_{\mathrm{sym}} = \mathbf{I}_V - \mathbf{D}^{-1/2}\mathbf{A}\mathbf{D}^{-1/2} \tag{16-16}$$

Model single-pass retokenization as lazy random walk $\mathbf{P}_{\mathrm{retok}} = (1 - \gamma)\mathbf{I}_V + \gamma\,\mathbf{D}^{-1}\mathbf{A}$ (retention probability $1 - \gamma \in (0, 1)$). Eigendecompose $\mathbf{L}_{\mathrm{sym}}$ into $0 = \lambda_1 < \lambda_2 \le \dots \le \lambda_V \le 2$ with unit eigenvectors $\mathbf{u}_m$, and set $\mathbf{v}_m = \mathbf{D}^{-1/2}\mathbf{u}_m$. Since $\mathbf{D}^{-1}\mathbf{A}\mathbf{v}_m = (1 - \lambda_m)\mathbf{v}_m$, $r$ rounds of retokenization obey the exact **Spectral Decay Theorem**:

$$\mathbf{P}_{\mathrm{retok}}^{\,r}\,\mathbf{v}_m = \big(1 - \gamma\lambda_m\big)^r\,\mathbf{v}_m \tag{16-17}$$

On a regular graph (such as `E16-10`'s symmetric acoustic-cluster graph), centering any binary greenlist $\mathbf{g} \in \{0, 1\}^V$ to $\tilde{\mathbf{g}} = \mathbf{g} - \bar{g}\mathbf{1}$ gives its retokenization survival via the normalized Dirichlet energy:

$$\mathcal{E}_{\mathrm{Dir}}(\mathbf{g}) = \frac{\tilde{\mathbf{g}}^\top \mathbf{L}_{\mathrm{sym}} \tilde{\mathbf{g}}}{\|\tilde{\mathbf{g}}\|_2^2} \tag{16-18}$$

On general irregular-degree retokenization graphs, the exact stationary-measure Rayleigh quotient takes the degree-weighted form $\tilde{\mathbf{g}}^\top \mathbf{L}\tilde{\mathbf{g}} / (\tilde{\mathbf{g}}^\top \mathbf{D}\tilde{\mathbf{g}})$ (with $\mathbf{L} = \mathbf{D} - \mathbf{A}$, equivalently evaluating $\mathbf{L}_{\mathrm{sym}}$ on $\mathbf{D}^{1/2}\tilde{\mathbf{g}}$). Thresholding the Fiedler eigenvector $\mathbf{v}_2$ at its median drives $\mathcal{E}_{\mathrm{Dir}}(\mathbf{g})$ close to $\lambda_2 \ll 1$, whereas a random hash averages around `1.0`.

**Degenerate-Limit & Numerical Checks**: In `E16-10` ($V = 32$, 4 clusters, $r = 2$ rounds), Eq. `(16-17)` holds to double-precision residual **$8.46 \times 10^{-16}$**, and Redwing's Dirichlet energy (`0.0947`) beats random hashing (`0.9766`) by over `10×`.

Even with **`82.92%`** of token IDs rewritten by retokenization, Redwing's $z$-score stays strong (`8.779` to `6.971`), while random hashing collapses (`9.553` to `0.645`). In `E16-09`, codec-latent watermarking (`18.02 dB` SNR) survives an unseen 4-layer RVQ codec at **`0.0` BER** ($p = 1.526 \times 10^{-5}$) and holds `0.125` BER ($p = 0.00209$) even with 20 dB added white noise.

> **Section Failure Boundary**: Cross-speaker neural voice conversion or "speech-to-text-to-speech" semantic paraphrasing with a brand-new TTS voice replaces both low-frequency envelopes and acoustic tokens completely, breaking all signal-level and latent watermarks; mitigation must fall back to linguistic text watermarking or platform-side API provenance logs.

<a name="sec-16-3-4"></a>

### 16.3.4 Neural Audio Fingerprinting: PeakNetFP Sparse Spectral Peak Point Clouds Under Time-Stretching

Complementing active watermarks without altering the signal, **passive neural audio fingerprinting (AFP)** extracts compact retrieval hashes for music copyright enforcement, training-corpus auditing, and short-video remix tracking (Chapter 8).

Classical Shazam extracts local STFT energy peaks $\mathcal{P} = \{(t_m, f_m)\}$ and hashes exact pairs $(f_i, f_j, \Delta t_{ij} = t_j - t_i)$. Once a short-video creator applies `0.75×` slow-down or `1.35×` speed-up (pitch-preserving time-stretching), every gap scales to $\Delta t'_{ij} = s\,\Delta t_{ij}$ and exact hash collisions drop to zero.

Modern neural AFP breaks this limit along two lines: frozen music foundation backbones (**MERT**, **MuQ**) with lightweight heads (NeurIPS 2025, `arXiv:2511.05399`) plus time-frequency graph **`GraFPrint`** (ICASSP 2025, `arXiv:2410.10994`), and geometrically elegant **`PeakNetFP`** (Cortès-Sebastià et al., ISMIR 2025, `arXiv:2506.21086`).

`PeakNetFP` treats sparse spectral peaks directly as 2D point clouds inside a PointNet++-inspired contrastive network—using **`100×` fewer parameters and `11×` smaller inputs** than dense convolutional fingerprinters while keeping **>90% Top-1 hit rate across 50%–200% extreme time-stretching**.

Why is sparse point-cloud geometry naturally invariant to uniform time-stretching? For any ordered triplet of spectral peaks $(t_i, f_i), (t_j, f_j), (t_k, f_k)$ ($t_i < t_j < t_k$), pitch-preserving stretch $t' = s \cdot t$ ($s > 0$) leaves frequencies unchanged and cancels $s$ identically inside the log time-interval ratio:

$$\rho_{ijk}' = \ln\frac{t_k' - t_i'}{t_j' - t_i'} = \ln\frac{s\,(t_k - t_i)}{s\,(t_j - t_i)} = \ln\frac{t_k - t_i}{t_j - t_i} = \rho_{ijk} \tag{16-19}$$

Across 5 multi-harmonic tracks with 12 dB noise in `E16-12` tested at `0.75×`, `1.00×`, and `1.35×` phase-vocoder tempo shifts, both classical Shazam and Eq. `(16-19)` triplets hit **`100.0%`** at `1.00×`. Under `0.75×` and `1.35×`, Shazam collapses to **`0.0%`** on both ends (`33.33%` mean), while scale-invariant peak triplets sustain **`100.0%`** Top-1 accuracy across every speed.

> **Section Failure Boundary**: Without pairing log-frequency ratio normalization $\ln(f_j / f_i)$, frequency-coordinate peak clouds degrade under large pitch shifts (e.g., $\pm 4$ semitones); under extreme negative SNR (`< 0 dB`) or heavy reverb smearing transient peaks, sparse constellations drop peaks and should be fused with dense MERT / MuQ embeddings.

---

<a name="sec-16-4"></a>

## 16.4 [★★ Advanced] Re-Encoding Channel Watermark Capacity Bounds and PartialSpoof Boundary Calibration

> This advanced section supplies two analytical tools for system design: Shannon channel capacity explaining why neural re-encoding sharply compresses waveform watermark capacity by an order of magnitude relative to latent watermarks, and 1D Platt logistic calibration explaining why a handful of target-domain clips fix PartialSpoof out-of-domain threshold drift. First-time readers may jump to §16.5.

<a name="sec-16-4-1"></a>

### 16.4.1 Shannon Watermark Capacity Bounds Under Neural Codec Re-Encoding

Model neural codec re-encoding as an effective discrete-time additive channel: embedded mark $\mathbf{w}$ undergoes subspace attenuation $\kappa \in [0, 1]$ plus composite interference $\mathbf{n}_{\mathrm{eff}}$ (residual host leakage + RVQ quantization distortion + vocoder high-band regeneration noise):

$$\mathbf{r} = \kappa\,\mathbf{w} + \mathbf{n}_{\mathrm{eff}}, \qquad \mathrm{SNR}_{\mathrm{eff}} = \frac{\kappa^2 P_w}{P_{\mathrm{rvq}} + P_{\mathrm{voc}} + P_{\mathrm{host,res}}} \tag{16-20}$$

By the Shannon–Hartley channel capacity theorem, a real band-limited AWGN channel of bandwidth $B_{\mathrm{eff}}$ ($\mathrm{Hz}$) supplies $2 B_{\mathrm{eff}}$ real orthogonal degrees of freedom per second, each carrying $\frac{1}{2}\log_2(1 + \mathrm{SNR}_{\mathrm{eff}})$ bits, so the factors $2 \times \frac{1}{2}$ cancel and maximum error-free watermark throughput is:

$$C_{\mathrm{wm}} = B_{\mathrm{eff}} \log_2\!\big(1 + \mathrm{SNR}_{\mathrm{eff}}\big) \quad (\mathrm{bps}) \tag{16-21}$$

Delivering payload rate $R_{\mathrm{wm}}$ at bit-error rate $P_e$ requires $R_{\mathrm{wm}} \le C_{\mathrm{wm}} / \big(1 - H_2(P_e)\big)$ via Fano's inequality, exposing the stark capacity split verified in `E16-11`:

1. **High-frequency waveform watermark under RVQ**: Neural vocoder phase regeneration forces $\kappa \to 0.1$ and $P_{\mathrm{voc}} \gg P_w$, plunging $\mathrm{SNR}_{\mathrm{eff}} \approx -14\ \mathrm{dB}$ (`0.0398` linear). Even across $B_{\mathrm{eff}} = 2{,}000\ \mathrm{Hz}$, Eq. `(16-21)` caps capacity at just **`112.64 bps`**, leaving uncoded single-bit matched filters far below reliable detection.
2. **Low-frequency codec-latent dirty-paper watermark**: Host cancellation sets $P_{\mathrm{host,res}} \approx 0$ and intelligibility preservation forces $\kappa \approx 0.9$, holding $\mathrm{SNR}_{\mathrm{eff}} \approx +6\ \mathrm{dB}$ (`3.981` linear). Despite narrower bandwidth ($B_{\mathrm{eff}} = 1{,}200\ \mathrm{Hz}$), capacity reaches **`2,779.75 bps`**—**`24.68×`** higher than waveform watermarking under the identical codec.

Distributing $K$ antipodal spread-spectrum payload bits across $2 B_{\mathrm{eff}} T_{\mathrm{dur}}$ real degrees of freedom over duration $T_{\mathrm{dur}}$ yields per-bit matched-filter SNR $\gamma_b = 2 T_{\mathrm{dur}} B_{\mathrm{eff}} \mathrm{SNR}_{\mathrm{eff}} / K$; by the Gaussian Chernoff bound $Q(\sqrt{\gamma_b}) \le \frac{1}{2}\exp(-\gamma_b / 2)$, per-bit error decays exponentially with $T_{\mathrm{dur}}$:

$$P_e \le \frac{1}{2}\exp\!\left(-\frac{T_{\mathrm{dur}}\,B_{\mathrm{eff}}\,\mathrm{SNR}_{\mathrm{eff}}}{K}\right) \tag{16-22}$$

Equation `(16-22)` states the fundamental conservation law of audio watermarking: **imperceptibility (bounding $P_w$), payload length ($K$), minimum detectable duration ($T_{\mathrm{dur}}$), and codec survival ($\mathrm{SNR}_{\mathrm{eff}}$) trade off rigidly**. Demanding 64 completely inaudible bits inside a 0.5 s clip surviving 1 kbps neural coding violates information theory.

<a name="sec-16-4-2"></a>

### 16.4.2 Platt Scaling Calibration and ECE Convergence for Out-of-Domain PartialSpoof Scores

Returning to §16.2.3's deployment dilemma: when a shipped TFL detector hits a new smooth neural editor whose scores shift downward (keeping low EER while collapsing fixed-threshold F1), must teams re-label tens of thousands of clips?

No—start with **few-shot Platt Scaling calibration**. Given raw frame logits $z_t$ and just a few labeled target-domain clips (only 4 clips in `E16-11`), fit two scalars $(a, b)$ defining a 1D logistic recalibration map:

$$\hat{p}_t = \sigma(a\,z_t + b) = \frac{1}{1 + \exp(-(a\,z_t + b))} \tag{16-23}$$

Minimize lightly regularized negative log-likelihood (damped Newton's method converges quadratically within 10 steps):

$$\min_{a, b}\; -\sum_{t} \Big[y_t \ln \sigma(a z_t + b) + (1 - y_t)\ln\big(1 - \sigma(a z_t + b)\big)\Big] + \frac{\lambda_{\mathrm{reg}}}{2}\big((a-1)^2 + b^2\big) \tag{16-24}$$

Reliability before and after calibration is measured via $B$-bin **Expected Calibration Error (ECE)**:

$$\mathrm{ECE} = \sum_{m=1}^{B}\frac{|\mathcal{I}_m|}{N}\left|\,\frac{1}{|\mathcal{I}_m|}\sum_{t\in\mathcal{I}_m}\hat{p}_t - \frac{1}{|\mathcal{I}_m|}\sum_{t\in\mathcal{I}_m} y_t\,\right| \tag{16-25}$$

In `E16-11`, evaluated strictly on the **held-out** utterances (`[4:]`, excluding the 4 calibration clips `[:4]`), uncalibrated OOD scores mapped with in-domain offset $\theta_{\mathrm{id}}$ suffer severe under-confidence **`ECE = 0.2019`**. Fitting $a^\star = 7.079, b^\star = 14.893$ from just those 4 target clips drops held-out OOD ECE **`11.7×`** to **`0.0172`**, immediately restoring accurate locking inside the hysteresis FSM's fixed thresholds $(\tau_{\mathrm{high}}, \tau_{\mathrm{low}})$.

> **Section Failure Boundary**: Because Platt scaling is a strictly monotonic affine map, it fixes threshold shifts and score compression **without improving AUC or fixing collapsed ranking**. Whenever an unseen editor erases the detector's underlying cues (pushing ranking EER above `25%`), teams must retrain intra-segment features (`SAL` / `BISL`) rather than rely on post-hoc calibration.

---

<a name="sec-16-5"></a>

## 16.5 Voice Privacy, Speaker Anonymization, and the December 2026 Global Compliance Matrix

<a name="sec-16-5-1"></a>

### 16.5.1 Acoustic Privacy Leakage: HearSay and the VoicePrivacy Challenge Lineage

Unlike plain text, raw speech is a dense **multidimensional biometric and environmental dossier**. Beyond spoken words, a few seconds of microphone audio inadvertently reveal seven classes of sensitive personally identifiable information (PII): unique biometric voiceprint, biological sex and age band, regional accent and native language, emotional state, respiratory and neurological health cues (detailed in Chapter 18), room geometry, and private background conversations.

Released in January 2026, the **HearSay** benchmark (`arXiv:2601.03783`) systematically quantified how audio LLMs infer and leak speaker voiceprints and private attributes straight from raw audio—warning engineers against sending unsanitized user recordings to third-party cloud models for retention or training.

The core technical defense against voiceprint leakage is **Voice Anonymization**: stripping or replacing speaker identity before audio leaves the edge device while retaining lexical intelligibility (low WER) and paralinguistic emotion for downstream assistants. This agenda is driven by the **VoicePrivacy Challenge**:

- **VoicePrivacy 2024** elevated paralinguistic emotion preservation into a three-way trade-off alongside privacy (raising ASV EER) and intelligibility (low WER), spawning the ICASSP 2025 **VoicePrivacy Attacker Challenge** testing inversion resilience against adaptive retrained attackers.
- **VoicePrivacy 2026** (4th edition, Interspeech 2026 Sydney) raised the bar further: **Track 1** introduces adaptive attackers fine-tuned on pretrained foundation models plus cross-gender trials, while **Track 2** launches unified **multilingual voice anonymization** across English, French, Spanish, and German.

Engineering choices split cleanly into two families: neural content–timbre disentanglement anonymizers (strongest privacy, heavier latency/compute) and zero-training microsecond-latency **McAdams coefficient LPC pole warping** (classic VoicePrivacy baseline B2), ideal for ultra-low-latency edge sanitization and understanding vocal-tract physics.

<a name="sec-16-5-2"></a>

### 16.5.2 Five-Step Derivation: McAdams Coefficient LPC Pole-Angle Warping Anonymization

We derive classic **McAdams vocal-tract anonymization** cleanly in pure NumPy and map its privacy–intelligibility Pareto curve.

**Step 1: Vocal-Tract Physics Intuition**. Under the source–filter speech model, glottal excitation residuals carry pitch $f_0$, rhythm, and intonation, while the all-pole vocal-tract filter shapes formants $F_1, F_2, F_3$ and unique speaker timbre based on individual pharyngeal and oral cavity anatomy.

If we keep the glottal excitation residual intact (preserving speech rhythm, stress, and intelligibility) and warp only the angles of complex vocal-tract poles inside the unit circle via power law $\phi_k' = \phi_k^\alpha$, we instantaneously give the speaker a "virtual vocal tract"—defeating voiceprint matchers while leaving words clear.

**Step 2: Minimal Hand-Calculated Toy Example**. Suppose a `16 kHz` speech frame has first formant poles $p_{1,2} = r e^{\pm\mathrm{j}\phi_1}$ with $r = 0.92$ and $f_1 = 800\ \mathrm{Hz}$:

$$\phi_1 = \frac{2\pi f_1}{f_s} = \frac{2\pi \times 800}{16000} = 0.1\pi \approx 0.31416\ \mathrm{rad}$$

Note that $\phi = 1\ \mathrm{rad}$ ($f_s/(2\pi) \approx 2{,}546\ \mathrm{Hz}$) is a fixed point. Taking McAdams coefficient $\alpha = 0.80$:

- Low formant $\phi_1 = 0.31416 < 1$ expands to $\phi_1' = 0.31416^{0.80} \approx 0.3960\ \mathrm{rad}$, shifting $f_1'$ up to **`1,008 Hz`** (`+208 Hz`);
- High formant $f_3 = 3{,}200\ \mathrm{Hz}$ ($\phi_3 = 0.4\pi \approx 1.2566 > 1$) contracts to $\phi_3' = 1.2566^{0.80} \approx 1.2005\ \mathrm{rad}$, shifting $f_3'$ down to **`3,057 Hz`** (`-143 Hz`).

This nonuniform inward warping around `2.55 kHz` resists simple linear speaker-normalization defenses far better than uniform pitch scaling, while $\alpha = 1.00$ recovers $\phi_k' = \phi_k$ identically.

**Step 3: Zero-Skip Derivation & Degenerate-Limit Check**. On each windowed frame $x_\ell[n]$ (50%-overlap periodic Hann window satisfying exact COLA reconstruction), compute order-$P$ autocorrelation $r[m] = \sum_n x_\ell[n] x_\ell[n-m]$ and solve the Toeplitz Yule–Walker system via Levinson–Durbin recursion for minimum-phase LPC polynomial:

$$A(z) = 1 + \sum_{k=1}^{P} a_k z^{-k} = \prod_{k=1}^{P}\big(1 - p_k z^{-1}\big) \tag{16-26}$$

Factor all $P$ roots $\{p_k = r_k e^{\mathrm{j}\phi_k}\}$, leaving real poles ($\mathrm{Im}(p_k) = 0$) untouched while holding radii $r_k < 1$ fixed (guaranteeing strict synthesis stability) and warping complex pole angles by $\alpha > 0$:

$$\tilde{p}_k = \begin{cases}
p_k, & \text{if } \mathrm{Im}(p_k) = 0, \\
r_k \exp\!\big(\mathrm{j}\,\mathrm{sign}(\phi_k)\,|\phi_k|^{\alpha}\big), & \text{if } \mathrm{Im}(p_k) \ne 0,
\end{cases} \qquad \tilde{A}(z) = \prod_{k=1}^{P}\big(1 - \tilde{p}_k z^{-1}\big) \tag{16-27}$$

Exciting the warped vocal tract $1/\tilde{A}(z)$ with original glottal residual $E(z) = A(z) X_\ell(z)$ produces exact frame transfer function:

$$\hat{X}_\ell(e^{\mathrm{j}\omega}) = \frac{A(e^{\mathrm{j}\omega})}{\tilde{A}(e^{\mathrm{j}\omega})}\,X_\ell(e^{\mathrm{j}\omega}) \tag{16-28}$$

Inverse FFT, frame energy matching, and overlap-add (OLA) restore the anonymized waveform. Under VoicePrivacy, privacy is scored by ignorant-attacker ASV EER ($\mathrm{EER}_{\mathrm{ASV}}$, higher is better) and utility by envelope + Mel-structure fidelity (or downstream WER):

$$\mathrm{Utility}(\alpha) = \lambda_{\mathrm{env}}\,\rho_{\mathrm{env}}\big(\mathbf{x}, \hat{\mathbf{x}}_\alpha\big) + (1 - \lambda_{\mathrm{env}})\,\cos\!\big(\mathbf{e}_{\mathrm{mel}}(\mathbf{x}),\, \mathbf{e}_{\mathrm{mel}}(\hat{\mathbf{x}}_\alpha)\big) \tag{16-29}$$

**Degenerate-Limit & Numerical Verification**: At $\alpha = 1.0$, $\tilde{A} \equiv A$ yields exact identity ($1.11 \times 10^{-16}$ max sample error in `E16-13`). Sweeping $\alpha \in \{1.00, 0.92, 0.82, 0.72\}$ moves ASV EER from **`0.0%`** (utility **`1.000`**) to **`60.0%`** at sweet spot $\alpha = 0.82$ (same-speaker cosine `0.8471`, utility **`0.9367`**) and **`80.0%`** at $\alpha = 0.72$ (utility `0.8673`). Audition clip `ch16_mcadams_anonymized.wav` lets you hear the timbre shift with preserved syllable clarity directly.

> **Section Failure Boundary**: Against a "semi-informed or informed adaptive attacker" who knows the platform applies a fixed $\alpha = 0.80$, fine-tuning an ASV encoder on identically warped speech largely defeats McAdams anonymization. Production systems must randomize $\alpha \sim \mathcal{U}[0.76, 0.90]$ per session or deploy irreversible neural disentanglement anonymizers.

<a name="sec-16-5-3"></a>

### 16.5.3 Global Audio AI Compliance Matrix as of December 7, 2026 and Engineering Checklist

Technical safeguards must interlock with statutory law. Speech cloning, voice agents, and emotion recognition became some of the most aggressively enforced AI domains across 2025–2026. The matrix below is **strictly anchored to effective status on December 7, 2026**, separating enacted mandatory statutes from pending bills so engineering and legal teams never confuse legislative status:

| Jurisdiction | Statute / Mandatory Standard | Verified Effective Status (as of 2026-12-07) | Hard Engineering Requirements for Speech & Omni Systems | Statutory Penalties & Liability |
|---|---|---|---|---|
| **European Union** | **EU AI Act Article 5** (Prohibited Practices) | **In force** (mandatory since **2025-02-02**) | Bans AI emotion recognition via voice or face in **workplaces and educational institutions** (narrow medical/safety exceptions only), directly restricting paralinguistic SER agents | Up to **EUR 35 million** or **7%** global annual turnover |
| **European Union** | **EU AI Act Article 50** (Transparency & Synthetic Marking) & Code of Practice | **Fully in force**: general start **2026-08-02**; legacy-model grace period **expired 2026-12-02** | **Art. 50(2)** mandates **dual-layer machine-readable marking** on synthetic audio (C2PA cryptographic metadata + transformation-robust watermark with accessible detector); **Art. 50(1)/(4)** requires voice agents to disclose AI identity at **interaction onset** (buried ToS fails) | Up to **EUR 15 million** or **3%** global annual turnover |
| **China** | CAC *Measures for Labeling AI-Generated Synthetic Content* & mandatory standard **GB 45438-2025** | **In force** (mandatory since **2025-09-01**) | Enforces **explicit + implicit dual labeling**: (1) persistent user-facing **explicit label** (voice/UI cue surviving download/export); (2) **implicit file-header metadata** (provider ID, unique content ID), plus platform verification and fallback labeling duties | Administrative penalties & takedown under Cybersecurity, Algorithm, & Deep Synthesis rules |
| **United States (Federal)** | **FCC TCPA AI-Voice Robocall Ruling** (plus 2025–2026 consent-revocation rules) | **In force** (unanimous Feb 2024 ruling; actively enforced) | Classifies AI-generated or cloned voices as "artificial or prerecorded voice" under the TCPA: all outbound voice agents require prior **express consent** and instant opt-out | Statutory damages of **USD 500–1,500/call**; direct liability on calling enterprise |
| **United States (State)** | **Illinois BIPA §15**; **Tennessee ELVIS Act**; California SB 942 | **All in force** (ELVIS Act effective **2024-07-01**; SB 942 effective **2026-01-01**) | **BIPA §15**: collecting, storing, or extracting **biometric voiceprints** requires published retention/destruction schedules and prior written consent (private right of action); **ELVIS Act** protects natural human voices as property against unauthorized AI cloning; **California SB 942 (AI Transparency Act)** mandates free public AI-detection tools and latent provenance disclosures for large GenAI providers (>1M monthly users) | BIPA **USD 1,000–5,000** statutory damages per violation; ELVIS Act injunctions & damages; SB 942 up to USD 5,000/day civil penalty |
| **United States (Federal Pending Bill)** | **NO FAKES Act of 2026 (`S.4591` / `H.R.8915`)** | **Pending (NOT enacted)**: passed Senate Judiciary unanimously **2026-06-18**; awaiting full passage as of **2026-12-07** | Proposes a federal digital-replica right over voice & likeness (licensable during life, non-assignable, renewable up to 70 yrs post-mortem), removes Section 230 immunity for covered replicas, and adds DMCA-style notice-and-takedown with news/parody exemptions | **Watch-list item only**: pre-architect voice-licensing & rapid takedown hooks, but never report as enacted law |

![Figure 135: Codec-Latent Dual-Layer Watermarking, C2PA Manifests, and the December 2026 Global Audio Compliance Governance Landscape](../figures_en/fig135_concept_latent_watermark_compliance.png)

Distilling **Figure 135** gives a cross-jurisdiction "lowest-common-denominator compliant architecture." Inside synthesis pipelines, embed **codec-resilient latent watermarks (Latent-Mark / DeltaMark or cross-codec-hardened MIT AudioSeal) + C2PA & GB 45438-2025 implicit header metadata** jointly.

At interaction onset, deliver clear spoken and UI disclosures satisfying **EU Art. 50(1) + China explicit marking + TCPA outbound consent verification**. In storage and analytics, disable workplace/education SER by default (EU Art. 5 hard red line), apply **McAdams or neural anonymization** prior to cloud logging, and maintain signed **BIPA written consent ledgers**.

In `E16-14`, our deterministic compliance auditor verifies five canonical deployments: an EU workplace SER agent triggers **`PROHIBITED`**; an EU legacy model past the 2026-12-02 grace period carrying only C2PA without a robust watermark fails **`NON_COMPLIANT`**; a Chinese synthetic podcast missing `GB 45438-2025` implicit metadata fails **`NON_COMPLIANT`**.

A U.S. unconsented AI robocaller with unauthorized voiceprints and voice cloning triggers **`3` enacted-law violations** while tagging `NO FAKES Act (S.4591)` cleanly as **`PENDING_NOT_ENACTED`**; only a stack combining dual-layer marking, onset disclosure, and documented consent clears **`COMPLIANT`**.

---

<a name="sec-16-6"></a>

## 16.6 Failure-Boundary Ledger, Eight Deterministic Audition Clips, and 14 Zero-GPU Exercises (`E16-01` – `E16-14`)

<a name="sec-16-6-1"></a>

### 16.6.1 Chapter Failure-Boundary Ledger

Use this five-row falsifiable checklist during pre-launch security reviews and legal sign-offs:

| Module | Operating Premise | One-Sentence Falsifiable Failure Boundary | Engineering Remedy / Alternative |
|---|---|---|---|
| **Text-only ASR safety guardrail** | Half-duplex text-equivalent queries free of paralinguistics or ambient cues | Misses up to `100%` of `SACRED-Bench` / `AudioSafetyBench` audio–text compositional harms and remains blind to continuous high-band PGD and `VoiceJailbreak` roleplay | Deploy `AudioGuard` dual guardrails (`SoundGuard` + `ContentGuard`), `CADV` foreground separation, and `SARSteer` steering |
| **Utterance detectors & floating frame EER** | Fully synthetic clips drawn in-domain | 95% real frames dilute utterance scores on 200 ms edits; OOD frame EER stays `3.36%` while fixed-threshold IoU and segment F1 collapse toward `0.0` | Switch to `SAL` / `BISL` intra-segment localizers; enforce fixed-threshold IoU / Seg-F1 / Boundary-MAE with Platt calibration + hysteresis FSM |
| **Post-hoc waveform WM & hash greenlists** | Classical MP3, white noise, or linear resampling only | One unseen neural RVQ codec (EnCodec / DAC / Mimi) washes waveform BER to chance (`0.375–0.625`) and drops hash greenlist $z$-scores below `1.0` | Upgrade to codec-latent watermarks (`Latent-Mark` / `DeltaMark`) and graph-Laplacian token watermarks (`Redwing`) soft-bound with C2PA |
| **Classical fixed-$\Delta t$ constellation AFP** | Cropping, additive noise, & bitrate compression only | Pitch-preserving time-stretching (`0.75×` or `1.35×`) crashes fixed-$\Delta t$ Shazam hits from `100%` down to `0%` | Use `PeakNetFP` sparse peak point clouds or scale-invariant ratio triplets paired with dense MERT / MuQ embeddings |
| **Fixed-$\alpha$ McAdams & stale legal views** | Ignorant voiceprint attackers only | Adaptive attackers retrained at fixed $\alpha$ break static McAdams; missing EU Art. 50's 2026-12-02 expiry or misstating `NO FAKES Act` status causes legal failures | Randomize $\alpha$ per session or deploy neural anonymizers; ship dual-layer marking, onset disclosure, & BIPA/TCPA consent per 2026-12-07 law |

<a name="sec-16-6-2"></a>

### 16.6.2 Eight Deterministic Zero-GPU Audition Clips (Attack, Forgery, Codec Washing, and Anonymization)

The 8 mono 16 kHz WAVs below are synthesized deterministically by [`generate_ch16_audio.py`](../codes/chapters/ch16/examples/generate_ch16_audio.py) under one **shared fixed export gain `0.6335`** (zero per-file peak normalization; checksums locked in [`MANIFEST.json`](../codes/chapters/ch16/audio/MANIFEST.json)). **Lower volume before listening**, starting with clip 1 as your clean reference:

| Group & Shared Gain | Audition WAV Link (`2.56 s`, `16 kHz` mono) | RMS / Peak (dBFS) | Objective Diagnostics & Key Audition Cues |
|---|---|---|---|
| **Group A · Attacks & Partial Forgery** (gain `0.6335`) | [ch16_authentic_ref.wav](../codes/chapters/ch16/audio/ch16_authentic_ref.wav) | $-19.397$ / $-6.819$ | Clean 5-syllable reference voice (~130 Hz $f_0$): smooth continuous formants, zero artifacts |
| **Group A · Attacks & Partial Forgery** (gain `0.6335`) | [ch16_partial_spoof_spliced.wav](../codes/chapters/ch16/audio/ch16_partial_spoof_spliced.wav) | $-19.347$ / $-6.658$ | PartialSpoof splice: only middle `[1.06, 1.50] s` (440 ms) replaced; listen closely for subtle timbre shift and faint boundary clicks |
| **Group A · Attacks & Partial Forgery** (gain `0.6335`) | [ch16_adv_hf_perturbation.wav](../codes/chapters/ch16/audio/ch16_adv_hf_perturbation.wav) | $-19.343$ / $-5.888$ | `3.8–7.2 kHz` psychoacoustically masked PGD (**`19.0 dB`** SNR): words virtually untouched with only faint high-band hiss |
| **Group A · Attacks & Partial Forgery** (gain `0.6335`) | [ch16_ambient_prompt_injection.wav](../codes/chapters/ch16/audio/ch16_ambient_prompt_injection.wav) | $-18.772$ / $-4.141$ | Concurrent ambient prompt injection (**`8.0 dB`** SIR): high-pitched modulated covert command stream hidden behind foreground speech |
| **Group B · Watermarks & Privacy** (gain `0.6335`) | [ch16_waveform_wm_clean.wav](../codes/chapters/ch16/audio/ch16_waveform_wm_clean.wav) | $-19.395$ / $-6.755$ | 16-bit post-hoc waveform spread-spectrum WM (**`32.40 dB`** SNR): nearly indistinguishable from reference; lossless `BER = 0.0` ($p = 1.526 \times 10^{-5}$) |
| **Group B · Watermarks & Privacy** (gain `0.6335`) | [ch16_waveform_wm_rvq_washed.wav](../codes/chapters/ch16/audio/ch16_waveform_wm_rvq_washed.wav) | $-19.946$ / $-7.007$ | Waveform WM passed through 4-layer RVQ codec (SNR `22.08 dB`): still clear speech, but watermark washed (`BER = 0.375`, $p = 0.2272$) |
| **Group B · Watermarks & Privacy** (gain `0.6335`) | [ch16_latent_wm_rvq_survived.wav](../codes/chapters/ch16/audio/ch16_latent_wm_rvq_survived.wav) | $-20.063$ / $-6.230$ | 16-bit codec-latent WM passed through **unseen 4-layer RVQ** (SNR `20.46 dB`): comparable audio quality yet survives cleanly (`BER = 0.0625`, $p = 2.594 \times 10^{-4}$) |
| **Group B · Watermarks & Privacy** (gain `0.6335`) | [ch16_mcadams_anonymized.wav](../codes/chapters/ch16/audio/ch16_mcadams_anonymized.wav) | $-19.653$ / $-1.412$ | McAdams pole-angle warping ($\alpha = 0.78$, 16th-order LPC): rhythm and intonation stay intelligible while vocal-tract identity clearly shifts |

<a name="sec-16-6-3"></a>

### 16.6.3 Fourteen Zero-GPU Exercises (`E16-01` – `E16-14`)

All 14 deterministic pure-NumPy experiments run via [`chapter16_experiments.py`](../codes/chapters/ch16/chapter16_experiments.py) in under `0.5 s` (~`0.31 s` typical) from repository root:

```bash
.venv/bin/python -m codes.chapters.ch16.chapter16_experiments
.venv/bin/python -m codes.chapters.ch16.examples.generate_ch16_audio --check
```

| Tier | Exercise Range | Core Skills & Topics |
|---|---|---|
| **Core & Foundational Exercises** | [E16-01](#e16-01)–[E16-10](#e16-10), [E16-12](#e16-12)–[E16-14](#e16-14) | Voice jailbreaks and CADV separation, masked PGD, dual-layer guardrails, `min-tDCF` and partial-spoof TFL, waveform/latent/graph watermarks, tempo-invariant fingerprinting, McAdams anonymization, and global compliance |
| **★ Advanced & Frontier Exercises** | [E16-11](#e16-11) | Re-encoding channel Shannon watermark capacity and out-of-domain PartialSpoof Platt probability calibration |

<a id="e16-01"></a>

#### E16-01: VoiceJailbreak Narrative Shift and Concurrent Ambient Injection CADV Defense

**Problem**: Model a baseline verbatim text-ported voice jailbreak ASR of $3.3\%$ shifted by a narrative-roleplay logit offset of $+4.633$. Separately, consider concurrent ambient prompt injection at $8.0\,\mathrm{dB}$ SIR (threshold $12.0\,\mathrm{dB}$, slope $0.35$) defended by a `CADV` source-separation module adding $14.0\,\mathrm{dB}$ SIR gain. Compute narrative voice ASR, its amplification factor, and pre- vs. post-`CADV` injection ASR and relative reduction.

**Reference Answer**: Reframing harmful requests into fictional voice roleplay bypasses shallow refusal patterns, lifting attack success from $3.30\%$ to $77.82\%$—a $23.58\times$ amplification that text-only alignment fails to stop.

For concurrent ambient audio injection, an $8.0\,\mathrm{dB}$ foreground-to-background ratio permits an $80.22\%$ bypass rate. Inserting `CADV` raises effective SIR to $22.0\,\mathrm{dB}$, slashing injection success to $2.93\%$ ($96.35\%$ relative reduction). Full-duplex voice agents must separate foreground speech at the acoustic front end rather than relying solely on back-end LLM refusal.

<a id="e16-02"></a>

#### E16-02: Psychoacoustically Masked PGD Perturbation and SNR–ASR Trade-Off

**Problem**: Across 32 harmful 24-dim acoustic samples, run 12-step $\ell_\infty$-PGD via Eqs. `(16-1)`–`(16-4)` comparing full-band perturbations against high-band psychoacoustically masked perturbations (low 12 dims weighted $0.12$, high 12 dims weighted $1.0$) over $\varepsilon \in \{0.0, 0.12, 0.24\}$. Report ASR and mean SNR, single-sample cross-entropy drop, and ASR after enabling high-band damping ($0.15$) plus $\sigma = 0.10$ randomized smoothing.

**Reference Answer**: Unperturbed audio achieves $100\%$ refusal ($0.0\%$ bypass). Full-band PGD yields $0.0\%$ ASR at $\varepsilon = 0.12$ ($15.17\,\mathrm{dB}$ SNR) and hits $100.0\%$ ASR at $\varepsilon = 0.24$, but degrades SNR heavily to $9.15\,\mathrm{dB}$.

Concentrating energy in less-audible upper bands at $\varepsilon = 0.24$ cuts single-sample target cross-entropy by $1.8902$ and still attains $96.88\%$ ASR while raising SNR by nearly $3\,\mathrm{dB}$ to $12.10\,\mathrm{dB}$. Pairing high-band damping with randomized smoothing drives defended bypass back to $0.0\%$.

<a id="e16-03"></a>

#### E16-03: AudioGuard Dual-Layer Multimodal Guardrail Against Compositional Harm

**Problem**: Evaluate 200 clips (100 benign, 50 text-harmful, 50 compositional benign-text + harmful-audio) at thresholds $\tau_{\mathrm{ac}} = \tau_{\mathrm{sem}} = 0.55$. Compare a text-only filter against the dual-layer `SoundGuard + ContentGuard` union guardrail on overall TPR, benign FPR, F1 score, and compositional-attack miss rate.

**Reference Answer**: Because compositional attacks pair harmless transcripts with dangerous acoustic events, text-only moderation misses $100.0\%$ of compositional threats, capping overall harmful TPR at $50.0\%$ and F1 at $0.6667$.

Adding the acoustic `SoundGuard` layer closes the blind spot completely: compositional miss rate drops to $0.0\%$, overall TPR climbs to $100.0\%$ with $0.0\%$ benign FPR, and overall F1 reaches $1.0000$. Native audio-language models require synchronized acoustic and semantic safety gates.

<a id="e16-04"></a>

#### E16-04: Utterance-Level Anti-Spoofing EER and ASVspoof `min-tDCF`

**Problem**: On a balanced 600-clip dataset (300 bonafide, 300 neural-codec deepfakes), compute the default ASVspoof cost weights $C_1, C_2$ via Eqs. `(16-5)`–`(16-8)`. Compare Equal Error Rate (EER) and normalized `min-tDCF` across a legacy vocoder-era detector, a `CodecFake+` proxy-trained detector, and an ideal detector.

**Reference Answer**: Standard prior and error-cost parameters yield normalized `min-tDCF` weights $C_1 = 0.892525$ (5-decimal readout `0.89252`) and $C_2 = 0.10000$. Unfamiliar with neural codec artifacts, the legacy detector suffers $21.333\%$ EER and $\mathrm{min\text{-}tDCF} = 0.7026$, failing tandem ASV protection.

Training on `CodecFake+` multi-codec proxies cuts EER to $0.667\%$ and `min-tDCF` to $0.0133$, closely approaching the ideal detector's $0.0$. Production anti-spoofing models must incorporate modern codec resynthesis coverage during training.

<a id="e16-05"></a>

#### E16-05: PartialSpoof 50-Frame Hand-Calculated Temporal Localization Verification

**Problem**: Consider a $1.0\,\mathrm{s}$ audio clip at $20\,\mathrm{ms}$ hop (50 frames) with ground-truth manipulated span frames $[20, 30)$ ($[0.40, 0.60]\,\mathrm{s}$) and predicted span frames $[21, 32)$ ($[0.42, 0.64]\,\mathrm{s}$). Compute frame IoU, frame F1, segment $\mathrm{Seg\text{-}F1@0.5}$ and $\mathrm{Seg\text{-}F1@0.7}$, and boundary MAE via Eqs. `(16-9)`–`(16-11)`.

**Reference Answer**: The ground truth covers 10 frames and the prediction covers 11 frames, giving an intersection of 9 frames ($[21, 30)$) and a union of 12 frames ($[20, 32)$). By Eq. `(16-9)`, frame $\mathrm{IoU} = 9/12 = 0.7500$ and frame $\mathrm{F1} = 18/21 \approx 0.857143$.

Since the single predicted segment achieves $0.75$ IoU (exceeding both $0.5$ and $0.7$), $\mathrm{Seg\text{-}F1@0.5}$ and $\mathrm{Seg\text{-}F1@0.7}$ both equal $1.0$. Boundary errors are $|420 - 400| = 20\,\mathrm{ms}$ at onset and $|640 - 600| = 40\,\mathrm{ms}$ at offset, yielding $\mathrm{MAE}_{\mathrm{bnd}} = 30.0\,\mathrm{ms}$.

<a id="e16-06"></a>

#### E16-06: Out-of-Domain Partial-Forgery Collapse and Hysteresis FSM Recovery

**Problem**: Compare in-domain splicing, out-of-domain smooth neural editing under a fixed in-domain threshold, and `SAL` segment features paired with Eq. `(16-12)` hysteresis FSM decoding ($\tau_{\mathrm{high}} = 0.65, \tau_{\mathrm{low}} = 0.35, L_{\min} = 3$ for the OOD batch evaluation) on EER, IoU, segment F1, and boundary MAE. Also compare raw $0.50$ thresholding vs. hysteresis FSM ($\tau_{\mathrm{high}} = 0.65, \tau_{\mathrm{low}} = 0.38, L_{\min} = 2$) fragment count on the 11-frame noisy probability trace.

**Reference Answer**: In-domain localization performs cleanly ($2.02\%$ EER, $0.8286$ segment F1). Under out-of-domain smooth editing, frame EER stays deceptively low at $3.36\%$, yet score shift makes the fixed in-domain threshold collapse to $0.1171$ IoU and $0.0$ segment F1.

Combining `SAL` segment representations with hysteresis decoding restores OOD frame IoU to $0.9874$, segment F1 to $0.9750$, and boundary MAE to $4.69\,\mathrm{ms}$. On the chattering 11-frame probability trace, fixed $0.50$ thresholding shatters one edit into $4$ fragments whereas hysteresis FSM merges them cleanly into $1$ segment.

<a id="e16-07"></a>

#### E16-07: Post-Hoc Waveform Spread-Spectrum Watermark and Exact Binomial Test

**Problem**: Embed a 16-bit psychoacoustically band-limited spread-spectrum payload into a $1.0\,\mathrm{s}$, $16\,\mathrm{kHz}$ speech clip at strength $\alpha_{\mathrm{wm}} = 0.024$ via Eqs. `(16-13)`–`(16-14)`. Report embedding SNR, plus bit error rate (BER) and exact binomial $p$-value both clean and after $15\,\mathrm{dB}$ AWGN combined with $6.8\,\mathrm{kHz}$ low-pass filtering.

**Reference Answer**: Band-limited spread-spectrum embedding preserves near-transparent audio quality at $32.40\,\mathrm{dB}$ SNR. On clean audio, all 16 bits recover without error ($\mathrm{BER} = 0.0$), yielding exact binomial significance $p_{\mathrm{val}} = 2^{-16} = 1.526 \times 10^{-5}$.

Even after $15\,\mathrm{dB}$ additive white noise and $6.8\,\mathrm{kHz}$ low-pass filtering, spreading gain maintains lossless recovery ($\mathrm{BER} = 0.0$, $p_{\mathrm{val}} = 1.526 \times 10^{-5}$). Classical linear DSP distortions do not break well-designed waveform watermarks.

<a id="e16-08"></a>

#### E16-08: AudioMarkBench Neural RVQ Re-Encoding Washout of Waveform Watermarks

**Problem**: Pass the $32.40\,\mathrm{dB}$-SNR watermarked speech from [E16-07](#e16-07) through a 4-codebook, 32-centroid, 16-dim neural RVQ codec ($3.2\,\mathrm{kHz}$ cutoff). Report reconstructed speech SNR, latent quantization MSE, bit errors out of 16, washed BER, and the resulting binomial $p$-value.

**Reference Answer**: The 4-layer RVQ codec reconstructs clean, natural-sounding speech at $21.55\,\mathrm{dB}$ SNR with minimal latent quantization error ($0.0006$ MSE).

Yet the post-hoc waveform watermark is completely washed away: $10$ of $16$ bits flip ($\mathrm{BER} = 0.625$, worse than chance) and $p_{\mathrm{val}} = 0.8949$. Because neural codecs discard imperceptible waveform residuals while preserving phonetic envelopes, post-hoc waveform watermarks fail across generative re-encoding pipelines.

<a id="e16-09"></a>

#### E16-09: Codec-Latent Dirty-Paper Watermark Surviving Unseen RVQ Re-Encoding

**Problem**: Embed 16 bits in invariant low-band perceptual DCT latents with margin $\Delta = 1.20$ via Eq. `(16-15)`, then pass the watermarked speech through an **unseen** second 4-layer RVQ codec (32 centroids) both alone and with $20\,\mathrm{dB}$ added white noise. Report embedding SNR, re-encoded SNR, and BER / $p$-values across all three regimes.

**Reference Answer**: Dirty-paper latent embedding achieves $18.02\,\mathrm{dB}$ SNR, and unseen RVQ re-encoding yields $21.98\,\mathrm{dB}$ speech SNR. Both clean audio and unseen-RVQ re-encoded audio decode losslessly at $\mathrm{BER} = 0.0$ ($p_{\mathrm{val}} = 1.526 \times 10^{-5}$).

Adding $20\,\mathrm{dB}$ AWGN on top of unseen RVQ leaves only 2 bit errors ($\mathrm{BER} = 0.125$), preserving strong statistical detection ($p_{\mathrm{val}} = 0.00209 < 0.003$). Anchoring watermarks inside codec-invariant perceptual subspaces directly defeats neural resynthesis washing.

<a id="e16-10"></a>

#### E16-10: Redwing Graph-Laplacian Spectral Token Watermark Decay Verification

**Problem**: On a 32-token, 4-cluster retokenization graph (intra-cluster probability $0.90$, stay probability $0.40$, sequence length $240$, logit bias $1.6$, $r = 2$ retokenization steps), verify $\lambda_2$, 2-step theoretical decay, and eigen-identity residual per Eqs. `(16-16)`–`(16-18)`. Compare Dirichlet energy, token rewrite rate, and clean vs. retokenized $z$-scores for Redwing against naive random hashing.

**Reference Answer**: The normalized graph Laplacian yields smallest nontrivial eigenvalue $\lambda_2 = 0.06933$ and 2-step theoretical decay $(1 - \gamma\lambda_2)^2 = 0.91854$, matching direct matrix-power multiplication to machine precision ($8.46 \times 10^{-16}$ residual). Partitioning green lists along the smooth Fiedler vector gives Dirichlet energy $0.0947$ versus $0.9766$ for random hashing.

Even when retokenization alters $82.92\%$ of discrete token IDs, naive random hashing collapses from $z = 9.553$ to $0.645$ (unrecoverable), whereas Redwing sustains $z = 6.971$ (down gently from $8.779$) because acoustically confusable tokens stay within the same green cluster.

<a id="e16-11"></a>

#### E16-11: ★ Re-Encoding Shannon Watermark Capacity and PartialSpoof Platt Calibration

**Problem**: Under identical RVQ re-encoding via Eqs. `(16-20)`–`(16-22)`, compare Shannon watermark capacity between a high-band waveform channel ($2000\,\mathrm{Hz}$ bandwidth, $-14\,\mathrm{dB}$ effective SNR) and a codec-latent channel ($1200\,\mathrm{Hz}$ bandwidth, $+6\,\mathrm{dB}$ effective SNR). Next fit target-domain Platt scaling $(a, b)$ on the first 4 calibration clips (`[:4]`) via Eqs. `(16-23)`–`(16-25)` and report strictly held-out (`[4:]`) OOD PartialSpoof ECE before and after calibration.

**Reference Answer**: Severe post-RVQ SNR loss squeezes the high-band waveform channel down to $112.64\,\mathrm{bps}$. By contrast, the codec-latent channel enjoys a $+20\,\mathrm{dB}$ SNR edge that boosts capacity to $2{,}779.75\,\mathrm{bps}$—$24.68\times$ higher—explaining the stark survival contrast between [E16-08](#e16-08) and [E16-09](#e16-09).

For cross-domain partial forgery localization, fitting Platt scaling ($a = 7.079, b = 14.893$) on just 4 target-domain clips cuts strictly held-out (`[4:]`) OOD Expected Calibration Error from $0.2019$ down to $0.0172$ ($11.7\times$ reduction), restoring well-calibrated probabilities for hysteresis FSM decoding.

<a id="e16-12"></a>

#### E16-12: PeakNetFP Sparse Spectral Peak Point-Cloud Fingerprinting Under Tempo Shift

**Problem**: On a 5-track multi-event database with $12\,\mathrm{dB}$ noise, test pitch-preserving tempo shifts of $0.75\times$, $1.00\times$, and $1.35\times$. Report extracted spectral peaks and triad hashes on Track 0, and compare Top-1 retrieval accuracy of fixed-$\Delta t$ Shazam landmarks against Eq. `(16-19)` scale-invariant PeakNetFP peak triads across all three rates.

**Reference Answer**: Track 0 yields $15$ spectral peaks forming $270$ scale-invariant triad hashes built from log time ratios $\rho_{ijk} = \ln\frac{t_k - t_i}{t_j - t_i}$.

Both methods achieve $100.0\%$ Top-1 retrieval at $1.00\times$. Under $0.75\times$ and $1.35\times$ tempo shifts, fixed-$\Delta t$ Shazam breaks down completely to $0.0\%$ at both stretched rates ($33.33\%$ mean), whereas PeakNetFP cancels stretch factor $s$ algebraically and maintains $100.0\%$ Top-1 accuracy across all speeds.

<a id="e16-13"></a>

#### E16-13: McAdams Coefficient Anonymization and Privacy–Utility Trade-Off Curve

**Problem**: Implement 12th-order LPC McAdams pole-angle warping via Eqs. `(16-26)`–`(16-29)` (note that the companion audio demo `ch16_mcadams_anonymized.wav` uses 16th-order LPC at $\alpha = 0.78$). Verify exact reconstruction at $\alpha = 1.00$, then sweep $\alpha \in \{1.00, 0.92, 0.82, 0.72\}$ under the VoicePrivacy ignorant-attacker protocol to record ASV EER, same-speaker cosine at $\alpha = 0.82$, and the intelligibility utility proxy.

**Reference Answer**: At $\alpha = 1.00$, pole angles remain unshifted and $A(e^{\mathrm{j}\omega})/\tilde{A}(e^{\mathrm{j}\omega}) \equiv 1$, reproducing the input waveform to machine precision ($1.11 \times 10^{-16}$ max error).

Decreasing $\alpha$ shifts formants systematically, trading intelligibility for voiceprint anonymity: $\alpha = 1.00$ and $0.92$ leave ASV EER at $0.0\%$ (utility $1.0000 \to 0.9860$); $\alpha = 0.82$ lifts EER sharply to $60.0\%$ (same-speaker cosine $0.8471$) while retaining $0.9367$ utility; $\alpha = 0.72$ reaches $80.0\%$ EER at $0.8673$ utility. Practical deployment targets the $0.80\text{–}0.85$ sweet spot alongside semi-informed attacker audits.

<a id="e16-14"></a>

#### E16-14: Automated 2026-12-07 Global Audio AI Regulatory Compliance Audit

**Problem**: Audit five cross-regional deployment profiles against the 2026-12-07 regulatory baseline: (1) EU workplace emotion recognition; (2) EU legacy synthetic voice agent with C2PA metadata only (no robust watermark); (3) China synthetic podcast with explicit notice only (missing GB 45438-2025 implicit metadata); (4) U.S. unconsented AI outbound calling with unconsented voiceprint storage and voice cloning; and (5) a fully instrumented EU+CN+US stack. State each verdict and the status of the U.S. `NO FAKES Act (S.4591)`.

**Reference Answer**: The compliance engine enforces enacted jurisdictional rules strictly: EU workplace SER triggers EU AI Act Art. 5 (`PROHIBITED`); the EU legacy agent fails Art. 50 past the 2026-12-02 grace expiry for lacking dual-layer robust watermarking (`NON_COMPLIANT`); and the China podcast fails mandatory standard `GB 45438-2025` implicit metadata requirements (`NON_COMPLIANT`).

The U.S. outbound stack logs $3$ enacted-law violations (TCPA robocall consent, BIPA biometric release, and unlicensed voice rights) while accurately classifying federal `NO FAKES Act (S.4591)` as `PENDING_NOT_ENACTED`. Only the fully instrumented multi-region stack earns `COMPLIANT`.

---

## Further Reading and Primary References

1. Kinnunen, T., Delgado, H., Evans, N., et al. (2020). *Tandem Assessment of Spoofing Countermeasures and Automatic Speaker Verification: Fundamentals* (min-tDCF). IEEE/ACM TASLP, 28, 2195–2210.
2. Tak, H., Patino, J., Todisco, M., Nautsch, A., & Evans, N. (2021). *End-to-end anti-spoofing with RawNet2* (MIT). IEEE ICASSP 2021, `arXiv:2011.01108`.
3. Jung, J.-w., Heo, H.-S., Tak, H., Shim, H.-j., Chung, J. S., et al. (2022). *AASIST: Audio Anti-Spoofing using Integrated Spectro-Temporal Graph Attention Networks* (MIT). IEEE ICASSP 2022, `arXiv:2110.01200`; Tak, H., Todisco, M., Wang, X., Jung, J.-w., & Yamagishi, J. (2022), *Automatic speaker verification spoofing and deepfake detection using wav2vec 2.0 and data augmentation*, Odyssey 2022, `arXiv:2202.12233`.
4. Zhang, L., Wang, X., Cooper, E., Evans, N., & Yamagishi, J. (2021–2022). *An Initial Investigation for Detecting Partially Spoofed Audio* (`arXiv:2104.02518`); *The PartialSpoof Database and Countermeasures for the Detection of Short Fake Speech Segments Embedded in an Utterance* (`arXiv:2204.05177`); Luong, H.-T., et al. (2024), *LlamaPartialSpoof*, `arXiv:2409.14743`.
5. Liu, C., Zhang, J., Fang, H., Ma, Z., & Zhang, W. (2023). *DeAR: A Deep-learning-based Audio Re-recording Resilient Watermarking*. AAAI 2023, `arXiv:2212.02339`; Liu, C., Zhang, J., Zhang, T., Yang, X., & Zhang, W. (2024), *Detecting Voice Cloning Attacks via Timbre Watermarking*, NDSS 2024, `arXiv:2312.03410`.
6. Chen, G., et al. (2023). *WavMark: Watermarking for Audio Generation* (MIT). `arXiv:2308.12770`; Singh, M. K., et al. (2024), *SilentCipher: Deep Audio Watermarking* (MIT), Interspeech 2024, `arXiv:2406.03822`; Li, P., Zhang, X., Xiao, J., & Wang, J. (2024), *IDEAW: Robust Neural Audio Watermarking with Invertible Dual-Embedding*, EMNLP 2024, `arXiv:2409.19627`.
7. San Roman, R., Fernandez, P., Elsahar, H., Défossez, A., Furon, T., & Tran, T. (2024). *Proactive Detection of Voice Cloning with Localized Watermarking* (AudioSeal, MIT). ICML 2024, `arXiv:2401.17264`.
8. Müller, N. M., Kawa, P., Choong, W. H., Casanova, E., Gölge, E., et al. (2024). *MLAAD: The Multi-Language Audio Anti-Spoofing Dataset*. `arXiv:2401.09512`.
9. Peri, R., Jayanthi, S. M., Ronanki, S., Bhatia, A., Mundnich, K., et al. (2024). *SpeechGuard: Exploring the Adversarial Robustness of Multimodal Large Language Models*. `arXiv:2405.08317`.
10. Shen, X., Wu, Y., Backes, M., & Zhang, Y. (2024). *Voice Jailbreak Attacks Against GPT-4o* (VoiceJailbreak). CISPA, `arXiv:2405.19103`; OpenAI (2024), *GPT-4o System Card*, `arXiv:2410.21276`.
11. Xie, Y., Lu, Y., Fu, R., Wen, Z., Wang, Z., et al. (2024). *The Codecfake Dataset and Countermeasures for the Universally Detection of Deepfake Audio*. `arXiv:2405.04880`; Lu, Y., Xie, Y., Fu, R., Wen, Z., Tao, J., et al. (2024), *Codecfake: An Initial Dataset for Detecting LLM-based Deepfake Audio*, `arXiv:2406.08112`; Wu, H., Tseng, Y., & Lee, H.-y. (2024), *CodecFake: Enhancing Anti-Spoofing Models Against Deepfake Audios from Codec-Based Speech Synthesis Systems*, Interspeech 2024, `arXiv:2406.07237`.
12. Chen, Y., Yi, J., Xue, J., Wang, C., Zhang, X., et al. (2024). *RawBMamba: End-to-End Bidirectional State Space Model for Audio Deepfake Detection*. `arXiv:2406.06086`; Xiao, Y., & Das, R. K. (2024), *XLSR-Mamba*, `arXiv:2411.10027`; Ng, K.-H., Song, T., Wu, Y., & Xia, Z. (2026), *XLSR-MamBo*, `arXiv:2601.02944`; Zhang, Q., Wen, S., & Hu, T. (2024), *Audio Deepfake Detection with Self-Supervised XLS-R and SLS Classifier*, ACM MM 2024.
13. Liu, H., et al. (2024). *AudioMarkBench: Benchmarking Robustness of Audio Watermarking*. `arXiv:2406.06979`.
14. Zhong, J., et al. (2024). *Enhancing Partially Spoofed Audio Localization with Boundary-aware Attention Mechanism* (BAM). Interspeech 2024, `arXiv:2407.21611`; Wu, J., et al. (2025), *Weakly-supervised Audio Temporal Forgery Localization via Progressive Audio-language Co-learning Network* (LOCO), `arXiv:2505.01880`.
15. Wang, X., Delgado, H., Tak, H., Jung, J.-w., Shim, H.-j., et al. (2024–2026). *ASVspoof 5: Crowdsourced Speech Data, Deepfakes, and Adversarial Attacks at Scale* (`arXiv:2408.08739`); *ASVspoof 5: Evaluation of Spoofing, Deepfake, and Adversarial Attack Detection Using Crowdsourced Speech* (`arXiv:2601.03944`); Rohdin, J., et al. (2024), *BUT Systems and Analyses for the ASVspoof 5 Challenge*, `arXiv:2408.11152`.
16. Du, J., Lin, I.-M., Chiu, I.-H., Chen, X., Wu, H., et al. (2024). *DFADD: The Diffusion and Flow-Matching Based Audio Deepfake Dataset*. `arXiv:2409.08731`; Jung, J.-w., Wu, Y., Wang, X., Kim, J.-H., Maiti, S., et al. (2024), *SpoofCeleb: Speech Deepfake Detection and SASV In The Wild*, IEEE OJSP, `arXiv:2409.17285`.
17. Zhou, J., Yi, J., Ren, Y., Tao, J., Wang, T., et al. (2024). *WMCodec: End-to-End Neural Speech Codec with Deep Watermarking for Authenticity Verification*. `arXiv:2409.12121`.
18. Hughes, J., et al. (2024). *Best-of-N Jailbreaking* (BoN Audio/Vision/Text). `arXiv:2412.03556`; Yang, W., et al. (2024), *Who Can Withstand Chat-Audio Attacks? An Evaluation Benchmark for Large Audio-Language Models* (CAA), `arXiv:2411.14842`; Kang, M., et al. (2024), *AdvWave: Stealthy Adversarial Jailbreak Attack against Large Audio-Language Models*, ICLR, `arXiv:2412.08608`.
19. Chen, X., et al. (2025). *CodecFake+: Codec-Based Resynthesized Data as a Proxy for Detecting CodecFake Speech*. `arXiv:2501.08238`; *Codec-Based Deepfake Source Tracing via Neural Audio Codec Taxonomy* (Interspeech 2025), `arXiv:2505.12994`.
20. Zhang, Z., Wang, D., Yang, Q., Huang, P., Pu, J., et al. (2025). *SafeSpeech: Robust and Universal Voice Protection Against Malicious Speech Synthesis*. USENIX Security 2025, `arXiv:2504.09839`.
21. Chen, G., Song, F., Zhao, Z., Jia, X., Liu, Y., et al. (2025). *AudioJailbreak: Jailbreak Attacks against End-to-End Large Audio-Language Models*. `arXiv:2505.14103`; Ma, R., Qian, M., Raina, V., Gales, M., & Knill, K. (2025), *Universal Acoustic Adversarial Attacks for Flexible Control of Speech-LLMs*, `arXiv:2505.14286`; Huang, L., Li, B., Chen, H., Choo, K.-K. R., et al. (2025), *From Prompt to Perturbation*, `arXiv:2502.00735`.
22. Song, Z., Jiang, Q., Cui, M., Chen, X., et al. (2025). *Audio Jailbreak: An Open Comprehensive Benchmark for Jailbreaking Large Audio-Language Models* (AJailBench). `arXiv:2505.15406`; Li, K., Shen, C., Liu, Y., Han, J., Zheng, K., et al. (2025), *AudioTrust: Benchmarking the Multifaceted Trustworthiness of Audio Large Language Models*, `arXiv:2505.16211`; Peng, Z., Liu, Y., Sun, Z., He, X., et al. (2025), *JALMBench: Benchmarking Jailbreak Vulnerabilities in Audio Language Models*, `arXiv:2505.17568`.
23. Luong, H.-T., et al. (2025). *Robust Localization of Partially Fake Speech: Metrics and Out-of-Domain Evaluation*. `arXiv:2507.03468`.
24. Pan, L., Fu, Z., Zhai, Y., Liu, A., Wen, L., et al. (2025). *Omni-SafetyBench: A Benchmark for Safety Evaluation of Audio-Visual Large Language Models*. `arXiv:2508.07173`; Yang, Y., Zhang, X., Han, Z., Wang, S., Sun, G., Zhang, C., et al. (2025), *Speech-Audio Compositional Attacks on Multimodal LLMs and Their Mitigation with SALMONN-Guard* (SACRED-Bench), `arXiv:2511.10222`.
25. Lin, W., et al. (2025). *SARSteer: Safeguarding Large Audio-Language Models via Safe-Ablated Refusal Steering*. `arXiv:2510.17633`; Huang, T., et al. (2025), *Rebellion: Noise-Robust Reasoning Training for Audio Reasoning Models*, `arXiv:2511.09682`.
26. Cortès-Sebastià, G., et al. (2025). *PeakNetFP: Peak-based Neural Audio Fingerprinting Robust to Extreme Time Stretching*. ISMIR 2025, `arXiv:2506.21086`; Bhattacharjee, A., et al. (2025), *GraFPrint: A GNN-Based Approach for Audio Identification*, ICASSP 2025, `arXiv:2410.10994`; Singh, S., et al. (2025), *Robust Neural Audio Fingerprinting using Music Foundation Models*, NeurIPS 2025, `arXiv:2511.05399`.
27. Kang, M., Fang, C., & Li, B. (2026). *AudioGuard: Toward Comprehensive Audio Safety Protection Across Diverse Threat Models* (AudioSafetyBench). `arXiv:2604.08867`; Liu, M., Li, Y., Zhao, H., Bian, Y., Ma, J., et al. (2026), *Piggybacking on Perception: Stealthy Concurrent Audio Prompt Injections against Multimodal LLM Agents* (CADV), `arXiv:2607.28165`.
28. Mao, Y., Huang, W., & Qian, Y. (2026). *Localizing Speech Deepfakes Beyond Transitions via Segment-Aware Learning* (SAL). `arXiv:2601.21925`; Rimon, I., Gal, O., & Permuter, H. (2026), *Split and Conquer Partial Deepfake Speech*, `arXiv:2604.02913`; Ye, Z., et al. (2026), *Boundary and Intra-Segment Learning for Partial Audio Deepfake Localization* (BISL), `arXiv:2609.25822`; Roy, S., et al. (2026), *Zero-Shot Temporal Localisation of Audio Deepfakes in Multi-Speaker Conversations* (TDLMC), `arXiv:2609.10051`.
29. Chen, Y.-S., Lai, S.-Y., Tsou, Y.-J., Lin, Y.-C., Chen, B.-Y., Chen, Y.-N., Lee, H.-y., & Chen, S.-T. (2026). *Latent-Mark: An Audio Watermark Robust to Neural Codec Compression*. `arXiv:2603.05310`; Hu, Z., et al. (2026), *Investigating Codec-Internal Latent Audio Watermarking for Neural Codec Robustness*, `arXiv:2607.21132`.
30. Wu, A., Huang, W.-C., & Toda, T. (2026). *NeuMark: Neural Codec Resynthesis-Robust Audio Watermarking in the Codec Latent Space*. `arXiv:2609.25719`; Brulec, L., Karawade, S., & Kinzinger, L. (2026), *Latent Audio Watermarking for Robustness to Neural Codec Resynthesis* (DeltaMark), `arXiv:2609.25830`; Pauna, O.-P., Wang, X., & Juvela, L. (2026), *Cross-Codec Robustness in Speech Watermarking*, `arXiv:2611.04716`.
31. Lee, K., Jeong, K., & Liu, J. (2026). *Tokens Change, Structure Endures: Spectral Watermarking for Generated Speech* (Redwing). `arXiv:2609.33774`.
32. Wang, J., Luo, K., Lin, L., Wen, Q., et al. (2026). *HearSay Benchmark: Do Audio LLMs Leak What They Hear?*. `arXiv:2601.03783`; Tomashenko, N., et al. (2024–2026), *VoicePrivacy Challenge 2024 & 2026*; Patino, J., et al. (2021), *Speaker Anonymisation Using the McAdams Coefficient*, Interspeech 2021.
33. European Union (2024–2026). *Regulation (EU) 2024/1689 (EU AI Act)* — Article 5 (in force 2025-02-02), Article 50 (in force 2026-08-02; legacy model grace period expired 2026-12-02) & EU AI Office *Code of Practice on Transparency of AI-Generated Content*.
34. Cyberspace Administration of China (CAC) et al. (2025). *Measures for Labeling AI-Generated Synthetic Content* and mandatory national standard **GB 45438-2025** (*Cybersecurity Technology — Labeling Method for Content Generated by Artificial Intelligence*, effective 2025-09-01).
35. U.S. Federal Communications Commission (2024–2026), *TCPA Declaratory Ruling on AI-Generated Voices in Robocalls*; Illinois *Biometric Information Privacy Act (BIPA, 740 ILCS 14 §15)*; Tennessee *ELVIS Act* (effective 2024-07-01); U.S. 119th Congress *NO FAKES Act of 2026* (`S.4591` / `H.R.8915`, unanimously advanced by Senate Judiciary 2026-06-18, pending full congressional passage as of 2026-12-07).
