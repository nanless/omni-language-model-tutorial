# Chapter 7: General Audio Understanding, SER, Reasoning & Interpretability

🌐 [简体中文](../chapters/07_audio-understanding-reasoning.md) ｜ **English**

> **Prerequisites & Dual-Track Reading Guide**: This chapter belongs to **Gate 2b** and assumes familiarity with cosine similarity, Softmax, cross-entropy, and linear algebra from Chapter 0, plus the acoustic front-ends and cross-modal adapters of Chapter 2. Under our dual-track layout, **§7.1–§7.4** form the required engineering core; on a first pass, readers may skip `[★★ Advanced]` **§7.5** (mechanistic interpretability and AudioSAE). This chapter contains no RL policy-gradient or group-relative advantage derivations—every verifiable-reward RL reference serves purely as a black-box interface pointing to Chapter 13 §13.2 and Appendix C §23.1. All pure-NumPy, zero-GPU experiments reside in [`chapter07_experiments.py`](../codes/chapters/ch07/chapter07_experiments.py).

> **Companion Handbooks & Browser Labs**: Cross-reference [HB-02](../codes/chapters/ch00/research_en/02_asr_tts_and_omni_models.md) for audio-understanding adapter anatomy and [HB-06](../codes/chapters/ch00/research_en/06_benchmarks_errata_and_licenses.md) for benchmark errata and license terms; inspect spectral and paralinguistic cue retention under compression in [Lab 1](../assets/readme/lab/lab01_mel_rvq_codec.html?lang=en), and simulate verifiable audio reasoning rewards with group-relative RL dynamics in [Lab 5](../assets/readme/lab/lab05_grpo_diffro_alignment.html?lang=en).

> **Dual-Track Reading Map (Core First, Advanced Second)**:
>
> - 🌱 **First-Pass Core**: [§7.1](#sec-7-1) CLAP contrastive alignment, [§7.2.1–§7.2.3](#sec-7-2-1) four LALM milestones and three blind spots, [§7.3.1](#sec-7-3-1)/[§7.3.3](#sec-7-3-3) emotion physics and text-shortcut traps, [§7.4.1–§7.4.3](#sec-7-4-1) acoustic CoT inverted scaling, and [§7.6](#sec-7-6) failure boundaries and selection matrix.
> - 🔬 **Second-Pass Advanced & Lineages**: §7.4.4–§7.4.5 long-horizon multi-hop and test-time compute, §7.5 `[★★]` mechanistic interpretability and AudioSAE, collapsed reading lists in each section, and [HB-02](../codes/chapters/ch00/research_en/02_asr_tts_and_omni_models.md).

Chapters 4 and 5 examined converting speech into text and generating speech from text. Yet the real auditory world extends far beyond clean read speech: a single ten-second clip may layer an approaching siren, a speaker's restrained scoff, and intensifying rain. Collapsing such a scene through ASR into plain text erases sarcastic intonation, physical causality, and exact event ordering at the text bottleneck.

This chapter builds general audio intelligence across four progressive layers. We begin with general acoustic perception and symmetric contrastive language-audio pretraining (CLAP); next dissect Large Audio-Language Models (LALMs) for captioning, QA, and their temporal blind spots; then examine speech emotion recognition (SER), paralinguistic physics, and cross-corpus failures; and subsequently diagnose "inverted scaling" in audio chain-of-thought reasoning. Finally, the advanced track opens the black box using linear probes, causal patching, and AudioSAE to trace internal auditory circuits and hallucination pathways.

### Chapter Highlights Quick Index (Highlights → Equations / Figures / Experiments)

| Chapter Highlight | Equations | Figures | Experiments / Exercises |
|---|---|---|---|
| Symmetric CLAP InfoNCE, Temperature & Zero-Shot Retrieval ([§7.1](#sec-7-1)) | Eq. (7-1)–Eq. (7-6) | Fig. 35 | [`E07-01`](#e07-01)–[`E07-04`](#e07-04) |
| Audio Captioning/QA & Emotion Valence-Arousal Geometry ([§7.2–§7.3](#sec-7-2)) | Eq. (7-7)–Eq. (7-10) | Fig. 110, Fig. 161, Fig. 36, Fig. 37 | [`E07-05`](#e07-05)–[`E07-09`](#e07-09) |
| Acoustic Reasoning, CoT Inverted Scaling & Test-Time Compute ([§7.4](#sec-7-4)) | Eq. (7-11)–Eq. (7-12) | Fig. 38, Fig. 111 | [`E07-10`](#e07-10)–[`E07-12`](#e07-12) |
| Mechanistic Probing, Patching, AudioSAE & SARSteer ([§7.5](#sec-7-5)) | Eq. (7-13)–Eq. (7-19) | Fig. 39, Fig. 112 | [`E07-13`](#e07-13)–[`E07-16`](#e07-16) |

---

<a name="sec-7-1"></a>

## 7.1 General Acoustic Perception and CLAP Contrastive Alignment

Before LLMs took over auditory instruction following, general audio understanding rested on four foundational perception tasks with distinct temporal-granularity demands:

- **Audio Tagging**: clip-level multi-label classification asking which sounds occur anywhere in a recording, standardly evaluated via mean Average Precision (mAP) on AudioSet (527 classes, ~2M ten-second clips).
- **Sound Event Detection (SED)**: frame-level localization answering both *what* sounded and its *exact onset/offset timestamps*, standard in DCASE benchmarks.
- **Acoustic Scene Classification (ASC)**: classifying the recording environment (airport, subway, rainy park, office) from global background statistics.
- **Audio-Text Retrieval & Automated Audio Captioning (AAC)**: bidirectional cross-modal mapping between audio and natural language, anchored by AudioCaps (~51k clips, ACL `N19-1011`), Clotho (~5,000 Freesound clips with 5 human captions each, `arXiv:1910.09387`), and WavCaps (~400k LLM-filtered weakly labeled clips, `arXiv:2303.17395`).

| Pretrained Audio Encoder | Year & Source | Core Mechanism | Role in Large Audio-Language Models |
|---|---|---|---|
| **AST** | 2021, `arXiv:2104.01778` | Feeds overlapping $16\times 16$ Mel spectrogram patches into a pure Vision Transformer | First convolution-free high-performing audio backbone; powers LTU and spatial extensions |
| **PaSST** | 2021, `arXiv:2110.05069` | Randomly drops entire frequency rows or time columns during training (Patchout) | Cuts quadratic 2D self-attention cost and curbs spectral overfitting |
| **BEATs** | 2022, `arXiv:2212.09058` | Iterative self-supervised acoustic tokenizer with masked discrete label prediction | Excels at non-speech general semantics; pairs with Whisper in SALMONN's dual encoder |
| **EAT** | 2024, `arXiv:2401.03497` | Joint utterance- and frame-level objective with 80% inverse block masking | High-efficiency self-supervised backbone for general acoustics |

For readers new to Vision Transformer patching, think of **AST** as treating a spectrogram like a 2D photograph—slicing it into a grid of small squares, lining them up in sequence, and running self-attention. **PaSST**'s Patchout works like practicing listening while randomly covering several frequency bands or time frames, cutting compute while stopping the model from memorizing a single frequency band.

These encoders turn waveforms into dense vectors but remain confined to closed taxonomies. **Contrastive Language-Audio Pretraining (CLAP)** projects audio and text encoders onto a shared unit hypersphere, unifying open-vocabulary classification, cross-modal retrieval, and generative reward scoring as a single cosine dot product.

The CLAP family evolved through three major generations. Elizalde et al. introduced original **CLAP** (`arXiv:2206.04769`), validating symmetric contrastive cross-entropy with CNN14 and BERT over 128k pairs.

**LAION-CLAP** (`arXiv:2211.06687`) scaled to LAION-Audio-630K using HTSAT and RoBERTa, introducing **feature fusion** (combining a globally downsampled spectrogram with three local crops via attention) for variable-length audio and T5 keyword-to-caption augmentation. **MS-CLAP** (`arXiv:2309.05767`) scaled further to 4.6M audio-text pairs, serving as the zero-shot auditory front-end and scoring backbone for Pengi and Audio Flamingo.

<a name="sec-7-1-1"></a>

### 7.1.1 Symmetric In-Batch InfoNCE Loss and Hyperspherical Gradients

Imagine matching $B$ vinyl records with $B$ printed liner cards in a room. Symmetric contrastive learning pulls in both directions at once: holding clip $i$, pull its true caption closer while pushing all $B-1$ distractors away; then hold caption $i$ and do the exact reverse across all clips. Normalizing every vector onto the unit hypersphere ensures semantic proximity depends purely on angular cosine, never vector magnitude.

Let us settle both symmetric loss and temperature dynamics on the smallest $B=2$ batch. Set unit audio embeddings $\hat{\mathbf{a}}_1 = (1, 0)^\top$, $\hat{\mathbf{a}}_2 = (0, 1)^\top$ and unit text embeddings $\hat{\mathbf{t}}_1 = (0.8, 0.6)^\top$, $\hat{\mathbf{t}}_2 = (0.6, 0.8)^\top$.

Cosine similarities are $S_{11} = S_{22} = 0.8$ and hard negatives $S_{12} = S_{21} = 0.6$, leaving a positive-negative margin $\Delta S = 0.20$. At a moderate temperature $T_{\mathrm{temp}} = 0.35$, scaled logits are $L_{11} = 16/7 \approx 2.2857$ and $L_{12} = 12/7 \approx 1.7143$ ($\Delta S / T_{\mathrm{temp}} = 4/7 \approx 0.5714$), so row-1 Softmax gives positive probability $P_{11} = e^{16/7}/(e^{16/7}+e^{12/7}) \approx 0.6391$ and negative probability $P_{12} \approx 0.3609$. Audio-to-text cross-entropy is:

$$
-\ln\frac{e^{16/7}}{e^{16/7} + e^{12/7}} = \ln\!\left(1 + e^{-4/7}\right) \approx 0.447706\ \mathrm{nats}
\tag{7-1}
$$

By symmetry the two directional losses both equal $0.447706$ nats. Relative to uniform guessing, the single-batch estimate is $\ln 2-0.447706=0.245441$ nats.

Now hold the exact same margin $\Delta S = 0.20$ (matching mid-training `pos = 0.55` vs. `hard-neg = 0.35`) and compare **$T_{\mathrm{temp}} = 1.0$** against CLAP's classic **$T_{\mathrm{temp}} = 0.07$** by hand:

| Temperature $T_{\mathrm{temp}}$ | Logit Gap $\Delta S / T_{\mathrm{temp}}$ | Positive Prob $P_{11}$ | Hard-Neg Prob $P_{12}$ | Symmetric Loss (nats) | Hard-Neg Cosine Grad Weight $P_{12} / T_{\mathrm{temp}}$ |
|---|---|---|---|---|---|
| $T_{\mathrm{temp}} = 1.00$ (too flat) | $0.20$ | $0.5498$ | $0.4502$ | $0.5981$ | $0.450$ (weak repulsion) |
| $T_{\mathrm{temp}} = 0.35$ (moderate) | $0.5714$ | $0.6391$ | $0.3609$ | $0.4477$ | $1.031$ (moderate repulsion) |
| $T_{\mathrm{temp}} = 0.07$ (CLAP classic) | $2.857$ | $0.9457$ | $0.0543$ | $0.0558$ | $0.776$ (focuses on hard negatives; peak near $T_{\mathrm{temp}} \approx 0.15644$) |

For this pair the negative weight is $1/[T(1+\exp(0.20/T))]$, with $T=T_{\mathrm{temp}}$. Substituting $x=0.20/T$ gives $x/[0.20(1+e^x)]$. Its derivative vanishes when $1+e^x-xe^x=0$. The positive root $x\approx1.27846$ gives a peak at $T\approx0.15644$. At $T=0.07$, increasing the margin to 0.54 reduces the weight to about 0.006. Figure 35 includes four additional candidates in the denominator.

Formally, given $B$ in-batch audio embeddings $\{\mathbf{a}_i\}_{i=1}^B \subset \mathbb{R}^d$ and text embeddings $\{\mathbf{t}_j\}_{j=1}^B \subset \mathbb{R}^d$, normalize onto the unit sphere and build the $B\times B$ logit matrix $\mathbf{L}$ using temperature $T_{\mathrm{temp}} > 0$:

$$
\hat{\mathbf{a}}_i = \frac{\mathbf{a}_i}{\|\mathbf{a}_i\|_2}, \qquad
\hat{\mathbf{t}}_j = \frac{\mathbf{t}_j}{\|\mathbf{t}_j\|_2}, \qquad
S_{ij} = \hat{\mathbf{a}}_i^\top \hat{\mathbf{t}}_j, \qquad
L_{ij} = \frac{S_{ij}}{T_{\mathrm{temp}}}
\tag{7-2}
$$

Applying Softmax across each row (audio-to-text) and each column (text-to-audio) and averaging diagonal negative log-likelihoods yields the closed-form symmetric InfoNCE loss:

$$
\begin{aligned}
P^{(a\to t)}_{ij} &= \frac{\exp(L_{ij})}{\sum_{k=1}^{B}\exp(L_{ik})}, \qquad
P^{(t\to a)}_{ij} = \frac{\exp(L_{ji})}{\sum_{k=1}^{B}\exp(L_{ki})}, \\
\mathcal{L}_{\mathrm{CLAP}} &= \frac{1}{2}\left(
-\frac{1}{B}\sum_{i=1}^{B}\ln P^{(a\to t)}_{ii}
-\frac{1}{B}\sum_{i=1}^{B}\ln P^{(t\to a)}_{ii}
\right)
\end{aligned}
\tag{7-3}
$$

Writing Eq. (7-3) via log-partition functions and differentiating with respect to $L_{mn}$—using $\frac{\partial}{\partial L_{mn}}\ln\sum_k e^{L_{mk}} = P^{(a\to t)}_{mn}$ and $\frac{\partial}{\partial L_{mn}}\ln\sum_k e^{L_{kn}} = P^{(t\to a)}_{nm}$—gives a remarkably clean logit gradient:

$$
\frac{\partial \mathcal{L}_{\mathrm{CLAP}}}{\partial L_{mn}}
= \frac{1}{2B}\left(P^{(a\to t)}_{mn} + P^{(t\to a)}_{nm} - 2\delta_{mn}\right)
\tag{7-4}
$$

where $\delta_{mn}$ is the Kronecker delta. Plugging in the `E07-01` toy case ($B=2, T_{\mathrm{temp}}=0.5$, giving $P_{11}=0.5987, P_{12}=0.4013$) checks the signs: the diagonal entry $\partial\mathcal{L}/\partial L_{11} = \frac{1}{4}(0.5987 + 0.5987 - 2) = -0.2007 < 0$ pulls true pairs closer under gradient descent, while the off-diagonal entry $\partial\mathcal{L}/\partial L_{12} = \frac{1}{4}(0.4013 + 0.4013) = +0.2007 > 0$ pushes negatives apart.

Dividing by $T_{\mathrm{temp}}$ via the chain rule yields the cosine-similarity gradient $\frac{\partial \mathcal{L}_{\mathrm{CLAP}}}{\partial S_{mn}} = \frac{1}{T_{\mathrm{temp}}}\frac{\partial \mathcal{L}_{\mathrm{CLAP}}}{\partial L_{mn}} = \frac{1}{2B T_{\mathrm{temp}}}(P^{(a\to t)}_{mn} + P^{(t\to a)}_{nm} - 2\delta_{mn})$. Two negatives in the same batch compete with weight ratio $P^{(a\to t)}_{ij}/P^{(a\to t)}_{ik} = \exp((S_{ij}-S_{ik})/T_{\mathrm{temp}})$: at $T_{\mathrm{temp}}=0.07$, a hard negative ($S_{ij}=0.35$) absorbs $e^{0.30/0.07} \approx 72.7\times$ stronger repulsion than an easy negative ($S_{ik}=0.05$).

Backpropagating through sphere projection $\hat{\mathbf{u}} = \mathbf{u}/\|\mathbf{u}\|_2$ with $r = \|\mathbf{u}\|_2$, the quotient rule gives componentwise $\partial(u_p/r)/\partial u_q = \delta_{pq}/r - (u_p/r^2)(u_q/r) = (\delta_{pq} - \hat{u}_p\hat{u}_q)/r$, i.e., Jacobian $\frac{1}{\|\mathbf{u}\|_2}(\mathbf{I} - \hat{\mathbf{u}}\hat{\mathbf{u}}^\top)$. This yields exact analytic gradients for raw audio embeddings and temperature:

$$
\begin{aligned}
\mathbf{g}_{\hat{\mathbf{a}}, i} &= \frac{1}{T_{\mathrm{temp}}}\sum_{j=1}^{B}\frac{\partial \mathcal{L}_{\mathrm{CLAP}}}{\partial L_{ij}}\,\hat{\mathbf{t}}_j, \qquad
\nabla_{\mathbf{a}_i}\mathcal{L}_{\mathrm{CLAP}} = \frac{\mathbf{g}_{\hat{\mathbf{a}}, i} - (\mathbf{g}_{\hat{\mathbf{a}}, i}^\top \hat{\mathbf{a}}_i)\hat{\mathbf{a}}_i}{\|\mathbf{a}_i\|_2}, \\
\frac{\partial \mathcal{L}_{\mathrm{CLAP}}}{\partial T_{\mathrm{temp}}} &= -\frac{1}{T_{\mathrm{temp}}^2}\sum_{i=1}^{B}\sum_{j=1}^{B}\frac{\partial \mathcal{L}_{\mathrm{CLAP}}}{\partial L_{ij}}\, S_{ij}
\end{aligned}
\tag{7-5}
$$

Eq. (7-5) exposes the geometry of hyperspherical contrastive optimization: subtracting the radial projection keeps every gradient strictly tangent to the unit sphere, rotating angular alignment without wasting updates stretching norms. In `E07-02`, analytic gradients match central finite differences to $1.62\times 10^{-9}$ (audio embeddings) and $3.75\times 10^{-8}$ (temperature).

**Degenerate-limit and mutual-information checks**:

1. **Orthogonal or high-temperature limit**: When embeddings are mutually orthogonal ($S_{ij} \equiv 0$) or $T_{\mathrm{temp}} \to +\infty$, Softmax collapses to uniform $1/B$ and loss equals exact $\ln B$. In `E07-01`, an orthogonal $B=4$ batch gives $1.386294$ with exact `0.0` error against $\ln 4$.
2. **Batch size and mutual information.** For independent paired draws with negatives sampled from the marginal, InfoNCE gives $I(A;T)\ge\ln B-\mathbb{E}[\mathcal{L}_{\mathrm{CLAP}}]$ (Appendix C §23.3). A single batch gives an estimate. Increasing $B$ raises the ceiling $\ln B$, but the estimate can stay flat. With tied scores, the loss equals $\ln B$ for every batch size and the estimate remains zero.
3. **Temperature sharpness trade-off and runaway proof**: Substituting Eq. (7-4) into Eq. (7-5) gives $\frac{\partial\mathcal{L}_{\mathrm{CLAP}}}{\partial T_{\mathrm{temp}}} = \frac{1}{B T_{\mathrm{temp}}^2}\sum_{i=1}^B\bigl(S_{ii} - \frac{1}{2}\mathbb{E}_{P^{(a\to t)}_i}[S_{ij}] - \frac{1}{2}\mathbb{E}_{P^{(t\to a)}_i}[S_{ji}]\bigr)$. Whenever $S_{ii}$ beats the Softmax-expected similarity, $\partial\mathcal{L}_{\mathrm{CLAP}}/\partial T_{\mathrm{temp}} > 0$, so gradient descent relentlessly shrinks learnable $T_{\mathrm{temp}} \to 0^+$. In `E07-02`, tightening $T_{\mathrm{temp}}$ from $0.50 \to 0.07 \to 0.02$ cuts loss from $0.364548 \to 1.1\times 10^{-5} \to 0$; clamping $\ln(1/T_{\mathrm{temp}}) \le \ln 100$ prevents unstable gradient spikes on a few hard negatives.

At inference time, CLAP performs **zero-shot classification** and retrieval without fine-tuning: construct $C$ class text prototypes $\{\hat{\mathbf{t}}_c\}_{c=1}^{C}$ (e.g., `"a sound of {class}"`) and compute scaled cosine posteriors:

$$
P(c \mid \mathbf{a}) = \frac{\exp\!\left(\hat{\mathbf{a}}^\top \hat{\mathbf{t}}_c / T_{\mathrm{temp}}\right)}{\sum_{c'=1}^{C}\exp\!\left(\hat{\mathbf{a}}^\top \hat{\mathbf{t}}_{c'} / T_{\mathrm{temp}}\right)}
\tag{7-6}
$$


![Figure 35: CLAP in-batch audio-text cosine similarity matrix and mid- vs. late-training InfoNCE temperature gradient control](../figures_en/fig35_ch07_clap_infonce_matrix.png)

Read **Figure 35** in three steps—from similarity matrix to dual-stage curves to deployment:

1. **Left panel (a) — locate the four red hard-negative boxes**: The $6\times 6$ late-stage cosine matrix spans *Human Speech*, *Solo Piano*, *Rain Ambience*, *Dog Bark*, *Siren Wail*, and *Footsteps*. Deep-blue diagonals (`0.84–0.91`) mark tightly aligned positive pairs, while four red boxes isolate the most confusable hard negatives (*Rain Ambience* / *Footsteps* `0.34 / 0.33`, *Dog Bark* / *Siren Wail* `0.31 / 0.30`) that shape mid-training decision boundaries.
2. **Compare the two red curves at the same temperature in panel (b).** Blue shows symmetric InfoNCE loss on the left axis. Red shows the hard-negative gradient weight on the right. With six candidates and 120 logarithmically spaced temperatures from 0.015 to 0.50, the mid-training pair (0.55 versus 0.35) peaks near $T_{\mathrm{temp}}\approx0.118$. The late-stage pair is 0.85 versus 0.34. At 0.07 the dashed red curve approaches zero as the margin widens.
3. **Extension to zero-shot margins (`E07-03`)**: Deploying converged CLAP via Eq. (7-6) still leaves tighter margins between acoustically similar labels. In `E07-03`'s 6-class synthetic retrieval, top-1 accuracy reaches `1.0000`, yet *alarm* vs. *siren* shrinks the minimum cosine margin to `0.3608` (six-class mean `0.6341`), showing why confusable classes benefit from specific acoustic prompt templates.

<a name="sec-7-1-2"></a>

### 7.1.2 The Resolution Gap Between Audio Tagging and Sound Event Detection

Why cannot clip-level contrastive retrieval replace fine-grained sound event detection? Because CLAP and clip taggers apply **global temporal pooling** at the encoder output, compressing an entire recording into one vector and erasing temporal coordinates permanently.

Experiment `E07-04` quantifies this rupture across 6 clips of 40 frames each: a framewise predictor achieves clip tagging `AP = 1.0000`, framewise SED `F1 = 1.0000`, and `IoU = 1.0000`. Switching to global max-pooling broadcast back across frames keeps clip `AP` at `1.0000` while slashing frame `F1` to `0.3158` and crashing `IoU` to `0.1875`.

A subtler failure is **dual-side bag-of-words collapse**. Global audio pooling commutes over time ($A\to B \equiv B\to A$, previewing Eq. 7-7), and random in-batch negatives rarely contrast `"dog barks then bell rings"` against `"bell rings then dog barks"` or swapped source attributes. Both encoders therefore solve in-batch InfoNCE via unordered concept presence alone, failing compositional order and attribute-binding benchmarks such as **CompA** (see [`HB-06`](../codes/chapters/ch00/research_en/06_benchmarks_errata_and_licenses.md) `D68`) until trained with order-preserving adapters and hard compositional negatives.

> **Failure Boundary**: Applying globally pooled CLAP embeddings directly to event boundary localization—or shrinking batch size $B$ far below the target acoustic ontology—preserves high clip-level mAP while causing systematic collapse in frame-level temporal IoU and fine-grained class separation margins.

---

<a name="sec-7-2"></a>

## 7.2 Large Audio-Language Models: Audio Captioning and Audio QA (SALMONN, Qwen2-Audio, AF-Next, and MiDashengLM)

CLAP aligns audio and text into a single vector point—ideal for retrieval and scoring, yet incapable of open multi-turn dialogue, long-form captioning, or multi-hop audio question answering (AQA). Combining Chapter 2's auditory encoders and cross-modal adapters with LLM backbones created the **Large Audio-Language Model (LALM)** lineage.

![Figure 110: Typical LALM architecture pipeline and perception bottlenecks for audio captioning and AQA](../figures_en/fig110_concept_lalm_caption_aqa.png)

To read **Figure 110** concretely, trace a single **10-second, 16 kHz** clip of a siren layered over a complaining speaker through all four stages:

1. **① Multi-source waveform input**: A single mono waveform linearly mixes human speech $S$, environmental events $E$ (sirens, rain), and music $M$.
2. **② Acoustic encoders (two generations)**: Early dual-tower **SALMONN** concatenates Whisper (speech-strong) with BEATs (environmental SFX) frame-by-frame to eliminate speech-only bias; modern 2025–2026 unified single-tower encoders (**AF-Whisper**, **AuT**) cover speech, SFX, and music jointly, turning 10 seconds of audio into `[B, 500, d_a]` continuous acoustic frames at 50 Hz.
3. **③ Order-preserving downsampling projector**: Feeding 500 frames directly crowds the LLM context. Concatenating 4 adjacent frames through an MLP or convolution compresses 500 frames into **125 frames (12.5 Hz)** in strict temporal order—cutting length $4\times$ while preserving event chronology for localization and QA.
4. **④ Instruct LLM backbone**: Those 125 audio vectors slot directly into the text prompt like ordinary word embeddings—`<bos> <audio_start> [125 audio vectors] <audio_end> What was the speaker's emotion before the siren? <eos>`—and the LLM autoregressively decodes audio captions (AAC), multi-hop AQA, paralinguistics (SER), or timestamps.

<a name="sec-7-2-1"></a>

### 7.2.1 From Point to Landscape: Four Representative Architectural Milestones (Full Lineages in HB-02 & HB-06)

Early pioneers (**LTU / LTU-AS** and **Pengi**) established the end-to-end "audio encoder + lightweight projector + instruct LLM" recipe. Subsequent 2023–2026 advances did not merely scale parameters—they systematically solved four engineering bottlenecks (**missing non-speech**, **brittle task tags**, **short windows**, and **text forgetting**) across four milestone tracks:

1. **SALMONN (`arXiv:2310.13289`) — Curing speech bias and task overfitting**. Pairs Whisper and BEATs frame-by-frame through a window-level Q-Former (about $0.33\ \mathrm{s}$ per window in the paper, or $0.34\ \mathrm{s}$ for $17$ frames at $50\ \mathrm{Hz}$ in Chapter 2 §2.4.3) into a LoRA-tuned backbone. Equally influential is its diagnosis of **task overfitting**: after standard multitask SFT, models default to rote transcription on unseen instructions; brief **activation tuning** on a small set of long-story and cross-modal reasoning samples lifts LoRA suppression and restores open generalization.
2. **Qwen2-Audio & Qwen3-Omni-Captioner (`arXiv:2407.10759`, `2509.17765`) — Natural instructions and low-hallucination captioning**. Qwen2-Audio (8.2B) dropped manual task tags to unify voice chat and acoustic analysis under natural language. Open-weight **Qwen3-Omni-30B-A3B-Captioner** (Apache-2.0) specializes in low-hallucination fine-grained audio captioning, serving as a core synthetic caption teacher in Chapters 11 and 12.
3. **Audio Flamingo 3 & AF-Next (`arXiv:2507.08128`, `2604.10905`) — 30-minute long audio and temporal grounding**. Evolving from sliding-window CLAP to unified single-tower **AF-Whisper + lightweight MLP**, **AF-Next** extends continuous comprehension to **30 minutes** with timestamp-anchored **Temporal Audio CoT** (note its noncommercial weights license `L12`; see Chapter 15 for commercial auditing).
4. **Anti-forgetting & efficient 5 Hz open tracks (DeSTA2.5-Audio, MiDashengLM-7B, Fun-Audio-Chat)**. **DeSTA2.5-Audio** (`2507.02768`) lets the base LLM self-generate 5M `DeSTA-AQA5M` alignment targets to help preserve text reasoning. **MiDashengLM-7B** (`2508.03983`, Apache-2.0) downsamples audio tokens to 5 Hz and speeds up first-token generation by up to `4x` over Qwen2.5-Omni-7B. In Table 13 throughput is `3.2x` at equal batch size 8. The 20.2x figure compares batch sizes 512 and 8. Meanwhile, **Fun-Audio-Chat** (`2512.20156`, Apache-2.0) uses 5 Hz dual-resolution tokens for high-efficiency audio QA and voice chat.

Full backbone architectures for **Kimi-Audio**, **Mistral Voxtral** (40-min window), **Qwen3.5-Omni** (256K hybrid MoE), and **MiMo-Audio** reside in Chapter 6. For local recipes covering additional models (`GAMA`, `MiDashengLM-Gen/Spatial`) plus the complete 20+ model selection matrix and license ledger, consult [`HB-02`](../codes/chapters/ch00/research_en/02_asr_tts_and_omni_models.md) and [`HB-06`](../codes/chapters/ch00/research_en/06_benchmarks_errata_and_licenses.md); the milestone card below summarizes the main text:

| Milestone Track | Representative Systems (Access) | Core Front-End & Adapter | Key Engineering Bottleneck Solved |
|---|---|---|---|
| **Dual-Tower & Activation** | **SALMONN** (7B/13B, open) | Whisper + BEATs + Window Q-Former | Removes speech-only bias; activation tuning cures task overfitting |
| **Natural Instruct & Captions** | **Qwen2-Audio / Qwen3-Captioner** | Whisper-v3 / AuT + Order-Preserving Proj. | Replaces manual tags; Apache-2.0 low-hallucination general captions |
| **Long-Window Temporal CoT** | **Audio Flamingo 3 / AF-Next** (NC) | Unified AF-Whisper + Lightweight MLP | Scales continuous context to **30 min** with Temporal Audio CoT |
| **Anti-Forgetting Self-Align** | **DeSTA2.5-Audio** (8B, open) | Whisper + Q-Former connector | Base-LLM self-generated targets preserve text reasoning ability |
| **Low-Rate Permissive Open** | **MiDashengLM-7B / Fun-Audio-Chat** | 5 Hz Dasheng / Dual-Resolution backbone | Commercial-friendly Apache-2.0; sharply cuts TTFT and compute |

> **License Quick-Check**: Models marked `NC` / `L12` above carry noncommercial research-weight or split-component restrictions; verify each component against the [Chapter 1 §1.4.5 four-tier open-license card](01_problem-definition.md#sec-1-4-5) before commercial deployment.

<a name="sec-7-2-2"></a>

### 7.2.2 General Audio Understanding and Reasoning Leaderboards (2025–2026 Snapshot)

Check the checkpoint, split and decoding mode for MMAU (`arXiv:2410.19168`). The [leaderboard](https://sakshi113.github.io/mmau_homepage/) lists MiMo-Audio (7B) at 81.68% on Sound and 74.70% overall for `v05.15.25` test-mini. [Table 8 of the report](https://arxiv.org/html/2512.23808v1) gives 82.58% on Sound and 74.90% overall for MiMo-Audio-7B-Instruct. The board omits the Instruct suffix. The names alone cannot establish checkpoint identity. Keep direct decoding and `+Think` separate too.

The table below distills 7 Pareto anchors from our December 2026 snapshot. Full 20-model breakdowns, AudioBench/AIR-Bench sub-scores, and license checks reside in [`reports/snapshots/2026-12.json`](../reports/snapshots/2026-12.json) `matrix_4`, Chapter 15 §15.4–§15.5, and [`HB-06`](../codes/chapters/ch00/research_en/06_benchmarks_errata_and_licenses.md):

| Representative Model (Access) | MMAU (%) $\uparrow$ | MMAU-Pro (%) $\uparrow$ | MMAR (%) $\uparrow$ | Role & Primary Split Notes |
|---|---|---|---|---|
| **Qwen3.5-Omni-Plus** (Closed) | **82.2** (test-mini) | N/A | 80.0 | `2604.15804`; VoiceBench `93.1`, MMSU `82.8` |
| **Gemini 3.1 Pro** (Closed) | 81.1 (test-mini) | **72.2** | **83.7** | `2604.15804`; leads multi-hop & shortcut resistance |
| **Step-Audio-R1 / R1.5** (32B) | 77.7 / 77.9 | N/A | N/A | `2511.15848` / `2604.25719`; R1 Big-Bench `98.7%` |
| **Fun-Audio-Chat-30B-A3B** (Open) | **77.9** | 59.9 | N/A | `2512.20156` (Apache-2.0); MMSU `70.1` |
| **Qwen3-Omni-30B-Think** (Open) | 75.4 (Inst 77.5) | N/A (Inst 62.9) | **66.4** | `2509.17765` (Apache-2.0); VoiceBench `88.8` (closed Qwen3-Omni-Flash: MMAU `77.6`, VoiceBench `89.5`) |
| **Audio Flamingo Next** (Open NC) | 75.76 (v05.15) | 58.7 (Think) | 63.0 (Cap) | `2604.10905`; 30-min context + Temporal CoT |
| **MiDashengLM-7B / DeSTA2.5** | 66.3 / 66.0 | N/A | N/A | Efficient 7B–8B open baselines (MuChoMusic `71.35%`) |

![Figure 36: 2025–2026 LALM capabilities on MMAU vs. MMAR and Step-Audio-R1's five-task reasoning jump](../figures_en/fig36_ch07_mmau_mmar_leaderboard.png)

Read **Figure 36** across its two panels to trace the gap from surface perception to grounded multi-hop reasoning:

1. **Left panel (a), MMAU and MMAR**. Blue bars show MMAU, and ochre bars show **MMAR** (`arXiv:2505.13032`), a 1,000-question benchmark for multi-step reasoning. Audio Flamingo 3 scores `74.3%` and `60.1%`, a gap of 14.2 percentage points. Qwen2.5-Omni-7B scores `65.6%` and `56.7%`, a gap of 8.9 points. **Gemini 3.1 Pro (`83.7%`)** and **Qwen3.5-Omni-Plus (`80.0%`)** both reach at least 80% on MMAR. The two benchmarks use different questions, so these gaps are descriptive.
2. **Right panel (b) — cross-task lift from acoustic-grounded reasoning**: Under an identical S2T harness, this panel contrasts the non-reasoning baseline **Step-Audio 2** with open **Step-Audio-R1** trained via MGRD grounding distillation (mechanisms in §7.4.3). On **Big-Bench Audio**, Step-Audio-R1 surges **`+39.6 pp`** (`59.1% → 98.7%`), lifting its 5-task mean from `68.3%` to `83.6%`—passing Gemini 2.5 Pro and closing in on Gemini 3 Pro.

<a name="sec-7-2-3"></a>

### 7.2.3 Three Structural Perception Blind Spots: Temporal Blindness, Counting Collapse, and Polyphonic Hallucination

Even above 75% on MMAU, models still need separate checks for ordering, counting and polyphonic perception. **TEMPO** (`arXiv:2608.29999`) trains a grounding model with atomic timestamp tokens and wall-clock encodings and provides a 10,000-example evaluation set. **TAG-Bench** (`arXiv:2609.01542`) asks for every interval matching the query. **TEROS** examines event-reference reasoning with silence controls.

1. **Temporal Ordering Blindness**. Consider one clip with event $A$ (high-frequency alarm) followed by event $B$ (low-mid chime), and a reversed clip $B \to A$. Any front-end applying global temporal average pooling ("acoustic bag of frames") produces identical representations by commutativity of addition:

    $$
    \bar{\mathbf{x}}_{A\to B} = \frac{1}{T}\sum_{\ell=1}^{T}\mathbf{x}_{A\to B}[\ell]
    = \frac{1}{T}\sum_{\ell=1}^{T}\mathbf{x}_{B\to A}[\ell] = \bar{\mathbf{x}}_{B\to A}
    \tag{7-7}
    $$

    In `E07-05`, splitting `ch07_temporal_order_ab_vs_ba.wav` at 1.2 s into $A\to B$ and $B\to A$ yields a globally pooled cosine similarity of **`1.000000`** (total order blindness), whereas preserving frame order yields cosine similarity `0.0001` and cleanly flips the low-vs-high centroid time delta (`+0.4112 s` vs. `-0.6488 s`).

2. **Rapid Transient Counting Collapse**. When 5 knocks, gunshots, or alarm pulses ($35\ \mathrm{ms}$ wide) strike every $110\ \mathrm{ms}$, pooling a $100\ \mathrm{Hz}$ spectrogram to lower token rates fills in the silent valleys and triggers severe undercounting, as quantified in Figure 161:

    ![Figure 161: Multi-rate temporal pooling pulse merging (100/50/12.5/3 Hz) and 2D polyphonic event-counting accuracy collapse heatmap](../figures_en/fig161_ch07_event_counting_polyphonic_blindspot.png)

    In Figure 161(a), the 100 Hz and 50 Hz envelopes each resolve five peaks. Averaging blocks of 8 or 33 frames leaves two peaks or one. Panel (b) addresses polyphonic counting. With one source ($K=1$), accuracy drops from 100.0% to 60.0% as the event count rises from $N=2$ to $N=8$. With $K=4$ sources, those two cells show 17.22% and 27.78%.

    Two frames per inter-onset interval $\Delta t=110\ \mathrm{ms}$ give a rule of thumb of $2/\Delta t\approx18.2\ \mathrm{Hz}$. A finite Gaussian pulse train contains many frequencies. Window alignment, averaging width, and the peak threshold all affect the count. Under the settings of `E07-06`, the counts at 100, 50, 12.5, and approximately 3 Hz are 5, 5, 2, and 1.

3. **Polyphonic Superposition and Hallucination**. Unlike visual scenes where foreground objects occlude background pixels, sound waves **superpose linearly** on the microphone diaphragm: $x(t) = \sum_m s_m(t)$. When speech overlaps an alarm or rain overlaps wind chimes, coarse adapters and strong text priors either drop the background source or hallucinate thunder and car horns out of broadband rain noise.

Lower the volume before playback. The three clips share an export gain of 0.55 without per-file peak scaling of the mixes. Identify overlapping events in each scene, then compare the two event orders in the third clip. These synthetic scenes cannot establish real-world sound levels.

| Listening Clip (2.400 s, 16 kHz) | RMS / Peak Level (dBFS) | Listening Timestamps & Focus Cues | Physical Mechanism & Takeaway |
|---|---|---|---|
| [ch07_scene_alarm_plus_voice.wav](../codes/chapters/ch07/audio/ch07_scene_alarm_plus_voice.wav) | $-20.84$ / $-6.33$ | 5 sharp dual-tone alarms at `0.20 / 0.62 / 1.04 / 1.46 / 1.88 s` over `0.25–2.20 s` speech | Linear superposition without occlusion; low-rate front-ends miss high-frequency pulses |
| [ch07_scene_rain_plus_chime.wav](../codes/chapters/ch07/audio/ch07_scene_rain_plus_chime.wav) | $-23.32$ / $-9.51$ | 4 ascending wind chimes at `0.22 / 0.78 / 1.34 / 1.86 s` inside steady broadband rain | Broadband noise floor invites language priors to hallucinate non-existent thunder |
| [ch07_temporal_order_ab_vs_ba.wav](../codes/chapters/ch07/audio/ch07_temporal_order_ab_vs_ba.wav) | $-19.11$ / $-7.06$ | Half 1: `0.14 s` alarm → `0.60 s` chime; Half 2: `1.34 s` chime → `1.94 s` alarm | Exact opposite event orders, yet global mean-pooled cosine equals `1.0` |

> **Failure Boundary**: Whenever an LALM uses pooling or windowed adapters wider than inter-event gaps, even fluent clip-level captioning cannot prevent systematic errors on rapid repetition counting ($f_r < 2 / \Delta t_{\mathrm{event}}$) and sub-second temporal ordering.

---

<a name="sec-7-3"></a>

## 7.3 Speech Emotion Recognition and Paralinguistics (Emotion2Vec, Emotion-LLaMA, Omni-Emotion)

The same words "Great job" signal praise with a bright rising contour and sarcasm when spoken low and drawn out; "I'm fine" delivered with vocal tremor and long pauses betrays suppressed anxiety. Everything conveyed beyond literal words belongs to **paralinguistics**: emotion, pragmatic attitude (sarcasm, hesitation, confidence), non-verbal vocalizations (laughter, sighs, sobs, coughs), and prosodic dynamics (rate, stress, pitch contour, loudness).

<a name="sec-7-3-1"></a>

### 7.3.1 Categorical vs. Dimensional Taxonomies and Core Acoustic Correlates

Psychology and speech engineering rely on two complementary annotation frameworks:

- **Categorical Taxonomy**: assigns utterances to mutually exclusive classes such as Ekman's six basic emotions or IEMOCAP's standard four-class split (neutral, happy, angry, sad). Intuitive to label and score, yet unable to capture blended states or intensity gradients.
- **Dimensional VAD Space** (affective Valence–Arousal–Dominance, distinct from Voice Activity Detection in Chapters 1–6 and 11): maps utterances into continuous **Valence** (negative to positive), **Arousal** (calm to excited), and **Dominance** (submissive to controlling). A 2D Valence–Arousal plane (Figure 37c) cannot separate **Anger** ($V<0, A>0, D>0$: loud, tense phonation, wide $f_0$ range) from **Fear** ($V<0, A>0, D<0$: elevated $f_0$ with breathy tremor and lower intensity), requiring Dominance. Acoustically, arousal tracks $\bar{f}_0$, energy, and rate, dominance tracks intensity and tension, while valence relies heavily on linguistic context or facial cues.

Physically, subglottal air pressure, vocal-fold tension, and vocal-tract stiffness manifest in five measurable prosodic correlates:

1. **Fundamental Frequency & Jitter ($f_0$ Mean/Std/Range & Jitter)**: higher vocal-fold tension raises mean $\bar{f}_0$ and widens dynamic range $\sigma_{f_0}$; trembling or hesitant phonation elevates frame-to-frame relative pitch perturbation (Jitter):

    $$
    \mathrm{Jitter}_{\mathrm{rel}} = \frac{1}{|\mathcal{V}_{\mathrm{pair}}|\,\bar{f}_0}\sum_{\ell \in \mathcal{V}_{\mathrm{pair}}} \left|f_0[\ell+1] - f_0[\ell]\right|
    \tag{7-8}
    $$

    Unlike clinical cycle-to-cycle glottal jitter, Eq. (7-8) uses $10\ \mathrm{ms}$ frame steps, so rapid intentional intonation sweeps also raise $|f_0[\ell+1]-f_0[\ell]|$—explaining why `excited_fast` reads `0.0246` versus `hesitant_pause` (`0.0116`) and `calm_slow` (`0.0017`) in `E07-07`.

2. **Loudness Envelope & Shimmer**: high-arousal states produce higher RMS sound pressure and energy variance; adjacent voiced-frame amplitude perturbation $\mathrm{Shimmer}_{\mathrm{rel}} = \frac{1}{|\mathcal{V}_{\mathrm{pair}}|\,\bar{A}}\sum_{\ell \in \mathcal{V}_{\mathrm{pair}}}|A[\ell+1] - A[\ell]|$ tracks glottal closure stability.
3. **Pause Ratio**: fraction of frames falling more than $18\ \mathrm{dB}$ below peak energy, $r_{\mathrm{pause}} = 1 - \frac{1}{T}\sum_{\ell=1}^{T}\mathbb{I}[E_{\mathrm{dB}}[\ell] \ge E_{\max} - 18]$, highly diagnostic of hesitation, fatigue, and cognitive load.
4. **Speaking Rate**: syllable-nucleus local maxima per second ($\mathrm{Hz}$) extracted from the smoothed short-time RMS envelope.
5. **Spectral Centroid**: power-weighted center frequency measuring timbral brightness—tense high-arousal phonation boosts upper harmonics and shifts centroid upward:

$$
f_{\mathrm{cent}}[\ell] = \frac{\sum_{k=0}^{N_{\mathrm{fft}}/2} f_k\, |X[k, \ell]|^2}{\sum_{k=0}^{N_{\mathrm{fft}}/2} |X[k, \ell]|^2 + \epsilon}
\tag{7-9}
$$

   As a quick check, a pure tone at $f^*$ yields $f_{\mathrm{cent}} = f^*$ and flat $16\ \mathrm{kHz}$ white noise on $[0, f_s/2]$ yields $f_s/4 = 4000\ \mathrm{Hz}$; two tones at `500 Hz` and `1500 Hz` with `3:1` power give `(3×500+1×1500)/4 = 750 Hz`, while flipping to `1:3` shifts the centroid to `1250 Hz`.

> **Minimal Operational Metric Box (SER Evaluation; full rules in Chapter 15)**: Emotion corpora are heavily imbalanced (neutral often exceeds 50%). Letting $N_c$ and $\mathrm{TP}_c$ denote class-$c$ support and true positives, **Weighted Accuracy (WA)** equals micro-average accuracy $\frac{\sum_c \mathrm{TP}_c}{\sum_c N_c}$, which majority classes inflate; **Unweighted Accuracy (UA)** equals macro-average recall $\frac{1}{C}\sum_{c=1}^{C}\frac{\mathrm{TP}_c}{N_c}$; **Macro-F1** averages per-class F1. Cross-corpus SER evaluations must report UA and Macro-F1, never WA alone.
>
> For continuous VAD regression, the standard metric is the **Concordance Correlation Coefficient (CCC)**: $\mathrm{CCC} = \frac{2\rho\sigma_y\sigma_{\hat{y}}}{\sigma_y^2+\sigma_{\hat{y}}^2+(\mu_y-\mu_{\hat{y}})^2}$. Unlike raw Pearson $\rho$, which overlooks scale distortion and offset bias, CCC explicitly penalizes both mean shift $(\mu_y-\mu_{\hat{y}})^2$ and variance mismatch in its denominator.

The three listening clips below share identical four-vowel phonetic content and unified export gain `0.55`, varying only prosodic physics (measured directly from these waveforms in `E07-07`). Listen blind first, then verify against the exact timestamps:

| Listening Clip (2.400 s, 16 kHz) | RMS / Peak (dBFS) | $\bar{f}_0$ / Centroid (Hz) | Rate / Pause Ratio | Listening Timestamps & Paralinguistic Cue |
|---|---|---|---|---|
| [ch07_ser_excited_fast.wav](../codes/chapters/ch07/audio/ch07_ser_excited_fast.wav) | $-16.97$ / $-5.81$ | $251.3$ / $1523.6$ | $4.58\ \mathrm{Hz}$ / $0.000$ | 12 rapid syllables every `0.19 s` (`0.16–2.25 s`, zero pause); high, bright urgency |
| [ch07_ser_calm_slow.wav](../codes/chapters/ch07/audio/ch07_ser_calm_slow.wav) | $-21.82$ / $-8.66$ | $130.0$ / $674.7$ | $2.08\ \mathrm{Hz}$ / $0.211$ | 5 syllables at `0.28 / 0.74 / 1.20 / 1.66 / 2.12 s`; low, steady warmth with breath gaps |
| [ch07_ser_hesitant_pause.wav](../codes/chapters/ch07/audio/ch07_ser_hesitant_pause.wav) | $-24.51$ / $-8.98$ | $167.2$ / $924.6$ | $1.67\ \mathrm{Hz}$ / $0.557$ | Only 4 short bursts at `0.22 / 0.95 / 1.68 / 2.18 s`, separated by `0.5 s` silences, tremor, and rising tail |

<a name="sec-7-3-2"></a>

### 7.3.2 Flagship Emotion and Paralinguistic Systems

Speech emotion understanding has shifted decisively from handcrafted OpenSMILE features plus shallow heads to self-supervised emotional backbones and multimodal reasoning LLMs:

1. **emotion2vec & emotion2vec+ (`arXiv:2312.15185`) — Universal self-supervised emotion representation**. Its online teacher–student distillation works intuitively: the teacher sees full unmasked speech, while the student sees randomly masked speech and must reconstruct both the teacher's **utterance-level emotional summary** and **frame-level local features**. Unlike phoneme-focused HuBERT or WavLM, emotion2vec emphasizes utterance-wide paralinguistic dynamics; scaled to 40k+ hours, **emotion2vec+** serves as the standard open backbone for SER, sarcasm, and laughter detection.
2. **SECap (`arXiv:2312.10381`) — Lexical-disentangled speech emotion captioning**. To prevent the LLM from peeking at literal words, SECap inserts a **Q-Former Bridge-Net** between HuBERT and LLaMA with an upper-bound mutual-information constraint against text: information predictive of lexical words is stripped out of the bridge vectors, leaving pure acoustic affect for open-ended natural-language emotion captioning.
3. **Emotion-LLaMA & Emotion-LLaMA v2 (`arXiv:2406.11161`, `arXiv:2601.16449`) — Multimodal emotional reasoning**. The first model combines HuBERT audio features with visual features from MAE, VideoMAE and EVA. The second uses Whisper for audio and two EVA branches for global and temporal frames. Instruction tuning teaches it to classify emotions and explain its predictions in free form.
4. **Omni-Emotion (`arXiv:2501.09502`) — Combining audio and facial cues**. The model initializes its audio encoder from Whisper-large-v3 and adds FaceXFormer alongside the general visual encoder to extract facial features at multiple scales. It uses sound and images to recognize and explain emotions.

<details>
<summary>📚 Further Reading: General Omni Models with Native Emotion and Paralinguistic Tags</summary>

General omni models—including Qwen2-Audio (`arXiv:2407.10759`), SenseVoice (`arXiv:2407.04051`), OSUM (`arXiv:2501.13306`), and Step-Audio (`arXiv:2502.11946`)—likewise incorporate emotion, gender, age, laughter, and crying tags natively (their primary backbones and ASR details reside in Chapters 6 and 4).

See [HB-02](../codes/chapters/ch00/research_en/02_asr_tts_and_omni_models.md) for the full omni backbone deployment matrix.
</details>

<a name="sec-7-3-3"></a>

### 7.3.3 Two Core Engineering Traps: Cross-Corpus Domain Shift and Text-Shortcut Dominance

High offline SER scores routinely shrink dramatically in production due to two quantitatively verifiable structural failures.

**Trap 1: Cross-Corpus Domain Shift**. Major emotion datasets differ sharply in recording protocol: **IEMOCAP** features studio close-talk acted improvisations at high SNR; **MELD** draws from the sitcom *Friends* with laugh tracks and theatrical delivery; **MSP-Podcast** samples natural podcasts with subtle affect and diverse microphones. Systematic evaluations in **EmoBox** show that strong in-domain classifiers routinely lose 15–30 UA points when transferred across corpora.

A primary driver is **baseline shift and channel scaling**: speakers and corpora differ in resting pitch and microphone gain, breaking absolute thresholds immediately. Consider a 3-line check: a deep male voice rests at `100 ± 20 Hz` and rises to **`140 Hz`** when angry, while a bright female voice rests calmly at `200 ± 20 Hz` (`200 Hz` when calm). A fixed `150 Hz` cutoff misclassifies both; per-speaker **z-normalization** ($z = (x - \mu)/\sigma$) maps the angry male to **`+2.0σ`** and the calm female to **`0.0σ`**, snapping the boundary back into alignment.

Experiment `E07-08` reproduces this in an imbalanced 4D prosody space: in-domain performance hits `WA = 0.9152` / `UA = 0.8875`; naive transfer under target shift and scaling crashes to `WA = 0.6970` / `UA = 0.7042`; simply applying **corpus- or speaker-level z-normalization** without retraining recovers `UA = 0.8819` (`WA = 0.9152`).

**Trap 2: Text-Shortcut Dominance and Sarcasm Blindness**. Pretrained LLMs carry overwhelming lexical priors. When literal text ("What a brilliant job.") clashes with acoustic tone (angry scoff), model combined logits as a convex blend of acoustic evidence $\mathbf{z}_{\mathrm{aud}}$ and text prior $\mathbf{z}_{\mathrm{txt}}$: $\mathbf{z}(\alpha) = (1 - \alpha)\mathbf{z}_{\mathrm{aud}} + \alpha\mathbf{z}_{\mathrm{txt}}$.

Let the acoustic margin for true class $c_a$ and text-shortcut margin for lexical class $c_t$ be $\Delta_a = z_{\mathrm{aud}, c_a} - z_{\mathrm{aud}, c_t} > 0$ and $\Delta_t = z_{\mathrm{txt}, c_t} - z_{\mathrm{txt}, c_a} > 0$. Setting $z_{c_a}(\alpha) = z_{c_t}(\alpha)$ yields the **exact critical weight** where text hijacks acoustic reality:

$$
(1 - \alpha^*)\,\Delta_a = \alpha^*\,\Delta_t
\quad\Longrightarrow\quad
\alpha^* = \frac{\Delta_a}{\Delta_a + \Delta_t}
\tag{7-10}
$$

In `E07-09`, angry acoustic margin $\Delta_a = 2.4 - (-0.8) = 3.2$ against flattering lexical margin $\Delta_t = 3.0 - (-1.0) = 4.0$ yields exact flip threshold $\alpha^* = 3.2 / 7.2 = 4/9 \approx 0.4444$. At $\alpha=0.35$, the model catches angry sarcasm; by $\alpha=0.50$, literal text hijacks prediction to "happy." Remedies include SECap's MI disentanglement, contrastive same-text/opposite-emotion pairs, and prompting models to describe raw prosody before judging sentiment.

**Paper-and-Pencil Check (Sarcastic `"Great, it crashed again"`)**: Suppose the positive token `"Great"` yields lexical score $s_{\mathrm{txt}} = +3.0$, while flat/falling $f_0$ plus a heavy sigh yields acoustic score $s_{\mathrm{ac}} = -4.0$.

| Fusion Head | Weights $(w_{\mathrm{txt}}, w_{\mathrm{ac}})$ | Weighted Logit | Predicted Label |
|---|---|---|---|
| Text-biased head | $(0.85,\ 0.15)$ | $0.85(3.0)+0.15(-4.0)=\mathbf{+1.95}$ | False "Happy" |
| Modality-dropout balanced | $(0.45,\ 0.55)$ | $0.45(3.0)+0.55(-4.0)=\mathbf{-0.85}$ | Correct "Frustrated/Sarcastic" |

![Figure 37: Neutral collapse under transcript-only SER, diagonal recall recovery with acoustic prosody, and continuous valence–arousal emotion space (mechanistic simulation)](../figures_en/fig37_ch07_ser_prosody_confusion.png)

Read **Figure 37** (an illustrative mechanistic confusion-matrix and Gaussian-cluster simulation rather than a single-corpus leaderboard) left to right to compare stripping sound away versus retaining prosody:

1. **Left panel (a) — transcript-only "neutral black hole" (mechanistic simulation)**: Focus on the red dashed box on the left column. In this simulated bottleneck, judging emotion from ASR transcripts alone flattens **`41%`** of Happy, **`36%`** of Angry, and **`44%`** of Sad utterances into Neutral—erasing nearly half of true affect and sarcasm.
2. **Center panel (b) — diagonal recovery with acoustic prosody (mechanistic simulation)**: Adding $f_0$, energy, and speaking rate lifts simulated row-normalized recall across Neutral, Happy, Angry, and Sad cleanly to **`84%–87%`**, shrinking off-diagonal confusions into single digits.
3. **Right panel (c) — continuous 2D Valence–Arousal space**: Projecting the four clusters onto the continuous affective plane shows why both modalities matter. Vertical **Arousal** aligns directly with pure acoustic physics—high-arousal Angry and Happy sit up top (higher $f_0$, stronger energy, faster pace) while low-arousal Sad sits below (flat pitch, longer pauses)—whereas horizontal **Valence** splits negative (left: Angry/Sad) from positive (right: Happy), requiring linguistic context alongside prosody. Cross-corpus z-norm recovery and Eq. (7-10)'s sarcasm flip at $\alpha^* = 4/9$ are verified numerically in `E07-08` and `E07-09`.

> **Failure Boundary**: In cross-corpus or open-mic deployment, omitting speaker-level prosodic z-normalization and same-text/opposite-affect contrastive training triggers over 15-point UA drops on unseen speakers and high-confidence misclassifications of sarcasm as literal sentiment.

---

<a name="sec-7-4"></a>

## 7.4 Audio & Multimodal Reasoning, CoT Inverted Scaling, and Test-Time Compute Scaling

Test-time compute scaling with long chain-of-thought traces (`<think>...</think>`) transformed math and coding LLMs. Porting the same recipe to audio uncovered a counterintuitive phenomenon rarely seen in text: letting audio models think longer often **lowered** accuracy instead of raising it. This section examines why acoustic reasoning is fundamentally harder than text reasoning, why long CoT triggers **inverted scaling**, and how flagship systems restore acoustic grounding.

> **Cross-Chapter Scope Note**: This section focuses strictly on acoustic reasoning mechanisms, data construction, inverted-scaling dynamics, and conceptual modality-grounded filtering. All RL policy-gradient objectives (GRPO, RLVR, GSPO), group-relative advantage $\hat{A}_j$ derivations, and reward-hacking defenses act here solely as a **black-box verifiable-answer optimization interface** defined in full in Chapter 13 §13.2 and Appendix C §23.1.

> **Zero-Equation RL Interface Micro-Bridge for Acoustic Reasoning**: Systems such as `R1-AQA`, `Audio-R1`, `Step-Audio-R1`, and `Omni-R1` invoke three RL interfaces before Chapters 12–13; on a first pass, treat them as three black-box tools:
>
> - **`RLVR` (Reinforcement Learning with Verifiable Rewards)**: Instead of training a fragile neural reward judge, check whether the final answer or timestamp IoU matches ground truth (`1` or `0`) as an incorruptible ruler.
> - **`GRPO` (Group Relative Policy Optimization)**: Sample $G$ reasoning chains for the same audio clip, score each with `RLVR`, and reinforce chains above the group average with zero Critic network needed; see the 3-minute math primer in [Chapter 13 §13.1](13_audio-reinforcement-learning.md#sec-13-1) and full derivation in [Chapter 13 §13.2.1](13_audio-reinforcement-learning.md#sec-13-2-1).
> - **`MGRD` (Multi-Granularity Acoustic-Grounded Rejection Distillation)**: Discard reasoning chains whose intermediate acoustic observations contradict frame-level audio evidence—even when they guess the multiple-choice letter right—before distilling; see [Chapter 13 §13.3.2](13_audio-reinforcement-learning.md#sec-13-3-2).

<a name="sec-7-4-1"></a>

### 7.4.1 Why Acoustic Reasoning Is Harder Than Text Reasoning, and Early 2025 Exploration

Text reasoning operates on discrete, unambiguous symbols. Acoustic reasoning must anchor symbolic logic onto continuous, overlapped, noisy physical sound fields across five unique hurdles:

1. **Continuous sub-second ordering**: judging whether a siren peaked before or after the second glass shatter demands precise cross-second timestamps.
2. **Overlapped transient counting**: as `E07-06` proved, coarse temporal downsampling silently merges rapid pulses.
3. **Polyphonic cocktail-party separation**: instruments, voices, and ambience superpose linearly without visual pixel boundaries.
4. **Physical and causal acoustics**: inferring wood vs. metal from impact decay, cathedral vs. closet from reverberation time, vehicle approach vs. recession from Doppler shift, and physical causality from screeching brakes to impact.
5. **Paralinguistic and music-theory reasoning**: detecting sarcasm, hesitation, chord progressions, modulations, and meter—all absent from plain transcripts.

Early audio chain-of-thought and verifiable-reward explorations mapped out this terrain:

<details>
<summary>📚 Further Reading: Early 2025 Audio-CoT, Reasoner, and Omni-R1 Lineages</summary>

- **Audio-CoT (`arXiv:2501.07246`)** compared several chain-of-thought prompts. For both information extraction and reasoning, accuracy improved on easy and medium questions. On hard questions, accuracy failed to improve and sometimes declined.
- **Audio-Reasoner (`arXiv:2503.02318`)** used secondary labeling, QA generation and structured reasoning to construct **CoTA**, a corpus of 1.2 million examples for supervised fine-tuning of `Qwen2-Audio-Instruct`. The model follows four steps (plan → caption → reason → summarize) and outperformed its base model on MMAU-mini and AIR-Bench.
- **R1-AQA (`arXiv:2503.11197`)**: connected a verifiable-answer RL black-box interface (Chapter 13 §13.2) to `Qwen2-Audio-7B-Instruct` using only ~38k QA pairs, jumping to **`64.5%`** on MMAU `test-mini` above SFT—yet carefully noting that **longer free-form reasoning traces did not reliably beat concise direct answers**.
- **Ke-Omni-R & Audio-Thinker (`arXiv:2508.08039`)**: Ke-Omni-R capped internal thinking on Qwen2.5-Omni-7B around ~50 words to curb drift; Audio-Thinker introduced adaptive gating to skip thinking on trivial perception while engaging deep reasoning on multi-hop questions.
- **Disambiguating three `Omni-R1` papers**: `arXiv:2505.09439` revealed that pure text-only verifiable RL transfers substantial gains to audio LMs, exposing heavy text-shortcut reliance; `arXiv:2505.20256` pairs global-coarse and local-fine dual systems for audio-visual reasoning; `arXiv:2601.09536` explores unified multimodal generative reasoning.
- **Audio Flamingo Sound-CoT (`arXiv:2508.11818`)**: built an automated sound-reasoning pipeline yielding 1.24M `AF-CoT-Train` samples and `AF-Reasoning-Eval` anchored to acoustic evidence.

See [HB-02](../codes/chapters/ch00/research_en/02_asr_tts_and_omni_models.md) for the broader audio-reasoning model lineage.
</details>

<a name="sec-7-4-2"></a>

### 7.4.2 Inverted Scaling and Surrogate Textual Thinking (STT / TSR)

Why did early models like R1-AQA grow less accurate as thoughts grew longer? **Step-Audio-R1** (`arXiv:2511.15848`) named this pathology **Inverted Scaling**, calling the failure mode **Surrogate Textual Thinking (STT)** and its remedy **Acoustic-Driven Thinking (ATT)**.

> **Acronym Disambiguation**: Here, the original paper's **STT** stands for *Surrogate Textual Thinking*, not Speech-to-Text ASR. To avoid confusing beginners, Figure 38 labels the same long-chain drift pathology **TSR** (*Text-Surrogate Reasoning*) while Figure 111 preserves the paper's **STT** notation; both refer to the exact same failure mechanism.

Start with the exact sarcastic clip shown in Figure 111: a speaker saying **`"Great, overtime again!"`** in a low, drawling tone with a heavy sigh (acoustic prosody flatly contradicts the positive word *"Great"*). Picture the audio prefix as $T_a$ slightly blurry spectrogram evidence cards on a desk; every generated `<think>` token adds a crisp, high-affinity handwritten text note card:

See **Figure 111** below for the full side-by-side trace: verbose Surrogate Textual Thinking lets audio attention collapse into single digits until the model talks itself into picking "Happy," whereas modality-grounded short CoT preserves an acoustic attention floor and catches the sarcastic sigh.

As the stack of self-generated notes grows taller, an unanchored model attends ever less to the original audio cards until it stops listening altogether and rationalizes inside its own fabricated text script.

A 16-second input at 12.5 Hz yields $T_a=200$ audio keys. In this teaching model all audio logits are zero, and all $s$ text logits equal $\Delta_{\mathrm{mod}}+\lambda_{\mathrm{echo}}s$, with $\Delta_{\mathrm{mod}}=1.6$ and $\lambda_{\mathrm{echo}}=0.004$.

In real Transformer decoders, $\Delta_{\mathrm{mod}}$ captures the cross-modal representation and norm gap plus RoPE recency attenuation pushing the audio prefix farther away, while $\lambda_{\mathrm{echo}}$ models autoregressive self-echo among generated text tokens in the same lexical cone. As a counterfactual at $s = 500$, setting $\lambda_{\mathrm{echo}} = 0$ leaves pure $O(1/s)$ dilution at $200 / (200 + 500 e^{1.6}) \approx 7.5\%$, whereas $\lambda_{\mathrm{echo}} = 0.004$ triggers exponential collapse to `1.08%`.

- At $s = 1$ (start of thinking): text mass is $1 \times e^{1.604} \approx 4.97$, keeping audio attention at $200 / (200 + 4.97) \approx 97.6\%$.
- At $s = 60$: text mass climbs to $60 \times e^{1.84} \approx 377.8$, cutting single-step audio attention to $200 / (200 + 377.8) \approx 34.6\%$.
- At $s = 500$ (tail of long CoT): text mass climbs to $500 \times e^{3.6} \approx 18{,}299$, collapsing audio attention to just **$1.08\%$**.

In general form, denote per-step decoder attention on the $T_a$ audio keys by $A_{\mathrm{aud}}(s)$ and mean acoustic grounding across a length-$L_{\mathrm{cot}}$ trace by $\bar{A}_{\mathrm{aud}}(L_{\mathrm{cot}})$:

$$
A_{\mathrm{aud}}(s) = \frac{T_a}{T_a + s\,\exp\!\left(\Delta_{\mathrm{mod}} + \lambda_{\mathrm{echo}} s\right)}, \qquad
\bar{A}_{\mathrm{aud}}(L_{\mathrm{cot}}) = \frac{1}{L_{\mathrm{cot}}}\sum_{s=1}^{L_{\mathrm{cot}}} A_{\mathrm{aud}}(s)
\tag{7-11}
$$

For unequal scores within a group $G$, set $m_G=\ln(\sum_{j\in G}e^{z_j})-\ln |G|$. Its total softmax weight before normalization is $|G|e^{m_G}$. Divide both groups' weights by $e^{m_{\mathrm{aud}}}$ to recover Eq. (7-11) with effective offset $m_{\mathrm{txt}}-m_{\mathrm{aud}}$. With no text keys, the audio share is 1.

For audio logits $(0,0)$ and text logits $(-2,2)$, both arithmetic means are zero. Direct softmax gives $2/(2+e^{-2}+e^2)\approx0.2100$, while replacing each group by its arithmetic mean gives 0.5.

Meanwhile, extra thinking yields diminishing pure-logic gain $G(L_{\mathrm{cot}}) = 1 - \exp(-L_{\mathrm{cot}} / L_0)$. Let fully grounded accuracy be $p_{\mathrm{ideal}}(L_{\mathrm{cot}}) = p_0 + \Delta p_{\mathrm{reason}}\, G(L_{\mathrm{cot}})$ and ungrounded text-surrogate accuracy drop to $p_{\mathrm{surr}} < p_0$. Given effective grounding probability $g(L_{\mathrm{cot}})$, expected accuracy is:

$$
\mathrm{Acc}(L_{\mathrm{cot}}) = g(L_{\mathrm{cot}})\, p_{\mathrm{ideal}}(L_{\mathrm{cot}}) + \left(1 - g(L_{\mathrm{cot}})\right) p_{\mathrm{surr}}
\tag{7-12}
$$

**Derivative Proof of the Inverted-Scaling Turnover**: Differentiating Eq. (7-12) with respect to $L$ gives the stationary balance $\frac{\mathrm{d}\mathrm{Acc}}{\mathrm{d}L} = g(L)\,p'_{\mathrm{ideal}}(L) + g'(L)\bigl(p_{\mathrm{ideal}}(L) - p_{\mathrm{surr}}\bigr) = 0$. Marginal reasoning gain $p'_{\mathrm{ideal}}(L) = \frac{\Delta p_{\mathrm{reason}}}{L_0}e^{-L/L_0} > 0$ shrinks exponentially, while grounding loss $g'(L) < 0$ scales with the acoustic-vs-text gap $p_{\mathrm{ideal}}(L) - p_{\mathrm{surr}}$. Once forgetting rate $|g'(L)|(p_{\mathrm{ideal}}-p_{\mathrm{surr}})$ overtakes marginal gain $g(L)p'_{\mathrm{ideal}}(L)$ past $L^* \approx 40$, every additional token strictly lowers accuracy.

Check both asymptotic regimes of Eqs. (7-11) and (7-12):

1. **Short-chain regime ($L_{\mathrm{cot}} \ll L_0$)**: $\bar{A}_{\mathrm{aud}} \approx 1$, so positive logic gain $G(L_{\mathrm{cot}})$ dominates and accuracy climbs.
2. **Long-chain regime ($L_{\mathrm{cot}} \to \infty$)**: For naive ungrounded models, $g_{\mathrm{naive}}(L_{\mathrm{cot}}) = \bar{A}_{\mathrm{aud}}(L_{\mathrm{cot}}) \to 0$, pulling $\mathrm{Acc}_{\mathrm{naive}}(L_{\mathrm{cot}}) \to p_{\mathrm{surr}} < p_0$—past peak $L^*$, accuracy falls monotonically, **reproducing inverted scaling exactly**. Conversely, maintaining an acoustic-grounding floor $g_{\mathrm{MGRD}}(L_{\mathrm{cot}}) \ge g_{\mathrm{floor}}$ lets $G(L_{\mathrm{cot}}) \to 1$ drive accuracy monotonically toward $g_{\mathrm{floor}}(p_0 + \Delta p_{\mathrm{reason}}) + (1 - g_{\mathrm{floor}})p_{\mathrm{surr}}$, flipping inverted scaling into positive test-time scaling.

In `E07-10` and `E07-11` ($T_a=200$, $\Delta_{\mathrm{mod}}=1.6$, $\lambda_{\mathrm{echo}}=0.004$), mean audio attention drops from `0.7964` at $L=20$ to `0.1381` at $L=500$. Naive accuracy peaks at $L^* = 40$ (**`0.6613`**) and slides to **`0.5044`** at $L = 400$ (a $15.69$-point drop); with acoustic grounding enforced, $L = 400$ climbs monotonically to **`0.8100`** (**`+30.55` points** over naive long CoT, from unrounded values).

**Probability Sanity Check (Why Longer Ungrounded CoT Drifts)**: Suppose step 1 summarizes the clip with $p_{\mathrm{ground}} = 0.90$ fidelity, and each extra unanchored text-only reasoning hop has a $0.08$ chance of drifting onto text priors ($0.92$ retention per hop).

| Unanchored Text Hops $k$ | Compounded Fidelity $0.90 \times 0.92^k$ | Intuition |
|---|---|---|
| $k = 1$ | $0.90 \times 0.92 = \mathbf{82.8\%}$ | Short chain stays close to raw acoustic frames |
| $k = 3$ | $0.90 \times 0.92^3 \approx \mathbf{70.1\%}$ | Text priors start diluting auditory detail |
| $k = 6$ | $0.90 \times 0.92^6 \approx \mathbf{54.6\%}$ | Drift compounds; re-attending or timestamp checks reset it |


![Figure 38: Inverted Audio-CoT scaling turnover vs. acoustic-grounded scaling and analytical long-chain audio attention dilution (mechanistic simulation)](../figures_en/fig38_ch07_audio_cot_inverted_scaling.png)

![Figure 111: Surrogate Textual Thinking under a sarcastic clip vs. Step-Audio-R1's three-step MGRD self-distillation loop](../figures_en/fig111_concept_inverted_scaling_mgrd.png)

Read **Figure 38** (mechanistic scaling simulation) and **Figure 111** together across three steps—symptom, mechanism, and cure (empirical fixed-budget benchmark averages appear in §7.4.3's comparison table):

1. **Figure 38 left panel (a) — locate the `≈ 50 tok` inverted-scaling peak (mechanistic simulation)**: The red dashed **text-surrogate CoT (TSR)** curve peaks near **`≈ 50` tokens** (matching `E07-11`'s analytical peak $L^* = 40$ tokens) and then degrades below `60%` as overthinking takes over. The ochre dash-dotted **length-capped concise CoT** (`≈ 50–128 tok`) offers only a temporary cap, whereas solid green **acoustic-reanchored CoT (MGRD mechanism)** scales monotonically with deliberation budget (see §7.4.3's comparison table for empirical benchmark scores).
2. **Compare the two simulations in Figure 38(b).** The horizontal axis counts generated tokens. The vertical axis shows the share of attention assigned to audio. Evaluated at integer steps, TSR starts near 80% and first falls below 10% at step 170. ATT remains above that line at step 600. The 10% line is a visual reference. Crossing it alone cannot establish loss of auditory information.
3. **Figure 111 — connect `"Great, overtime again!"` with the `① → ② → ③` MGRD loop**: The top red dashed box traces single-thinking text-surrogate CoT (`STT`, labeled `TSR` in Figure 38) collapsing audio attention from **`42%`** (`L=20`) → **`18%`** (`L=150`) → **`7%`** (`L=400`), flipping the answer to `[Happy]`. The bottom green solid box shows anchored ATT holding an attention floor **`≥ 44%`** (`48% / 46% / 44%`) via **`① Cold-Start SFT → ② Acoustic-Anchor Filter (dual gate: right answer + acoustic evidence) → ③ Iter SFT + GRPO`** across outer $M$-round self-distillation, where $R = r_{\mathrm{acc}} + \lambda r_{\mathrm{acoust}} + r_{\mathrm{fmt}}$ weights accuracy, acoustic grounding, and format (RL optimization in Chapter 13). The right panel confirms scaling reversal: **`98.7%`** (ATT/MGRD positive scale) vs. **`59.1%`** (STT inverse scaling) on Big-Bench Audio, lifting the 5-task average from `68.3%` to `83.6%`.

> **Check step zero.** Equation (7-11) gives 100% with no text keys. Figure 38(b) starts with 125 audio keys and 30 units of text weight, giving $125/(125+30)\approx80.6\%$. The TSR numerator decays as $125e^{-s/140}$ and the denominator adds $30+1.8s$. Figure 111 uses 42% for illustration. With 200 audio keys, `E07-10` gives single-step shares of about 65.1% and 1.08% at steps 20 and 500 under Eq. (7-11).

<a name="sec-7-4-3"></a>

### 7.4.3 Three Representative Solutions to Inverted Scaling: Step-Audio-R1, Audio-DeepThinker, and Audio-R1

Three representative architectures broke inverted scaling via modality-grounded filtering, cold-start-free emergence, and free self-supervised verifiable rewards:

1. **Step-Audio-R1 (`arXiv:2511.15848`) — Modality-Grounded Reasoning Distillation (MGRD)**. Pairs a frozen Qwen2 audio encoder with **Qwen2.5-32B**. Rather than blindly extending CoT, **MGRD** inserts a conceptual **acoustic-grounding filter** inside iterative refinement: candidate traces must pass not only black-box answer verification (Chapter 13 §13.2), but also discard "lucky text-surrogate" traces that guessed correctly without relying on raw acoustic evidence. In `E07-12`, out of 20 candidate traces (12 correct, including 5 low-grounding surrogates), MGRD filtering removes all 5 shortcuts and raises mean grounding from `0.5967` to `0.8171`.

    Under an identical evaluation harness (`arXiv:2511.15848` Table 1, speech-to-text reasoning suite), Step-Audio-R1 reverses inverted scaling, surpassing Gemini 2.5 Pro and approaching Gemini 3 Pro:

    | Identical-Harness Models (`2511.15848` Tab. 1, %) | 5-Task Avg $\uparrow$ | Big-Bench Audio | Spoken MQA / MMSU | MMAU / Wild Speech |
    |---|---|---|---|---|
    | **Step-Audio 2** (non-reasoning baseline) | 68.3 | 59.1 | 88.8 / 64.3 | 78.0 / 51.1 |
    | **Gemini 2.5 Pro** (closed ref) | 81.5 | 96.1 | 94.8 / 79.3 | 77.4 / 60.0 |
    | **Step-Audio-R1** (open MGRD flagship) | **83.6** | **98.7** | 95.2 / 75.9 | 77.7 / 70.6 |
    | **Gemini 3 Pro** (closed frontier) | **85.1** | 92.1 | **95.3** / **82.9** | **78.9** / **76.4** |

    This lineage bifurcates into two distinct 2026 successors that must not be conflated. **Step-Audio-R1.1** (Jan 2026) targets real-time streaming interaction via a **Dual-Brain Architecture** (*Formulation Brain* + *Articulation Brain*) for asynchronous "think-while-speaking" full-duplex dialogue (Chapter 9).

    By contrast, **Step-Audio-R1.5** (`arXiv:2604.25719`, 32B **closed weights**; Apache-2.0 applies only to repo code and evals) diagnoses the **"Verifiable Reward Trap"**: pure RLVR compresses rich continuous speech into brittle discrete answer labels, producing robotic "answering machines" that lose prosodic warmth and conversational immersion.

To escape this trap, Step-Audio-R1.5 shifts to rubric-based **Generative-RM Audio RLHF** (Chapter 13 §13.3), achieving a **`77.97`** 8-benchmark average—including **`79.03`** on **`MMSU`**, **`98.30`** on **`Big Bench Audio`**, **`77.90`** on **`MMAU`**, and **`41.15%`** on **`Audio MultiChallenge`** (`arXiv:2512.14865`). Note that `77.97` is an 8-benchmark average, whereas Step-Audio-R1's `83.6` above is a 5-task speech-to-text reasoning average; the two use different scopes and must not be subtracted.

2. **Audio-DeepThinker (`arXiv:2604.18187`) and two-stage reasoning training**. The authors start with an instruction-tuned model and apply no additional supervised fine-tuning on chains of thought. Stage 1 uses a hybrid reward comparing generated and reference reasoning chains on basic audio QA. Stage 2 uses only a language model as the judge on harder acoustic examples. Chapter 13 covers optimization. The authors find that the main changes occur in upper-layer MoE routing.
3. **Audio-R1 (`arXiv:2610.34609`) — Self-supervised acoustics as free verifiable rewards**. Because labeled acoustic reasoning data is scarce, Audio-R1 turns three classic self-supervised acoustic tasks—**Identity Detection**, **Masked Region Inpainting**, and **Temporal Ordering**—into zero-annotation, zero-judge verifiable QA rewards. Forced to inspect raw physical signals to solve these hard tasks, the model transfers acoustic reasoning zero-shot to unseen AQA benchmarks.

<a name="sec-7-4-4"></a>

### 7.4.4 Long-Context Temporal Audio CoT, Multi-Hop Grounding, and Audio-Visual Conflict Reasoning

Scaling acoustic reasoning from 10-second clips to 30-minute podcasts and tri-modal video streams exposes three deeper structural hurdles: hour-scale memory decay, single-hop-to-multi-hop reasoning breaks, and **audio-visual conflict** where dense visual priors override real sound.

#### 1. Long-Context Temporal Audio CoT and Multi-Hop Grounding Breaks

Across half-hour to hour-long audio, unanchored text CoT quickly loses track of exact event windows. Frontier systems attack this along three axes:

- **Timestamp-anchored CoT (Temporal Audio CoT)**: **Audio Flamingo Next (AF-Next, `arXiv:2604.10905`)** extends context to **30 minutes** and anchors every `<think>` hop to explicit `[t_start, t_end]` timestamps (MMAU/MMAR/MMAU-Pro scores in §7.2.2). Mechanistically, Audio Flamingo 3's SFT Sound-CoT curriculum lacks an online grounding rejection gate and can still drift on hard multi-hop MMAR questions (contributing to Figure 36a's `74.3% → 60.1%` gap), whereas AF-Next binds hops to timestamps and Step-Audio-R1's MGRD explicitly filters out text-surrogate shortcuts during iterative self-distillation.
- **Hour-scale unedited AQA**: **VoiceGiraffe** (`arXiv:2605.27976`) pairs 123 unedited EN/ZH recordings averaging `55.2` minutes with 1,500 QA triplets—evaluating extreme long-context audio understanding rather than multi-turn dialogue (which belongs to `Audio MultiChallenge`). **BLAB** (`arXiv:2505.03054`) tests tasks such as localization and counting on recordings averaging 51 minutes. Performance generally declines with duration. **AudioMarathon** (`arXiv:2510.07293`) uses 90–300 s clips and separately evaluates how token pruning and KV cache eviction affect efficiency and accuracy.
- **256K hybrid backbones & open-weight roles**: **Qwen3.5-Omni** (`arXiv:2604.15804`) pairs a 3:1 Gated DeltaNet hybrid MoE with ARIA rate alignment across 256K AV context, adding `WorldSense 62.8%` and `Daily-Omni 84.68%` (Plus, 1,175 valid answers) beyond its §7.2.2 scores. For open backbones see §7.2.1 and [`HB-02`](../codes/chapters/ch00/research_en/02_asr_tts_and_omni_models.md)/[`HB-06`](../codes/chapters/ch00/research_en/06_benchmarks_errata_and_licenses.md); the MiDashengLM family further extends into generation and spatial alignment (`2608.11804` / `2610.11156`).
- **Single-hop perception vs. multi-hop propagation & hallucination audits**: **SAKURA** (`arXiv:2505.13237`) proves LALMs frequently recognize an attribute (emotion, language, animal) in single-hop QA yet fail to propagate that acoustic fact into multi-hop world-knowledge reasoning. **HalluAudio** (`arXiv:2604.19300`, 5,720 human-verified speech/sound/music pairs) quantifies event fabrication, false-premise compliance, and temporal inversion.

#### 2. Audio-Visual Conflict Reasoning and Modality-Grounding Failure

In tri-modal omni models, **Visual Dominance** is even more pervasive than lexical hijacking. One second of 2 FPS video generates hundreds of ViT patch tokens versus just 12.5–25 synchronized audio tokens, giving visual keys overwhelming attention mass and gradient share.

When video contradicts audio—such as an off-screen siren during a quiet room shot, an occluded speaker interrupting, or mismatched dubbing—model combined logits as a convex sum $\mathbf{z} = \beta_{\mathrm{aud}}\mathbf{z}_{\mathrm{aud}} + \beta_{\mathrm{vis}}\mathbf{z}_{\mathrm{vis}} + \beta_{\mathrm{txt}}\mathbf{z}_{\mathrm{txt}}$ with non-negative weights summing to $1$.

Analogous to the sarcasm crossover in Eq. `(7-10)`, whenever acoustic ground-truth class $c_a$ and visually misleading class $c_v$ satisfy

$$
\beta_{\mathrm{vis}}\,\Delta_v + \beta_{\mathrm{txt}}\,\Delta_t \;>\; \beta_{\mathrm{aud}}\,\Delta_a
$$

the model "hallucinates sound from pixels" and ignores unambiguous audio cues.

Four core audio-visual benchmarks explicitly block visual-only shortcuts:

- **WorldSense (`arXiv:2502.04326`)**: 3,172 QA pairs over 1,662 videos across 8 real-world domains; even Qwen3.5-Omni-Plus scores `62.8%`.
- **Daily-Omni (`arXiv:2505.17862`)**: 1,197 daily-event AV temporal-alignment questions (25% random chance), with `84.68%` for Qwen3.5-Omni-Plus on the 1,175 valid answers scored on the [leaderboard](https://lliar-liar.github.io/Daily-Omni/).
- **OmniVideoBench (`arXiv:2510.10689`)**: 1,000 QA pairs on videos up to 30 minutes with CoT traces auditing cross-modal complementarity.
- **AV-Odyssey Bench (`arXiv:2412.02611`)**: 4,555 MCQs tightly coupling pitch, loudness, timbre, and duration to video so visual-only models drop to chance.

<a name="sec-7-4-5"></a>

### 7.4.5 Test-Time Compute Scaling: Best-of-N Acoustic Verifiers, Tool-Augmented Audio CoT, and Streaming Thinking

Once single-chain CoT hits attention dilution and front-end resolution limits, audio test-time compute scales along three orthogonal axes: **parallel acoustic verification**, **active tool inspection**, and **asynchronous streaming thinking**.

#### 1. Best-of-$N$ Parallel Sampling and Counterfactual Acoustic Verifiers

A recording contains two bells and an echo. If the model counts the echo as a third bell, all $N$ samples might agree on the wrong answer. To test reliance on the recording, keep the prompt and choices fixed. Compare full audio, a masked bell interval, and an equally long masked control interval. If both masks reduce the correct option’s probability, check for artifacts introduced by masking.

[Not All Audio Counts, `arXiv:2612.13543v1`](https://arxiv.org/html/2612.13543v1), Table 3, tests this distinction. The authors stratified MMAU-Pro by audio type into 60% training, 20% validation, and 20% test data. On sound questions, some LoRA accuracy gains persisted with audio blocked. Audio contribution gain averages the difference in correct-option probability between full input and audio knockout. It can detect a shift even when the top choice stays unchanged. Keep this split separate from full leaderboard evaluations.

#### 2. Tool-Augmented Audio CoT (Active Listening Loops)

In `E07-06`, pooling at 12.5 Hz hides several knocks. If only the pooled sequence survives, a longer text trace cannot remeasure lost peaks. With the original recording available, a tool can revisit a short interval. For a 30-minute recording, one could first locate a suspicious half-second and then inspect it at higher temporal resolution.

- **High-rate segment replay (`replay_segment(t1, t2)`)**: scan globally at low frame rate, then re-encode `[t1, t2]` at 50–100 Hz to recover fast pulse counts and note attacks.
- **Spectrogram cropping & bandpass zoom (`spectrogram_crop(t1, t2, f_lo, f_hi)`)**: isolate narrowband alarms, whistles, or harmonics masked by broadband ambience.
- **Acoustic probes & prompted separation (`pitch_onset_probe` / Ch. 8 §8.4 handoff)**: extract $f_0$ contours or onset envelopes, or invoke prompted separation (such as SAM Audio) to strip interferers before answering, converting test-time compute from text rumination into signal re-inspection.

The 4-step tool-augmented trace below illustrates how active inspection bypasses 12.5 Hz front-end counting collapse:

```text
Step 1 [Think]   Coarse 12.5 Hz scan finds a dense knocking energy blob at 1.0-1.5 s, but valleys are smeared.
Step 2 [Call]    replay_segment(t1=1.0, t2=1.5, fps=100)  # Re-encode locally at 10 ms hop
Step 3 [Observe] Local 100 Hz envelope resolves 5 distinct peaks spaced 110 ms apart with clean valleys.
Step 4 [Answer]  There are 5 rapid door knocks between 1.0 s and 1.5 s in the clip.
```

#### 3. Post-RLVR Triad: Offline Verification, Audio RLHF, and Streaming Thinking

Modern audio reasoning now splits cleanly into three complementary regimes matched to latency and behavioral goals:

| 2026 Reasoning Regime | Representative Systems | Core Mechanism & Compute Profile | Strengths & Key Trade-Offs |
|---|---|---|---|
| **Verifiable-Reward Offline CoT (RLVR + MGRD)** | **Step-Audio-R1** (`2511.15848`), **Audio-R1** (`2610.34609`), **Audio-DeepThinker** (`2604.18187`) | MGRD grounding filters or free self-supervised verifiable rewards + offline multi-hop CoT | Excels at closed-form counting and multi-hop QA; over-optimizing alone triggers the Verifiable Reward Trap |
| **Generative-RM Audio RLHF** | **Step-Audio-R1.5** (`2604.25719`, 32B closed weights) | Rubric-based Generative-RM Audio RLHF (Chapter 13 §13.3) | Unifies deep reasoning (8-bench scores in §7.4.3) with natural prosodic dialogue |
| **Low-Latency Streaming Thinking** | **Step-Audio-R1.1**, **StepAudio 3 Realtime** (`2609.14005`), **Gemini 3.8 / 4 Live** | Dual-Brain decoupling or tiered `thinking_level` (`MINIMAL`–`HIGH`) + non-blocking background reasoning | Measure TTFA and audio multiple-choice accuracy separately. Chapters 9–10 cover asynchronous integration of tool results and longer reasoning |

> **Failure boundary.** Hold the model, questions, and sampling budget fixed. Compare short and long traces on original and counterfactual recordings. If longer traces improve accuracy only on the originals and retain the old answer after the defining sound changes, test for textual or visual shortcuts. Evaluate prosody and intelligibility separately for spoken responses.

---

<a name="sec-7-5"></a>

## 7.5 [★★ Advanced] Mechanistic Interpretability for Audio LMs: Probing, Causal Patching, and AudioSAE

> **Dual-Track Note**: Aimed at advanced readers and researchers investigating internal audio-LM circuits, hallucination mechanisms, and retraining-free inference steering. On a first pass through core engineering, skip straight to §7.6.

Earlier sections diagnosed external LALM pathologies: why layer choice governs phoneme vs. emotion accuracy, why models attend to the right frame yet hallucinate a wrong sound, why Whisper hallucinates captions on silence, and why text refusal vectors fail against audio jailbreaks. **Mechanistic interpretability** tools—layerwise linear probes, Logit Lens / LatentLens, causal activation patching, and Audio Sparse Autoencoders (AudioSAE)—now let us inspect and surgically repair audio models like circuit boards.

<a name="sec-7-5-1"></a>

### 7.5.1 Layerwise Linear Probing: Acoustic-to-Semantic Gradient and Deep Speaker Re-emergence

Given an $L$-layer encoder with hidden states $\mathbf{H}^{(l)} \in \mathbb{R}^{N \times d}$, how do we measure what layer $l$ represents explicitly? Freeze the backbone and fit a low-capacity regularized **linear probe** on layer $l$. High accuracy proves the target attribute is already linearly disentangled there.

**Closed-Form $L_2$ Ridge Probe**: Let centered layer-$l$ activations be $\tilde{\mathbf{H}}^{(l)} \in \mathbb{R}^{N \times d}$, centered one-hot labels be $\tilde{\mathbf{Y}} \in \mathbb{R}^{N \times C}$, and regularization be $\lambda > 0$. Ridge regression minimizes:

$$
\min_{\mathbf{W} \in \mathbb{R}^{d \times C}} \left\| \tilde{\mathbf{H}}^{(l)}\mathbf{W} - \tilde{\mathbf{Y}} \right\|_{F}^{2} + \lambda \left\| \mathbf{W} \right\|_{F}^{2}
\tag{7-13}
$$

Setting the matrix gradient to zero yields $2(\tilde{\mathbf{H}}^{(l)\top}\tilde{\mathbf{H}}^{(l)} + \lambda \mathbf{I}_d)\mathbf{W} = 2\tilde{\mathbf{H}}^{(l)\top}\tilde{\mathbf{Y}}$. Since $\lambda > 0$ guarantees strict positive definiteness, the unique global solution and intercept are:

$$
\mathbf{W}^{*(l)} = \left(\tilde{\mathbf{H}}^{(l)\top}\tilde{\mathbf{H}}^{(l)} + \lambda \mathbf{I}_d\right)^{-1} \tilde{\mathbf{H}}^{(l)\top}\tilde{\mathbf{Y}}, \qquad
\mathbf{b}^{*(l)} = \bar{\mathbf{y}} - \mathbf{W}^{*(l)\top}\bar{\mathbf{h}}^{(l)}
\tag{7-14}
$$

**Intercept Decoupling, Regularization Limits, and Probe Selectivity**. Setting $\partial/\partial\mathbf{b}$ of the uncentered objective $\|\mathbf{H}^{(l)}\mathbf{W}+\mathbf{1}\mathbf{b}^\top-\mathbf{Y}\|_F^2+\lambda\|\mathbf{W}\|_F^2$ to zero yields $\mathbf{b}^{*(l)}=\bar{\mathbf{y}}-\mathbf{W}^{*(l)\top}\bar{\mathbf{h}}^{(l)}$, whose substitution reduces the objective to centered Eq. (7-13). As $\lambda\to 0^+$, high-dimensional layers ($d \ge N$) approach unregularized least squares and can memorize arbitrary labels; as $\lambda\to\infty$, $\mathbf{W}^{*(l)}\to\mathbf{0}$ and predictions collapse to the class-prior mean $\bar{\mathbf{y}}$.

High test accuracy alone therefore cannot rule out probe memorization. Standard practice pairs the task probe with a randomized-label **control task** at the exact same $\lambda$ and reports **probe selectivity** $S_{\mathrm{sel}}(l) = \mathrm{Acc}_{\mathrm{task}}(l) - \mathrm{Acc}_{\mathrm{ctrl}}(l)$: only high task accuracy paired with strong positive selectivity confirms genuine linear disentanglement at layer $l$.

**Reading a layer probe.** Pasad et al. (`arXiv:2107.04734`, `arXiv:2211.03929`) examined what can be recovered from successive speech encoder layers. The 12-layer example below illustrates shifts from acoustic to phonetic and semantic information. Peak layers depend on the model, pretraining objective, and probe task. Fit the same probe at each layer and compare results on the same held-out examples.

Subsequent probing studies across scaled SSL encoders and LALMs added three vital updates:

1. **Deep Speaker Re-emergence**: Rather than erasing timbre monotonically, speaker separability often dips in middle linguistic layers and **re-emerges in the deepest layers**; meanwhile, **middle SSL layers consistently outperform dedicated speaker-verification vectors on dynamic prosody and emotion** because they retain both voice color and utterance-level dynamics.
2. **Deferred specialization in LoRA**: Ma et al. (ICASSP 2026, `arXiv:2509.08454`) applied CKA/SVD and layer-contribution analysis to emotion-adapted LoRA-Whisper, showing LoRA preserves universal shallow acoustics while deferring affective specialization to upper layers.
3. **Final-layer alignment collapse**: Time-resolved probes in end-to-end speech LMs confirm syntactic anticipation emerges hundreds of milliseconds before word offset, yet late instruction alignment can abruptly reduce linear syntactic readability at the final layer.

In `E07-13` (a 12-layer, 5-attribute orthogonal-subspace probe suite), peaks land at **Layer 2** (acoustics), **Layer 6** (prosody), **Layer 7** (phonemes), and **Layer 11** (semantics), while speaker accuracy dips from `0.8452` at Layer 1 to `0.2262` at Layer 7 before strongly re-emerging to **`0.6429`** at Layer 12.

<a name="sec-7-5-2"></a>

### 7.5.2 Logit Lens and `LatentLens`: Exposing "Heard It Right, Said It Wrong" Semantic Mismatch

**Logit Lens** projects layer-$l$ hidden states through final RMSNorm and the shared unembedding matrix $\mathbf{W}_U \in \mathbb{R}^{V \times d}$ to peek at intermediate vocabulary distributions and KL convergence toward the final layer—for an alarm clip, top-1 predictions typically sharpen across depth from Layer 1 `"noise"` → Layer 3 `"beep"` → Layer 6 `"alarm"`:

$$
\mathbf{p}^{(l)} = \operatorname{Softmax}\!\left(\mathbf{W}_U\,\operatorname{RMSNorm}\!\left(\mathbf{h}^{(l)}\right)\right), \qquad
d_{\mathrm{KL}}^{(l)} = D_{\mathrm{KL}}\!\left(\mathbf{p}^{(L)} \,\|\, \mathbf{p}^{(l)}\right)
\tag{7-15}
$$

In ASR experiments (`arXiv:2508.15882`), activation patching identified decoder cross-attention heads that affect repetition in Whisper. **`LatentLens`** (Krojer et al., `arXiv:2602.00462`) retrieves contextualized text representations to interpret visual tokens. **Sun et al. (2026, `arXiv:2611.25789`)** adapted this approach to detect and mitigate sound-event hallucinations in Audio Flamingo 3, Qwen2.5-Omni-7B and Step-Audio 2 mini. In Audio Flamingo 3, **real and hallucinated events could receive similar total audio attention while focusing on different temporal positions**.

The following simplified example separates attention from semantic support. Assign a text-concept distribution $\mathbf{q}_t$ to each audio frame vector $\mathbf{h}_t$. Compare the attention-weighted distribution $\mathbf{q}_{\mathrm{att}} = \sum_{t} \alpha_t \mathbf{q}_t$ with the decoded distribution $\mathbf{p}_{\mathrm{dec}}$. Even if attention peaks on frames containing the event, the two distributions can show a **semantic mismatch**. The mismatch alone cannot establish its cause.

Experiment `E07-14` quantifies this diagnostic directly: true-alarm frame attention reaches `0.8000`, yet decoded-vs-attended cosine consistency is just `0.1848` with `0.3642 nats` Jensen-Shannon divergence.

<a name="sec-7-5-3"></a>

### 7.5.3 Causal Activation Patching and Indirect Effect $\mathrm{IE}(l)$

Linear probes measure correlation ("layer $l$ contains the information"), not causation ("the final prediction actually uses it"). **Causal Activation Patching** establishes causal necessity via counterfactual intervention.

Prepare two inputs differing only in audio: a clean clip (alarm → model predicts alarm) and a corrupted counterfactual (reversed or chime → model predicts distractor). Run the corrupted forward pass, overwrite layer $l$'s hidden activation with the cached clean activation, and measure output recovery. If patching layer $l$ alone resurrects the right answer, layer $l$ is a causal routing hub.

**Indirect Effect and Normalized Recovery**: Define the logit margin between target $y_{\mathrm{true}}$ and foil $y_{\mathrm{foil}}$ as $m = \operatorname{logit}(y_{\mathrm{true}}) - \operatorname{logit}(y_{\mathrm{foil}})$.

From clean run $m_{\mathrm{clean}}$, corrupted run $m_{\mathrm{corrupt}}$, and layer-$l$ patched run $m_{\mathrm{patch}}^{(l)}$, define **Causal Indirect Effect**, **Normalized Recovery**, and **Marginal Layer Injection**:

$$
\mathrm{IE}(l) = m_{\mathrm{patch}}^{(l)} - m_{\mathrm{corrupt}}, \qquad
\mathrm{IE}_{\mathrm{norm}}(l) = \frac{m_{\mathrm{patch}}^{(l)} - m_{\mathrm{corrupt}}}{m_{\mathrm{clean}} - m_{\mathrm{corrupt}}}, \qquad
\Delta\mathrm{IE}(l) = \mathrm{IE}(l) - \mathrm{IE}(l - 1)
\tag{7-16}
$$

**Residual-Stream Additivity and Denoising vs. Noising**. Because each Transformer layer adds $\mathbf{h}^{(l)} = \mathbf{h}^{(l-1)} + \Delta\mathbf{h}_{\mathrm{attn}}^{(l)} + \Delta\mathbf{h}_{\mathrm{mlp}}^{(l)}$, patching full state $\mathbf{h}^{(l)}$ carries all writes from layers $1\dots l$; thus $\mathrm{IE}(l)$ is cumulative while $\Delta\mathrm{IE}(l)$ or sub-layer head patching isolates layer $l$'s own write. Injecting clean states into a corrupted run (**denoising patching**) measures causal *sufficiency*, whereas injecting corrupted states into a clean run (**noising patching**) measures *necessity*; in redundant OR-gate circuits with backup heads (the Hydra effect), single-head noising underestimates causal role and diverges from denoising.

**Degenerate-limit check**. Identical clean and corrupted inputs give $\mathrm{IE}(l) \equiv 0$ at every layer. Normalized recovery in Eq. (7-16) is undefined because its denominator is zero. If $m_{\mathrm{clean}}\ne m_{\mathrm{corrupt}}$ and the complete final residual stream determines the output, patching that stream at $l=L$ yields $m_{\mathrm{patch}}^{(L)}=m_{\mathrm{clean}}$ and $\mathrm{IE}_{\mathrm{norm}}(L)=1.0$. Neural speech decoding studies (`arXiv:2602.01247`, `arXiv:2609.31992`) used activation patching across vocalized, mimed and imagined speech to identify small groups of decoder neurons involved in cross-mode transfer.

To see how $\mathrm{IE}_{\mathrm{norm}}(l)$ pinpoints the routing hub, inspect a minimal 3-layer patch sweep with total causal gap $m_{\mathrm{clean}} - m_{\mathrm{corrupt}} = (+2.0) - (-1.0) = 3.0$:

| Forward Pass Mode | Output Logit Gap $m$ | Indirect Effect $\mathrm{IE}(l)$ | Normalized Recovery $\mathrm{IE}_{\mathrm{norm}}(l)$ | Causal Verdict |
|---|---|---|---|---|
| Clean / Corrupt baseline | $+2.0$ / $-1.0$ | — | $100\%$ / $0\%$ | Upper & lower bounds |
| Patch Layer 1 only | $-0.9$ | $+0.1$ | $3.3\%$ | Non-critical layer |
| Patch Layer 2 only | $+1.7$ | $+2.7$ | **`90.0%`** (jump $+86.7\%$) | **Core cross-modal causal hub** |
| Patch Layer 3 only | $+2.0$ | $+3.0$ | $100.0\%$ | Final-layer passthrough |

In `E07-15` (a 6-layer audio residual circuit with $m_{\mathrm{clean}} = +1.9693$ and $m_{\mathrm{corrupt}} = -1.3541$), normalized recovery reads `[0.0246, 0.0546, 0.7191, 0.9346, 0.9646, 1.0000]`: a sharp $+0.6645$ jump between Layers 2 and 3 pinpoints **Layer 3** as the core cross-modal routing layer, with exact `0.0` degenerate error.

<a name="sec-7-5-4"></a>

### 7.5.4 `AudioSAE` Sparse Autoencoders and Inference-Time Representation Steering

Even inside a causal layer, individual neurons exhibit **polysemantic superposition**. A 2D intuition makes this effortless: a 2D plane has only 2 orthogonal axes, yet if audio concepts are sparse (typically one active at a time), a network can pack 3 concept directions at `120°` angles inside 2D with mild interference—at the cost that zeroing one coordinate axis damages multiple healthy speech concepts at once.

Applying **overcomplete Sparse Autoencoders (SAEs)** to audio foundation models unfolds 2D back into an overcomplete sparse dictionary where each concept gets its own drawer. Given hidden activation $\mathbf{x} \in \mathbb{R}^{d_{\mathrm{model}}}$ and dictionary width $d_{\mathrm{sae}} \gg d_{\mathrm{model}}$ ($4\times\text{–}16\times$), the $L_1$-regularized autoencoder objective is:

$$
\begin{aligned}
\mathbf{z} &= \operatorname{ReLU}\!\left(\mathbf{W}_{\mathrm{enc}}(\mathbf{x} - \mathbf{b}_{\mathrm{dec}}) + \mathbf{b}_{\mathrm{enc}}\right) \in \mathbb{R}_{\ge 0}^{d_{\mathrm{sae}}}, \qquad
\hat{\mathbf{x}} = \mathbf{W}_{\mathrm{dec}}\mathbf{z} + \mathbf{b}_{\mathrm{dec}}, \\
\mathcal{L}_{\mathrm{SAE}}(\mathbf{x}) &= \|\mathbf{x} - \hat{\mathbf{x}}\|_2^2 + \lambda_1 \|\mathbf{z}\|_1, \qquad
\|\mathbf{W}_{\mathrm{dec}, :, j}\|_2 = 1 \;\;\forall j
\end{aligned}
\tag{7-17}
$$

Enforcing unit-norm decoder columns alongside $L_1$ sparsity decomposes superposed activations into interpretable **monosemantic** latent primitives. Two analytical properties govern this objective. First, without $\|\mathbf{W}_{\mathrm{dec},:,j}\|_2 = 1$, rescaling $(\mathbf{W}_{\mathrm{dec},:,j},\; z_j) \mapsto (c\mathbf{W}_{\mathrm{dec},:,j},\; z_j/c)$ as $c\to\infty$ keeps $\hat{\mathbf{x}}$ unchanged while driving $\lambda_1\|\mathbf{z}\|_1\to 0$, breaking sparsity completely.

Second, for an orthonormal decoder atom with $z_j > 0$, setting $\partial[\|\mathbf{x}-\mathbf{b}_{\mathrm{dec}}-\mathbf{W}_{\mathrm{dec}}\mathbf{z}\|_2^2 + \lambda_1 z_j]/\partial z_j = 0$ yields the soft-thresholding optimum $z_j^* = \max\bigl(0,\, \mathbf{W}_{\mathrm{dec},:,j}^\top(\mathbf{x}-\mathbf{b}_{\mathrm{dec}}) - \lambda_1/2\bigr)$, proving active latents shrink by $\lambda_1/2$ (matching `0.2` below at $\lambda_1=0.4$). Geometrically, each ReLU atom fires only on the active half-space $\mathbf{w}_{\mathrm{enc},j}^\top(\mathbf{x}-\mathbf{b}_{\mathrm{dec}})+b_{\mathrm{enc},j} > 0$; excessive $\lambda_1$ pushes $b_{\mathrm{enc},j}$ negative until this hyperplane slides off the data cloud, driving $\operatorname{ReLU}' \equiv 0$ and creating **dead latents** (`E07-16` records `dead_frac = 0.05`, 1/20 dead at $\lambda_1=0.25$), which large-scale training mitigates via resampling, ghost gradients, or Top-$K$/JumpReLU SAEs.

| Representative Audio SAE & Steering Work | Venue & Verified arXiv ID | Target Models | Key Mechanistic Findings & Intervention Results |
|---|---|---|---|
| **Mariotte et al.** | arXiv 2025 / ICASSP 2026, `arXiv:2509.24793` | SSL speech/audio models | In a singing-technique study, SAEs concentrated information predictive of vocal attributes in fewer dimensions than the original representations |
| **`AudioSAE`** (Aparin et al.) | EACL 2026, `arXiv:2602.05027` | Whisper, HuBERT (all layers) | Extracts stable monosemantic features (noise, laughter, whisper); **suppressing hallucination latents cuts Whisper non-speech hallucinations ~70% with near-zero WER loss**; HuBERT SAE features correlate significantly with human auditory EEG |
| **Pluth et al.** | IEEE RTC 2026, `arXiv:2605.12225` | Whisper encoder | Framewise high-dim sparse latents span phoneme-to-semantic boundaries for cross-lingual ASR steering |
| **Whisper SAE Steering** (Aparin et al.) | 2026, `arXiv:2606.07473` | Whisper Small / Large-v3 | Proves non-speech hallucination features are linearly separable in hidden & SAE spaces for retraining-free suppression |
| **`SARSteer`** | 2025, `arXiv:2510.17633` | Qwen2-Audio | Safe-subspace orthogonal refusal projection fixing cross-modal shift and benign over-refusal |
| **`Steering Where to Listen`** | 2026, `arXiv:2606.11400` | Qwen2-Audio, Audio Flamingo 3 | Contrasts text prompts on fixed audio to construct steering vectors **redirecting temporal cross-attention training-free** |

For **residual-preserving AudioSAE steering** at inference, scale the targeted hallucination latent $z_{j^*}$ to $\alpha z_{j^*}$ while adding back the unmodeled residual $(\mathbf{x} - \hat{\mathbf{x}})$ to preserve acoustic fidelity. Defining **suppression strength $\gamma \triangleq 1 - \alpha$** to match the subtraction notation in Figure 39(b) and Figure 112 exactly, Eq. (7-18) reads:

$$
\tilde{\mathbf{x}} = \mathbf{x} + \left(\hat{\mathbf{x}}_{\mathrm{steered}} - \hat{\mathbf{x}}\right) = \mathbf{x} + (\alpha - 1)\, z_{j^*}\, \mathbf{W}_{\mathrm{dec}, :, j^*}
= \mathbf{x} - \gamma\, z_{j^*}\, \mathbf{W}_{\mathrm{dec}, :, j^*}
\tag{7-18}
$$

**2-Feature Hand Trace (Residual Preservation and $\gamma = 1.25$ / $\alpha = -0.25$)**. Suppose a frame activation $\mathbf{x} = (1.0,\; 2.0)^\top$ mixes two orthogonal unit directions: a hallucination direction $\mathbf{W}_{\mathrm{dec},:,j^*} = (1, 0)^\top$ (true amplitude `1.0`) and a clean-speech direction $\mathbf{W}_{\mathrm{dec},:,1} = (0, 1)^\top$ (true amplitude `2.0`).

Because Eq. (7-17)'s $L_1$ penalty induces **$L_1$ shrinkage bias** (say shrinking each active latent by `0.2`), the SAE encodes only $z_{j^*} = 0.8$ and $z_1 = 1.8$, giving reconstruction $\hat{\mathbf{x}} = (0.8,\; 1.8)^\top$ and residual $\mathbf{x} - \hat{\mathbf{x}} = (0.2,\; 0.2)^\top$ containing `0.2` of clean-speech detail plus `0.2` of unmodeled hallucination leakage. Plugging three settings into Eq. (7-18):

| Steering Setting ($\gamma = 1 - \alpha$) | Eq. (7-18) Arithmetic | Steered Activation $\tilde{\mathbf{x}}$ | Hallucination Residual / Clean Speech |
|---|---|---|---|
| $\alpha = 1.0$ ($\gamma = 0$, identity) | $(1.0, 2.0)^\top - 0 \times 0.8(1,0)^\top$ | $(1.0,\; 2.0)^\top$ | Hallucination `1.0` / Speech `2.0` (baseline) |
| $\alpha = 0.0$ ($\gamma = 1.0$, hard zero) | $(1.0, 2.0)^\top - 1.0 \times 0.8(1,0)^\top$ | $(0.2,\; 2.0)^\top$ | Residual saves speech `2.0`, but `0.2` shrinkage leaks |
| $\alpha = -0.25$ (**$\gamma = 1.25$**, slight over-sub) | $(1.0, 2.0)^\top - 1.25 \times 0.8(1,0)^\top$ | **$(0.0,\; 2.0)^\top$** | **Hallucination zeroed exactly; speech `2.0` intact** |

This 2D trace explains why practical operating points sit slightly negative at $\alpha \in [-0.25, -0.15]$, i.e., $\gamma \in [1.15, 1.25]$: `E07-16` and Figure 112 use $\alpha = -0.15$ ($\gamma = 1.15$), while Figure 39(b) marks $\alpha = -0.25$ ($\gamma = 1.25$). Mild over-subtraction cancels the $L_1$-shrinkage sliver exactly while residual preservation leaves the clean-speech axis untouched.

Safety and attention steering in LALMs must also account for **cross-modal activation shift** introduced by audio projectors. **`SARSteer`** (`arXiv:2510.17633`) showed that adding a pure-text refusal vector $\mathbf{v}_{\mathrm{ref}}$ directly to Qwen2-Audio triggers heavy benign over-refusal; projecting $\mathbf{v}_{\mathrm{ref}}$ orthogonal to the benign safe subspace $\mathbf{Q}_{\mathrm{safe}}$ resolves the clash:

$$
\mathbf{v}_{\perp} = \frac{\left(\mathbf{I} - \mathbf{Q}_{\mathrm{safe}}\mathbf{Q}_{\mathrm{safe}}^\top\right)\mathbf{v}_{\mathrm{ref}}}{\left\|\left(\mathbf{I} - \mathbf{Q}_{\mathrm{safe}}\mathbf{Q}_{\mathrm{safe}}^\top\right)\mathbf{v}_{\mathrm{ref}}\right\|_2}, \qquad
\mathbf{h}' = \mathbf{h} + \eta\,\mathbf{v}_{\perp}
\tag{7-19}
$$

When its denominator is nonzero, Eq. (7-19) preserves the component of the hidden state in the selected benign subspace. Effects on ordinary audio understanding still need evaluation. For noise robustness, see `Rebellion` `arXiv:2511.09682` and see Chapter 16 for safety and deepfake governance. Complementarily, **`Steering Where to Listen`** (`arXiv:2606.11400`) holds audio fixed and contrasts text prompts to steer temporal cross-attention directly onto target event spans without weight updates.

In `E07-16`, training a 20D overcomplete `AudioSAE` on 12 superposed acoustic concepts in 8D space achieves reconstruction $R^2 = 0.9628$, mean sparsity $L_0 = 3.638$, and monosemantic recovery **`MCC = 0.9660`**. Steering one hallucination latent via Eq. (7-18) ($\alpha = -0.15$) slashes hallucination rate from `1.000` to **`0.050`** (**`95.0%`** cut) while maintaining clean speech retention at **`1.000 → 1.000`**; `SARSteer` Eq. (7-19) drops benign safe-subspace drift from naive `0.6802` to exact **`0.000000`**.

![Figure 39: 12-layer audio encoder probing gradient and AudioSAE Eq. (7-17)/(7-18) inference-time dehallucination trade-off](../figures_en/fig39_ch07_mech_interp_probing_sae.png)

![Figure 112: Audio LLM mechanistic interpretability loop: layer probing, causal activation patching, and AudioSAE monosemantic steering](../figures_en/fig112_concept_audio_sae_patching.png)

Connect **Figure 39** and **Figure 112** as a three-step surgical workflow—locate the layer, prove causation, then steer cleanly:

1. **Figure 39(a) illustrates a 12-layer encoder.** Locate each peak and follow the curve to the last layer. The semantic curve peaks at layer 10 here and at layer 11 in the independent simulation in `E07-13`. Both illustrate easier semantic readout in deeper layers. A final-layer dip alone cannot identify which training objective caused it.
2. **Figure 39 right panel (b) — track suppression strength $\gamma = 1 - \alpha$ in Eq. (7-18)**: Horizontal $\gamma = 0$ is no steering, and the vertical dotted line $\gamma = 1.0$ marks hard zeroing ($\alpha = 0$). Non-speech hallucination rate (solid green, left axis) drops steeply while clean-speech $\Delta\mathrm{WER}$ (dashed red, right axis) stays nearly flat through $\gamma \approx 1.3$. The marked operating point **`γ = 1.25 (Eq. 7-18 α = -0.25)`** cancels Eq. (7-17)'s $L_1$ shrinkage residual—cutting hallucinations ~**70%** with almost no change in WER—whereas over-steering past $\gamma > 1.8$ degrades clean speech.
3. **Figure 112 — walk the three-stage closed loop**: **① Layer Probing & Logit Lens** maps attribute depth → **② Activation Patching** overwrites corrupted states with clean activations and measures $\Delta\mathrm{Logit}$ to separate probe correlation from causal routing → **③ AudioSAE & Monosemantic Steering** splits polysemantic $\mathbf{x}$ via Eq. (7-17) $\mathbf{z} = \operatorname{ReLU}(\mathbf{W}_{\mathrm{enc}}(\mathbf{x}-\mathbf{b}_{\mathrm{dec}})+\mathbf{b}_{\mathrm{enc}})$ into distinct latents (laugh, whisper, hallucination) and applies Eq. (7-18) $\tilde{\mathbf{x}} = \mathbf{x} - \gamma z_{j^*}\mathbf{W}_{\mathrm{dec},:,j^*}$ (paired with `SARSteer` orthogonal ablation) for surgical, low-side-effect edits.

> **Failure Boundary**: Intervening directly on a layer solely because of high linear-probe accuracy without checking whether patching improves the target logit margin in this comparison ($\mathrm{IE}(l)>0$)—or applying hard zero-clamping under excessive $L_1$ sparsity causing dead latents and shrinkage residue—fails to suppress hallucinations reliably and degrades phonetic and paralinguistic fidelity.

---

<a name="sec-7-6"></a>

## 7.6 Failure Boundaries and 16 Exercises (E07-01 to E07-16)

<a name="sec-7-6-1"></a>

### 7.6.1 Master Ledger of Falsifiable One-Sentence Failure Boundaries

Audit audio understanding, emotion, reasoning, and mechanistic steering modules against these eight falsifiable criteria before production rollout:

1. **CLAP global-pooling temporal blindness**: Using globally pooled CLAP vectors for onset/offset detection leaves clip mAP near 1.0 while crashing frame IoU below 0.25 and yielding cosine similarity ~1.0 between reversed pairs $A\to B$ and $B\to A$.
2. **Transient counting.** Mean pooling can smooth out valleys when the spacing is below two frame hops. For the 110 ms example, compare counts at 50 Hz, 12.5 Hz, and about 3 Hz. Shift the pooling grid to test stability.
3. **Cross-version MMAU leaderboard mixing**: Comparing original MMAU `test-mini` against revised `v05.15.25`—or mixing direct decoding with `+Think`—creates spurious gaps exceeding 5 percentage points on the exact same model.
4. **Uncalibrated cross-corpus SER transfer**: Deploying SER across corpora without speaker/channel prosodic z-normalization triggers >15-point UA drops while WA masks minority-class collapse.
5. **Sarcasm text-shortcut hijacking**: Once text-prior weight exceeds $\alpha^* = \Delta_a / (\Delta_a + \Delta_t)$ without same-text/opposite-emotion contrastive training, LALMs ignore vocal anger or irony and follow literal words.
6. **Ungrounded long-CoT inverted scaling**: Extending `<think>` to hundreds of tokens without acoustic grounding dilutes cross-modal attention, triggers textual surrogate reasoning, and lowers accuracy below short-thinking baselines.
7. **Mistaking probe correlation for causality**: High linear-probe accuracy alone—without causal activation patching confirming $\mathrm{IE}(l) > 0$—cannot prove a layer drives downstream audio predictions.
8. **Unprojected cross-modal safety over-refusal**: Adding raw text refusal vectors to LALM residual streams without safe-subspace orthogonal projection induces large benign-subspace drift and widespread false refusals.

<a name="sec-7-6-2"></a>

### 7.6.2 Engineering Selection Matrix: Audio Understanding, Emotion, Reasoning, and Diagnostics

| Application Need & Core Constraint | Recommended Starting Stack | Key Configuration & Anti-Failure Controls | Cross-Chapter Links |
|---|---|---|---|
| **Zero-shot retrieval, tagging & generative scoring** | LAION-CLAP / MS-CLAP | Large negative batches + clamped learnable temperature; fine prompts for confusable classes | Ch. 8 generative reranking |
| **Open audio captioning & long-form QA (up to 30 min)** | Audio Flamingo Next (NC) / MiDashengLM-7B (Apache-2.0) / Qwen3-Omni-Captioner / Fun-Audio-Chat | Retain $\ge 12.5\ \mathrm{Hz}$ frame rate + timestamp tokens; avoid NC weights `L12` commercially | Ch. 2 adapters; Ch. 15 boards |
| **Speech emotion recognition & sarcasm understanding** | emotion2vec+ (features) + SECap / Emotion-LLaMA v2 / Omni-Emotion | Track UA & Macro-F1 jointly; enforce deployment speaker z-norm | Ch. 4 ASR+X; Ch. 15 eval |
| **Multi-hop reasoning, long CoT & streaming thinking** | Step-Audio-R1 / R1.5 / Audio-R1 / StepAudio 3 Realtime / Gemini 4 Live | Use MGRD, counterfactual verification, or tool zoom-in; Dual-Brain or `thinking_level` live | Chapters 9–10 for duplex dialogue and tools, Chapter 13 §13.2–13.3 for training |
| **Hallucination diagnosis & training-free steering** | Ridge probes + LatentLens / Sun et al. (`2611.25789`) + AudioSAE + SARSteer | Patch causally before intervening; preserve residual for SAE/orthogonal steering | Ch. 4 Whisper loops; Ch. 16 safety |

<a name="sec-7-6-3"></a>

### 7.6.3 16 Zero-GPU Hands-On Exercises (`E07-01` to `E07-16`)

Run the following commands from the repository root to reproduce all 16 deterministic NumPy experiments (core kernels in `codes/chapters/ch07/core/`) and byte-verify all 6 listening clips in ~0.36 s on a laptop CPU:

```bash
.venv/bin/python -m codes.chapters.ch07.chapter07_experiments --lang en
.venv/bin/python -m codes.chapters.ch07.examples.generate_ch07_audio --check
```

All 16 exercises retain stable IDs (preserving cross-chapter anchors) and follow a **four-tier progressive roadmap** from 5-minute pencil-and-paper warm-ups to zero-GPU mechanistic-steering challenges:

| Progressive Tier | Recommended IDs | Format & Effort | Core Learning Goals & Linked Sections |
|---|---|---|---|
| **Tier 1: Warm-Up & Intuition** | `E07-01`, `E07-04`, `E07-06`, `E07-09` | `[Warm-up · 5 min Pencil]` | CLAP symmetric loss (§7.1), SED pooling gap (§7.1), pulse-counting collapse (§7.2), sarcasm flip threshold (§7.3) |
| **Tier 2: Core Derivations** | `E07-10`, `E07-11`, `E07-12` | `[Core · Derivation]` | Audio attention decay, long-CoT inverted-scaling turnover, and MGRD dual-gate filtering (§7.4) |
| **Tier 3: Zero-GPU Lab Exploration** | `E07-02`, `E07-03`, `E07-05`, `E07-07`, `E07-08` | `[Lab · Zero-GPU]` | Hyperspherical gradient audit, confusable retrieval margins, temporal-blindness clips, prosody physics, cross-corpus z-norm (§7.1–§7.3) |
| **Tier 4 ★: Frontier Mech-Interp** | `E07-13`, `E07-14`, `E07-15`, `E07-16` | `[Challenge ★ · Mech Lab]` | 12-layer Ridge probes & speaker re-emergence, Logit/LatentLens hallucination mismatch, causal patching, AudioSAE / SARSteer (§7.5) |

<a id="e07-01"></a>

#### E07-01 `[Warm-up · Pencil & Paper]`: Hand-Calculable CLAP Symmetric InfoNCE and the Orthogonal Limit

Consider a $B = 2$ batch with unit audio embeddings $\hat{\mathbf{a}}_1 = (1, 0)^\top$, $\hat{\mathbf{a}}_2 = (0, 1)^\top$, unit text embeddings $\hat{\mathbf{t}}_1 = (0.8, 0.6)^\top$, $\hat{\mathbf{t}}_2 = (0.6, 0.8)^\top$, and temperature $T_{\mathrm{temp}} = 0.5$.

1. Using Eqs. (7-1)–(7-3), compute $\mathcal{L}_{a\to t}$, $\mathcal{L}_{t\to a}$, the symmetric loss $\mathcal{L}_{\mathrm{CLAP}}$, and the single-batch estimate $\ln B - \mathcal{L}_{\mathrm{CLAP}}$.
2. Evaluate a $B = 4$ batch whose audio and text subspaces are strictly orthogonal ($S_{ij} \equiv 0$, $T_{\mathrm{temp}} = 0.07$), and explain the physical meaning of the limit.

<details>
<summary>💡 Hint</summary>

First form the $2\times 2$ cosine matrix $\mathbf{S} = \hat{\mathbf{A}}\hat{\mathbf{T}}^\top$ and check whether it is symmetric. Dividing numerator and denominator of $-\ln\frac{e^a}{e^a+e^b}$ by $e^a$ simplifies it to $\ln(1 + e^{-(a-b)})$, depending only on the logit gap. In the orthogonal case every entry is zero, so Softmax collapses to uniform.

</details>

<details>
<summary>🔑 Key Step</summary>

Dot products give $S_{11} = S_{22} = 0.8$ and $S_{12} = S_{21} = 0.6$. Dividing by $T_{\mathrm{temp}} = 0.5$ yields $L_{11} = L_{22} = 1.6$ and $L_{12} = L_{21} = 1.2$.

</details>

<details>
<summary>✅ Final Answer</summary>

Because $\mathbf{L}$ is symmetric, row-wise and column-wise Softmax losses match identically:

$$
\mathcal{L}_{a\to t} = \mathcal{L}_{t\to a} = -\ln\frac{e^{1.6}}{e^{1.6} + e^{1.2}} = \ln\!\left(1 + e^{-0.4}\right) \approx 0.513015\ \mathrm{nats}.
$$

Thus directional asymmetry is exact $0.0$, total loss is $\mathcal{L}_{\mathrm{CLAP}} = 0.513015\ \mathrm{nats}$, and the single-batch estimate is $\ln 2 - 0.513015 = 0.693147 - 0.513015 = 0.180132\ \mathrm{nats}$.

When $S_{ij} \equiv 0$, every $L_{ij} = 0$ for any $T_{\mathrm{temp}} > 0$ and Softmax becomes uniform $1/4$, yielding exact $-\ln(1/4) = \ln 4 \approx 1.386294\ \mathrm{nats}$ ($0.0$ error).

- **Common pitfall**: Plugging base-2 $\log_2$ into $\ln B$ mixes bits with nats (off by $\ln 2 \approx 0.693$), or forgetting to divide cosine similarities by $T_{\mathrm{temp}}$ before Softmax.
- **Engineering takeaway**. A larger batch raises the ceiling on the estimate. Use `batch2` for this exercise, `batch3` for the three-pair extension at temperature 0.10 and `orth4` for the orthogonal limit.
- **Reproduce**: Run `.venv/bin/python -m codes.chapters.ch07.chapter07_experiments --lang en` to verify `E07-01`.

</details>

<a id="e07-02"></a>

#### E07-02 `[Lab · Zero-GPU]`: CLAP Hyperspherical Analytic Gradient Audit and Temperature Sweep

This zero-GPU script verifies Eq. (7-5)'s spherical tangent-plane gradient and temperature sharpness trade-off. In `codes/chapters/ch07/chapter07_experiments.py`, fixed seed `2026` draws $5\times 6$ unnormalized audio and text matrices at $T_{\mathrm{temp}} = 0.07$, checking Eq. (7-5) against central finite differences ($\epsilon = 10^{-6}$); it then sweeps $T_{\mathrm{temp}} \in \{0.02, 0.07, 0.50\}$ on a mildly perturbed aligned $4\times 4$ batch ($\mathbf{I}_4 + 0.1\mathbf{E}$).

1. Derive by hand from Eq. (7-5) why the gradient subtracts $(\mathbf{g}_{\hat{\mathbf{a}}, i}^\top \hat{\mathbf{a}}_i)\hat{\mathbf{a}}_i$.
2. Run the script to record finite-difference errors and losses across the three temperatures, and explain what numerical risk arises if $T_{\mathrm{temp}}$ is pushed down to `0.005`.

<details>
<summary>💡 Hint</summary>

For a unit vector $\hat{\mathbf{a}} = \mathbf{a}/\|\mathbf{a}\|_2$, radial scaling along $\hat{\mathbf{a}}$ leaves every angular cosine unchanged, so the true gradient with respect to $\mathbf{a}$ must be strictly orthogonal to $\hat{\mathbf{a}}$ (zero dot product).

</details>

<details>
<summary>🔑 Key Step</summary>

From Eq. (7-5), $\nabla_{\mathbf{a}_i}\mathcal{L}_{\mathrm{CLAP}} = \left(\mathbf{g}_{\hat{\mathbf{a}}, i} - (\mathbf{g}_{\hat{\mathbf{a}}, i}^\top \hat{\mathbf{a}}_i)\hat{\mathbf{a}}_i\right) / \|\mathbf{a}_i\|_2$. Taking the dot product with $\hat{\mathbf{a}}_i$ cancels both terms inside the parentheses to exact zero, proving updates stay tangent to the unit sphere and rotate angles without stretching norms.

</details>

<details>
<summary>✅ Final Answer</summary>

Running `.venv/bin/python -m codes.chapters.ch07.chapter07_experiments --lang en` for `E07-02` gives a maximum elementwise audio gradient error of **$1.62\times 10^{-9}$** and temperature gradient error of **$3.75\times 10^{-8}$**, confirming Eq. (7-5):

| Temperature $T_{\mathrm{temp}}$ | Symmetric InfoNCE Loss (nats) | Softmax Regime & Gradient Behavior |
|---|---|---|
| $0.02$ | $0.000000$ | Ultra-sharp; gradients concentrate on a few hard negatives |
| $0.07$ | $0.000011$ | Classic operating point balancing ranking sharpness and stability |
| $0.50$ | $0.364548$ | Too flat; weak repulsion between positives and negatives |

- **Common pitfall**: Omitting the radial subtraction term $(\mathbf{g}^\top\hat{\mathbf{a}})\hat{\mathbf{a}}$ from the hyperspherical Jacobian when writing manual backpropagation produces finite-difference errors on the order of $10^{-1}$.
- **Parameter exploration**: Pushing $T_{\mathrm{temp}}$ down to `0.005` drives $\Delta S / T_{\mathrm{temp}}$ into the hundreds—risking `exp` overflow and $1/T_{\mathrm{temp}}$ gradient spikes early in training. Production CLAP implementations learn $\ln(1/T_{\mathrm{temp}})$ capped at an upper clamp (e.g., $\le \ln 100$).

</details>

<a id="e07-03"></a>

#### E07-03 `[Lab · Zero-GPU]`: Zero-Shot Six-Class Acoustic Retrieval and Confusable Margins

In `chapter07_experiments.py`, six text prototypes in $\mathbb{R}^{12}$ (alarm, rain, chime, speech, bark, siren) start from orthonormal vectors $\mathbf{q}_1,\dots,\mathbf{q}_6$, with siren blended into alarm via $\mathbf{t}_6 = 0.85\mathbf{q}_6 + 0.35\mathbf{q}_1$ to model acoustic overlap. Audio embeddings add Gaussian noise ($\sigma = 0.18$, seed `2026`, $T_{\mathrm{temp}} = 0.07$).

1. Before running code, calculate the exact noise-free cosine similarity between normalized siren $\hat{\mathbf{t}}_6$ and alarm $\hat{\mathbf{t}}_1$.
2. Run the script to verify Eq. (7-6) zero-shot top-1 accuracy, bidirectional Recall@1, and minimum/mean cosine margins, explaining why the tightest boundary lands between alarm and siren.

<details>
<summary>💡 Hint</summary>

Because $\mathbf{q}_1^\top\mathbf{q}_6 = 0$, the norm of $\mathbf{t}_6$ is simply $\sqrt{0.85^2 + 0.35^2}$, making its cosine with $\mathbf{q}_1$ equal to $0.35 / \|\mathbf{t}_6\|_2$ and directly shrinking the siren-vs-alarm margin.

</details>

<details>
<summary>🔑 Key Step</summary>

Since $\mathbf{q}_1 \perp \mathbf{q}_6$, $\|\mathbf{t}_6\|_2 = \sqrt{0.85^2 + 0.35^2} = \sqrt{0.845} \approx 0.9192$, giving intrinsic cosine similarity $0.35 / 0.9192 \approx \mathbf{0.3808}$. Even with zero noise, their separation margin is already compressed to $1 - 0.3808 = 0.6192$.

</details>

<details>
<summary>✅ Final Answer</summary>

Running `.venv/bin/python -m codes.chapters.ch07.chapter07_experiments --lang en` for `E07-03` confirms both zero-shot top-1 accuracy and bidirectional Recall@1 reach **`1.0000`**. Across the six classes, the mean top-1 cosine margin is **`0.6341`**, whereas the minimum margin shrinks to **`0.3608`** between the coupled *alarm* and *siren* classes.

- **Common pitfall**: Treating `100%` top-1 accuracy as proof of deployment robustness while ignoring a thin `0.36` minimum margin that flips easily under extra background noise.
- **Parameter exploration**: Raise the siren blend coefficient from `0.35` to `0.65` in code to watch the minimum margin and top-1 accuracy break down. In practice, write finer acoustic prompt templates (e.g., pulsed beep vs. continuous pitch-sweeping wail) for confusable classes.

</details>

<a id="e07-04"></a>

#### E07-04 `[Warm-up · Pencil & Paper]`: Clip-Level Audio Tagging mAP vs. Framewise SED Localization

Consider 6 clips of 40 frames each (240 frames total). Clips 0–3 contain single active events on $[6, 14)$, $[18, 28)$, $[24, 30)$, and $[4, 10)$, while clips 4–5 contain no event. A framewise detector outputs $0.85$ on active frames and $0.12$ elsewhere (decision threshold $0.5$).

1. Count the total number of ground-truth positive frames across all 6 clips.
2. Calculate clip-level AP, frame-level F1, and frame-level IoU for both framewise SED and "global max-pooling broadcast back to all 40 frames."

<details>
<summary>💡 Hint</summary>

Lower the threshold through distinct scores, admitting ties together. Average precision (AP) sums the precision at each step times the increase in recall. For one positive and one negative with equal scores, the only step has precision $1/2$ and recall rises from 0 to 1, so AP is $0.5$. Broadcasting the maximum leaves clip ranking unchanged but can label inactive frames as positive.

</details>

<details>
<summary>🔑 Key Step</summary>

Summing the four active intervals gives $(14-6) + (28-18) + (30-24) + (10-4) = 8 + 10 + 6 + 6 = \mathbf{30}$ positive frames.

</details>

<details>
<summary>✅ Final Answer</summary>

Both methods assign clip score $0.85$ to clips 0–3 and $0.12$ to clips 4–5, so both achieve clip-level $\mathrm{AP} = 1.0000$. The framewise predictor recovers all 30 positive frames cleanly ($\mathrm{F1} = 1.0000$, $\mathrm{IoU} = 1.0000$). Broadcasting the clip max flags $4 \times 40 = 160$ frames as positive ($\mathrm{TP} = 30$, $\mathrm{FP} = 130$, $\mathrm{FN} = 0$):

$$
\mathrm{F1}_{\mathrm{pool}} = \frac{2\mathrm{TP}}{2\mathrm{TP} + \mathrm{FP} + \mathrm{FN}} = \frac{60}{190} \approx 0.3158, \qquad
\mathrm{IoU}_{\mathrm{pool}} = \frac{\mathrm{TP}}{\mathrm{TP} + \mathrm{FP} + \mathrm{FN}} = \frac{30}{160} = 0.1875.
$$

- **Common pitfall**: Including the `80` true-negative (`TN`) frames inside the IoU denominator (`30 / 240`). Neither F1 nor IoU includes `TN` in its denominator.
- **Engineering takeaway**: A perfect clip-level mAP does not mean the model knows event start and end times; strong localization requires preserving the time axis and frame-level supervision.

</details>

<a id="e07-05"></a>

#### E07-05 `[Lab · Zero-GPU]`: Temporal Order Blindness Diagnostic ($A\to B$ vs. $B\to A$)

Use the companion clip `ch07_temporal_order_ab_vs_ba.wav` ($2.4\ \mathrm{s}$, $16\ \mathrm{kHz}$) to verify Eq. (7-7). Half 1 ($0\text{–}1.2\ \mathrm{s}$) plays high-frequency alarm $A$ at `0.14 s` followed by low-frequency chime $B$ at `0.60 s`; Half 2 ($1.2\text{–}2.4\ \mathrm{s}$) plays chime $B$ at relative `0.14 s` followed by alarm $A$ at `0.74 s`.

1. Prove from Eq. (7-7) why global temporal mean pooling over magnitude spectrograms forces cosine similarity toward $1.0$.
2. Run the script on STFTs ($400$-point window, $160$-sample hop) to verify pooled cosine, order-preserving flattened cosine, and the low-band ($350\text{–}1200\ \mathrm{Hz}$) minus high-band ($\ge 2000\ \mathrm{Hz}$) energy centroid delay.

<details>
<summary>💡 Hint</summary>

Summing frames over $\ell = 1,\dots,T$ and dividing by $T$ treats frame indices purely as unordered summation slots; swapping the positions of identical events $A$ and $B$ leaves the elementwise sum virtually identical.

</details>

<details>
<summary>🔑 Key Step</summary>

Because the two halves contain the same local acoustic frames permuted in time (modulo brief edge fades), commutativity of addition implies $\frac{1}{T}\sum_{\ell=1}^T \mathbf{x}_{A\to B}[\ell] = \frac{1}{T}\sum_{\ell=1}^T \mathbf{x}_{B\to A}[\ell]$, forcing mean-pooled cosine similarity to $1.0$.

</details>

<details>
<summary>✅ Final Answer</summary>

Running `.venv/bin/python -m codes.chapters.ch07.chapter07_experiments --lang en` for `E07-05` gives global mean-pooled cosine **`1.000000`**, whereas flattening the time-ordered spectrogram drops cosine to **`0.0001`** (nearly orthogonal). The energy centroid delay $\Delta t = t_{\mathrm{low}} - t_{\mathrm{high}}$ reads **`+0.4112 s`** in Half 1 (alarm then chime) and flips sign to **`-0.6488 s`** in Half 2 (chime then alarm).

- **Common pitfall**: Assuming Transformer self-attention automatically prevents order blindness—appending global mean pooling at the encoder output or omitting positional encodings still creates an "acoustic bag of frames."
- **Engineering takeaway**: Audio QA and localization adapters must preserve strict temporal frame grids (as in Figure 110 Stage ③) with positional encodings.

</details>

<a id="e07-06"></a>

#### E07-06 `[Warm-up · Pencil & Paper]`: Rapid Transient Pulse Counting Collapse Under Downsampling

Construct 5 identical Gaussian transient pulses spaced $\Delta t = 110\ \mathrm{ms}$ apart (FWHM $35\ \mathrm{ms}$) on a $100\ \mathrm{Hz}$ ($10\ \mathrm{ms}$ hop) envelope grid. Apply non-overlapping mean pooling to output rates $\{100, 50, 12.5, 3\}\ \mathrm{Hz}$ and count local maxima exceeding $35\%$ of peak amplitude.

1. Estimate the frame rate and hop for pulses $110\ \mathrm{ms}$ apart using two samples per peak–valley cycle as a guideline.
2. Match `E07-06`'s effective strides and detected counts across all four frame rates, explaining why the downstream LLM cannot recover lost counts.

<details>
<summary>💡 Hint</summary>

Treat one inter-pulse interval as a cycle and allow a frame each for its peak and valley. Consider how a pooling boundary at the peak would split its energy.

</details>

<details>
<summary>🔑 Key Step</summary>

The spacing $\Delta t=0.110\ \mathrm{s}$ gives a reference hop of $\Delta t/2=55\ \mathrm{ms}$ and rate $2/0.110\approx18.18\ \mathrm{Hz}$. This estimate considers only repetition frequency. Pulse width and smoothing by pooling also matter.

</details>

<details>
<summary>✅ Final Answer</summary>

On the 100 Hz grid, non-overlapping mean-pooling strides are $1, 2, 8, 33$ frames:

| Output Rate | Effective Stride | Detected Pulses (True = 5) | Physical Regime |
|---|---|---|---|
| $100\ \mathrm{Hz}$ | $10\ \mathrm{ms}$ | **5** | Well above $18.2\ \mathrm{Hz}$; exact count |
| $50\ \mathrm{Hz}$ | $20\ \mathrm{ms}$ | **5** | Above threshold; valleys remain clear |
| $12.5\ \mathrm{Hz}$ | $80\ \mathrm{ms}$ | **2** | Stride exceeds $55\ \mathrm{ms}$ half-period; adjacent pulses merge |
| $3\ \mathrm{Hz}$ | $330\ \mathrm{ms}$ | **1** | Window spans 3 pulses; collapses into a single blob |

- **Common pitfall.** The repetition rate is $1/0.110\approx9.1\ \mathrm{Hz}$. Doubling it to approximately 18.2 Hz still does not guarantee all five peaks at every sampling phase.
- **Engineering takeaway**: Pooling erasure is irreversible; counting rapid knocks or fast rhythms requires retaining high frame rates or invoking the local high-rate replay tool from §7.4.5.

</details>

<a id="e07-07"></a>

#### E07-07 `[Lab · Zero-GPU]`: Physical Prosody Extraction on Three Controlled SER Clips

Analyze the three $2.4\ \mathrm{s}$ ($16\ \mathrm{kHz}$) listening clips synthesized with identical four-vowel trajectories and shared export gain `0.55`—`ch07_ser_excited_fast.wav`, `ch07_ser_calm_slow.wav`, and `ch07_ser_hesitant_pause.wav`—using a $512$-sample window ($32\ \mathrm{ms}$), $160$-sample hop ($10\ \mathrm{ms}$), and $-18\ \mathrm{dB}$ active threshold via Eqs. (7-8) and (7-9).

1. Predict from §7.3.1's audio table and Eqs. (7-8)–(7-9) which clip has the highest spectral centroid and which exceeds $50\%$ pause ratio.
2. Run the script to verify exact measurements and explain why plain ASR transcripts discard every one of these signals.

<details>
<summary>💡 Hint</summary>

High-arousal excited phonation combines tighter vocal folds with stronger high-frequency harmonics, lifting $\bar{f}_0$, speaking rate, and spectral centroid together; hesitant speech inserts long silent gaps and higher frame-to-frame pitch jitter.

</details>

<details>
<summary>🔑 Key Step</summary>

Running `.venv/bin/python -m codes.chapters.ch07.chapter07_experiments --lang en` for `E07-07` extracts these acoustic fingerprints (hesitant speaking rate `1.67 Hz` and centroid `924.6 Hz` come directly from `extract_prosody_features(tracks["ch07_ser_hesitant_pause.wav"])`):

| Listening Clip | Mean Pitch $\bar{f}_0$ | Speaking Rate | Pause Ratio | Active Spectral Centroid | Relative Jitter |
|---|---|---|---|---|---|
| Excited / fast | $251.34\ \mathrm{Hz}$ | $4.58\ \mathrm{Hz}$ | $0.000$ | $1523.6\ \mathrm{Hz}$ | `0.0246` (fast sweep) |
| Calm / slow | $129.98\ \mathrm{Hz}$ | $2.08\ \mathrm{Hz}$ | $0.211$ | $674.7\ \mathrm{Hz}$ | `0.0017` |
| Hesitant / pause | $167.16\ \mathrm{Hz}$ | $1.67\ \mathrm{Hz}$ | $0.557$ | $924.6\ \mathrm{Hz}$ | $0.0116$ |

</details>

<details>
<summary>✅ Final Answer</summary>

Excited speech nearly doubles both pitch (`251.34 Hz`) and speaking rate (`4.58 Hz`) relative to calm delivery, pushes spectral centroid to `1523.6 Hz` (bright upper spectrum), and leaves zero pauses; its `0.0246` frame-step jitter reflects rapid intentional $f_0$ sweeps rather than vocal tremor. Hesitant speech spends `55.7%` in silence with `1.16%` relative pitch jitter (vs. `0.17%` for calm).

- **Common pitfall**: Applying per-file peak normalization during export destroys genuine loudness differences between excited and hesitant clips; always export comparative sets with one shared gain (`0.55`).
- **Engineering takeaway**: All three tracks share identical phonetic content and transcribe identically, directly explaining the neutral collapse seen in Figure 37(a).

</details>

<a id="e07-08"></a>

#### E07-08 `[Lab · Zero-GPU]`: SER Class Imbalance, Cross-Corpus Domain Shift, and z-Norm Repair

In `ser_cross_corpus_shift_demo(seed=2026)`, an imbalanced 4-emotion dataset (180 neutral, 60 happy, 45 angry, 45 sad; 330 clips per split) is classified in 4D prosody space via nearest centroids, with target-corpus affine shift $\boldsymbol{\mu}_{\mathrm{shift}} = (1.25, 0.65, 0.75, -1.05)$ and scale $(1.25, 1.15, 0.85, 1.30)$.

1. Using §7.3.1's metric box, calculate the WA and UA of a trivial majority-class predictor that labels all 330 test clips as "neutral."
2. Run the script to compare in-domain, raw transfer, and domain z-norm transfer on WA and UA, explaining why zero-mean unit-variance scaling repairs accuracy without retraining.

<details>
<summary>💡 Hint</summary>

WA divides total correct predictions by 330, whereas UA averages the four per-class recalls equally. Under any positive affine distortion $x' = s x + b$ ($s > 0$), subtracting the target mean and dividing by the target standard deviation cancels both $b$ and $s$ exactly.

</details>

<details>
<summary>🔑 Key Step</summary>

Predicting "neutral" everywhere scores 180 hits and zero recall on the three minority classes: $\mathrm{WA} = 180/330 = 6/11 \approx \mathbf{0.5455}$, while $\mathrm{UA} = (1+0+0+0)/4 = \mathbf{0.2500}$. Class imbalance lets WA overstate performance by nearly 30 points.

</details>

<details>
<summary>✅ Final Answer</summary>

Running `E07-08` yields:

| Evaluation Regime | Weighted Accuracy (WA) | Unweighted Accuracy (UA) | Change vs. In-Domain |
|---|---|---|---|
| In-domain test | $0.9152$ | $0.8875$ | Baseline |
| Raw cross-corpus transfer | $0.6970$ | $0.7042$ | $-21.82\ \mathrm{pp}$ WA, $-18.33\ \mathrm{pp}$ UA |
| Domain z-norm transfer | $0.9152$ | $0.8819$ | Near-complete retraining-free recovery |

Analytically, $(x' - (s\mu + b))/(s\sigma) = (x - \mu)/\sigma$, so speaker- or corpus-level z-normalization eliminates global pitch and gain shifts identically.

- **Common pitfall**: Computing z-norm over a single 1-second streaming utterance wipes out genuine emotional swings; live systems should maintain a rolling per-speaker statistics window.
- **Parameter exploration**: Increase the first shift entry in `ch07/core/clap_infonce_ser.py` from `1.25` to `2.50` to watch raw transfer collapse further while z-norm remains invariant.

</details>

<a id="e07-09"></a>

#### E07-09 `[Warm-up · Pencil & Paper]`: Critical Lexical-Shortcut Flip Threshold Under Sarcasm Conflict

Model a 3-class sarcasm conflict ("Great job!" delivered angrily) over $\{0=\text{angry/sarcastic},\; 1=\text{happy},\; 2=\text{neutral}\}$. Acoustic logits are $\mathbf{z}_a = (2.4, -0.8, 0.2)^\top$, text logits are $\mathbf{z}_t = (-1.0, 3.0, 0.1)^\top$, and fused logits are $\mathbf{z}(\alpha) = (1 - \alpha)\mathbf{z}_a + \alpha \mathbf{z}_t$.

1. Derive the critical flip weight $\alpha^*$ from Eq. (7-10) as an exact fraction and 4-decimal value.
2. Evaluate $\mathbf{z}(\alpha)$ and the predicted class at $\alpha \in \{0.35, 0.50, 0.70\}$.

<details>
<summary>💡 Hint</summary>

Compare class $0$ (acoustic truth) against class $1$ (lexical shortcut): find how far class $0$ leads in acoustics ($\Delta_a$) and how far class $1$ leads in text ($\Delta_t$), then balance the two weighted pulls.

</details>

<details>
<summary>🔑 Key Step</summary>

$$
\Delta_a = z_{a,0} - z_{a,1} = 2.4 - (-0.8) = 3.2, \qquad
\Delta_t = z_{t,1} - z_{t,0} = 3.0 - (-1.0) = 4.0.
$$

</details>

<details>
<summary>✅ Final Answer</summary>

Setting $(1 - \alpha^*)\Delta_a = \alpha^*\Delta_t$ gives Eq. (7-10)'s exact crossover:

$$
\alpha^* = \frac{\Delta_a}{\Delta_a + \Delta_t} = \frac{3.2}{3.2 + 4.0} = \frac{4}{9} \approx 0.4444.
$$

- $\alpha = 0.35$: $\mathbf{z} = 0.65(2.4, -0.8, 0.2) + 0.35(-1.0, 3.0, 0.1) = (\mathbf{1.21},\; 0.53,\; 0.165)$ → predicts **class 0 (angry/sarcastic, correct)**;
- $\alpha = 0.50$: $\mathbf{z} = (0.70,\; \mathbf{1.10},\; 0.15)$ → lexical bias overtakes tone, mispredicting **class 1 (happy)**;
- $\alpha = 0.70$: $\mathbf{z} = (0.02,\; \mathbf{1.86},\; 0.13)$ → high-confidence error on **class 1 (happy)**.

- **Common pitfall**: Dropping the double negative in $\Delta_a = 2.4 - (-0.8) = 3.2$ and mistakenly computing $2.4 - 0.8 = 1.6$.
- **Engineering takeaway**: When text pretraining overwhelms paralinguistic labels, multimodal models easily drift past $\alpha^*$; contrastive same-text/opposite-emotion pairs are essential to keep acoustic evidence dominant.

</details>

<a id="e07-10"></a>

#### E07-10 `[Core · Derivation]`: Acoustic-Attention Mass Decay Across Audio-CoT Lengths

Set audio prefix length $T_a = 200$ tokens, cross-modal text logit advantage $\Delta_{\mathrm{mod}} = 1.6$, and self-echo drift $\lambda_{\mathrm{echo}} = 0.004$.

1. Compute single-step audio attention $A_{\mathrm{aud}}(s)$ by hand from Eq. (7-11) at $s = 20$ and $s = 500$.
2. Verify against the script to list chain-averaged attention $\bar{A}_{\mathrm{aud}}(L_{\mathrm{cot}})$ and final-step attention $A_{\mathrm{aud}}(L_{\mathrm{cot}})$ over $L_{\mathrm{cot}} \in \{0, 20, 60, 120, 250, 500\}$.

<details>
<summary>💡 Hint</summary>

Keep $T_a = 200$ fixed in the numerator while the denominator grows by the competing text mass $s\,e^{1.6 + 0.004 s}$; at $s = 500$, the exponent hits $3.6$ ($e^{3.6} \approx 36.6$), multiplying by $500$ to swamp $200$ completely.

</details>

<details>
<summary>🔑 Key Step</summary>

- $s = 20$: text competition $= 20\,e^{1.6 + 0.08} = 20\,e^{1.68} \approx 20 \times 5.3656 = 107.31$, so $A_{\mathrm{aud}}(20) = 200/(200 + 107.31) \approx \mathbf{0.6508}$.
- $s = 500$: text competition $= 500\,e^{1.6 + 2.0} = 500\,e^{3.6} \approx 500 \times 36.5982 = 18{,}299.1$, so $A_{\mathrm{aud}}(500) = 200/(200 + 18{,}299.1) \approx \mathbf{0.0108}$.

</details>

<details>
<summary>✅ Final Answer</summary>

**Step 2 · Full Decay Schedule** (verified via `E07-10`):

| CoT Length $L_{\mathrm{cot}}$ | Chain-Averaged Audio Attention $\bar{A}_{\mathrm{aud}}$ | Final-Step Audio Attention $A_{\mathrm{aud}}$ |
|---|---|---|
| $0$ | $1.0000$ | $1.0000$ |
| $20$ | $0.7964$ | $0.6508$ |
| $60$ | $0.5791$ | $0.3461$ |
| $120$ | $0.4114$ | $0.1723$ |
| $250$ | $0.2496$ | $0.0561$ |
| $500$ | $0.1381$ | $0.0108$ |

- **Common pitfall**: Confusing chain-averaged attention $\bar{A}_{\mathrm{aud}}$ with final-step attention $A_{\mathrm{aud}}$—at $L = 500$ the chain average is still `13.81%`, yet the decisive final step allocates only `1.08%` to audio!
- **Engineering takeaway.** A falling attention share calls for a test of evidence use. Mask the relevant interval and check whether the answer changes. The 10% line in Figure 38(b) only illustrates the trend.

</details>

<a id="e07-11"></a>

#### E07-11 `[Core · Derivation]`: Naive CoT Inverted Scaling vs. MGRD Positive Scaling

Keeping `E07-10`'s attention parameters, evaluate Eq. (7-12) over $L_{\mathrm{cot}} \in \{0, 20, 40, 60, 100, 200, 400\}$ with ideal grounded accuracy $p_{\mathrm{ideal}}(L) = 0.58 + 0.34(1 - e^{-L/45})$ and text-surrogate floor $p_{\mathrm{surr}} = 0.42$. MGRD enforces a grounding floor $g_{\mathrm{MGRD}}(L) = \max\bigl(g_{\mathrm{naive}}(L), 0.78\bigr)$.

1. Hand-calculate $p_{\mathrm{ideal}}(400)$ and MGRD accuracy $\mathrm{Acc}_{\mathrm{MGRD}}(400)$ at $L = 400$.
2. Verify with the script to report the naive peak $L^*$, the inverted-scaling drop at $L = 400$, and MGRD's net gain.

<details>
<summary>💡 Hint</summary>

At $L = 400$, $400/45 \approx 8.89$ and $e^{-8.89} \approx 0.00014$, so $p_{\mathrm{ideal}}(400)$ nearly saturates at $0.58 + 0.34 = 0.92$; substitute $g_{\mathrm{MGRD}} = 0.78$ straight into Eq. (7-12).

</details>

<details>
<summary>🔑 Key Step</summary>

Since $e^{-400/45} = e^{-8.8889} \approx 0.000138$, $p_{\mathrm{ideal}}(400) = 0.58 + 0.34(1 - 0.000138) \approx 0.91995$. Because naive grounding has fallen well below $0.78$ by $L = 400$, $g_{\mathrm{MGRD}}(400) = 0.78$, yielding:

$$
\mathrm{Acc}_{\mathrm{MGRD}}(400) = 0.78 \times 0.91995 + (1 - 0.78) \times 0.42 = 0.71756 + 0.09240 = \mathbf{0.8100}.
$$

</details>

<details>
<summary>✅ Final Answer</summary>

**Step 2 · Inverted Peak and Net Gain** (verified via `E07-11`): Naive Audio-CoT peaks at **$L^* = 40$ tokens** (**`0.6613`**, echoing Figure 38(a)'s `≈50 tok` peak), then falls to **`0.5044`** at $L = 400$ (a **`-15.69 pp`** inverted drop). MGRD climbs monotonically to **`0.8100`**, gaining **`+30.55 pp`** (from unrounded values) over naive long CoT.

- **Common pitfall**: Mistaking $p_{\mathrm{ideal}}$'s asymptote `0.92` for the MGRD score while forgetting that $g_{\mathrm{floor}} = 0.78$ still leaves `22%` weight on $p_{\mathrm{surr}} = 0.42$.
- **Engineering takeaway**: Audio test-time compute scales positively only when acoustic grounding stays anchored above a floor; unanchored extra `<think>` tokens actively hurt accuracy.

</details>

<a id="e07-12"></a>

#### E07-12 `[Core · Derivation]`: ★ Conceptual MGRD Acoustic-Grounding Trace Filter

An audio reasoning model samples 20 candidate traces: 8 are wrong and 12 reach the right final answer. Among the 12 correct traces, 7 are acoustically grounded with scores $0.88, 0.84, 0.79, 0.76, 0.91, 0.72, 0.82$, while 5 are lucky text-prior shortcuts with scores $0.21, 0.34, 0.18, 0.42, 0.29$. With MGRD grounding threshold $\theta_g = 0.65$, compute retained counts, mean acoustic grounding, and net gain for outcome-only vs. MGRD dual filtering.

<details>
<summary>💡 Hint</summary>

Sum the 7 high-grounding scores and the 5 shortcut scores separately. Outcome-only filtering accepts all 12 right-answer traces, whereas MGRD enforces a logical AND requiring both a right answer and grounding $\ge 0.65$.

</details>

<details>
<summary>🔑 Key Step</summary>

- 7 grounded traces sum to $0.88 + 0.84 + 0.79 + 0.76 + 0.91 + 0.72 + 0.82 = \mathbf{5.72}$;
- 5 text-shortcut traces sum to $0.21 + 0.34 + 0.18 + 0.42 + 0.29 = \mathbf{1.44}$.

</details>

<details>
<summary>✅ Final Answer</summary>

- **Outcome-only** (12 retained): mean grounding $\bar{g}_{\mathrm{naive}} = (5.72 + 1.44)/12 = 7.16/12 \approx \mathbf{0.5967}$;
- **MGRD dual gate** (drops all 5 shortcuts, retains 7): mean grounding $\bar{g}_{\mathrm{MGRD}} = 5.72/7 \approx \mathbf{0.8171}$, a net lift of **`+0.2204`**.

- **Common pitfall**: Accidentally including any of the 8 wrong-answer traces (even if one scored `0.68` on grounding); MGRD's dual gate requires both conditions simultaneously.
- **Engineering takeaway**: Five of the 12 correct traces here fall below the acoustic-grounding threshold; answer-only filtering for self-distillation keeps all five shortcuts.

</details>

<a id="e07-13"></a>

#### E07-13 `[Challenge ★ · Mech-Interp Lab]`: ★ Twelve-Layer Ridge Linear Probing and Deep Speaker Re-Emergence

In `chapter07_experiments.py`, 12 synthetic layers ($N = 240$, $d = 24$, 5 orthogonal 4D attribute subspaces with 4 classes each, $65\%/35\%$ train/test split, seed `2026`) are probed layer by layer with closed-form Ridge regression ($\lambda = 0.5$) via Eqs. (7-13)–(7-14).

1. Explain from Eq. (7-14) why adding $\lambda \mathbf{I}_d$ ($\lambda > 0$) guarantees the normal-equation matrix is always invertible.
2. Run the script to find peak layers for acoustics, prosody, phonetics, and semantics, and quantify the U-shaped deep speaker re-emergence jump.

<details>
<summary>💡 Hint</summary>

The Gram matrix $\tilde{\mathbf{H}}^\top\tilde{\mathbf{H}}$ is positive semidefinite (all eigenvalues $\ge 0$), so adding $\lambda \mathbf{I}_d$ shifts every eigenvalue to $\ge \lambda > 0$, ensuring strict positive definiteness and invertibility.

</details>

<details>
<summary>🔑 Key Step</summary>

For any nonzero $\mathbf{v} \in \mathbb{R}^d$, $\mathbf{v}^\top(\tilde{\mathbf{H}}^\top\tilde{\mathbf{H}} + \lambda\mathbf{I}_d)\mathbf{v} = \|\tilde{\mathbf{H}}\mathbf{v}\|_2^2 + \lambda\|\mathbf{v}\|_2^2 \ge \lambda\|\mathbf{v}\|_2^2 > 0$. Eq. (7-14) therefore always admits a unique closed-form solution even under small $N$ or collinear features.

</details>

<details>
<summary>✅ Final Answer</summary>

**Step 2 · Zero-GPU 12-Layer Probe Results** (verified via `E07-13`):

- **Four attribute peak layers** (1-indexed): low-level acoustics peak at **Layer 2**, prosody at **Layer 6**, phonetics at **Layer 7**, and semantics at **Layer 11** (the separate illustration in Figure 39(a) peaks at layer 10).
- **U-shaped speaker re-emergence**: speaker accuracy falls from **`0.8452`** at Layer 1 to **`0.2262`** in linguistic Layer 7, then rebounds at Layer 12 to **`0.6429`** (**`+0.4167`** recovery).

- **Common pitfall**: Assuming a deep nonlinear MLP probe gives a better representation audit—nonlinear probes can compute new features themselves, whereas only a linear probe faithfully measures what the layer already linearly disentangled.
- **Parameter exploration**: Change $\lambda$ from `0.5` to `50.0` or `1e-6` in code to inspect underfitting vs. overfitting shifts on the held-out test split.

</details>

<a id="e07-14"></a>

#### E07-14 `[Challenge ★ · Mech-Interp Lab]`: ★ Logit Lens Depth Convergence and LatentLens Hallucination Mismatch

Complete two mechanistic diagnostics:

1. **Logit Lens (script check)**: Run `chapter07_experiments.py` on its 6-layer hidden trajectory `h_traj` with $\mathbf{W}_U = 2.5\mathbf{I}_6$ to read Eq. (7-15) top-1 token IDs and KL divergence to Layer 6.
2. **LatentLens (hand-calculable!)**: In an 8-frame clip, only frames `2, 3, 4` (**0-based indices 2, 3, 4**) carry true alarm evidence with concept distribution `(0.88, 0.04, 0.04, 0.04)`, while the other 5 frames carry background distribution `(0.10, 0.10, 0.10, 0.70)`. Decoder cross-attention weights are `(0.04, 0.06, 0.28, 0.32, 0.20, 0.05, 0.03, 0.02)`, yet the decoder emits hallucinated $\mathbf{p}_{\mathrm{dec}} = (0.08, 0.07, 0.80, 0.05)$ (concept 2). Hand-calculate true-frame attention mass, $\mathbf{q}_{\mathrm{att}}$, and cosine alignment against $\mathbf{p}_{\mathrm{dec}}$, then verify Jensen–Shannon divergence with the script.

<details>
<summary>💡 Hint</summary>

Part 2 works cleanly by hand: sum the three attention weights at 0-based indices `2, 3, 4` to get `0.80`, leaving `0.20` for the other 5 frames. Then blend $\mathbf{q}_{\mathrm{att}} = 0.80(0.88, 0.04, 0.04, 0.04) + 0.20(0.10, 0.10, 0.10, 0.70)$ and compute its 4D cosine with $\mathbf{p}_{\mathrm{dec}}$.

</details>

<details>
<summary>🔑 Key Step</summary>

**Step 1 · Logit Lens Trajectory** (verified via `E07-14`): Early Layers 1–2 point to foil token `1`, then Layers 3–6 lock onto target token `0` (sequence **`[1, 1, 0, 0, 0, 0]`**), while KL divergence to Layer 6 decays monotonically from **`4.1672 nats`** down to exact **`0.0 nats`**.

</details>

<details>
<summary>✅ Final Answer</summary>

1. True alarm frames (0-based indices `2, 3, 4`) receive attention mass $0.28 + 0.32 + 0.20 = \mathbf{0.8000}$, leaving $0.2000$ on the remaining 5 background frames.
2. The attention-weighted concept distribution is:

    $$\mathbf{q}_{\mathrm{att}} = 0.80(0.88, 0.04, 0.04, 0.04) + 0.20(0.10, 0.10, 0.10, 0.70) = (\mathbf{0.724},\; 0.052,\; 0.052,\; 0.172).$$

3. Against $\mathbf{p}_{\mathrm{dec}} = (0.08, 0.07, 0.80, 0.05)$, the dot product is $0.11176$, $\|\mathbf{q}_{\mathrm{att}}\|_2 \approx 0.7478$, and $\|\mathbf{p}_{\mathrm{dec}}\|_2 \approx 0.8086$, giving cosine alignment $0.11176/(0.7478 \times 0.8086) \approx \mathbf{0.1848}$; the script reports Jensen–Shannon divergence **`0.3642 nats`**.

- **Common pitfall**: Indexing frames `2–4` as 1-based entries (picking `0.06, 0.28, 0.32` instead of `0.28, 0.32, 0.20`), or omitting the `0.20` background contribution from $\mathbf{q}_{\mathrm{att}}$.
- **Engineering takeaway**. In this example, alarm frames receive `80%` of attention, yet the decoded result conflicts with the acoustic evidence. Check the attended time spans and the extracted meaning separately.

</details>

<a id="e07-15"></a>

#### E07-15 `[Challenge ★ · Mech-Interp Lab]`: ★ Causal Activation Patching and Indirect Effect $\mathrm{IE}(l)$

On `chapter07_experiments.py`'s deterministic 6-layer audio residual circuit ($d = 12$, seed `2026`, Layer-3 audio gain `1.65`), feed clean audio $\mathbf{e}_1$, corrupt audio $\mathbf{e}_2$, and text prompt $0.3\mathbf{e}_3$, scoring the logit margin $m$ between target and foil classes.

1. Prove both degenerate limits of Eq. (7-16): why $\mathrm{IE}(l) \equiv 0$ when $\mathbf{x}_{\mathrm{corrupt}} = \mathbf{x}_{\mathrm{clean}}$, and why $\mathrm{IE}_{\mathrm{norm}}(L) = 1$ when the clean and corrupt scores differ and the full final-layer stream is patched.
2. Run the script to record $m_{\mathrm{clean}}$, $m_{\mathrm{corrupt}}$, and $\mathrm{IE}_{\mathrm{norm}}(1\text{–}6)$, using marginal jumps $\Delta\mathrm{IE}_{\mathrm{norm}}(l)$ to pinpoint the core causal layer.

<details>
<summary>💡 Hint</summary>

Because $\mathrm{IE}_{\mathrm{norm}}(l)$ is cumulative, the final layer reaches `1.0` in this example with a nonzero total effect. The layer that truly writes audio evidence into the residual stream is identified by the **largest marginal jump** $\Delta\mathrm{IE}_{\mathrm{norm}}(l) = \mathrm{IE}_{\mathrm{norm}}(l) - \mathrm{IE}_{\mathrm{norm}}(l-1)$.

</details>

<details>
<summary>🔑 Key Step</summary>

When $\mathbf{x}_{\mathrm{corrupt}} = \mathbf{x}_{\mathrm{clean}}$, every hidden state is identical across both passes, so overwriting changes nothing: $m_{\mathrm{patch}}^{(l)} \equiv m_{\mathrm{corrupt}}$ and $\mathrm{IE}(l) \equiv 0$ (normalized recovery is undefined, so code returns guard `0.0` whenever the denominator magnitude is at most `1e-12`). When the total effect is nonzero, overwriting the complete residual stream at final layer $l = L$ feeds the output head the exact clean activation, forcing $m_{\mathrm{patch}}^{(L)} = m_{\mathrm{clean}}$ and $\mathrm{IE}_{\mathrm{norm}}(L) = 1.0$.

</details>

<details>
<summary>✅ Final Answer</summary>

**Step 2 · Zero-GPU 6-Layer Localization** (verified via `E07-15`): Clean and corrupt margins are $m_{\mathrm{clean}} = +1.9693$ and $m_{\mathrm{corrupt}} = -1.3541$ (total effect $3.3234$), with normalized restoration curve:

$$
\mathrm{IE}_{\mathrm{norm}}(1\text{–}6) = [0.0246,\; 0.0546,\; \mathbf{0.7191},\; 0.9346,\; 0.9646,\; 1.0000].
$$

Layer 3 contributes the dominant jump $0.7191 - 0.0546 = \mathbf{+0.6645}$, pinpointing **Layer 3** as the core cross-modal write layer; the degenerate zero-effect error is exact **`0.0`**.

- **Common pitfall**: Treating Layer 6 as the critical causal hub just because $\mathrm{IE}_{\mathrm{norm}}(6) = 1.0000$—always inspect first differences $\Delta\mathrm{IE}_{\mathrm{norm}}(l)$.
- **Parameter exploration**: Move the audio injection gain from Layer 3 to Layer 5 inside `ch07/core/interp_probing_patching.py` and verify that the peak jump shifts directly to Layer 5.

</details>

<a id="e07-16"></a>

#### E07-16 `[Challenge ★ · Mech-Interp Lab]`: ★ AudioSAE Hallucination Clamping and SARSteer Orthogonal Projection

Jointly verify both training-free representation interventions from §7.5.4:

1. **AudioSAE hallucination suppression (zero-GPU lab)**: In `chapter07_experiments.py`, 12 sparse monosemantic factors ($k = 2$ active; concept 0 is a non-speech hallucination trigger) are superposed into $\mathbb{R}^8$ ($N = 320$, seed `2026`). Train a 20D overcomplete ReLU AudioSAE ($\lambda_1 = 0.25$, 160 Adam steps) via Eq. (7-17), then clamp the hallucination latent via Eq. (7-18) at $\alpha = -0.15$ ($\gamma = 1 - \alpha = 1.15$). Record $R^2$, $L_0$, MCC, hallucination rate, and clean-speech retention.
2. **SARSteer orthogonal projection (hand-calculable!)**: In $\mathbb{R}^8$ with 3D benign subspace $\mathbf{Q}_{\mathrm{safe}} = \mathbf{I}_{8\times 3}$ (first 3 coordinates) and refusal vector $\mathbf{v}_{\mathrm{ref}} = (0.55, 0.35, 0.20, 0.70, 0.20, 0.10, 0, 0)^\top$ ($\eta = 1.0$), calculate benign-subspace Euclidean drift under naive unit steering vs. SARSteer Eq. (7-19).

<details>
<summary>💡 Hint</summary>

Part 2 takes two lines of Pythagorean norm arithmetic: naive unit steering $\hat{\mathbf{v}}_{\mathrm{ref}} = \mathbf{v}_{\mathrm{ref}}/\|\mathbf{v}_{\mathrm{ref}}\|_2$ leaks onto the first 3 coordinates by the norm of its 3D slice, whereas multiplying by $\mathbf{I} - \mathbf{Q}_{\mathrm{safe}}\mathbf{Q}_{\mathrm{safe}}^\top$ zeroes the first 3 coordinates outright.

</details>

<details>
<summary>🔑 Key Step</summary>

**Step 1 · AudioSAE Verification** (verified via `E07-16`): The trained SAE achieves reconstruction $R^2 = \mathbf{0.9628}$, mean sparsity $L_0 = \mathbf{3.638}$, and signed mean cosine correlation **`MCC = 0.9660`**. Applying residual-preserving Eq. (7-18) at $\alpha = -0.15$ ($\gamma = 1.15$) slashes non-speech hallucination triggers from `1.000` to **`0.050`** (**`95.0%`** relative cut) while keeping clean-speech retention intact at **`1.000 → 1.000`**.

</details>

<details>
<summary>✅ Final Answer</summary>

- Total norm: $\|\mathbf{v}_{\mathrm{ref}}\|_2 = \sqrt{0.55^2 + 0.35^2 + 0.20^2 + 0.70^2 + 0.20^2 + 0.10^2} = \sqrt{1.005} \approx 1.0025$;
- Norm in the first 3 benign coordinates: $\sqrt{0.55^2 + 0.35^2 + 0.20^2} = \sqrt{0.465} \approx 0.6819$;
- Naive unit steering therefore induces benign-subspace drift $0.6819 / 1.0025 \approx \mathbf{0.6802}$;
- After Eq. (7-19) orthogonal projection, $(\mathbf{I} - \mathbf{Q}_{\mathrm{safe}}\mathbf{Q}_{\mathrm{safe}}^\top)\mathbf{v}_{\mathrm{ref}} = (0, 0, 0, 0.70, 0.20, 0.10, 0, 0)^\top$, driving benign drift to exact **`0.000000`**.

- **Common pitfall**: Mixing up Eq. (7-18)'s scaling factor $\alpha$ ($\alpha = 1$ means no edit) with Figure 39(b)'s suppression strength $\gamma = 1 - \alpha$ ($\gamma = 0$ means no edit)—passing $\alpha = +1.15$ amplifies hallucinations instead of suppressing them!
- **Parameter exploration**: Sweep `scale` (implementing Eq. 7-18's $\alpha$) passed to `sae_steer_activation` inside `sae_hallucination_steering_demo` from `-0.15` to `0.0` (hard zeroing) and `-1.2` (over-inversion) to observe both $L_1$ shrinkage bleed and the over-steering clean-speech degradation elbow shown on the right of Figure 39(b).

</details>

---

## Further Reading and Primary References

1. **Perception Corpora, Pretrained Encoders & CLAP**: Gemmeke, J. F. et al. (2017), *Audio Set: An Ontology and Human-Labeled Dataset for Audio Events*, IEEE ICASSP; Kim, C. D. et al. (2019), *AudioCaps: Generating Captions for Audios in The Wild*, NAACL (`N19-1011`); Drossos, K. et al. (2020), *Clotho* ([arXiv:1910.09387](https://arxiv.org/abs/1910.09387)); Mei, X. et al. (2023), *WavCaps* ([arXiv:2303.17395](https://arxiv.org/abs/2303.17395)); Gong, Y. et al. (2021), *AST* ([arXiv:2104.01778](https://arxiv.org/abs/2104.01778)); Koutini, K. et al. (2021), *PaSST* ([arXiv:2110.05069](https://arxiv.org/abs/2110.05069)); Chen, S. et al. (2022), *BEATs* ([arXiv:2212.09058](https://arxiv.org/abs/2212.09058)); Chen, W. et al. (2024), *EAT* ([arXiv:2401.03497](https://arxiv.org/abs/2401.03497)); Elizalde, B. et al. (2022/2023), *CLAP & MS-CLAP* ([arXiv:2206.04769](https://arxiv.org/abs/2206.04769), [arXiv:2309.05767](https://arxiv.org/abs/2309.05767)); Wu, Y. et al. (2022), *LAION-CLAP* ([arXiv:2211.06687](https://arxiv.org/abs/2211.06687)).
2. **Large Audio-Language Models (LALMs) & Benchmarks**: Gong, Y. et al. (2023), *LTU & LTU-AS* ([arXiv:2305.10790](https://arxiv.org/abs/2305.10790), [arXiv:2309.14405](https://arxiv.org/abs/2309.14405)); Deshmukh, S. et al. (2023), *Pengi* ([arXiv:2305.11834](https://arxiv.org/abs/2305.11834)); Tang, C. et al. (2023), *SALMONN* ([arXiv:2310.13289](https://arxiv.org/abs/2310.13289)); Chu, Y. et al. (2023/2024), *Qwen-Audio & Qwen2-Audio* ([arXiv:2311.07919](https://arxiv.org/abs/2311.07919), [arXiv:2407.10759](https://arxiv.org/abs/2407.10759)); Xu, J. et al. (2025) / Qwen Team (2026), *Qwen3-Omni & Qwen3.5-Omni* ([arXiv:2509.17765](https://arxiv.org/abs/2509.17765), [arXiv:2604.15804](https://arxiv.org/abs/2604.15804)); Ghosh, S. et al. (2024), *GAMA* ([arXiv:2406.11768](https://arxiv.org/abs/2406.11768)); Kong, Z. et al. (2024) / Ghosh, S. et al. (2025/2026) / Goel, A. et al. (2025), *Audio Flamingo 1, 2, 3 & Next* ([arXiv:2402.01831](https://arxiv.org/abs/2402.01831), [arXiv:2503.03983](https://arxiv.org/abs/2503.03983), [arXiv:2507.08128](https://arxiv.org/abs/2507.08128), [arXiv:2604.10905](https://arxiv.org/abs/2604.10905)); Lu, K.-H. et al. (2024/2025), *DeSTA2 & DeSTA2.5-Audio* ([arXiv:2409.20007](https://arxiv.org/abs/2409.20007), [arXiv:2507.02768](https://arxiv.org/abs/2507.02768)); Dinkel, H. et al. (2025) / Sun, X. et al. (2026) / Hu, J. et al. (2026), *MiDashengLM Trilogy* ([arXiv:2508.03983](https://arxiv.org/abs/2508.03983), [arXiv:2608.11804](https://arxiv.org/abs/2608.11804), [arXiv:2610.11156](https://arxiv.org/abs/2610.11156)); KimiTeam, Ding, D. et al. (2025), *Kimi-Audio Technical Report* ([arXiv:2504.18425](https://arxiv.org/abs/2504.18425)); Xiaomi MiMo Core Team, Zhang, D. et al. (2025), *MiMo-Audio: Audio Language Models are Few-Shot Learners* ([arXiv:2512.23808](https://arxiv.org/abs/2512.23808)); Tongyi Fun Team (2025), *Fun-Audio-Chat* ([arXiv:2512.20156](https://arxiv.org/abs/2512.20156)); Liu, A. H. et al. (2025), *Voxtral* ([arXiv:2507.13264](https://arxiv.org/abs/2507.13264)); Sakshi, S. et al. (2024), *MMAU* ([arXiv:2410.19168](https://arxiv.org/abs/2410.19168)); Ma, Z. et al. (2025), *MMAR* ([arXiv:2505.13032](https://arxiv.org/abs/2505.13032)); Kumar, S. et al. (2025), *MMAU-Pro* ([arXiv:2508.13992](https://arxiv.org/abs/2508.13992)); Wang, D. et al. (2025), *MMSU* ([arXiv:2506.04779](https://arxiv.org/abs/2506.04779)); Kulkarni, A. et al. (2026), *TEMPO* ([arXiv:2608.29999](https://arxiv.org/abs/2608.29999)); Dai, Y. et al. (2026), *TAG-Bench* ([arXiv:2609.01542](https://arxiv.org/abs/2609.01542)).
3. **Speech Emotion Recognition, Paralinguistics & General Suites**: Ma, Z. et al. (2023), *emotion2vec: Self-Supervised Pre-Training for Speech Emotion Representation* ([arXiv:2312.15185](https://arxiv.org/abs/2312.15185)); Xu, Y. et al. (2023), *SECap: Speech Emotion Captioning with Large Language Model* ([arXiv:2312.10381](https://arxiv.org/abs/2312.10381)); Cheng, Z. et al. (2024), *Emotion-LLaMA* ([arXiv:2406.11161](https://arxiv.org/abs/2406.11161)); Peng, X. et al. (2026), *Emotion-LLaMAv2 and MMEVerse* ([arXiv:2601.16449](https://arxiv.org/abs/2601.16449)); Yang, Q., Bai, D., Peng, Y.-X. et al. (2025), *Omni-Emotion* ([arXiv:2501.09502](https://arxiv.org/abs/2501.09502)); An, K. et al. (2024), *FunAudioLLM* (SenseVoice, [arXiv:2407.04051](https://arxiv.org/abs/2407.04051)); Geng, X. et al. (2025), *OSUM: Advancing Open Speech Understanding Models with Limited Resources in Academia* ([arXiv:2501.13306](https://arxiv.org/abs/2501.13306)); Huang, A. et al. (2025), *Step-Audio* ([arXiv:2502.11946](https://arxiv.org/abs/2502.11946)); Yang, Q. et al. (2024), *AIR-Bench* ([arXiv:2402.07729](https://arxiv.org/abs/2402.07729)); Wang, B. et al. (2024), *AudioBench* ([arXiv:2406.16020](https://arxiv.org/abs/2406.16020)); Chen, Y. et al. (2024), *VoiceBench* ([arXiv:2410.17196](https://arxiv.org/abs/2410.17196)).
4. **Acoustic Reasoning, Inverted Scaling, Long-Context & AV Conflict Benchmarks**: Ma, Z. et al. (2025), *Audio-CoT* ([arXiv:2501.07246](https://arxiv.org/abs/2501.07246)); Xie, Z. et al. (2025), *Audio-Reasoner* ([arXiv:2503.02318](https://arxiv.org/abs/2503.02318)); Li, G. et al. (2025), *R1-AQA* ([arXiv:2503.11197](https://arxiv.org/abs/2503.11197)); Rouditchenko, A. et al. (2025) / Zhong, H. et al. (2025) / Cheng, D. et al. (2026), *Omni-R1* ([arXiv:2505.09439](https://arxiv.org/abs/2505.09439), [arXiv:2505.20256](https://arxiv.org/abs/2505.20256), [arXiv:2601.09536](https://arxiv.org/abs/2601.09536)); Wu, S., Li, C., Wang, W. et al. (2025), *Audio-Thinker* ([arXiv:2508.08039](https://arxiv.org/abs/2508.08039)); Kong, Z., Goel, A. et al. (2025), *Audio Flamingo Sound-CoT* ([arXiv:2508.11818](https://arxiv.org/abs/2508.11818)); Tian, F. et al. (2025), *Step-Audio-R1* ([arXiv:2511.15848](https://arxiv.org/abs/2511.15848)); Zhang, Y. et al. (2026), *Step-Audio-R1.5* ([arXiv:2604.25719](https://arxiv.org/abs/2604.25719)); Lin, B. et al. (2026), *StepAudio 3 Realtime* ([arXiv:2609.14005](https://arxiv.org/abs/2609.14005)); He, X. et al. (2026), *Audio-DeepThinker* ([arXiv:2604.18187](https://arxiv.org/abs/2604.18187)); Jeong, J., Ravanelli, M., Wang, Z. et al. (2026), *Audio-R1* ([arXiv:2610.34609](https://arxiv.org/abs/2610.34609)); Yang, C.-K. et al. (2025), *SAKURA* ([arXiv:2505.13237](https://arxiv.org/abs/2505.13237)); Zhao, F. et al. (2026), *HalluAudio* ([arXiv:2604.19300](https://arxiv.org/abs/2604.19300)); Ahia, O. et al. (2025), *BLAB* ([arXiv:2505.03054](https://arxiv.org/abs/2505.03054)); He, P. et al. (2025), *AudioMarathon* ([arXiv:2510.07293](https://arxiv.org/abs/2510.07293)); Ye, J. et al. (2026), *VoiceGiraffe* ([arXiv:2605.27976](https://arxiv.org/abs/2605.27976)); Gosai, A. et al. (2025), *Audio MultiChallenge* ([arXiv:2512.14865](https://arxiv.org/abs/2512.14865)); Gong, K. et al. (2024), *AV-Odyssey Bench* ([arXiv:2412.02611](https://arxiv.org/abs/2412.02611)); Hong, J. et al. (2025), *WorldSense* ([arXiv:2502.04326](https://arxiv.org/abs/2502.04326)); Zhou, Z. et al. (2025), *Daily-Omni* ([arXiv:2505.17862](https://arxiv.org/abs/2505.17862)); Li, C. et al. (2025), *OmniVideoBench* ([arXiv:2510.10689](https://arxiv.org/abs/2510.10689)).
5. **Mechanistic Interpretability, AudioSAE & Steering**: Pasad, A. et al. (2021/2022), *Layer-wise Analysis of Self-Supervised Speech Representations* ([arXiv:2107.04734](https://arxiv.org/abs/2107.04734), [arXiv:2211.03929](https://arxiv.org/abs/2211.03929)); Glazer, N. et al. (2025), *Beyond Transcription: Mechanistic Interpretability in ASR* ([arXiv:2508.15882](https://arxiv.org/abs/2508.15882)); Ma, Y. et al. (2025), *Mechanistic Interpretability of LoRA-adapted Whisper for SER* ([arXiv:2509.08454](https://arxiv.org/abs/2509.08454)); Mariotte, T. et al. (2025), *Sparse Autoencoders Make Audio Foundation Models more Explainable* ([arXiv:2509.24793](https://arxiv.org/abs/2509.24793)); Lin, W. et al. (2025), *SARSteer* ([arXiv:2510.17633](https://arxiv.org/abs/2510.17633)); Huang, T. et al. (2025), *Rebellion* ([arXiv:2511.09682](https://arxiv.org/abs/2511.09682)); Krojer, B. et al. (2026), *LatentLens* ([arXiv:2602.00462](https://arxiv.org/abs/2602.00462)); Sun, T., Lv, M., Yu, C. et al. (2026), *From Attention to Semantics: Detecting and Mitigating Sound Event Hallucinations in Large Audio-Language Models* ([arXiv:2611.25789](https://arxiv.org/abs/2611.25789)); Maghsoudi, M., Mishra, A. et al. (2026), *Causal Subspaces in Brain-to-Speech Decoders* ([arXiv:2602.01247](https://arxiv.org/abs/2602.01247), [arXiv:2609.31992](https://arxiv.org/abs/2609.31992)); Aparin, G. et al. (2026), *AudioSAE* ([arXiv:2602.05027](https://arxiv.org/abs/2602.05027)) & *Whisper Hallucination Steering* ([arXiv:2606.07473](https://arxiv.org/abs/2606.07473)); Pluth, D. et al. (2026), *Interpretability of Whisper Encodings Using SAEs* ([arXiv:2605.12225](https://arxiv.org/abs/2605.12225)); Lin, T.-E., & Lee, H.-Y. (2026), *Steering Where to Listen* ([arXiv:2606.11400](https://arxiv.org/abs/2606.11400)).
