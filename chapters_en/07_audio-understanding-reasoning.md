# Chapter 7: General Audio Understanding, SER, Reasoning & Interpretability

🌐 [简体中文](../chapters/07_audio-understanding-reasoning.md) ｜ **English**

> **Prerequisites & Dual-Track Reading Guide**: This chapter belongs to **Gate 2b** and assumes familiarity with cosine similarity, Softmax, cross-entropy, and ridge-regression linear algebra from Chapter 0, plus the acoustic front-ends and cross-modal adapters of Chapter 2. Under our dual-track layout, **§7.1–§7.4** form the required engineering core; on a first pass, readers may skip `[★★ Advanced]` **§7.5** (mechanistic interpretability and AudioSAE). This chapter contains no RL policy-gradient or group-relative advantage derivations—every verifiable-reward RL reference serves purely as a black-box interface pointing to Chapter 11 §11.4 and Appendix C §21.1. All pure-NumPy, zero-GPU experiments reside in [`chapter07_experiments.py`](../codes/chapters/ch07/chapter07_experiments.py).

Chapters 5 and 6 examined converting speech into text and generating speech from text. Yet the real auditory world extends far beyond clean read speech: a single ten-second clip may layer an approaching siren, a speaker's restrained scoff, and intensifying rain. Collapsing such a scene through ASR into plain text erases sarcastic intonation, physical causality, and exact event ordering at the text bottleneck.

This chapter builds general audio intelligence across four progressive layers. We begin with general acoustic perception and symmetric contrastive language-audio pretraining (CLAP); next dissect Large Audio-Language Models (LALMs) for captioning, QA, and their temporal blind spots; then examine speech emotion recognition (SER), paralinguistic physics, and cross-corpus failures; and subsequently diagnose "inverted scaling" in audio chain-of-thought reasoning. Finally, the advanced track opens the black box using linear probes, causal patching, and AudioSAE to trace internal auditory circuits and hallucination pathways.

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
| **EAT** | 2023, `arXiv:2311.18188` | Joint utterance- and frame-level objective with 80% inverse block masking | High-efficiency self-supervised backbone for general acoustics |

These encoders turn waveforms into dense vectors but remain confined to closed taxonomies. **Contrastive Language-Audio Pretraining (CLAP)** projects audio and text encoders onto a shared unit hypersphere, unifying open-vocabulary classification, cross-modal retrieval, and generative reward scoring as a single cosine dot product.

The CLAP family evolved through three major generations. Elizalde et al. introduced original **CLAP** (`arXiv:2206.04769`), validating symmetric contrastive cross-entropy with CNN14 and BERT over 128k pairs.

**LAION-CLAP** (`arXiv:2211.06687`) scaled to LAION-Audio-630K using HTSAT and RoBERTa, introducing **feature fusion** (combining a globally downsampled spectrogram with three local crops via attention) for variable-length audio and T5 keyword-to-caption augmentation. **MS-CLAP** (`arXiv:2309.05767`) scaled further to 4.6M audio-text pairs, serving as the zero-shot auditory front-end and scoring backbone for Pengi and Audio Flamingo.

<a name="sec-7-1-1"></a>

### 7.1.1 Five-Step Derivation: Symmetric In-Batch InfoNCE Loss and Hyperspherical Gradients

**Step 1: Information-Theoretic and Geometric Intuition**. Imagine matching $B$ vinyl records with $B$ printed liner cards in a room. Symmetric contrastive learning pulls in both directions at once: holding clip $i$, pull its true caption closer while pushing all $B-1$ distractors away; then hold caption $i$ and do the exact reverse across all clips. Normalizing every vector onto the unit hypersphere ensures semantic proximity depends purely on angular cosine, never vector magnitude.

**Step 2: Minimal Hand-Calculated Toy Example** (matching `E07-01`). Set batch size $B=2$, unit audio matrix $\hat{\mathbf{A}} = \mathbf{I}_2$, unit text rows $\hat{\mathbf{t}}_1 = (0.8, 0.6)$ and $\hat{\mathbf{t}}_2 = (0.6, 0.8)$, and temperature $T_{\mathrm{temp}} = 0.5$.

Cosine similarities are $S_{11} = S_{22} = 0.8$ and $S_{12} = S_{21} = 0.6$, yielding scaled logits $L_{11} = L_{22} = 1.6$ and $L_{12} = L_{21} = 1.2$. Row 1 Softmax puts $e^{1.6}$ over $e^{1.6} + e^{1.2}$, so audio-to-text cross-entropy is:

$$
-\ln\frac{e^{1.6}}{e^{1.6} + e^{1.2}} = \ln\!\left(1 + e^{-0.4}\right) \approx 0.513015\ \mathrm{nats}
\tag{7-1}
$$

By symmetry of $S$, text-to-audio loss is also $0.513015\ \mathrm{nats}$, giving symmetric average loss $\mathcal{L}_{\mathrm{CLAP}} = 0.513015\ \mathrm{nats}$—extracting a cross-modal mutual-information lower bound of $0.180132\ \mathrm{nats}$ below the random ceiling $\ln 2 \approx 0.693147\ \mathrm{nats}$.

**Step 3: Zero-Skip Derivation and Degenerate-Limit Checks**. Given $B$ in-batch audio embeddings $\{\mathbf{a}_i\}_{i=1}^B \subset \mathbb{R}^d$ and text embeddings $\{\mathbf{t}_j\}_{j=1}^B \subset \mathbb{R}^d$, normalize onto the unit sphere and build the $B\times B$ logit matrix $\mathbf{L}$ using temperature $T_{\mathrm{temp}} > 0$:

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

Writing Eq. `(7-3)` via log-partition functions and differentiating with respect to $L_{mn}$—using $\frac{\partial}{\partial L_{mn}}\ln\sum_k e^{L_{mk}} = P^{(a\to t)}_{mn}$ and $\frac{\partial}{\partial L_{mn}}\ln\sum_k e^{L_{kn}} = P^{(t\to a)}_{nm}$—gives a remarkably clean logit gradient:

$$
\frac{\partial \mathcal{L}_{\mathrm{CLAP}}}{\partial L_{mn}}
= \frac{1}{2B}\left(P^{(a\to t)}_{mn} + P^{(t\to a)}_{nm} - 2\delta_{mn}\right)
\tag{7-4}
$$

where $\delta_{mn}$ is the Kronecker delta. Backpropagating via the chain rule through $L = S / T_{\mathrm{temp}}$ and sphere projection $\hat{\mathbf{u}} = \mathbf{u}/\|\mathbf{u}\|_2$—whose Jacobian is $\frac{1}{\|\mathbf{u}\|_2}(\mathbf{I} - \hat{\mathbf{u}}\hat{\mathbf{u}}^\top)$—yields exact analytic gradients for raw audio embeddings and temperature:

$$
\begin{aligned}
\mathbf{g}_{\hat{\mathbf{a}}, i} &= \frac{1}{T_{\mathrm{temp}}}\sum_{j=1}^{B}\frac{\partial \mathcal{L}_{\mathrm{CLAP}}}{\partial L_{ij}}\,\hat{\mathbf{t}}_j, \qquad
\nabla_{\mathbf{a}_i}\mathcal{L}_{\mathrm{CLAP}} = \frac{\mathbf{g}_{\hat{\mathbf{a}}, i} - (\mathbf{g}_{\hat{\mathbf{a}}, i}^\top \hat{\mathbf{a}}_i)\hat{\mathbf{a}}_i}{\|\mathbf{a}_i\|_2}, \\
\frac{\partial \mathcal{L}_{\mathrm{CLAP}}}{\partial T_{\mathrm{temp}}} &= -\frac{1}{T_{\mathrm{temp}}^2}\sum_{i=1}^{B}\sum_{j=1}^{B}\frac{\partial \mathcal{L}_{\mathrm{CLAP}}}{\partial L_{ij}}\, S_{ij}
\end{aligned}
\tag{7-5}
$$

Eq. `(7-5)` exposes the geometry of hyperspherical contrastive optimization: subtracting the radial projection keeps every gradient strictly tangent to the unit sphere, rotating angular alignment without wasting updates stretching norms. In `E07-02`, analytic gradients match central finite differences to $1.62\times 10^{-9}$ (audio embeddings) and $3.75\times 10^{-8}$ (temperature).

**Degenerate-limit and mutual-information checks**:

1. **Orthogonal or high-temperature limit**: When embeddings are mutually orthogonal ($S_{ij} \equiv 0$) or $T_{\mathrm{temp}} \to +\infty$, Softmax collapses to uniform $1/B$ and loss equals exact $\ln B$. In `E07-01`, an orthogonal $B=4$ batch gives $1.386294$ with exact `0.0` error against $\ln 4$.
2. **Batch size and MI lower bound**: Formally, audio-text mutual information satisfies $I(A; T) \ge \ln B - \mathcal{L}_{\mathrm{CLAP}}$ (variational proof in Appendix C §21.3). Raising effective negative batch size $B$ directly lifts this bound, explaining why LAION-CLAP and MS-CLAP rely on large batches.
3. **Temperature sharpness trade-off**: On a well-aligned batch (`E07-02`), tightening $T_{\mathrm{temp}}$ from $0.50 \to 0.07 \to 0.02$ drives loss from $0.364548 \to 1.1\times 10^{-5} \to 0$. Yet overly small initial $T_{\mathrm{temp}}$ concentrates gradients onto a handful of hard negatives and destabilizes training, so implementations learn $\ln(1/T_{\mathrm{temp}})$ capped at an upper clamp (e.g., $\le \ln 100$).

At inference time, CLAP performs **zero-shot classification** and retrieval without fine-tuning: construct $C$ class text prototypes $\{\hat{\mathbf{t}}_c\}_{c=1}^{C}$ (e.g., `"a sound of {class}"`) and compute scaled cosine posteriors:

$$
P(c \mid \mathbf{a}) = \frac{\exp\!\left(\hat{\mathbf{a}}^\top \hat{\mathbf{t}}_c / T_{\mathrm{temp}}\right)}{\sum_{c'=1}^{C}\exp\!\left(\hat{\mathbf{a}}^\top \hat{\mathbf{t}}_{c'} / T_{\mathrm{temp}}\right)}
\tag{7-6}
$$

**Step 4: Visual Guide**.

![Figure 35: CLAP symmetric in-batch cosine similarity matrix, InfoNCE temperature sharpness, and zero-shot classification margins](../figures_en/fig35_ch07_clap_infonce_matrix.png)

In **Figure 35**, trace three connected views: bright diagonals and dark off-diagonals on the left reflect bidirectional pull-push geometry; the center curve tracks temperature $T_{\mathrm{temp}}$ sharpening loss slope; the right margin plot (`E07-03`, 6 classes) shows acoustically similar *alarm* and *siren* pinching the minimum cosine margin down to $0.3608$ (mean $0.6341$), underscoring the need for specific text prompts on confusable classes.

<a name="sec-7-1-2"></a>

### 7.1.2 The Resolution Gap Between Audio Tagging and Sound Event Detection

Why cannot clip-level contrastive retrieval replace fine-grained sound event detection? Because CLAP and clip taggers apply **global temporal pooling** at the encoder output, compressing an entire recording into one vector and erasing temporal coordinates permanently.

Experiment `E07-04` quantifies this rupture across 6 clips of 40 frames each: a framewise predictor achieves clip tagging `AP = 1.0000`, framewise SED `F1 = 1.0000`, and `IoU = 1.0000`. Switching to global max-pooling broadcast back across frames keeps clip `AP` at `1.0000` while slashing frame `F1` to `0.3158` and crashing `IoU` to `0.1875`.

> **Step 5 (Falsifiable One-Sentence Failure Boundary)**: Applying globally pooled CLAP embeddings directly to event boundary localization—or shrinking batch size $B$ far below the target acoustic ontology—preserves high clip-level mAP while causing systematic collapse in frame-level temporal IoU and fine-grained class separation margins.

---

<a name="sec-7-2"></a>

## 7.2 Large Audio-Language Models: Audio Captioning and Audio QA (SSOT: SALMONN, Qwen2-Audio, Audio Flamingo 2/3)

CLAP aligns audio and text into a single vector point—ideal for retrieval and scoring, yet incapable of open multi-turn dialogue, long-form captioning, or multi-hop audio question answering (AQA). Combining Chapter 2's auditory encoders and cross-modal adapters with LLM backbones created the **Large Audio-Language Model (LALM)** lineage.

![Figure 110: Typical LALM architecture pipeline and perception bottlenecks for audio captioning and AQA](../figures_en/fig110_concept_lalm_caption_aqa.png)

In **Figure 110**, follow the three-stage signal flow from waveform to natural-language answer: an auditory front-end produces continuous acoustic frames, an adapter downsamples and aligns dimensions, and an LLM autoregressively decodes answers conditioned on text instructions. We now examine this section's SSOT flagship architectures in detail.

<a name="sec-7-2-1"></a>

### 7.2.1 From Task Tags to Natural Instructions: Early Pioneers and Flagship SSOT Systems

Early pioneers proved that pairing an audio encoder, projector, and frozen or LoRA-tuned LLM works at scale. **LTU** (`arXiv:2305.10790`) coupled AST and a linear projector to LLaMA-7B on the 5.6M-pair OpenAQA-5M perception-to-reasoning curriculum; **LTU-AS** (`arXiv:2309.14405`) upgraded to Whisper plus a Time-and-Layer Transformer (TLTR) to cover speech and non-speech jointly.

Contemporaneous **Pengi** (`arXiv:2305.11834`) framed tagging, captioning, and QA as prefix-conditioned generation over CLAP's HTSAT encoder, while **GAMA** (`arXiv:2406.11768`) introduced a multi-layer Audio Q-Former and the CompA-R complex-reasoning suite.

Building on these foundations, four landmark architectures shaped production audio understanding:

1. **SALMONN (`arXiv:2310.13289`) — Dual-encoder complementarity and activation tuning**. Whisper excels at speech transcription yet misses environmental acoustics, while BEATs excels at non-speech and music yet cannot transcribe speech. SALMONN concatenates both encoders frame-by-frame into a window-level Q-Former (17-frame / ~$0.33\ \mathrm{s}$ windows, 1 query per window; see Chapter 2 §2.4.3) feeding a LoRA-tuned Vicuna LLM. Crucially, SALMONN uncovered **task overfitting**: after standard multitask SFT, models revert to rote ASR or brief captions on novel instructions; brief **activation tuning** on a small set of long story-generation and cross-modal reasoning samples lifts LoRA suppression and unlocks emergent auditory storytelling.
2. **Qwen-Audio & Qwen2-Audio (`arXiv:2311.07919`, `arXiv:2407.10759`) — From hierarchical tags to natural instructions**. Qwen-Audio paired Whisper-large-v2 with Qwen-7B using hierarchical task tags to prevent interference across 30+ speech, sound, and music tasks. Qwen2-Audio (8.2B, Whisper-large-v3) discarded manual tags entirely, unifying **voice chat** and **audio analysis** under plain natural-language instructions plus DPO alignment, reaching `6.93 / 10` on AIR-Bench Chat (vs. `5.70 / 10` for Gemini 1.5 Pro).
3. **Audio Flamingo 1 / 2 / 3 (`arXiv:2402.01831`, `arXiv:2503.03983`, `arXiv:2507.08128`) — Long-audio scaling and architectural simplification**. Audio Flamingo 1 introduced sliding-window MS-CLAP with gated cross-attention for in-context few-shot learning and multi-turn dialogue. Audio Flamingo 2 switched to custom long-window **AF-CLAP** and Qwen2.5-3B with a *LongAudio* curriculum stretching context from 30 s to 5 minutes. **Audio Flamingo 3 (7B)** then made an instructive architectural pivot: training a unified **AF-Whisper** encoder for speech, sounds, and music while replacing gated cross-attention with a plain **MLP projector** (injecting audio tokens directly into full LLM self-attention for deep multi-hop reasoning; Chapter 2 §2.4.5), extending context to **10-minute multi-audio inputs** with on-demand CoT and streaming `AF3-Chat`.
4. **DeSTA2.5-Audio (`arXiv:2507.02768`) — Self-generated cross-modal alignment against forgetting**. Standard audio SFT trains on answers written by external models, causing distribution shift that erodes the base LLM's text reasoning. DeSTA2.5-Audio lets the base LLM generate its own cross-modal training targets from audio metadata—building the 5M-sample **DeSTA-AQA5M** dataset from 7,000 audio hours—preserving text capabilities while reaching `66.00%` on MMAU `test-mini` at 8B scale (Table II).

**SSOT boundary note**: **Kimi-Audio** (`arXiv:2504.18425`, hybrid 12.5 Hz discrete semantic tokens + continuous Whisper features), **Qwen3-Omni / Qwen3.5-Omni** (`arXiv:2509.17765`, Thinker–Talker), and **MiMo-Audio** (`arXiv:2512.23808`, 100M+ hour patch pretraining) also lead audio understanding benchmarks; their full backbones live in Chapter 4 while their quantitative scores appear in our unified table below.

| Representative Model | Scale & Openness | Auditory Front-End & Adapter | Key Design Breakthrough & Max Context |
|---|---|---|---|
| **LTU / LTU-AS** | 7B, open | AST + Linear / Whisper + TLTR | OpenAQA-5M perception-to-reasoning curriculum; single encoder for speech + SFX |
| **SALMONN** | 7B/13B, open | Whisper + BEATs + Window Q-Former | Dual-stream acoustic complementarity + activation tuning curing task overfitting |
| **Qwen2-Audio** | 8.2B, open | Whisper-v3 + Pooled Linear | Drops manual tags; plain natural language unifies voice chat & analysis (30 s window) |
| **Audio Flamingo 2** | 3B, open | Long-window AF-CLAP + Gated Cross-Attn | Long-window curriculum extending reasoning from 30 s to 5 min |
| **Audio Flamingo 3** | 7B, open | Unified AF-Whisper + Lightweight MLP | Returns to full-layer self-attention; 10 min multi-audio + on-demand thinking |
| **DeSTA2.5-Audio** | 8B, open | Whisper + Q-Former connector | Base-LLM self-generated DeSTA-AQA5M alignment curbing text forgetting |

<a name="sec-7-2-2"></a>

### 7.2.2 General Audio Understanding and Reasoning Leaderboards (2025–2026 Snapshot)

Under our eight-element reporting discipline and Audio Evaluation Red Lines, reading audio benchmarks requires watching **MMAU version and split drift** closely. Original MMAU (`arXiv:2410.19168`) has 1,000 four-way multiple-choice items in `test-mini` (333 sound / 334 music / 333 speech) and 9,000 in full `test`; label fixes later produced **`MMAU-v05.15.25`**, and papers mix direct decoding with `+Think` modes. For example, `Qwen2.5-Omni-7B` reports `65.60%` in its paper, `64.4%` under the MiMo-Audio harness, and `71.0%–71.5%` on community `v05.15.25` re-evaluations.

The table below preserves exact splits and primary sources (snapshot as of December 2026; benchmark construction and anti-gaming rules live in Chapter 13):

| Model | Scale & Access | MMAU (%) $\uparrow$ | MMAU-Pro (%) $\uparrow$ | MMAR (%) $\uparrow$ | VoiceBench $\uparrow$ | Primary Source & Split Notes |
|---|---|---|---|---|---|---|
| **Qwen3.5-Omni-Plus** | Closed API | **82.2** (test-mini) | N/A | 80.0 | **93.1** | Qwen3.5-Omni Report Tab. 5 |
| **Gemini 3.1 Pro** | Closed API | 81.1 (test-mini) | **68.5–72.2** | **83.7** | 88.9 | Qwen3.5 Report Tab. 5; benchlm.ai |
| **Gemini 2.5 Pro** | Closed API | 77.4 (Step-R1 Tab. 1) | N/A | 74.7 | 89.6 | `2511.15848`; MMAR official; `2509.17765` |
| **GPT-4o Audio** | Closed API | 72.9 (MiMo Tab.) | 67.4 (MiMo Tab.) | 63.5 | 86.8 | `2512.23808`; MMAR; benchlm.ai |
| **Qwen3-Omni-30B-A3B-Think** | 30B MoE open | 77.5–77.6 (v05.15.25) | N/A | **66.4** | **89.5** | `arXiv:2509.17765` Tab. 7 |
| **Qwen3-Omni-30B-A3B-Inst** | 30B MoE open | 76.5 (v05.15.25) | **62.9** | N/A | 85.5 | `arXiv:2509.17765`; benchlm.ai |
| **Step-Audio-R1** | Open reasoning | **77.7** (Step-R1 Tab. 1) | N/A | N/A | N/A | `2511.15848` (Big-Bench Audio S2T 98.7%) |
| **MiMo-Audio-7B-Instruct** | 7B open | 59.2 (orig) / 81.68 (v05.15) | 56.8 (self) | N/A | N/A | `arXiv:2512.23808`; MMAU board |
| **Audio Flamingo 3 (7B)** | 7B open | 73.30 / **74.26** (+Think) | 51.7 | 60.1 (+Think) | N/A | `arXiv:2507.08128` (test-mini) |
| **Kimi-Audio-7B-Instruct** | ~7B open | 68.20 (self) / 70.2 (MiMo) | 46.6–48.3 | N/A | 76.93 | `arXiv:2504.18425`; `2512.23808` |
| **Qwen2.5-Omni-7B** | 7B open | 65.60 (self) / 71.0 (v05.15) | 52.2 | 56.7 | 74.12 | `arXiv:2503.20215`; benchlm.ai |
| **DeSTA2.5-Audio (8B)** | 8B open | 66.00 (self Tab. II) | N/A | N/A | N/A | `arXiv:2507.02768` |

![Figure 36: Open-source and proprietary LALM capabilities across MMAU, MMAU-Pro, and MMAR](../figures_en/fig36_ch07_mmau_mmar_leaderboard.png)

Two structural trends stand out in **Figure 36**. First, while open 7B models exceed 73%–78% on original MMAU, they still lag frontier closed and large MoE models by 10–20 percentage points on shortcut-resistant **MMAU-Pro** (`arXiv:2508.13992`) and 1,000-question multi-hop **MMAR** (`arXiv:2505.13032`). Second, enabling thinking boosts complex reasoning (Audio Flamingo 3 rises from `73.30%` to `74.26%` on MMAU `test-mini` and hits `60.1%` on MMAR), yet raises the stakes for acoustic grounding.

<a name="sec-7-2-3"></a>

### 7.2.3 Three Structural Perception Blind Spots: Temporal Blindness, Counting Collapse, and Polyphonic Hallucination

Even LALMs clearing 75% on MMAU routinely stumble on three basic physical perception tests, prompting targeted diagnostic suites such as **TEMPO** (`arXiv:2608.29999`, atomic timestamp tokens and wall-clock encoding), **TAG-Bench** (`arXiv:2609.01542`, fine onset/offset grounding), and **TEROS** (event reference reasoning with silence controls):

1. **Temporal Ordering Blindness**. Consider one clip with event $A$ (high-frequency alarm) followed by event $B$ (low-mid chime), and a reversed clip $B \to A$. Any front-end applying global temporal average pooling ("acoustic bag of frames") produces identical representations by commutativity of addition:

$$
\bar{\mathbf{x}}_{A\to B} = \frac{1}{T}\sum_{\ell=1}^{T}\mathbf{x}_{A\to B}[\ell]
= \frac{1}{T}\sum_{\ell=1}^{T}\mathbf{x}_{B\to A}[\ell] = \bar{\mathbf{x}}_{B\to A}
\tag{7-7}
$$

In `E07-05`, splitting `ch07_temporal_order_ab_vs_ba.wav` at 1.2 s into $A\to B$ and $B\to A$ yields a globally pooled cosine similarity of **`1.000000`** (total order blindness), whereas preserving frame order yields cosine similarity `0.0001` and cleanly flips the low-vs-high centroid time delta (`+0.4112 s` vs. `-0.6488 s`).

2. **Rapid Transient Counting Collapse**. When 5 knocks, gunshots, or alarm pulses ($35\ \mathrm{ms}$ wide) strike every $110\ \mathrm{ms}$, downsampling $100\ \mathrm{Hz}$ spectra to $12.5\ \mathrm{Hz}$ ($80\ \mathrm{ms}$ stride) or a $3\ \mathrm{Hz}$ Q-Former window (~$330\ \mathrm{ms}$) averages out the silent valleys between pulses. In `E07-06`, the true count of 5 reads **5** at $100\ \mathrm{Hz}$ and $50\ \mathrm{Hz}$, collapses to **2** at $12.5\ \mathrm{Hz}$, and merges into **1** at $3\ \mathrm{Hz}$.

3. **Polyphonic Superposition and Hallucination**. Unlike visual scenes where foreground objects occlude background pixels, sound waves **superpose linearly** on the microphone diaphragm: $x(t) = \sum_m s_m(t)$. When speech overlaps an alarm or rain overlaps wind chimes, coarse adapters and strong text priors either drop the background source or hallucinate thunder and car horns out of broadband rain noise.

Audition the three shared-gain clips below (`SHARED_EXPORT_GAIN = 0.55`, no per-file peak normalization; lower volume first) to hear polyphonic superposition and $A\to B$ vs. $B\to A$ ordering directly:

| Listening Clip (2.400 s, 16 kHz mono) | RMS Level (dBFS) | Peak Level (dBFS) | Physical Mechanism & Listening Cue |
|---|---|---|---|
| [ch07_scene_alarm_plus_voice.wav](../codes/chapters/ch07/audio/ch07_scene_alarm_plus_voice.wav) | $-20.427$ | $-5.917$ | Polyphonic mix: speech formants overlaid with 5 high-frequency dual-tone alarm pulses |
| [ch07_scene_rain_plus_chime.wav](../codes/chapters/ch07/audio/ch07_scene_rain_plus_chime.wav) | $-20.119$ | $-6.303$ | Polyphonic scene: steady broadband rain overlaid with 4 decaying harmonic wind chimes |
| [ch07_temporal_order_ab_vs_ba.wav](../codes/chapters/ch07/audio/ch07_temporal_order_ab_vs_ba.wav) | $-19.110$ | $-7.058$ | Temporal pair: alarm-then-chime in half 1 vs. chime-then-alarm in half 2 (`E07-05` pooled cosine 1.0) |

> **Failure Boundary**: Whenever an LALM uses pooling or windowed adapters wider than inter-event gaps, even fluent clip-level captioning cannot prevent systematic errors on rapid repetition counting ($f_r < 2 / \Delta t_{\mathrm{event}}$) and sub-second temporal ordering.

---

<a name="sec-7-3"></a>

## 7.3 Speech Emotion Recognition and Paralinguistics (SSOT: Emotion2Vec, Emotion-LLaMA, Omni-Emotion)

The same words "Great job" signal praise with a bright rising contour and sarcasm when spoken low and drawn out; "I'm fine" delivered with vocal tremor and long pauses betrays suppressed anxiety. Everything conveyed beyond literal words belongs to **paralinguistics**: emotion, pragmatic attitude (sarcasm, hesitation, confidence), non-verbal vocalizations (laughter, sighs, sobs, coughs), and prosodic dynamics (rate, stress, pitch contour, loudness).

<a name="sec-7-3-1"></a>

### 7.3.1 Categorical vs. Dimensional Taxonomies and Core Acoustic Correlates

Psychology and speech engineering rely on two complementary annotation frameworks:

- **Categorical Taxonomy**: assigns utterances to mutually exclusive classes such as Ekman's six basic emotions or IEMOCAP's standard four-class split (neutral, happy, angry, sad). Intuitive to label and score, yet unable to capture blended states or intensity gradients.
- **Dimensional VAD Space**: maps every utterance into continuous **Valence** (negative to positive), **Arousal** (calm to excited), and **Dominance** (submissive to controlling). Acoustic studies consistently show that **arousal** correlates tightly with pitch, rate, and energy, whereas **valence** typically requires linguistic context or facial cues.

Physically, subglottal air pressure, vocal-fold tension, and vocal-tract stiffness manifest in five measurable prosodic correlates:

1. **Fundamental Frequency & Jitter ($f_0$ Mean/Std/Range & Jitter)**: higher vocal-fold tension raises mean $\bar{f}_0$ and widens dynamic range $\sigma_{f_0}$; trembling or hesitant phonation elevates frame-to-frame relative pitch perturbation (Jitter):

$$
\mathrm{Jitter}_{\mathrm{rel}} = \frac{1}{|\mathcal{V}_{\mathrm{pair}}|\,\bar{f}_0}\sum_{\ell \in \mathcal{V}_{\mathrm{pair}}} \left|f_0[\ell+1] - f_0[\ell]\right|
\tag{7-8}
$$

2. **Loudness Envelope & Shimmer**: high-arousal states (excitement, anger) produce higher RMS sound pressure and energy variance; adjacent amplitude perturbation $\mathrm{Shimmer}_{\mathrm{rel}}$ tracks glottal closure stability.
3. **Pause Ratio**: fraction of frames falling more than $18\ \mathrm{dB}$ below peak energy, $r_{\mathrm{pause}} = 1 - \frac{1}{L}\sum_{\ell=1}^{L}\mathbb{I}[E_{\mathrm{dB}}[\ell] \ge E_{\max} - 18]$, highly diagnostic of hesitation, fatigue, and cognitive load.
4. **Speaking Rate**: syllable-nucleus local maxima per second ($\mathrm{Hz}$) extracted from the smoothed short-time RMS envelope.
5. **Spectral Centroid**: power-weighted center frequency measuring timbral brightness—tense high-arousal phonation boosts upper harmonics and shifts centroid upward:

$$
f_{\mathrm{cent}}[\ell] = \frac{\sum_{k=0}^{N_{\mathrm{fft}}/2} f_k\, |X[k, \ell]|^2}{\sum_{k=0}^{N_{\mathrm{fft}}/2} |X[k, \ell]|^2 + \epsilon}
\tag{7-9}
$$

> **Minimal Operational Metric Box (SER Evaluation; full rules in Chapter 13)**: Emotion corpora are heavily imbalanced (neutral often exceeds 50%). Letting $N_c$ and $\mathrm{TP}_c$ denote class-$c$ support and true positives, **Weighted Accuracy (WA)** equals micro-average accuracy $\frac{\sum_c \mathrm{TP}_c}{\sum_c N_c}$, which majority classes easily inflate; **Unweighted Accuracy (UA)** equals macro-average recall $\frac{1}{C}\sum_{c=1}^{C}\frac{\mathrm{TP}_c}{N_c}$; **Macro-F1** averages per-class F1. Cross-corpus SER evaluations must always report UA and Macro-F1, never WA alone.

The three listening clips below share identical four-vowel phonetic content and unified export gain `0.55`, varying only prosodic physics (measured directly from the waveforms in `E07-07`):

| Listening Clip (2.400 s, 16 kHz) | RMS / Peak (dBFS) | $\bar{f}_0$ (Hz) | Rate (Hz) | Pause Ratio | Centroid (Hz) | Paralinguistic Signature |
|---|---|---|---|---|---|---|
| [ch07_ser_excited_fast.wav](../codes/chapters/ch07/audio/ch07_ser_excited_fast.wav) | $-16.972$ / $-5.811$ | $251.34$ | $4.58$ | $0.000$ | $1523.6$ | High-arousal excited: high pitch, fast tempo, bright upper spectrum |
| [ch07_ser_calm_slow.wav](../codes/chapters/ch07/audio/ch07_ser_calm_slow.wav) | $-21.815$ / $-8.662$ | $129.98$ | $2.08$ | $0.211$ | $674.7$ | Low-arousal calm: steady low pitch, slow pace, natural breath pauses |
| [ch07_ser_hesitant_pause.wav](../codes/chapters/ch07/audio/ch07_ser_hesitant_pause.wav) | $-24.513$ / $-8.975$ | $167.16$ | $1.67$ | $0.557$ | $924.6$ | Hesitant: over half silent pauses, jitter `0.0116`, subtle final rise |

<a name="sec-7-3-2"></a>

### 7.3.2 Flagship Emotion and Paralinguistic Systems (SSOT)

Speech emotion understanding has shifted decisively from handcrafted OpenSMILE features plus shallow heads to self-supervised emotional backbones and multimodal reasoning LLMs:

1. **emotion2vec (`arXiv:2312.15185`) — Universal self-supervised emotion representation**. Adapting data2vec 2.0 online teacher-student distillation to unlabeled emotional speech, it jointly optimizes an **utterance-level global emotion loss** and a **frame-level local context loss**. Unlike phoneme-centric HuBERT or WavLM, emotion2vec explicitly preserves global paralinguistic dynamics, establishing the linear-probe standard across speech emotion, song emotion, sarcasm, and laughter detection.
2. **SECap (`arXiv:2312.10381`) — Lexical-disentangled speech emotion captioning**. To move past fixed class sets without letting the LLM cheat from literal words, SECap inserts a **Q-Former Bridge-Net** between HuBERT and LLaMA trained with **mutual-information minimization and contrastive alignment** to strip lexical content and describe pure acoustic emotion in free-form text.
3. **Emotion-LLaMA & Emotion-LLaMA v2 (`arXiv:2406.11161`, `arXiv:2601.16449`) — Multimodal emotional reasoning**. Projects speech encoders (HuBERT / Qwen-Audio) alongside multi-view visual encoders (MAE / VideoMAE / FaceXFormer) into an instruction-tuned LLaMA, outputting both emotion labels and causal explanations linking vocal urgency and furrowed brows to anger rather than surprise.
4. **Omni-Emotion (`arXiv:2501.09502`) — Micro-expression and paralinguistic dialogue understanding**. Integrates a dedicated paralinguistic encoder and FaceXFormer micro-expression encoder inside a video MLLM to infer speaker intent, implicit attitude, and subtle affective shifts in natural conversational video.

General omni models—including Qwen2-Audio (`arXiv:2407.10759`), SenseVoice (`arXiv:2407.04051`), OSUM (`arXiv:2501.13306`), and Step-Audio (`arXiv:2502.11946`)—likewise incorporate emotion, gender, age, laughter, and crying tags natively (their primary backbones and ASR details reside in Chapters 4 and 5).

<a name="sec-7-3-3"></a>

### 7.3.3 Two Core Engineering Traps: Cross-Corpus Domain Shift and Text-Shortcut Dominance

High offline SER scores routinely shrink dramatically in production due to two quantitatively verifiable structural failures.

**Trap 1: Cross-Corpus Domain Shift**. Major emotion datasets differ sharply in recording protocol: **IEMOCAP** features studio close-talk acted improvisations at high SNR; **MELD** draws from the sitcom *Friends* with laugh tracks and theatrical delivery; **MSP-Podcast** samples natural podcasts with subtle affect and diverse microphones. Systematic evaluations in **EmoBox** show that strong in-domain classifiers routinely lose 15–30 UA points when transferred across corpora.

A primary driver is **baseline shift and channel scaling**: corpora differ systematically in mean pitch, gain, and baseline speaking rate, invalidating fixed decision boundaries. Experiment `E07-08` reproduces this in an imbalanced 4D prosody space: in-domain performance hits `WA = 0.9152` / `UA = 0.8875`; naive transfer under target shift and scaling crashes to `WA = 0.6970` / `UA = 0.7042`; simply applying **corpus- or speaker-level z-normalization** without retraining recovers `UA = 0.8819` (`WA = 0.9152`).

**Trap 2: Text-Shortcut Dominance and Sarcasm Blindness**. Pretrained LLMs carry overwhelming lexical priors. When literal text ("What a brilliant job!") clashes with acoustic tone (angry scoff), model combined logits as a convex blend of acoustic evidence $\mathbf{z}_{\mathrm{aud}}$ and text prior $\mathbf{z}_{\mathrm{txt}}$: $\mathbf{z}(\alpha) = (1 - \alpha)\mathbf{z}_{\mathrm{aud}} + \alpha\mathbf{z}_{\mathrm{txt}}$.

Let the acoustic margin for true class $c_a$ and text-shortcut margin for lexical class $c_t$ be $\Delta_a = z_{\mathrm{aud}, c_a} - z_{\mathrm{aud}, c_t} > 0$ and $\Delta_t = z_{\mathrm{txt}, c_t} - z_{\mathrm{txt}, c_a} > 0$. Setting $z_{c_a}(\alpha) = z_{c_t}(\alpha)$ yields the **exact critical weight** where text hijacks acoustic reality:

$$
(1 - \alpha^*)\,\Delta_a = \alpha^*\,\Delta_t
\quad\Longrightarrow\quad
\alpha^* = \frac{\Delta_a}{\Delta_a + \Delta_t}
\tag{7-10}
$$

In `E07-09`, angry acoustic margin $\Delta_a = 2.4 - (-0.8) = 3.2$ against flattering lexical margin $\Delta_t = 3.0 - (-1.0) = 4.0$ yields exact flip threshold $\alpha^* = 3.2 / 7.2 = 4/9 \approx 0.4444$. At $\alpha=0.35$, the model catches angry sarcasm; by $\alpha=0.50$, literal text hijacks prediction to "happy." Remedies include SECap's MI disentanglement, contrastive same-text/opposite-emotion pairs, and prompting models to describe raw prosody before judging sentiment.

![Figure 37: SER prosodic feature separation, cross-corpus domain-shift confusion matrices, and text-shortcut sarcasm flip threshold](../figures_en/fig37_ch07_ser_prosody_confusion.png)

In **Figure 37**, compare all three panels: clean 3D prosodic separation (left), majority-class collapse under raw transfer restored by z-norm (center), and the sharp posterior crossover around $\alpha^* = 0.4444$ (right).

> **Failure Boundary**: In cross-corpus or open-mic deployment, omitting speaker-level prosodic z-normalization and same-text/opposite-affect contrastive training triggers over 15-point UA drops on unseen speakers and high-confidence misclassifications of sarcasm as literal sentiment.

---

<a name="sec-7-4"></a>

## 7.4 Acoustic Reasoning (Audio CoT) and the "Inverted Scaling" Phenomenon (SSOT: Step-Audio-R1, Audio-R1, R1-AQA)

Test-time compute scaling with long chain-of-thought traces (`<think>...</think>`) transformed math and coding LLMs. Porting the same recipe to audio hit an unexpected wall rarely seen in text: letting audio models think longer often **lowered** accuracy instead of raising it. This section examines why acoustic reasoning is fundamentally harder than text reasoning, why long CoT triggers **inverted scaling**, and how flagship systems restore acoustic grounding.

> **SSOT Boundary Notice**: This section focuses strictly on acoustic reasoning mechanisms, data construction, inverted-scaling dynamics, and conceptual modality-grounded filtering. All RL policy-gradient objectives (GRPO, RLVR, GSPO), group-relative advantage $\hat{A}_j$ derivations, and reward-hacking defenses act here solely as a **black-box verifiable-answer optimization interface** defined in full in Chapter 11 §11.4 and Appendix C §21.1.

<a name="sec-7-4-1"></a>

### 7.4.1 Why Acoustic Reasoning Is Harder Than Text Reasoning, and Early 2025 Exploration

Text reasoning operates on discrete, unambiguous symbols. Acoustic reasoning must anchor symbolic logic onto continuous, overlapped, noisy physical sound fields across five unique hurdles:

1. **Continuous sub-second ordering**: judging whether a siren peaked before or after the second glass shatter demands precise cross-second timestamps.
2. **Overlapped transient counting**: as `E07-06` proved, coarse temporal downsampling silently merges rapid pulses.
3. **Polyphonic cocktail-party separation**: instruments, voices, and ambience superpose linearly without visual pixel boundaries.
4. **Physical and causal acoustics**: inferring wood vs. metal from impact decay, cathedral vs. closet from reverberation time, vehicle approach vs. recession from Doppler shift, and physical causality from screeching brakes to impact.
5. **Paralinguistic and music-theory reasoning**: detecting sarcasm, hesitation, chord progressions, modulations, and meter—all absent from plain transcripts.

Early audio chain-of-thought and verifiable-reward explorations mapped out this terrain:

- **Audio-CoT (`arXiv:2501.07246`)**: systematically tested zero-shot and structured audio CoT, finding gains on multi-hop problems alongside added hallucinations on simple perceptual questions.
- **Audio-Reasoner (`arXiv:2503.02318`)**: built the 1.2M-sample **CoTA** corpus on `Qwen2-Audio-Instruct`, enforcing a four-stage structured trace (plan -> detailed auditory caption -> reasoning -> summary) with early test-time scaling gains on MMAU and AIR-Bench.
- **R1-AQA (`arXiv:2503.11197`)**: connected a verifiable-answer RL black-box interface (Chapter 11 §11.4) to `Qwen2-Audio-7B-Instruct` using only ~38k QA pairs, jumping to **`64.5%`** on MMAU `test-mini` above SFT—yet carefully noting that **longer free-form reasoning traces did not reliably beat concise direct answers**.
- **Ke-Omni-R & Audio-Thinker (`arXiv:2508.08039`)**: Ke-Omni-R capped internal thinking on Qwen2.5-Omni-7B around ~50 words to curb drift; Audio-Thinker introduced adaptive gating to skip thinking on trivial perception while engaging deep reasoning on multi-hop questions.
- **Disambiguating three `Omni-R1` papers**: `arXiv:2505.09439` revealed that pure text-only verifiable RL transfers substantial gains to audio LMs, exposing heavy text-shortcut reliance; `arXiv:2505.20256` pairs global-coarse and local-fine dual systems for audio-visual reasoning; `arXiv:2601.09536` explores unified multimodal generative reasoning.
- **Audio Flamingo Sound-CoT (`arXiv:2508.11818`)**: built an automated sound-reasoning pipeline yielding 1.24M `AF-CoT-Train` samples and `AF-Reasoning-Eval` anchored to acoustic evidence.

<a name="sec-7-4-2"></a>

### 7.4.2 Five-Step Dissection: Inverted Scaling and Textual Surrogate Reasoning

Why did early models like R1-AQA grow less accurate as thoughts grew longer? **Step-Audio-R1** (`arXiv:2511.15848`) named this pathology **Inverted Scaling** and diagnosed its mechanism as **Textual Surrogate Reasoning**: because the LLM backbone is overwhelmingly shaped by text pretraining, extending `<think>` fills the context with self-generated fluent text tokens that rapidly dilute cross-modal attention. The model stops looking back at raw audio embeddings, invents a plausible internal "transcript or scene script," and spends hundreds of tokens reasoning rigorously over that fabricated text surrogate!

**Step 1: Attention-Dilution Intuition**. Picture the audio prefix as $T_a$ slightly blurry spectrogram evidence cards on a desk. Every generated `<think>` token adds a crisp, high-affinity handwritten note card. As the stack of notes grows taller, attention lingers ever less on the original audio cards until the model argues solely with its own notes.

**Step 2: Minimal Hand-Calculated Toy Example**. Let a 16-second clip at $12.5\ \mathrm{Hz}$ occupy $T_a = 200$ audio tokens. Suppose self-generated text keys hold an average logit advantage $\Delta_{\mathrm{mod}} = 1.6$ over cross-modal audio keys plus autoregressive echo drift $\lambda_{\mathrm{echo}} = 0.004$ per step $s$:

- At $s = 1$ (start of thinking): text mass is $1 \times e^{1.604} \approx 4.97$, keeping audio attention at $200 / (200 + 4.97) \approx 97.6\%$.
- At $s = 60$: text mass climbs to $60 \times e^{1.84} \approx 377.8$, cutting single-step audio attention to $200 / (200 + 377.8) \approx 34.6\%$.
- At $s = 500$ (tail of long CoT): text mass explodes to $500 \times e^{3.6} \approx 18{,}299$, collapsing audio attention to just **$1.08\%$**!

**Step 3: Zero-Skip Model and Degenerate-Limit Checks**. Denote per-step decoder attention on the $T_a$ audio keys by $A_{\mathrm{aud}}(s)$ and mean acoustic grounding across a length-$L_{\mathrm{cot}}$ trace by $\bar{A}_{\mathrm{aud}}(L_{\mathrm{cot}})$:

$$
A_{\mathrm{aud}}(s) = \frac{T_a}{T_a + s\,\exp\!\left(\Delta_{\mathrm{mod}} + \lambda_{\mathrm{echo}} s\right)}, \qquad
\bar{A}_{\mathrm{aud}}(L_{\mathrm{cot}}) = \frac{1}{L_{\mathrm{cot}}}\sum_{s=1}^{L_{\mathrm{cot}}} A_{\mathrm{aud}}(s)
\tag{7-11}
$$

Meanwhile, extra thinking yields diminishing pure-logic gain $G(L_{\mathrm{cot}}) = 1 - \exp(-L_{\mathrm{cot}} / L_0)$. Let fully grounded accuracy be $p_{\mathrm{ideal}}(L_{\mathrm{cot}}) = p_0 + \Delta p_{\mathrm{reason}}\, G(L_{\mathrm{cot}})$ and ungrounded text-surrogate accuracy drop to $p_{\mathrm{surr}} < p_0$. Given effective grounding probability $g(L_{\mathrm{cot}})$, expected accuracy is:

$$
\mathrm{Acc}(L_{\mathrm{cot}}) = g(L_{\mathrm{cot}})\, p_{\mathrm{ideal}}(L_{\mathrm{cot}}) + \left(1 - g(L_{\mathrm{cot}})\right) p_{\mathrm{surr}}
\tag{7-12}
$$

Check both asymptotic regimes of Eqs. `(7-11)` and `(7-12)`:

1. **Short-chain regime ($L_{\mathrm{cot}} \ll L_0$)**: $\bar{A}_{\mathrm{aud}} \approx 1$, so positive logic gain $G(L_{\mathrm{cot}})$ dominates and accuracy climbs.
2. **Long-chain regime ($L_{\mathrm{cot}} \to \infty$)**: For naive ungrounded models, $g_{\mathrm{naive}}(L_{\mathrm{cot}}) = \bar{A}_{\mathrm{aud}}(L_{\mathrm{cot}}) \to 0$, pulling $\mathrm{Acc}_{\mathrm{naive}}(L_{\mathrm{cot}}) \to p_{\mathrm{surr}} < p_0$—past peak $L^*$, accuracy falls monotonically, **reproducing inverted scaling exactly**. Conversely, maintaining an acoustic-grounding floor $g_{\mathrm{MGRD}}(L_{\mathrm{cot}}) \ge g_{\mathrm{floor}}$ lets $G(L_{\mathrm{cot}}) \to 1$ drive accuracy monotonically toward $g_{\mathrm{floor}}(p_0 + \Delta p_{\mathrm{reason}}) + (1 - g_{\mathrm{floor}})p_{\mathrm{surr}}$, flipping inverted scaling into positive test-time scaling.

In `E07-10` and `E07-11` ($T_a=200$, $\Delta_{\mathrm{mod}}=1.6$, $\lambda_{\mathrm{echo}}=0.004$), mean audio attention drops from `0.7964` at $L=20$ to `0.1381` at $L=500$. Naive accuracy peaks at $L^* = 40$ (**`0.6613`**) and slides to **`0.5044`** at $L = 400$ (a $15.69$-point drop); with acoustic grounding enforced, $L = 400$ climbs monotonically to **`0.8100`** (**`+30.55` points** over naive long CoT).

**Step 4: Visual Guide**.

![Figure 38: Audio attention decay under CoT length scaling and inverted scaling vs. MGRD positive scaling](../figures_en/fig38_ch07_audio_cot_inverted_scaling.png)

![Figure 111: Conceptual diagram of textual surrogate reasoning causing inverted scaling and MGRD modality-grounded filtering](../figures_en/fig111_concept_inverted_scaling_mgrd.png)

Read **Figure 38** and **Figure 111** side by side: Figure 38 plots Eq. `(7-11)` attention collapse (left) and the turnover past $L^* = 40$ (right), while Figure 111 traces how modality-grounded filtering detects and discards lucky text-surrogate shortcuts.

<a name="sec-7-4-3"></a>

### 7.4.3 Three SSOT Solutions to Inverted Scaling: Step-Audio-R1, Audio-DeepThinker, and Audio-R1

Three landmark architectures broke inverted scaling via modality-grounded filtering, cold-start-free emergence, and free self-supervised verifiable rewards:

1. **Step-Audio-R1 (`arXiv:2511.15848`) — Modality-Grounded Reasoning Distillation (MGRD)**. Pairs a frozen Qwen2 audio encoder with **Qwen2.5-32B**. Rather than blindly extending CoT, **MGRD** inserts a conceptual **acoustic-grounding filter** inside iterative refinement: candidate traces must pass not only black-box answer verification (Chapter 11 §11.4), but also discard "lucky text-surrogate" traces that guessed correctly without relying on raw acoustic evidence. In `E07-12`, out of 20 candidate traces (12 correct, including 5 low-grounding surrogates), MGRD filtering removes all 5 shortcuts and raises mean grounding from `0.5967` to `0.8171`.

Under an identical evaluation harness (`arXiv:2511.15848` Table 1, speech-to-text reasoning suite), Step-Audio-R1 reverses inverted scaling, surpassing Gemini 2.5 Pro and approaching Gemini 3 Pro:

| Identical-Harness Models (`2511.15848` Tab. 1, %) | 5-Task Avg $\uparrow$ | Big-Bench Audio (S2T) | Spoken MQA | MMSU | MMAU | Wild Speech |
|---|---|---|---|---|---|---|
| **Step-Audio 2** (non-reasoning baseline) | 68.3 | 59.1 | 88.8 | 64.3 | 78.0 | 51.1 |
| **Gemini 2.5 Pro** (closed ref) | 81.5 | 96.1 | 94.8 | 79.3 | 77.4 | 60.0 |
| **Step-Audio-R1** (open MGRD flagship) | **83.6** | **98.7** | 95.2 | 75.9 | 77.7 | 70.6 |
| **Gemini 3 Pro** (closed frontier) | **85.1** | 92.1 | **95.3** | **82.9** | **78.9** | **76.4** |

Follow-up *Step-Audio-R1.5* extends this to asynchronous "listen-think-speak" streaming, connecting to Chapter 9's dual-speed full-duplex dialogue systems.

2. **Audio-DeepThinker (`arXiv:2604.18187`) — Progressive emergence without CoT cold start**. Avoiding expensive synthetic CoT SFT cold starts, Audio-DeepThinker uses a two-stage progressive verifiable-reward curriculum (black-box RL interface in Chapter 11) to elicit acoustic thinking from **zero synthetic CoT SFT**. Internal circuit analysis further reveals that alignment preserves lower acoustic perception while reshaping upper-layer MoE expert routing.
3. **Audio-R1 (`arXiv:2610.34609`) — Self-supervised acoustics as free verifiable rewards**. Because labeled acoustic reasoning data is scarce, Audio-R1 turns three classic self-supervised acoustic tasks—**Identity Detection**, **Masked Region Inpainting**, and **Temporal Ordering**—into zero-annotation, zero-judge verifiable QA rewards! Forced to inspect raw physical signals to solve these hard tasks, the model transfers acoustic reasoning zero-shot to unseen AQA benchmarks.

> **Step 5 (Falsifiable One-Sentence Failure Boundary)**: Filtering or optimizing audio CoT solely on final-answer correctness—without acoustic-grounding constraints or silence/order counterfactual checks—triggers textual surrogate drift past ~100 reasoning tokens and drops multi-hop accuracy below short-thinking baselines.

---

<a name="sec-7-5"></a>

## 7.5 [★★ Advanced] Mechanistic Interpretability for Audio LMs: Probing, Causal Patching, and AudioSAE

> **Dual-Track Note**: Aimed at advanced readers and researchers investigating internal audio-LM circuits, hallucination mechanisms, and retraining-free inference steering. On a first pass through core engineering, skip straight to §7.6.

Earlier sections diagnosed external LALM pathologies: why layer choice governs phoneme vs. emotion accuracy, why models attend to the right frame yet hallucinate a wrong sound, why Whisper hallucinates captions on silence, and why text refusal vectors fail against audio jailbreaks. **Mechanistic interpretability** tools—layerwise linear probes, Logit Lens / LatentLens, causal activation patching, and Audio Sparse Autoencoders (AudioSAE)—now let us inspect and surgically repair audio models like circuit boards.

<a name="sec-7-5-1"></a>

### 7.5.1 Layerwise Linear Probing: Acoustic-to-Semantic Gradient and Deep Speaker Re-emergence

**Step 1: Readability Intuition**. Given an $L$-layer encoder with hidden states $\mathbf{H}^{(\ell)} \in \mathbb{R}^{N \times d}$, how do we measure what layer $\ell$ represents explicitly? Freeze the backbone and fit a low-capacity regularized **linear probe** on layer $\ell$. High accuracy proves the target attribute is already linearly disentangled there.

**Steps 2 & 3: Closed-Form $L_2$ Ridge Probe**. Let centered layer-$\ell$ activations be $\tilde{\mathbf{H}}^{(\ell)} \in \mathbb{R}^{N \times d}$, centered one-hot labels be $\tilde{\mathbf{Y}} \in \mathbb{R}^{N \times C}$, and regularization be $\lambda > 0$. Ridge regression minimizes:

$$
\min_{\mathbf{W} \in \mathbb{R}^{d \times C}} \left\| \tilde{\mathbf{H}}^{(\ell)}\mathbf{W} - \tilde{\mathbf{Y}} \right\|_{F}^{2} + \lambda \left\| \mathbf{W} \right\|_{F}^{2}
\tag{7-13}
$$

Setting the matrix gradient to zero yields $2(\tilde{\mathbf{H}}^{(\ell)\top}\tilde{\mathbf{H}}^{(\ell)} + \lambda \mathbf{I}_d)\mathbf{W} = 2\tilde{\mathbf{H}}^{(\ell)\top}\tilde{\mathbf{Y}}$. Since $\lambda > 0$ guarantees strict positive definiteness, the unique global solution and intercept are:

$$
\mathbf{W}^{*(\ell)} = \left(\tilde{\mathbf{H}}^{(\ell)\top}\tilde{\mathbf{H}}^{(\ell)} + \lambda \mathbf{I}_d\right)^{-1} \tilde{\mathbf{H}}^{(\ell)\top}\tilde{\mathbf{Y}}, \qquad
\mathbf{b}^{*(\ell)} = \bar{\mathbf{y}} - \bar{\mathbf{h}}^{(\ell)\top}\mathbf{W}^{*(\ell)}
\tag{7-14}
$$

**The Layerwise Map and Three Key Revisions**. Pasad et al. (`arXiv:2107.04734`, `arXiv:2211.03929`) established the classic **acoustic-to-linguistic gradient** across wav2vec 2.0, HuBERT, and WavLM: shallow layers (1–4) encode local acoustics, middle layers (5–9) encode phonemes, word boundaries, and syllables, and deep layers (10–12) encode lexical semantics—with a slight phonetic dip at the very last layer(s) where masked-prediction models fold back toward acoustic reconstruction.

Subsequent probing studies across scaled SSL encoders and LALMs added three vital updates:

1. **Deep Speaker Re-emergence**: Rather than erasing timbre monotonically, speaker separability often dips in middle linguistic layers and **re-emerges in the deepest layers**; meanwhile, **middle SSL layers consistently outperform dedicated speaker-verification vectors on dynamic prosody and emotion** because they retain both voice color and utterance-level dynamics.
2. **Deferred specialization in LoRA**: Ma et al. (ICASSP 2026, `arXiv:2509.08454`) applied CKA/SVD and layer-contribution analysis to emotion-adapted LoRA-Whisper, showing LoRA preserves universal shallow acoustics while deferring affective specialization to upper layers.
3. **Final-layer alignment collapse**: Time-resolved probes in end-to-end speech LMs confirm syntactic anticipation emerges hundreds of milliseconds before word offset, yet late instruction alignment can abruptly reduce linear syntactic readability at the final layer.

In `E07-13` (a 12-layer, 5-attribute orthogonal-subspace probe suite), peaks land at **Layer 2** (acoustics), **Layer 6** (prosody), **Layer 7** (phonemes), and **Layer 11** (semantics), while speaker accuracy dips from `0.8452` at Layer 1 to `0.2262` at Layer 7 before strongly re-emerging to **`0.6429`** at Layer 12.

<a name="sec-7-5-2"></a>

### 7.5.2 Logit Lens and `LatentLens`: Exposing "Heard It Right, Said It Wrong" Semantic Mismatch

**Logit Lens** projects layer-$\ell$ hidden states through final RMSNorm and the shared unembedding matrix $\mathbf{W}_U \in \mathbb{R}^{V \times d}$ to inspect intermediate vocabulary distributions and KL convergence toward the final layer:

$$
\mathbf{p}^{(\ell)} = \operatorname{Softmax}\!\left(\mathbf{W}_U\,\operatorname{RMSNorm}\!\left(\mathbf{h}^{(\ell)}\right)\right), \qquad
d_{\mathrm{KL}}^{(\ell)} = D_{\mathrm{KL}}\!\left(\mathbf{p}^{(L)} \,\|\, \mathbf{p}^{(\ell)}\right)
\tag{7-15}
$$

In mechanistic ASR studies (`arXiv:2508.15882`), Logit Lens and patching isolated the encoder-decoder cross-attention routes driving Whisper repetition loops. Extending **`LatentLens`** (`arXiv:2602.00462`) to Qwen2-Audio and Audio Flamingo 3 uncovered a striking insight: when an LALM hallucinates a sound event (e.g., calling an alarm "music"), **cross-attention has often not looked at the wrong frame at all**.

Even when attention peaks cleanly on the true event frames, mapping those attended latent frames to their concept distribution $\mathbf{q}_{\mathrm{att}} = \sum_{t} \alpha_t \mathbf{q}_t$ exposes sharp **semantic mismatch** against the decoded token distribution $\mathbf{p}_{\mathrm{dec}}$—proving deep language priors overrode accurate front-end evidence. In `E07-14`, true-alarm frame attention reaches `0.8000`, yet decoded-vs-attended cosine consistency is just `0.1848` with `0.3642 nats` Jensen-Shannon divergence.

<a name="sec-7-5-3"></a>

### 7.5.3 Five-Step Derivation: Causal Activation Patching and Indirect Effect $\mathrm{IE}(\ell)$

Linear probes measure correlation ("layer $\ell$ contains the information"), not causation ("the final prediction actually uses it"). **Causal Activation Patching** establishes causal necessity via counterfactual intervention.

**Step 1: Surgical Substitution Intuition**. Prepare two inputs differing only in audio: a clean clip (alarm -> model predicts alarm) and a corrupted counterfactual (reversed or chime -> model predicts distractor). Run the corrupted forward pass, overwrite layer $\ell$'s hidden activation with the cached clean activation, and measure output recovery. If patching layer $\ell$ alone resurrects the right answer, layer $\ell$ is a causal routing hub.

**Steps 2 & 3: Indirect Effect and Normalized Recovery**. Define the logit margin between target $y_{\mathrm{true}}$ and foil $y_{\mathrm{foil}}$ as $m = \operatorname{logit}(y_{\mathrm{true}}) - \operatorname{logit}(y_{\mathrm{foil}})$.

From clean run $m_{\mathrm{clean}}$, corrupted run $m_{\mathrm{corrupt}}$, and layer-$\ell$ patched run $m_{\mathrm{patch}}^{(\ell)}$, define **Causal Indirect Effect**, **Normalized Recovery**, and **Marginal Layer Injection**:

$$
\mathrm{IE}(\ell) = m_{\mathrm{patch}}^{(\ell)} - m_{\mathrm{corrupt}}, \qquad
\mathrm{IE}_{\mathrm{norm}}(\ell) = \frac{m_{\mathrm{patch}}^{(\ell)} - m_{\mathrm{corrupt}}}{m_{\mathrm{clean}} - m_{\mathrm{corrupt}}}, \qquad
\Delta\mathrm{IE}(\ell) = \mathrm{IE}(\ell) - \mathrm{IE}(\ell - 1)
\tag{7-16}
$$

**Degenerate-limit check**: When clean and corrupted inputs match identically, $\mathrm{IE}(\ell) \equiv 0$ at every layer; patching the complete residual stream at final layer $\ell = L$ gives $m_{\mathrm{patch}}^{(L)} = m_{\mathrm{clean}}$ and $\mathrm{IE}_{\mathrm{norm}}(L) = 1.0$. Cross-modal patching in neural speech decoders (`arXiv:2602.01247`, `arXiv:2609.31992`) even shows overt, mimed, and imagined speech share a compact hierarchical causal manifold.

In `E07-15` (a 6-layer audio residual circuit with $m_{\mathrm{clean}} = +1.9693$ and $m_{\mathrm{corrupt}} = -1.3541$), normalized recovery reads `[0.0246, 0.0546, 0.7191, 0.9346, 0.9646, 1.0000]`: a sharp $+0.6645$ jump between Layers 2 and 3 pinpoints **Layer 3** as the core cross-modal routing layer, with exact `0.0` degenerate error.

<a name="sec-7-5-4"></a>

### 7.5.4 `AudioSAE` Sparse Autoencoders and Inference-Time Representation Steering

Even inside a causal layer, individual neurons exhibit **polysemantic superposition**: packing far more acoustic concepts (phonemes, laughter, whispers, alarms, rain, hallucination triggers) than dimensions $d_{\mathrm{model}}$ overlaps features along near-orthogonal directions, so editing single neurons causes collateral damage.

Applying **overcomplete Sparse Autoencoders (SAEs)** to audio foundation models resolves this bottleneck. Given hidden activation $\mathbf{x} \in \mathbb{R}^{d_{\mathrm{model}}}$ and overcomplete dictionary width $d_{\mathrm{sae}} \gg d_{\mathrm{model}}$ ($4\times\text{--}16\times$), the $L_1$-regularized autoencoder objective is:

$$
\begin{aligned}
\mathbf{z} &= \operatorname{ReLU}\!\left(\mathbf{W}_{\mathrm{enc}}(\mathbf{x} - \mathbf{b}_{\mathrm{dec}}) + \mathbf{b}_{\mathrm{enc}}\right) \in \mathbb{R}_{\ge 0}^{d_{\mathrm{sae}}}, \qquad
\hat{\mathbf{x}} = \mathbf{W}_{\mathrm{dec}}\mathbf{z} + \mathbf{b}_{\mathrm{dec}}, \\
\mathcal{L}_{\mathrm{SAE}}(\mathbf{x}) &= \|\mathbf{x} - \hat{\mathbf{x}}\|_2^2 + \lambda_1 \|\mathbf{z}\|_1, \qquad
\|\mathbf{W}_{\mathrm{dec}, :, j}\|_2 = 1 \;\;\forall j
\end{aligned}
\tag{7-17}
$$

Enforcing unit-norm decoder columns (preventing the network from shrinking $\|\mathbf{z}\|_1$ cheaply by scaling up $\mathbf{W}_{\mathrm{dec}}$) alongside $L_1$ sparsity decomposes superposed activations into interpretable **monosemantic** latent primitives:

| Audio SAE & Steering Landmark | Venue & Verified arXiv ID | Target Models | Key Mechanistic Findings & Intervention Results |
|---|---|---|---|
| **Mariotte et al.** | ICASSP 2025, `arXiv:2509.24793` | SSL speech/audio models | First systematic proof that SAEs disentangle vocal techniques better than linear probes |
| **`AudioSAE`** (Aparin et al.) | EACL 2026, `arXiv:2602.05027` | Whisper, HuBERT (all layers) | Extracts stable monosemantic features (noise, laughter, whisper); **suppressing hallucination latents cuts Whisper non-speech hallucinations ~70% with near-zero WER loss**; HuBERT SAE features correlate significantly with human auditory EEG |
| **Pluth et al.** | IEEE RTC 2026, `arXiv:2605.12225` | Whisper encoder | Framewise high-dim sparse latents span phoneme-to-semantic boundaries for cross-lingual ASR steering |
| **Whisper SAE Steering** (Aparin et al.) | 2026, `arXiv:2606.07473` | Whisper Small / Large-v3 | Proves non-speech hallucination features are linearly separable in hidden & SAE spaces for retraining-free suppression |
| **`SARSteer`** | 2025, `arXiv:2510.17633` | Qwen2-Audio | Safe-subspace orthogonal refusal projection fixing cross-modal shift and benign over-refusal |
| **`Steering Where to Listen`** | 2026, `arXiv:2606.11400` | Qwen2-Audio, Audio Flamingo 3 | Contrasts text prompts on fixed audio to construct steering vectors **redirecting temporal cross-attention training-free** |

For **residual-preserving AudioSAE steering** at inference, scale the targeted hallucination latent $z_{j^*}$ to $\alpha z_{j^*}$ while adding back the unmodeled reconstruction residual $(\mathbf{x} - \hat{\mathbf{x}})$ to preserve acoustic fidelity:

$$
\tilde{\mathbf{x}} = \mathbf{x} + \left(\hat{\mathbf{x}}_{\mathrm{steered}} - \hat{\mathbf{x}}\right) = \mathbf{x} + (\alpha - 1)\, z_{j^*}\, \mathbf{W}_{\mathrm{dec}, :, j^*}
\tag{7-18}
$$

Notice two critical properties: at $\alpha = 1$, $\tilde{\mathbf{x}} \equiv \mathbf{x}$ exactly; and because $L_1$ regularization systematically under-estimates active amplitudes (**$L_1$ shrinkage bias**), a residual sliver of the hallucination feature may linger inside $(\mathbf{x} - \hat{\mathbf{x}})$. Practical interventions therefore use $\alpha = 0$ (hard ablation) or slightly negative $\alpha$ (e.g., $-0.15$) to cancel shrinkage bleed.

Safety and attention steering in LALMs must also account for **cross-modal activation shift** introduced by audio projectors. **`SARSteer`** (`arXiv:2510.17633`) showed that adding a pure-text refusal vector $\mathbf{v}_{\mathrm{ref}}$ directly to Qwen2-Audio triggers heavy benign over-refusal; projecting $\mathbf{v}_{\mathrm{ref}}$ orthogonal to the benign safe subspace $\mathbf{Q}_{\mathrm{safe}}$ resolves the clash:

$$
\mathbf{v}_{\perp} = \frac{\left(\mathbf{I} - \mathbf{Q}_{\mathrm{safe}}\mathbf{Q}_{\mathrm{safe}}^\top\right)\mathbf{v}_{\mathrm{ref}}}{\left\|\left(\mathbf{I} - \mathbf{Q}_{\mathrm{safe}}\mathbf{Q}_{\mathrm{safe}}^\top\right)\mathbf{v}_{\mathrm{ref}}\right\|_2}, \qquad
\mathbf{h}' = \mathbf{h} + \eta\,\mathbf{v}_{\perp}
\tag{7-19}
$$

This restores harmful-audio refusal with zero perturbation on benign audio representations (noise-robust hardening appears in `Rebellion` `arXiv:2511.09682`; full safety and deepfake governance live in Chapter 16). Complementarily, **`Steering Where to Listen`** (`arXiv:2606.11400`) holds audio fixed and contrasts text prompts to steer temporal cross-attention directly onto target event spans without weight updates.

In `E07-16`, training a 20D overcomplete `AudioSAE` on 12 superposed acoustic concepts in 8D space achieves reconstruction $R^2 = 0.9628$, mean sparsity $L_0 = 3.638$, and monosemantic recovery **`MCC = 0.9660`**. Steering one hallucination latent via Eq. `(7-18)` ($\alpha = -0.15$) slashes hallucination rate from `1.000` to **`0.050`** (**`95.0%`** cut) while maintaining clean speech retention at **`1.000 -> 1.000`**; `SARSteer` Eq. `(7-19)` drops benign safe-subspace drift from naive `0.6802` to exact **`0.000000`**.

![Figure 39: 12-layer probe trajectories, causal activation patching indirect effect, and AudioSAE sparse hallucination suppression](../figures_en/fig39_ch07_mech_interp_probing_sae.png)

![Figure 112: Conceptual diagram of causal activation patching and AudioSAE overcomplete dictionary decomposition with inference steering](../figures_en/fig112_concept_audio_sae_patching.png)

Connect all three mechanistic steps across **Figure 39** and **Figure 112**: layerwise probes locate enriched layers (shallow acoustics, middle prosody, deep semantics and speaker re-emergence), causal patching confirms true routing hubs rather than redundant correlates, and AudioSAE splits superposed features for surgical low-side-effect steering.

> **Failure Boundary**: Intervening directly on a layer solely because of high linear-probe accuracy without verifying causal $\mathrm{IE}(\ell) > 0$—or applying hard zero-clamping under excessive $L_1$ sparsity causing dead latents and shrinkage residue—fails to suppress hallucinations reliably and degrades phonetic and paralinguistic fidelity.

---

<a name="sec-7-6"></a>

## 7.6 Failure Boundaries and 16 Exercises (E07-01 to E07-16)

<a name="sec-7-6-1"></a>

### 7.6.1 Master Ledger of Falsifiable One-Sentence Failure Boundaries

Audit audio understanding, emotion, reasoning, and mechanistic steering modules against these eight falsifiable criteria before production rollout:

1. **CLAP global-pooling temporal blindness**: Using globally pooled CLAP vectors for onset/offset detection leaves clip mAP near 1.0 while crashing frame IoU below 0.25 and yielding cosine similarity ~1.0 between reversed pairs $A\to B$ and $B\to A$.
2. **Rapid transient counting collapse**: Whenever inter-event gaps fall below twice the adapter frame stride (e.g., 110 ms pulses fed into 12.5 Hz or 3 Hz pooling), energy valleys smear away and pulse counts under-report deterministically.
3. **Cross-version MMAU leaderboard mixing**: Comparing original MMAU `test-mini` against revised `v05.15.25`—or mixing direct decoding with `+Think`—creates spurious gaps exceeding 5 percentage points on the exact same model.
4. **Uncalibrated cross-corpus SER transfer**: Deploying SER across corpora without speaker/channel prosodic z-normalization triggers >15-point UA drops while WA masks minority-class collapse.
5. **Sarcasm text-shortcut hijacking**: Once text-prior weight exceeds $\alpha^* = \Delta_a / (\Delta_a + \Delta_t)$ without same-text/opposite-emotion contrastive training, LALMs ignore vocal anger or irony and follow literal words.
6. **Ungrounded long-CoT inverted scaling**: Extending `<think>` to hundreds of tokens without acoustic grounding dilutes cross-modal attention, triggers textual surrogate reasoning, and lowers accuracy below short-thinking baselines.
7. **Mistaking probe correlation for causality**: High linear-probe accuracy alone—without causal activation patching confirming $\mathrm{IE}(\ell) > 0$—cannot prove a layer drives downstream audio predictions.
8. **Unprojected cross-modal safety over-refusal**: Adding raw text refusal vectors to LALM residual streams without safe-subspace orthogonal projection induces large benign-subspace drift and widespread false refusals.

<a name="sec-7-6-2"></a>

### 7.6.2 Engineering Selection Matrix: Audio Understanding, Emotion, Reasoning, and Diagnostics

| Application Need & Core Constraint | Recommended Starting Stack | Key Configuration & Anti-Failure Controls | Cross-Chapter Links |
|---|---|---|---|
| **Zero-shot retrieval, tagging & generative scoring** | LAION-CLAP / MS-CLAP | Large negative batches + clamped learnable temperature; fine prompts for confusable classes | Ch. 8 generative reranking |
| **Open audio captioning & long-form QA (up to 10 min)** | Audio Flamingo 3 / Qwen2-Audio / DeSTA2.5-Audio | Retain $\ge 12.5\ \mathrm{Hz}$ frame rate + timestamp tokens for counting and ordering | Ch. 2 adapters; Ch. 13 boards |
| **Speech emotion recognition & sarcasm understanding** | emotion2vec (features) + SECap / Emotion-LLaMA / Omni-Emotion | Track UA & Macro-F1 jointly; enforce deployment speaker z-norm | Ch. 5 ASR+X; Ch. 13 eval |
| **Multi-hop acoustic reasoning & complex AQA** | Step-Audio-R1 (MGRD) / Audio-R1 / Audio-Thinker | Adaptive thinking budgets; filter traces for acoustic grounding | Ch. 11 §11.4 RLVR/GRPO |
| **Hallucination diagnosis & training-free steering** | Ridge probes + LatentLens + AudioSAE + SARSteer | Patch causally before intervening; preserve residual for SAE/orthogonal steering | Ch. 5 Whisper loops; Ch. 16 safety |

<a name="sec-7-6-3"></a>

### 7.6.3 16 Zero-GPU Hands-On Exercises (`E07-01` to `E07-16`)

Run the following commands from the repository root to reproduce all 16 deterministic NumPy experiments (core kernels in `codes/chapters/ch07/core/`) and byte-verify all 6 listening clips in ~0.36 s on a laptop CPU:

```bash
.venv/bin/python -m codes.chapters.ch07.chapter07_experiments
.venv/bin/python -m codes.chapters.ch07.examples.generate_ch07_audio --check
```

Reference outputs under fixed `seed=2026`:

- **`E07-01` (CLAP Symmetric InfoNCE & Orthogonal Limit)**: Recompute Eq. `(7-1)` $2\times 2$ toy case and $B=4$ orthogonal limit. Output: `toy2_loss=0.513015`, `toy2_symmetry_diff=0.0`, `toy2_mi_lb_nats=0.180132`, `orth4_loss=1.386294` (exact `0.0` error vs. $\ln 4$).
- **`E07-02` (CLAP Analytic Gradient & Temperature Sweep)**: Verify Eq. `(7-5)` against finite differences and sweep $T_{\mathrm{temp}} \in \{0.02, 0.07, 0.50\}$. Output: `grad_audio_max_err=1.62e-09`, `grad_temp_err=3.75e-08`, losses `0.0 / 1.1e-05 / 0.364548`.
- **`E07-03` (Zero-Shot 6-Class Retrieval & Margins)**: Evaluate zero-shot accuracy, bidirectional Recall@1, and hard-negative margins. Output: `top1_acc=1.0`, `r1_a2t=1.0`, `r1_t2a=1.0`, `min_cosine_margin=0.3608`, `mean_cosine_margin=0.6341`.
- **`E07-04` (Clip Tagging mAP vs. Framewise SED)**: Quantify global max-pooling broadcast collapse on boundaries. Output: `clip_tagging_ap=1.0`, `sed_frame_f1=1.0`, `sed_frame_iou=1.0`, vs. `pooled_frame_f1=0.3158` and `pooled_frame_iou=0.1875`.
- **`E07-05` (Temporal Ordering Blindness `A->B` vs. `B->A`)**: Verify Eq. `(7-7)` on `ch07_temporal_order_ab_vs_ba.wav`. Output: `pooled_cosine=1.0`, `temporal_cosine=0.0001`, low-vs-high centroid lag flips cleanly from `+0.4112 s` to `-0.6488 s`.
- **`E07-06` (Rapid Pulse Counting Collapse)**: Count 5 pulses spaced 110 ms apart across output frame rates. Output: `100Hz: 5`, `50Hz: 5`, `12.5Hz: 2`, `3Hz: 1`.
- **`E07-07` (Physical Prosody Extraction on 3 SER Clips)**: Measure excited, calm, and hesitant tracks directly. Output: excited $f_0 = 251.34\ \mathrm{Hz}$ / rate `4.58 Hz` / pause `0.0` / centroid `1523.6 Hz`; calm $f_0 = 129.98\ \mathrm{Hz}$ / rate `2.08 Hz` / pause `0.211` / centroid `674.7 Hz`; hesitant $f_0 = 167.16\ \mathrm{Hz}$ / pause `0.557` / jitter `0.0116`.
- **`E07-08` (Cross-Corpus Shift & z-Norm Repair)**: Compare source, raw transfer, and z-normed transfer under class imbalance. Output: source `WA=0.9152 / UA=0.8875`, raw transfer `WA=0.6970 / UA=0.7042`, z-norm `WA=0.9152 / UA=0.8819`.
- **`E07-09` (Sarcasm Text-Shortcut Flip Threshold)**: Verify Eq. `(7-10)` for angry tone vs. flattering words. Output: `critical_alpha_star=0.4444` ($4/9$); `alpha=0.35` predicts `0` (acoustic truth), while `alpha=0.50` and `0.70` flip to `1` (text shortcut).
- **`E07-10` (Audio Attention Decay Across CoT Length)**: Track Eq. `(7-11)` over $L_{\mathrm{cot}} \in \{0, 20, 60, 120, 250, 500\}$. Output: mean decays `1.0 -> 0.7964 -> 0.5791 -> 0.4114 -> 0.2496 -> 0.1381`, final step drops to `0.0108`.
- **`E07-11` (Inverted Scaling vs. MGRD Positive Scaling)**: Evaluate Eq. `(7-12)`. Output: naive peaks at `L*=40` (`0.6613`) then falls to `0.5044` at `L=400` (`-0.1569`); MGRD climbs to `0.8100` at `L=400` (`+0.3055` advantage).
- **`E07-12` (Conceptual MGRD Grounding Filter)**: Filter 20 candidate traces (12 correct, 5 low-grounding surrogates). Output: `n_naive_keep=12`, `n_mgrd_keep=7`, `n_surrogate_filtered=5`, raising mean grounding from `0.5967` to `0.8171`.
- **`E07-13` (12-Layer Ridge Probes & Deep Speaker Re-emergence)**: Sweep 5 orthogonal attributes via Eq. `(7-14)`. Output: peaks at acoustics `2`, prosody `6`, phonemes `7`, semantics `11`; speaker curve `L1=0.8452 -> L7=0.2262 -> L12=0.6429` (re-emergence verified).
- **`E07-14` (Logit Lens Convergence & LatentLens Mismatch)**: Compute Eq. `(7-15)` KL decay and hallucination mismatch. Output: `logit_lens_kl` drops `4.1672 -> 0.0`; hallucination case holds `0.8000` true-frame attention yet only `0.1848` decoded-concept cosine and `0.3642 nats` JSD mismatch.
- **`E07-15` (Causal Activation Patching Indirect Effect)**: Compute Eq. `(7-16)` on a 6-layer circuit plus degenerate zero check. Output: `m_clean=1.9693`, `m_corrupt=-1.3541`, `ie_norm` jumps to `0.7191` at causal Layer `3`, degenerate max error `0.0`.
- **`E07-16` (AudioSAE Hallucination Suppression & SARSteer Projection)**: Evaluate Eqs. `(7-17)`–`(7-19)`. Output: `sae_r2=0.9628`, `sae_l0_mean=3.638`, `sae_mcc=0.9660`, hallucination cut `1.0 -> 0.05` (`95.0%` reduction) with clean speech at `1.0`; SARSteer drops benign drift from `0.6802` to exact `0.0`.

---

## Further Reading and Primary References

1. **Perception Corpora, Pretrained Encoders & CLAP**: Gemmeke, J. F. et al. (2017), *Audio Set: An Ontology and Human-Labeled Dataset for Audio Events*, IEEE ICASSP; Kim, C. D. et al. (2019), *AudioCaps: Generating Captions for Audios in The Wild*, NAACL (`N19-1011`); Drossos, K. et al. (2020), *Clotho* ([arXiv:1910.09387](https://arxiv.org/abs/1910.09387)); Mei, X. et al. (2023), *WavCaps* ([arXiv:2303.17395](https://arxiv.org/abs/2303.17395)); Gong, Y. et al. (2021), *AST* ([arXiv:2104.01778](https://arxiv.org/abs/2104.01778)); Koutini, K. et al. (2021), *PaSST* ([arXiv:2110.05069](https://arxiv.org/abs/2110.05069)); Chen, S. et al. (2022), *BEATs* ([arXiv:2212.09058](https://arxiv.org/abs/2212.09058)); Chen, W. et al. (2023), *EAT* ([arXiv:2311.18188](https://arxiv.org/abs/2311.18188)); Elizalde, B. et al. (2022/2023), *CLAP & MS-CLAP* ([arXiv:2206.04769](https://arxiv.org/abs/2206.04769), [arXiv:2309.05767](https://arxiv.org/abs/2309.05767)); Wu, Y. et al. (2022), *LAION-CLAP* ([arXiv:2211.06687](https://arxiv.org/abs/2211.06687)).
2. **Large Audio-Language Models (LALMs) & Benchmarks**: Gong, Y. et al. (2023), *LTU & LTU-AS* ([arXiv:2305.10790](https://arxiv.org/abs/2305.10790), [arXiv:2309.14405](https://arxiv.org/abs/2309.14405)); Deshmukh, S. et al. (2023), *Pengi* ([arXiv:2305.11834](https://arxiv.org/abs/2305.11834)); Tang, C. et al. (2023), *SALMONN* ([arXiv:2310.13289](https://arxiv.org/abs/2310.13289)); Chu, Y. et al. (2023/2024), *Qwen-Audio & Qwen2-Audio* ([arXiv:2311.07919](https://arxiv.org/abs/2311.07919), [arXiv:2407.10759](https://arxiv.org/abs/2407.10759)); Ghosh, S. et al. (2024), *GAMA* ([arXiv:2406.11768](https://arxiv.org/abs/2406.11768)); Kong, Z. et al. (2024) / Ghosh, S. et al. (2025) / Goel, A. et al. (2025), *Audio Flamingo 1, 2 & 3* ([arXiv:2402.01831](https://arxiv.org/abs/2402.01831), [arXiv:2503.03983](https://arxiv.org/abs/2503.03983), [arXiv:2507.08128](https://arxiv.org/abs/2507.08128)); Lu, K.-H. et al. (2025), *DeSTA2.5-Audio* ([arXiv:2507.02768](https://arxiv.org/abs/2507.02768)); Sakshi, S. et al. (2024), *MMAU* ([arXiv:2410.19168](https://arxiv.org/abs/2410.19168)); Ma, Z. et al. (2025), *MMAR* ([arXiv:2505.13032](https://arxiv.org/abs/2505.13032)); Kumar, S. et al. (2025), *MMAU-Pro* ([arXiv:2508.13992](https://arxiv.org/abs/2508.13992)); *TEMPO* ([arXiv:2608.29999](https://arxiv.org/abs/2608.29999)); *TAG-Bench* ([arXiv:2609.01542](https://arxiv.org/abs/2609.01542)).
3. **Speech Emotion Recognition & Paralinguistics**: Ma, Z. et al. (2023), *emotion2vec: Self-Supervised Pre-Training for Speech Emotion Representation* ([arXiv:2312.15185](https://arxiv.org/abs/2312.15185)); Xu, Y. et al. (2023), *SECap: Speech Emotion Captioning with Large Language Model* ([arXiv:2312.10381](https://arxiv.org/abs/2312.10381)); Cheng, Z. et al. (2024/2026), *Emotion-LLaMA & Emotion-LLaMA v2* ([arXiv:2406.11161](https://arxiv.org/abs/2406.11161), [arXiv:2601.16449](https://arxiv.org/abs/2601.16449)); Yang, L. et al. (2025), *Omni-Emotion* ([arXiv:2501.09502](https://arxiv.org/abs/2501.09502)); Huang, A. et al. (2025), *Step-Audio* ([arXiv:2502.11946](https://arxiv.org/abs/2502.11946)); Yang, Q. et al. (2024), *AIR-Bench* ([arXiv:2402.07729](https://arxiv.org/abs/2402.07729)); Wang, B. et al. (2024), *AudioBench* ([arXiv:2406.16020](https://arxiv.org/abs/2406.16020)); Chen, Y. et al. (2024), *VoiceBench* ([arXiv:2410.17196](https://arxiv.org/abs/2410.17196)).
4. **Acoustic Reasoning, Inverted Scaling & Modality Grounding**: Ma, Z. et al. (2025), *Audio-CoT* ([arXiv:2501.07246](https://arxiv.org/abs/2501.07246)); Xie, Z. et al. (2025), *Audio-Reasoner* ([arXiv:2503.02318](https://arxiv.org/abs/2503.02318)); Li, G. et al. (2025), *R1-AQA* ([arXiv:2503.11197](https://arxiv.org/abs/2503.11197)); *Omni-R1* ([arXiv:2505.09439](https://arxiv.org/abs/2505.09439), [arXiv:2505.20256](https://arxiv.org/abs/2505.20256), [arXiv:2601.09536](https://arxiv.org/abs/2601.09536)); Wu, J. et al. (2025), *Audio-Thinker* ([arXiv:2508.08039](https://arxiv.org/abs/2508.08039)); NVIDIA (2025), *Audio Flamingo Sound-CoT* ([arXiv:2508.11818](https://arxiv.org/abs/2508.11818)); StepFun AI (2025), *Step-Audio-R1* ([arXiv:2511.15848](https://arxiv.org/abs/2511.15848)); *Audio-DeepThinker* ([arXiv:2604.18187](https://arxiv.org/abs/2604.18187)); Jeong, H., Ravanelli, M. et al. (2026), *Audio-R1* ([arXiv:2610.34609](https://arxiv.org/abs/2610.34609)).
5. **Mechanistic Interpretability, AudioSAE & Steering**: Pasad, A. et al. (2021/2022), *Layer-wise Analysis of Self-Supervised Speech Representations* ([arXiv:2107.04734](https://arxiv.org/abs/2107.04734), [arXiv:2211.03929](https://arxiv.org/abs/2211.03929)); *Beyond Transcription: Mechanistic Interpretability in ASR* ([arXiv:2508.15882](https://arxiv.org/abs/2508.15882)); Ma, Y. et al. (2025), *Mechanistic Interpretability of LoRA-adapted Whisper for SER* ([arXiv:2509.08454](https://arxiv.org/abs/2509.08454)); Mariotte, T. et al. (2025), *Sparse Autoencoders Make Audio Foundation Models more Explainable* ([arXiv:2509.24793](https://arxiv.org/abs/2509.24793)); *SARSteer* ([arXiv:2510.17633](https://arxiv.org/abs/2510.17633)); *Rebellion* ([arXiv:2511.09682](https://arxiv.org/abs/2511.09682)); *LatentLens* ([arXiv:2602.00462](https://arxiv.org/abs/2602.00462)); *Causal Subspaces in Brain-to-Speech Decoders* ([arXiv:2602.01247](https://arxiv.org/abs/2602.01247), [arXiv:2609.31992](https://arxiv.org/abs/2609.31992)); Aparin, A. et al. (2026), *AudioSAE* ([arXiv:2602.05027](https://arxiv.org/abs/2602.05027)) & *Whisper Hallucination Steering* ([arXiv:2606.07473](https://arxiv.org/abs/2606.07473)); Pluth, M. et al. (2026), *Interpretability of Whisper Encodings Using SAEs* ([arXiv:2605.12225](https://arxiv.org/abs/2605.12225)); *Steering Where to Listen* ([arXiv:2606.11400](https://arxiv.org/abs/2606.11400)).
