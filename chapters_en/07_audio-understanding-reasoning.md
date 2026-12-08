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
| **EAT** | 2024, `arXiv:2401.03497` | Joint utterance- and frame-level objective with 80% inverse block masking | High-efficiency self-supervised backbone for general acoustics |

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

Writing Eq. (7-3) via log-partition functions and differentiating with respect to $L_{mn}$—using $\frac{\partial}{\partial L_{mn}}\ln\sum_k e^{L_{mk}} = P^{(a\to t)}_{mn}$ and $\frac{\partial}{\partial L_{mn}}\ln\sum_k e^{L_{kn}} = P^{(t\to a)}_{nm}$—gives a remarkably clean logit gradient:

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

Eq. (7-5) exposes the geometry of hyperspherical contrastive optimization: subtracting the radial projection keeps every gradient strictly tangent to the unit sphere, rotating angular alignment without wasting updates stretching norms. In `E07-02`, analytic gradients match central finite differences to $1.62\times 10^{-9}$ (audio embeddings) and $3.75\times 10^{-8}$ (temperature).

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

## 7.2 Large Audio-Language Models: Audio Captioning and Audio QA (SALMONN, Qwen2-Audio, AF-Next, and MiDashengLM)

CLAP aligns audio and text into a single vector point—ideal for retrieval and scoring, yet incapable of open multi-turn dialogue, long-form captioning, or multi-hop audio question answering (AQA). Combining Chapter 2's auditory encoders and cross-modal adapters with LLM backbones created the **Large Audio-Language Model (LALM)** lineage.

![Figure 110: Typical LALM architecture pipeline and perception bottlenecks for audio captioning and AQA](../figures_en/fig110_concept_lalm_caption_aqa.png)

In **Figure 110**, follow the three-stage signal flow from waveform to natural-language answer: an auditory front-end produces continuous acoustic frames, an adapter downsamples and aligns dimensions, and an LLM autoregressively decodes answers conditioned on text instructions. We now examine this section's flagship architectures in detail.

<a name="sec-7-2-1"></a>

### 7.2.1 From Task Tags to Natural Instructions: Early Pioneers and Flagship Systems

Early pioneers proved that pairing an audio encoder, projector, and frozen or LoRA-tuned LLM works at scale. **LTU** (`arXiv:2305.10790`) coupled AST and a linear projector to LLaMA-7B on the 5.6M-pair OpenAQA-5M perception-to-reasoning curriculum; **LTU-AS** (`arXiv:2309.14405`) upgraded to Whisper plus a Time-and-Layer Transformer (TLTR) to cover speech and non-speech jointly.

Contemporaneous **Pengi** (`arXiv:2305.11834`) framed tagging, captioning, and QA as prefix-conditioned generation over CLAP's HTSAT encoder, while **GAMA** (`arXiv:2406.11768`) introduced a multi-layer Audio Q-Former and the CompA-R complex-reasoning suite.

Building on these foundations, four representative architectures shaped production audio understanding:

1. **SALMONN (`arXiv:2310.13289`) — Dual-encoder complementarity and activation tuning**. Whisper excels at speech transcription yet misses environmental acoustics, while BEATs excels at non-speech and music yet cannot transcribe speech. SALMONN concatenates both encoders frame-by-frame into a window-level Q-Former (17-frame / $0.34\ \mathrm{s}$ windows at $50\ \mathrm{Hz}$, 1 query per window; see Chapter 2 §2.4.3) feeding a LoRA-tuned Vicuna LLM. Crucially, SALMONN uncovered **task overfitting**: after standard multitask SFT, models revert to rote ASR or brief captions on novel instructions; brief **activation tuning** on a small set of long story-generation and cross-modal reasoning samples lifts LoRA suppression and unlocks emergent auditory storytelling.
2. **Qwen-Audio, Qwen2-Audio & Qwen3-Omni-Captioner (`arXiv:2311.07919`, `arXiv:2407.10759`, `arXiv:2509.17765`) — Natural instructions and low-hallucination captioning**. Qwen-Audio paired Whisper-large-v2 with Qwen-7B using hierarchical task tags. Qwen2-Audio (8.2B, Whisper-large-v3) dropped manual tags to unify voice chat and audio analysis under plain natural language, reaching `6.93 / 10` on **AIR-Bench** (`arXiv:2402.07729`) Chat. Open-weight **Qwen3-Omni-30B-A3B-Captioner** (Apache-2.0) provides a low-hallucination universal audio captioner widely used as a synthetic caption teacher in Chapters 10a and 11.
3. **Audio Flamingo 1 / 2 / 3 & Audio Flamingo Next (`arXiv:2402.01831`, `2503.03983`, `2507.08128`, `2604.10905`) — Long-audio scaling and temporal CoT**. AF1 introduced sliding-window MS-CLAP with gated cross-attention; AF2 adopted long-window AF-CLAP up to 5 min; AF3 (7B) switched to unified **AF-Whisper** plus a lightweight **MLP projector** for 10-minute inputs. **Audio Flamingo Next (AF-Next, `arXiv:2604.10905`)** pushes context to **30 minutes** with timestamp-anchored **Temporal Audio CoT** across `Instruct`, `Think`, and `Captioner` variants (note its **NVIDIA OneWay Noncommercial license `L12`**).
4. **DeSTA2 / DeSTA2.5-Audio (`arXiv:2409.20007`, `arXiv:2507.02768`) — Self-generated cross-modal alignment against forgetting**. Standard audio SFT on externally written answers causes distribution shift that erodes text reasoning. DeSTA2 through DeSTA2.5-Audio let the base LLM synthesize its own 5M-sample **DeSTA-AQA5M** targets from audio metadata, preserving text abilities while hitting `66.00%` on MMAU `test-mini` at 8B scale (Table II).
5. **Xiaomi MiDashengLM Trilogy & Alibaba Fun-Audio-Chat (`arXiv:2508.03983`, `arXiv:2512.20156`) — Permissive open-weight frontiers**. **MiDashengLM-7B** (Apache-2.0) pairs the open `Dasheng` encoder with general audio captions (`ACAVCaps`) instead of ASR-only warmups, achieving ~`4x` faster TTFT and `20x` throughput (MMAU `66.3%`, MuChoMusic `71.35%`, AudioCaps FENSE `62.18`). Siblings extend to **MiDashengLM-Gen** (`arXiv:2608.11804`, Ch. 8/15) and **MiDashengLM-Spatial** (`arXiv:2610.11156`, Ch. 14). **Fun-Audio-Chat** (`arXiv:2512.20156`, Apache-2.0) uses **5 Hz dual-resolution** speech tokens and Core-Cocktail training: `8B` leads its class on **VoiceBench** (`arXiv:2410.17196`, `83.21`), while `30B-A3B` reaches MMAU `77.9%`, MMAU-Pro `59.9%`, and **MMSU** (`arXiv:2506.04779`) `70.1%`.

**Cross-chapter scope note**: **Kimi-Audio** (`arXiv:2504.18425`), **Mistral Voxtral** (`arXiv:2507.13264`, Apache-2.0, 40-min audio), **Qwen3-Omni / Qwen3.5-Omni** (`2509.17765` / `2604.15804`, 3:1 GDN hybrid MoE + ARIA), and **MiMo-Audio** (`arXiv:2512.23808`) also lead audio benchmarks; their full backbones live in Chapter 4 while their scores appear below.

| Representative Model | Scale & License | Auditory Front-End & Adapter | Key Design Advance & Max Context |
|---|---|---|---|
| **LTU / LTU-AS** | 7B, open | AST + Linear / Whisper + TLTR | OpenAQA-5M perception-to-reasoning curriculum; single encoder for speech + SFX |
| **SALMONN** | 7B/13B, open | Whisper + BEATs + Window Q-Former | Dual-stream acoustic complementarity + activation tuning curing task overfitting |
| **Qwen2-Audio / Qwen3-Captioner** | 8.2B / 30B-A3B | Whisper-v3 / AuT + Projector | Natural-language analysis & chat; Captioner offers Apache-2.0 low-hallucination captions |
| **Audio Flamingo 3 / AF-Next** | 7B, NC weights | Unified AF-Whisper + Lightweight MLP | Scales from 10 min to **30 min** input + Temporal Audio CoT |
| **DeSTA2.5-Audio** | 8B, open | Whisper + Q-Former connector | Base-LLM self-generated DeSTA-AQA5M alignment curbing text forgetting |
| **MiDashengLM-7B** | 7B, Apache-2.0 | 5 Hz Dasheng general encoder | General-caption pretraining; `4x` TTFT & `20x` throughput speedup |
| **Fun-Audio-Chat** | 8B / 30B-A3B, Apache-2.0 | 5 Hz Dual-Resolution + Core-Cocktail | High-efficiency S2S chat & audio QA (full-duplex variant in Ch. 9) |

<a name="sec-7-2-2"></a>

### 7.2.2 General Audio Understanding and Reasoning Leaderboards (2025–2026 Snapshot)

Under our eight-element reporting discipline, broad audio evaluations rely on **AudioBench** (`arXiv:2406.16020`), **AIR-Bench** (`arXiv:2402.07729`), and **VoiceBench** (`arXiv:2410.17196`), detailed in Chapter 13 §13.2. When reading leaderboards, watch **MMAU version and split drift** closely.

Original MMAU (`arXiv:2410.19168`) has 1,000 four-way items in `test-mini`; label fixes later produced **`MMAU-v05.15.25`**, and papers mix direct decoding with `+Think` modes. Thus `Qwen2.5-Omni-7B` shifts from `65.60%` in its paper to `71.0%–71.5%` on `v05.15.25`.

The table below curates core Pareto anchors from our December 2026 snapshot with exact splits preserved. Full 20-model tables live in [`reports/snapshots/2026-12.json`](../reports/snapshots/2026-12.json) `matrix_4`, Chapter 13, and HB-06:

| Model | Scale & Access | MMAU (%) $\uparrow$ | MMAU-Pro (%) $\uparrow$ | MMAR (%) $\uparrow$ | VoiceBench $\uparrow$ | Primary Source & Split Notes |
|---|---|---|---|---|---|---|
| **Qwen3.5-Omni-Plus** | Closed API | **82.2** (test-mini) | N/A | 80.0 | **93.1** | `arXiv:2604.15804` Tab. 5 (MMSU `82.8`) |
| **Gemini 3.1 Pro** | Closed API | 81.1 (test-mini) | **72.2** | **83.7** | 88.9 | `arXiv:2604.15804` Tab. 5; MMSU `81.3` |
| **Step-Audio-R1.5** | 32B closed weights | 77.9 (R1.5 Tab. 1) | N/A | N/A | N/A | `arXiv:2604.25719` (**MMSU `98.3`**, 8-bench avg `77.97`) |
| **Gemini 2.5 Pro** | Closed API | 77.4 (Step-R1 Tab. 1) | N/A | 74.7 | 89.6 | `2511.15848`; MMAR; `2509.17765` |
| **Fun-Audio-Chat-30B-A3B** | 30B MoE Apache-2.0 | **77.9** (Tab. 3) | 59.9 | N/A | 85.63 | `arXiv:2512.20156` (MMSU `70.1`, 8B VB `83.21`) |
| **Step-Audio-R1** | 32B open reasoning | 77.7 (Step-R1 Tab. 1) | N/A | N/A | N/A | `2511.15848` (Big-Bench Audio S2T `98.7%`) |
| **Qwen3-Omni-30B-A3B-Think** | 30B MoE Apache-2.0 | 77.6 (v05.15.25) | N/A | **66.4** | **89.5** | `arXiv:2509.17765` Tab. 7 (Inst MMAU-Pro `62.9`) |
| **Audio Flamingo Next** | Open NC weights | 75.76 (Cap, v05.15) | 58.7 (Think) | 63.0 (Cap) | N/A | `arXiv:2604.10905` (30 min + Temporal CoT) |
| **MiMo-Audio-7B-Instruct** | 7B open | 59.2 (orig) / 81.68 (v05.15) | 56.8 | N/A | N/A | `arXiv:2512.23808` (classic split-drift example) |
| **MiDashengLM-7B** | 7B Apache-2.0 | 66.3 (Tab. 12) | N/A | N/A | N/A | `arXiv:2508.03983` (MuChoMusic `71.35%`) |
| **DeSTA2.5-Audio (8B)** | 8B open | 66.0 (Tab. II) | N/A | N/A | N/A | `arXiv:2507.02768` (self-generated alignment) |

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

Audition the three shared-gain clips below (shared export gain `0.55`, no per-file peak normalization; lower volume first) to hear polyphonic superposition and $A\to B$ vs. $B\to A$ ordering directly:

| Listening Clip (2.400 s, 16 kHz mono) | RMS Level (dBFS) | Peak Level (dBFS) | Physical Mechanism & Listening Cue |
|---|---|---|---|
| [ch07_scene_alarm_plus_voice.wav](../codes/chapters/ch07/audio/ch07_scene_alarm_plus_voice.wav) | $-20.427$ | $-5.917$ | Polyphonic mix: speech formants overlaid with 5 high-frequency dual-tone alarm pulses |
| [ch07_scene_rain_plus_chime.wav](../codes/chapters/ch07/audio/ch07_scene_rain_plus_chime.wav) | $-20.119$ | $-6.303$ | Polyphonic scene: steady broadband rain overlaid with 4 decaying harmonic wind chimes |
| [ch07_temporal_order_ab_vs_ba.wav](../codes/chapters/ch07/audio/ch07_temporal_order_ab_vs_ba.wav) | $-19.110$ | $-7.058$ | Temporal pair: alarm-then-chime in half 1 vs. chime-then-alarm in half 2 (`E07-05` pooled cosine 1.0) |

> **Failure Boundary**: Whenever an LALM uses pooling or windowed adapters wider than inter-event gaps, even fluent clip-level captioning cannot prevent systematic errors on rapid repetition counting ($f_r < 2 / \Delta t_{\mathrm{event}}$) and sub-second temporal ordering.

---

<a name="sec-7-3"></a>

## 7.3 Speech Emotion Recognition and Paralinguistics (Emotion2Vec, Emotion-LLaMA, Omni-Emotion)

The same words "Great job" signal praise with a bright rising contour and sarcasm when spoken low and drawn out; "I'm fine" delivered with vocal tremor and long pauses betrays suppressed anxiety. Everything conveyed beyond literal words belongs to **paralinguistics**: emotion, pragmatic attitude (sarcasm, hesitation, confidence), non-verbal vocalizations (laughter, sighs, sobs, coughs), and prosodic dynamics (rate, stress, pitch contour, loudness).

<a name="sec-7-3-1"></a>

### 7.3.1 Categorical vs. Dimensional Taxonomies and Core Acoustic Correlates

Psychology and speech engineering rely on two complementary annotation frameworks:

- **Categorical Taxonomy**: assigns utterances to mutually exclusive classes such as Ekman's six basic emotions or IEMOCAP's standard four-class split (neutral, happy, angry, sad). Intuitive to label and score, yet unable to capture blended states or intensity gradients.
- **Dimensional VAD Space** (affective Valence–Arousal–Dominance, distinct from Voice Activity Detection in Chapters 1–6 and 9): maps every utterance into continuous **Valence** (negative to positive), **Arousal** (calm to excited), and **Dominance** (submissive to controlling). Acoustic studies consistently show that **arousal** correlates tightly with pitch, rate, and energy, whereas **valence** typically requires linguistic context or facial cues.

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

### 7.3.2 Flagship Emotion and Paralinguistic Systems

Speech emotion understanding has shifted decisively from handcrafted OpenSMILE features plus shallow heads to self-supervised emotional backbones and multimodal reasoning LLMs:

1. **emotion2vec & emotion2vec+ (`arXiv:2312.15185`) — Universal self-supervised emotion representation**. Adapting data2vec 2.0 online teacher-student distillation to unlabeled emotional speech, it jointly optimizes an **utterance-level global emotion loss** and a **frame-level local context loss**. Unlike phoneme-centric HuBERT or WavLM, emotion2vec preserves global paralinguistic dynamics; its scaled **emotion2vec+** family (`seed` / `base` / `large`, 40k+ hours) serves as the standard open backbone for frame- and utterance-level SER, sarcasm, and laughter detection.
2. **SECap (`arXiv:2312.10381`) — Lexical-disentangled speech emotion captioning**. To move past fixed class sets without letting the LLM cheat from literal words, SECap inserts a **Q-Former Bridge-Net** between HuBERT and LLaMA trained with **mutual-information minimization and contrastive alignment** to strip lexical content and describe pure acoustic emotion in free-form text.
3. **Emotion-LLaMA & Emotion-LLaMA v2 (`arXiv:2406.11161`, `arXiv:2601.16449`) — Multimodal emotional reasoning**. Projects speech encoders (HuBERT / Qwen-Audio) alongside multi-view visual encoders (MAE / VideoMAE / FaceXFormer) into an instruction-tuned LLaMA, outputting both emotion labels and causal explanations linking vocal urgency and furrowed brows to anger rather than surprise.
4. **Omni-Emotion (`arXiv:2501.09502`) — Micro-expression and paralinguistic dialogue understanding**. Integrates a dedicated paralinguistic encoder and FaceXFormer micro-expression encoder inside a video MLLM to infer speaker intent, implicit attitude, and subtle affective shifts in natural conversational video.

General omni models—including Qwen2-Audio (`arXiv:2407.10759`), SenseVoice (`arXiv:2407.04051`), OSUM (`arXiv:2501.13306`), and Step-Audio (`arXiv:2502.11946`)—likewise incorporate emotion, gender, age, laughter, and crying tags natively (their primary backbones and ASR details reside in Chapters 4 and 5).

<a name="sec-7-3-3"></a>

### 7.3.3 Two Core Engineering Traps: Cross-Corpus Domain Shift and Text-Shortcut Dominance

High offline SER scores routinely shrink dramatically in production due to two quantitatively verifiable structural failures.

**Trap 1: Cross-Corpus Domain Shift**. Major emotion datasets differ sharply in recording protocol: **IEMOCAP** features studio close-talk acted improvisations at high SNR; **MELD** draws from the sitcom *Friends* with laugh tracks and theatrical delivery; **MSP-Podcast** samples natural podcasts with subtle affect and diverse microphones. Systematic evaluations in **EmoBox** show that strong in-domain classifiers routinely lose 15–30 UA points when transferred across corpora.

A primary driver is **baseline shift and channel scaling**: corpora differ systematically in mean pitch, gain, and baseline speaking rate, invalidating fixed decision boundaries. Experiment `E07-08` reproduces this in an imbalanced 4D prosody space: in-domain performance hits `WA = 0.9152` / `UA = 0.8875`; naive transfer under target shift and scaling crashes to `WA = 0.6970` / `UA = 0.7042`; simply applying **corpus- or speaker-level z-normalization** without retraining recovers `UA = 0.8819` (`WA = 0.9152`).

**Trap 2: Text-Shortcut Dominance and Sarcasm Blindness**. Pretrained LLMs carry overwhelming lexical priors. When literal text ("What a brilliant job.") clashes with acoustic tone (angry scoff), model combined logits as a convex blend of acoustic evidence $\mathbf{z}_{\mathrm{aud}}$ and text prior $\mathbf{z}_{\mathrm{txt}}$: $\mathbf{z}(\alpha) = (1 - \alpha)\mathbf{z}_{\mathrm{aud}} + \alpha\mathbf{z}_{\mathrm{txt}}$.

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

## 7.4 Audio & Multimodal Reasoning, CoT Inverted Scaling, and Test-Time Compute Scaling

Test-time compute scaling with long chain-of-thought traces (`<think>...</think>`) transformed math and coding LLMs. Porting the same recipe to audio hit an unexpected wall rarely seen in text: letting audio models think longer often **lowered** accuracy instead of raising it. This section examines why acoustic reasoning is fundamentally harder than text reasoning, why long CoT triggers **inverted scaling**, and how flagship systems restore acoustic grounding.

> **Cross-Chapter Scope Note**: This section focuses strictly on acoustic reasoning mechanisms, data construction, inverted-scaling dynamics, and conceptual modality-grounded filtering. All RL policy-gradient objectives (GRPO, RLVR, GSPO), group-relative advantage $\hat{A}_j$ derivations, and reward-hacking defenses act here solely as a **black-box verifiable-answer optimization interface** defined in full in Chapter 11 §11.4 and Appendix C §21.1.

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
- **Audio-Reasoner (`arXiv:2503.02318`)**: built the 1.2M-sample **CoTA** corpus on `Qwen2-Audio-Instruct`, enforcing a four-stage structured trace (plan → detailed auditory caption → reasoning → summary) with early test-time scaling gains on MMAU and AIR-Bench.
- **R1-AQA (`arXiv:2503.11197`)**: connected a verifiable-answer RL black-box interface (Chapter 11 §11.4) to `Qwen2-Audio-7B-Instruct` using only ~38k QA pairs, jumping to **`64.5%`** on MMAU `test-mini` above SFT—yet carefully noting that **longer free-form reasoning traces did not reliably beat concise direct answers**.
- **Ke-Omni-R & Audio-Thinker (`arXiv:2508.08039`)**: Ke-Omni-R capped internal thinking on Qwen2.5-Omni-7B around ~50 words to curb drift; Audio-Thinker introduced adaptive gating to skip thinking on trivial perception while engaging deep reasoning on multi-hop questions.
- **Disambiguating three `Omni-R1` papers**: `arXiv:2505.09439` revealed that pure text-only verifiable RL transfers substantial gains to audio LMs, exposing heavy text-shortcut reliance; `arXiv:2505.20256` pairs global-coarse and local-fine dual systems for audio-visual reasoning; `arXiv:2601.09536` explores unified multimodal generative reasoning.
- **Audio Flamingo Sound-CoT (`arXiv:2508.11818`)**: built an automated sound-reasoning pipeline yielding 1.24M `AF-CoT-Train` samples and `AF-Reasoning-Eval` anchored to acoustic evidence.

<a name="sec-7-4-2"></a>

### 7.4.2 Five-Step Dissection: Inverted Scaling and Textual Surrogate Reasoning

Why did early models like R1-AQA grow less accurate as thoughts grew longer? **Step-Audio-R1** (`arXiv:2511.15848`) named this pathology **Inverted Scaling** and diagnosed its mechanism as **Textual Surrogate Reasoning**: because the LLM backbone is overwhelmingly shaped by text pretraining, extending `<think>` fills the context with self-generated fluent text tokens that rapidly dilute cross-modal attention. The model stops looking back at raw audio embeddings, invents a plausible internal "transcript or scene script," and spends hundreds of tokens reasoning rigorously over that fabricated text surrogate.

**Step 1: Attention-Dilution Intuition**. Picture the audio prefix as $T_a$ slightly blurry spectrogram evidence cards on a desk. Every generated `<think>` token adds a crisp, high-affinity handwritten note card. As the stack of notes grows taller, attention lingers ever less on the original audio cards until the model argues solely with its own notes.

**Step 2: Minimal Hand-Calculated Toy Example**. Let a 16-second clip at $12.5\ \mathrm{Hz}$ occupy $T_a = 200$ audio tokens. Suppose self-generated text keys hold an average logit advantage $\Delta_{\mathrm{mod}} = 1.6$ over cross-modal audio keys plus autoregressive echo drift $\lambda_{\mathrm{echo}} = 0.004$ per step $s$:

- At $s = 1$ (start of thinking): text mass is $1 \times e^{1.604} \approx 4.97$, keeping audio attention at $200 / (200 + 4.97) \approx 97.6\%$.
- At $s = 60$: text mass climbs to $60 \times e^{1.84} \approx 377.8$, cutting single-step audio attention to $200 / (200 + 377.8) \approx 34.6\%$.
- At $s = 500$ (tail of long CoT): text mass climbs to $500 \times e^{3.6} \approx 18{,}299$, collapsing audio attention to just **$1.08\%$**.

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

Check both asymptotic regimes of Eqs. (7-11) and (7-12):

1. **Short-chain regime ($L_{\mathrm{cot}} \ll L_0$)**: $\bar{A}_{\mathrm{aud}} \approx 1$, so positive logic gain $G(L_{\mathrm{cot}})$ dominates and accuracy climbs.
2. **Long-chain regime ($L_{\mathrm{cot}} \to \infty$)**: For naive ungrounded models, $g_{\mathrm{naive}}(L_{\mathrm{cot}}) = \bar{A}_{\mathrm{aud}}(L_{\mathrm{cot}}) \to 0$, pulling $\mathrm{Acc}_{\mathrm{naive}}(L_{\mathrm{cot}}) \to p_{\mathrm{surr}} < p_0$—past peak $L^*$, accuracy falls monotonically, **reproducing inverted scaling exactly**. Conversely, maintaining an acoustic-grounding floor $g_{\mathrm{MGRD}}(L_{\mathrm{cot}}) \ge g_{\mathrm{floor}}$ lets $G(L_{\mathrm{cot}}) \to 1$ drive accuracy monotonically toward $g_{\mathrm{floor}}(p_0 + \Delta p_{\mathrm{reason}}) + (1 - g_{\mathrm{floor}})p_{\mathrm{surr}}$, flipping inverted scaling into positive test-time scaling.

In `E07-10` and `E07-11` ($T_a=200$, $\Delta_{\mathrm{mod}}=1.6$, $\lambda_{\mathrm{echo}}=0.004$), mean audio attention drops from `0.7964` at $L=20$ to `0.1381` at $L=500$. Naive accuracy peaks at $L^* = 40$ (**`0.6613`**) and slides to **`0.5044`** at $L = 400$ (a $15.69$-point drop); with acoustic grounding enforced, $L = 400$ climbs monotonically to **`0.8100`** (**`+30.55` points** over naive long CoT).

**Step 4: Visual Guide**.

![Figure 38: Audio attention decay under CoT length scaling and inverted scaling vs. MGRD positive scaling](../figures_en/fig38_ch07_audio_cot_inverted_scaling.png)

![Figure 111: Conceptual diagram of textual surrogate reasoning causing inverted scaling and MGRD modality-grounded filtering](../figures_en/fig111_concept_inverted_scaling_mgrd.png)

Read **Figure 38** and **Figure 111** side by side: Figure 38 plots Eq. (7-11) attention collapse (left) and the turnover past $L^* = 40$ (right), while Figure 111 traces how modality-grounded filtering detects and discards lucky text-surrogate shortcuts.

<a name="sec-7-4-3"></a>

### 7.4.3 Three Representative Solutions to Inverted Scaling: Step-Audio-R1, Audio-DeepThinker, and Audio-R1

Three representative architectures broke inverted scaling via modality-grounded filtering, cold-start-free emergence, and free self-supervised verifiable rewards:

1. **Step-Audio-R1 (`arXiv:2511.15848`) — Modality-Grounded Reasoning Distillation (MGRD)**. Pairs a frozen Qwen2 audio encoder with **Qwen2.5-32B**. Rather than blindly extending CoT, **MGRD** inserts a conceptual **acoustic-grounding filter** inside iterative refinement: candidate traces must pass not only black-box answer verification (Chapter 11 §11.4), but also discard "lucky text-surrogate" traces that guessed correctly without relying on raw acoustic evidence. In `E07-12`, out of 20 candidate traces (12 correct, including 5 low-grounding surrogates), MGRD filtering removes all 5 shortcuts and raises mean grounding from `0.5967` to `0.8171`.

Under an identical evaluation harness (`arXiv:2511.15848` Table 1, speech-to-text reasoning suite), Step-Audio-R1 reverses inverted scaling, surpassing Gemini 2.5 Pro and approaching Gemini 3 Pro:

| Identical-Harness Models (`2511.15848` Tab. 1, %) | 5-Task Avg $\uparrow$ | Big-Bench Audio (S2T) | Spoken MQA | MMSU | MMAU | Wild Speech |
|---|---|---|---|---|---|---|
| **Step-Audio 2** (non-reasoning baseline) | 68.3 | 59.1 | 88.8 | 64.3 | 78.0 | 51.1 |
| **Gemini 2.5 Pro** (closed ref) | 81.5 | 96.1 | 94.8 | 79.3 | 77.4 | 60.0 |
| **Step-Audio-R1** (open MGRD flagship) | **83.6** | **98.7** | 95.2 | 75.9 | 77.7 | 70.6 |
| **Gemini 3 Pro** (closed frontier) | **85.1** | 92.1 | **95.3** | **82.9** | **78.9** | **76.4** |

This lineage bifurcates into two distinct 2026 successors that must not be conflated. **Step-Audio-R1.1** (Jan 2026) targets real-time streaming interaction via a **Dual-Brain Architecture** (*Formulation Brain* + *Articulation Brain*) for asynchronous "think-while-speaking" full-duplex dialogue (Chapter 9).

By contrast, **Step-Audio-R1.5** (`arXiv:2604.25719`, 32B **closed weights**; Apache-2.0 applies only to repo code and evals) diagnoses the **"Verifiable Reward Trap"**: pure RLVR compresses rich continuous speech into brittle discrete answer labels, producing robotic "answering machines" that lose prosodic warmth and conversational immersion.

To escape this trap, Step-Audio-R1.5 shifts to rubric-based **Generative-RM Audio RLHF** (Chapter 11 §11.5), achieving a **`77.97`** 8-benchmark average—including **`98.30`** on **`MMSU`**, **`77.90`** on **`MMAU`**, and **`41.15%`** on **`Audio MultiChallenge`** (`arXiv:2512.14865`).

2. **Audio-DeepThinker (`arXiv:2604.18187`) — Progressive emergence without CoT cold start**. Avoiding expensive synthetic CoT SFT cold starts, Audio-DeepThinker uses a two-stage progressive verifiable-reward curriculum (black-box RL interface in Chapter 11) to elicit acoustic thinking from **zero synthetic CoT SFT**. Internal circuit analysis further reveals that alignment preserves lower acoustic perception while reshaping upper-layer MoE expert routing.
3. **Audio-R1 (`arXiv:2610.34609`) — Self-supervised acoustics as free verifiable rewards**. Because labeled acoustic reasoning data is scarce, Audio-R1 turns three classic self-supervised acoustic tasks—**Identity Detection**, **Masked Region Inpainting**, and **Temporal Ordering**—into zero-annotation, zero-judge verifiable QA rewards. Forced to inspect raw physical signals to solve these hard tasks, the model transfers acoustic reasoning zero-shot to unseen AQA benchmarks.

<a name="sec-7-4-4"></a>

### 7.4.4 Long-Context Temporal Audio CoT, Multi-Hop Grounding, and Audio-Visual Conflict Reasoning

Scaling acoustic reasoning from 10-second clips to 30-minute podcasts and tri-modal video streams exposes three deeper structural hurdles: hour-scale memory decay, single-hop-to-multi-hop reasoning breaks, and **audio-visual conflict** where dense visual priors override real sound.

#### 1. Long-Context Temporal Audio CoT and Multi-Hop Grounding Breaks

Across half-hour to hour-long audio, unanchored text CoT quickly loses track of exact event windows. Frontier systems attack this along three axes:

- **Timestamp-anchored CoT (Temporal Audio CoT)**: **Audio Flamingo Next (AF-Next, `arXiv:2604.10905`)** extends context to **30 minutes** and anchors every `<think>` hop to explicit `[t_start, t_end]` timestamps, reaching **`75.76%`** on `MMAU-v05.15.25` (Captioner), **`63.0%`** on `MMAR`, and **`58.7%`** on `MMAU-Pro` (Think).
- **Hour-scale unedited AQA**: **VoiceGiraffe** (`arXiv:2605.27976`) pairs 123 unedited EN/ZH recordings averaging `55.2` minutes with 1,500 QA triplets—evaluating extreme long-context audio understanding rather than multi-turn dialogue (which belongs to `Audio MultiChallenge`). Together with **BLAB** (`arXiv:2505.03054`) and **AudioMarathon** (`arXiv:2510.07293`), it exposes severe degradation under 30 s windowing and naive KV eviction.
- **256K hybrid backbones & open-weight roles**: **Qwen3.5-Omni** (`arXiv:2604.15804`) combines a 3:1 Gated DeltaNet hybrid MoE with ARIA rate alignment across 256K AV context (`MMAU 82.2%`, `MMAR 80.0%`, `WorldSense 62.8%`, `Daily-Omni 84.68%`). On the open side, **Qwen3-Omni-Captioner**, **MiDashengLM** (`2508.03983` / `2608.11804` / `2610.11156`), **Fun-Audio-Chat** (`2512.20156`), and **DeSTA2.5-Audio** (`2507.02768`) cover low-hallucination captioning, high-throughput understanding, low-rate speech interaction, and anti-forgetting alignment.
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
- **Daily-Omni (`arXiv:2505.17862`)**: 1,197 daily-event AV temporal-alignment questions (25% random chance), where Qwen3.5-Omni-Plus reaches `84.68%`.
- **OmniVideoBench (`arXiv:2510.10689`)**: 1,000 QA pairs on videos up to 30 minutes with CoT traces auditing cross-modal complementarity.
- **AV-Odyssey Bench (`arXiv:2412.02611`)**: 4,555 MCQs tightly coupling pitch, loudness, timbre, and duration to video so visual-only models drop to chance.

<a name="sec-7-4-5"></a>

### 7.4.5 Test-Time Compute Scaling: Best-of-N Acoustic Verifiers, Tool-Augmented Audio CoT, and Streaming Thinking

Once single-chain CoT hits attention dilution and front-end resolution limits, audio test-time compute scales along three orthogonal axes: **parallel acoustic verification**, **active tool inspection**, and **asynchronous streaming thinking**.

#### 1. Best-of-$N$ Parallel Sampling and Counterfactual Acoustic Verifiers

In pure text math, majority voting (self-consistency) over $N$ traces boosts accuracy reliably. In audio QA, however, if all $N$ samples share the same textual surrogate or visual bias, majority voting amplifies a shared hallucination to $100\%$ confidence.

Effective audio Best-of-$N$ therefore relies on **modality-grounded acoustic verifiers**. Two verification signals work best in practice: (1) **counterfactual masking verification**, scoring candidates on original audio versus silenced, time-reversed, or span-masked counterfactuals and keeping only traces whose likelihood drops sharply when the cited audio span is masked; and (2) **rubric-based Generative-RM scoring** (as in Step-Audio-R1.5), jointly auditing acoustic evidence, logical coherence, and natural delivery.

#### 2. Tool-Augmented Audio CoT (Active Listening Loops)

As `E07-06` proved, compressing 100 Hz spectra to 12.5 Hz merges 110 ms pulses irreversibly before the LLM sees them; likewise, one coarse pass over 30-minute audio misses subtle transients. **Tool-augmented Audio CoT** replaces passive one-shot encoding with deterministic inspection calls inside `<think>`:

- **High-rate segment replay (`replay_segment(t1, t2)`)**: scan globally at low frame rate, then re-encode `[t1, t2]` at 50–100 Hz to recover fast pulse counts and note attacks.
- **Spectrogram cropping & bandpass zoom (`spectrogram_crop(t1, t2, f_lo, f_hi)`)**: isolate narrowband alarms, whistles, or harmonics masked by broadband ambience.
- **Acoustic probes & prompted separation (`pitch_onset_probe` / Ch. 8 §8.4 handoff)**: extract exact $f_0$ contours or invoke prompted separation (such as SAM Audio) to strip interferers before answering, converting test-time compute from text rumination into signal re-inspection.

#### 3. Post-RLVR Triad: Offline Verification, Audio RLHF, and Streaming Thinking

Modern audio reasoning now splits cleanly into three complementary regimes matched to latency and behavioral goals:

| 2026 Reasoning Regime | Representative Systems | Core Mechanism & Compute Profile | Strengths & Key Trade-Offs |
|---|---|---|---|
| **Verifiable-Reward Offline CoT (RLVR + MGRD)** | **Step-Audio-R1** (`2511.15848`), **Audio-R1** (`2610.34609`), **Audio-DeepThinker** (`2604.18187`) | MGRD grounding filters or free self-supervised verifiable rewards + offline multi-hop CoT | Excels at closed-form counting and multi-hop QA; over-optimizing alone triggers the Verifiable Reward Trap |
| **Generative-RM Audio RLHF** | **Step-Audio-R1.5** (`2604.25719`, 32B closed weights) | Rubric-based Generative-RM Audio RLHF (Chapter 11 §11.5) | Unifies deep reasoning (`MMSU 98.30`, 8-bench `77.97`) with natural prosodic dialogue |
| **Low-Latency Streaming Thinking** | **Step-Audio-R1.1**, **StepAudio 3 Realtime** (`2609.14005`), **Gemini 3.8 / 4 Live** | Dual-Brain decoupling or tiered `thinking_level` (`MINIMAL`–`HIGH`) + non-blocking background reasoning | Delivers sub-second TTFA (`0.39 s` on Gemini 4 Live; `49.3%` Audio MC on StepAudio 3); relies on Ch. 9–10 async backfill |

> **Step 5 (Falsifiable One-Sentence Failure Boundary)**: Optimizing audio CoT purely on final-answer correctness—without acoustic-grounding filters or audio-visual counterfactual checks—induces textual surrogate drift and visual dominance past ~100 tokens, hurts long-audio multi-hop accuracy, and degrades natural prosody via the Verifiable Reward Trap.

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
\mathbf{b}^{*(\ell)} = \bar{\mathbf{y}} - \mathbf{W}^{*(\ell)\top}\bar{\mathbf{h}}^{(\ell)}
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

In mechanistic ASR studies (`arXiv:2508.15882`), Logit Lens and patching isolated the encoder-decoder cross-attention routes driving Whisper repetition loops. Building on the vision-LLM precursor **`LatentLens`** (Krojer et al., `arXiv:2602.00462`), **Sun et al. (2026, `arXiv:2611.25789`)** adapted latent semantic decoding to detect and mitigate sound-event hallucinations in Qwen2-Audio and Audio Flamingo 3, uncovering a striking insight: when an LALM hallucinates a sound event (e.g., calling an alarm "music"), **cross-attention has often not looked at the wrong frame at all**.

Even when attention peaks cleanly on the true event frames, mapping those attended latent frames to their concept distribution $\mathbf{q}_{\mathrm{att}} = \sum_{t} \alpha_t \mathbf{q}_t$ exposes sharp **semantic mismatch** against the decoded token distribution $\mathbf{p}_{\mathrm{dec}}$—proving deep language priors overrode accurate front-end evidence. In `E07-14`, true-alarm frame attention reaches `0.8000`, yet decoded-vs-attended cosine consistency is just `0.1848` with `0.3642 nats` Jensen-Shannon divergence.

<a name="sec-7-5-3"></a>

### 7.5.3 Five-Step Derivation: Causal Activation Patching and Indirect Effect $\mathrm{IE}(\ell)$

Linear probes measure correlation ("layer $\ell$ contains the information"), not causation ("the final prediction actually uses it"). **Causal Activation Patching** establishes causal necessity via counterfactual intervention.

**Step 1: Surgical Substitution Intuition**. Prepare two inputs differing only in audio: a clean clip (alarm → model predicts alarm) and a corrupted counterfactual (reversed or chime → model predicts distractor). Run the corrupted forward pass, overwrite layer $\ell$'s hidden activation with the cached clean activation, and measure output recovery. If patching layer $\ell$ alone resurrects the right answer, layer $\ell$ is a causal routing hub.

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

Applying **overcomplete Sparse Autoencoders (SAEs)** to audio foundation models resolves this bottleneck. Given hidden activation $\mathbf{x} \in \mathbb{R}^{d_{\mathrm{model}}}$ and overcomplete dictionary width $d_{\mathrm{sae}} \gg d_{\mathrm{model}}$ ($4\times\text{–}16\times$), the $L_1$-regularized autoencoder objective is:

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

| Representative Audio SAE & Steering Work | Venue & Verified arXiv ID | Target Models | Key Mechanistic Findings & Intervention Results |
|---|---|---|---|
| **Mariotte et al.** | arXiv 2025 / ICASSP 2026, `arXiv:2509.24793` | SSL speech/audio models | First systematic proof that SAEs disentangle vocal techniques better than linear probes |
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

In `E07-16`, training a 20D overcomplete `AudioSAE` on 12 superposed acoustic concepts in 8D space achieves reconstruction $R^2 = 0.9628$, mean sparsity $L_0 = 3.638$, and monosemantic recovery **`MCC = 0.9660`**. Steering one hallucination latent via Eq. (7-18) ($\alpha = -0.15$) slashes hallucination rate from `1.000` to **`0.050`** (**`95.0%`** cut) while maintaining clean speech retention at **`1.000 → 1.000`**; `SARSteer` Eq. (7-19) drops benign safe-subspace drift from naive `0.6802` to exact **`0.000000`**.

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
| **Open audio captioning & long-form QA (up to 30 min)** | Audio Flamingo Next (NC) / MiDashengLM-7B (Apache-2.0) / Qwen3-Omni-Captioner / Fun-Audio-Chat | Retain $\ge 12.5\ \mathrm{Hz}$ frame rate + timestamp tokens; avoid NC weights `L12` commercially | Ch. 2 adapters; Ch. 13 boards |
| **Speech emotion recognition & sarcasm understanding** | emotion2vec+ (features) + SECap / Emotion-LLaMA v2 / Omni-Emotion | Track UA & Macro-F1 jointly; enforce deployment speaker z-norm | Ch. 5 ASR+X; Ch. 13 eval |
| **Multi-hop reasoning, long CoT & streaming thinking** | Step-Audio-R1 / R1.5 / Audio-R1 / StepAudio 3 Realtime / Gemini 4 Live | Use MGRD, counterfactual verification, or tool zoom-in; Dual-Brain or `thinking_level` live | Ch. 9–10 duplex; Ch. 11 §11.4–11.5 |
| **Hallucination diagnosis & training-free steering** | Ridge probes + LatentLens / Sun et al. (`2611.25789`) + AudioSAE + SARSteer | Patch causally before intervening; preserve residual for SAE/orthogonal steering | Ch. 5 Whisper loops; Ch. 16 safety |

<a name="sec-7-6-3"></a>

### 7.6.3 16 Zero-GPU Hands-On Exercises (`E07-01` to `E07-16`)

Run the following commands from the repository root to reproduce all 16 deterministic NumPy experiments (core kernels in `codes/chapters/ch07/core/`) and byte-verify all 6 listening clips in ~0.36 s on a laptop CPU:

```bash
.venv/bin/python -m codes.chapters.ch07.chapter07_experiments
.venv/bin/python -m codes.chapters.ch07.examples.generate_ch07_audio --check
```

The 16 exercises are grouped into two difficulty tiers below. Start with the core perception and reasoning exercises, then tackle the advanced grounding and mechanistic interpretability problems:

| Exercise Tier | IDs | Core Topics & Linked Sections |
|---|---|---|
| **Core & Foundational Exercises** | `E07-01`–`E07-11` | CLAP contrastive loss & zero-shot retrieval (§7.1), SED & temporal counting collapse (§7.2), SER prosody & sarcasm shortcuts (§7.3), Audio-CoT decay & inverted scaling (§7.4) |
| **★ Advanced & Frontier Exercises** | `E07-12`–`E07-16` | MGRD acoustic-grounding filter (§7.4), 12-layer Ridge probing, Logit/LatentLens hallucination mismatch, causal activation patching, and AudioSAE/SARSteer interventions (§7.5) |

<a id="e07-01"></a>

#### E07-01: Hand-Calculable CLAP Symmetric InfoNCE and the Orthogonal Limit

Consider a $B = 2$ batch with unit audio embeddings $\hat{\mathbf{a}}_1 = (1, 0)^\top$, $\hat{\mathbf{a}}_2 = (0, 1)^\top$, unit text embeddings $\hat{\mathbf{t}}_1 = (0.8, 0.6)^\top$, $\hat{\mathbf{t}}_2 = (0.6, 0.8)^\top$, and temperature $T_{\mathrm{temp}} = 0.5$.

1. Using Eqs. (7-1)–(7-3), compute $\mathcal{L}_{a\to t}$, $\mathcal{L}_{t\to a}$, the symmetric loss $\mathcal{L}_{\mathrm{CLAP}}$, and the mutual-information lower bound $\ln B - \mathcal{L}_{\mathrm{CLAP}}$.
2. Evaluate a $B = 4$ batch whose audio and text subspaces are strictly orthogonal ($S_{ij} \equiv 0$, $T_{\mathrm{temp}} = 0.07$), and explain the physical meaning of the limit.

**Reference Answer**: For the $2\times 2$ toy batch, the cosine similarity matrix has diagonal entries $0.8$ and off-diagonal entries $0.6$. Scaling by $T_{\mathrm{temp}} = 0.5$ gives diagonal logits $1.6$ and off-diagonal logits $1.2$. Symmetry yields identical row and column losses:

$$
\mathcal{L}_{a\to t} = \mathcal{L}_{t\to a} = -\ln\frac{e^{1.6}}{e^{1.6} + e^{1.2}} = \ln\!\left(1 + e^{-0.4}\right) \approx 0.513015\ \mathrm{nats}.
$$

Thus the directional symmetry difference is exact $0.0$, total loss equals $0.513015\ \mathrm{nats}$, and the mutual-information lower bound is $\ln 2 - 0.513015 = 0.180132\ \mathrm{nats}$. For the $B = 4$ orthogonal batch, all logits vanish and softmax collapses to uniform $1/4$, yielding exact $\ln 4 \approx 1.386294\ \mathrm{nats}$ ($0.0$ error).

This boundary check shows that batch size $B$ sets the random-guessing ceiling $\ln B$. Positive mutual-information gain appears only once true diagonal pairs rise cleanly above off-diagonal negatives.

<a id="e07-02"></a>

#### E07-02: CLAP Hyperspherical Analytic Gradient Audit and Temperature Sweep

Draw $5\times 6$ unnormalized audio and text matrices under fixed seed $2026$ at $T_{\mathrm{temp}} = 0.07$. Verify the analytic audio-embedding and temperature gradients of Eq. (7-5) against central finite differences ($\epsilon = 10^{-6}$). Then sweep $T_{\mathrm{temp}} \in \{0.02, 0.07, 0.50\}$ on a mildly noisy aligned $4\times 4$ batch ($\mathbf{I}_4 + 0.1\mathbf{E}$).

**Reference Answer**: Equation (7-5) multiplies the raw cosine gradient by the hyperspherical Jacobian $\left(\mathbf{I} - \hat{\mathbf{a}}_i\hat{\mathbf{a}}_i^\top\right)/\|\mathbf{a}_i\|_2$, projecting updates onto the unit sphere's tangent plane so steps rotate angles instead of stretching norms. Compared with central finite differences, the maximum elementwise audio gradient error is $1.62\times 10^{-9}$ and the temperature gradient error is $3.75\times 10^{-8}$.

Sweeping temperature on the aligned batch demonstrates the sharpness trade-off:

| Temperature $T_{\mathrm{temp}}$ | Symmetric InfoNCE Loss (nats) | Softmax Regime |
|---|---|---|
| $0.02$ | $0.000000$ | Ultra-sharp; gradients concentrate on a few hard negatives |
| $0.07$ | $0.000011$ | Standard balance of ranking sharpness and stability |
| $0.50$ | $0.364548$ | Overly flat; weak discrimination between positives and negatives |

Production CLAP models therefore parameterize $\ln(1/T_{\mathrm{temp}})$ as a clamped learnable scalar, avoiding both low-temperature gradient spikes and high-temperature underfitting.

<a id="e07-03"></a>

#### E07-03: Zero-Shot Six-Class Acoustic Retrieval and Confusable Margins

Construct six text prototypes in $\mathbb{R}^{12}$ (alarm, rain, chime, speech, bark, siren) from orthonormal basis vectors, then blend siren with alarm via $\mathbf{t}_6 = 0.85\mathbf{q}_6 + 0.35\mathbf{q}_1$ to reflect shared acoustic cues. Perturb each prototype with Gaussian noise ($\sigma = 0.18$, seed $2026$) to create audio embeddings at $T_{\mathrm{temp}} = 0.07$. Evaluate zero-shot top-1 accuracy, bidirectional Recall@1, and cosine margins using Eq. (7-6).

**Reference Answer**: Across the $6\times 6$ unit-normalized similarity matrix, every clip matches its ground-truth text prototype first. Zero-shot top-1 accuracy reaches $1.0000$ ($6/6$), and both audio-to-text and text-to-audio Recall@1 achieve $1.0000$.

Inspecting per-clip margins (top-1 minus top-2 cosine similarity) reveals the hidden risk: while the mean cosine margin is a healthy $0.6341$, the minimum margin tightens to $0.3608$. That tightest boundary falls directly between the acoustically coupled alarm and siren classes.

In deployment, coarse classes separate cleanly, whereas confusable sound families require more descriptive text prompts—such as tonal modulation or temporal rhythm cues—to widen decision margins.

<a id="e07-04"></a>

#### E07-04: Clip-Level Audio Tagging mAP vs. Framewise SED Localization

Consider 6 clips of 40 frames each (240 frames total). Clips 0–3 contain single active events on $[6, 14)$, $[18, 28)$, $[24, 30)$, and $[4, 10)$ (30 positive frames total), while clips 4–5 contain no event. A framewise detector outputs $0.85$ on active frames and $0.12$ elsewhere (threshold $0.5$). Compare framewise SED against global max-pooling broadcast back to all frames on clip AP, frame F1, and frame IoU.

**Reference Answer**: Both methods rank the 4 positive clips ($0.85$) cleanly above the 2 negative clips ($0.12$), so both achieve clip-level tagging $\mathrm{AP} = 1.0000$. Framewise thresholding recovers all 30 active frames with zero false positives, yielding frame $\mathrm{F1} = 1.0000$ and $\mathrm{IoU} = 1.0000$.

Broadcasting the clip max score back across all 40 frames flags $4\times 40 = 160$ frames as positive ($\mathrm{TP} = 30$, $\mathrm{FP} = 130$, $\mathrm{FN} = 0$):

$$
\mathrm{F1}_{\mathrm{pool}} = \frac{2 \times 30}{2 \times 30 + 130} = \frac{60}{190} \approx 0.3158, \qquad
\mathrm{IoU}_{\mathrm{pool}} = \frac{30}{30 + 130} = \frac{30}{160} = 0.1875.
$$

A perfect clip-level tagging AP can therefore mask complete boundary collapse. Timestamp localization requires preserving temporal resolution with frame-level supervision.

<a id="e07-05"></a>

#### E07-05: Temporal Order Blindness Diagnostic ($A\to B$ vs. $B\to A$)

Split the $2.4\ \mathrm{s}$ ($16\ \mathrm{kHz}$) diagnostic track `ch07_temporal_order_ab_vs_ba.wav` at $1.2\ \mathrm{s}$ into $A\to B$ (high-frequency alarm followed by low-frequency chime) and $B\to A$ (chime followed by alarm). Compute magnitude STFTs ($400$-point FFT, $160$-sample hop) to verify Eq. (7-7): compare global mean-pooled cosine similarity against flattened frame-sequence cosine, and compute low-band ($350$–$1200\ \mathrm{Hz}$) minus high-band ($\ge 2000\ \mathrm{Hz}$) energy centroid lag.

**Reference Answer**: Global temporal mean pooling sums all frames symmetrically per Eq. (7-7), erasing event sequence altogether. Consequently, the mean-pooled cosine similarity between $A\to B$ and $B\to A$ is $1.000000$, whereas comparing flattened time-ordered spectrograms drops cosine similarity to $0.0001$.

Measuring the energy-weighted centroid delay $\Delta t = t_{\mathrm{low}} - t_{\mathrm{high}}$ recovers event chronology cleanly. In the $A\to B$ half, the low-frequency chime trails the high-frequency alarm by $+0.4112\ \mathrm{s}$; in the reversed $B\to A$ half, the delay flips sign to $-0.6488\ \mathrm{s}$.

Any audio encoder that ends with order-invariant global pooling reduces soundscapes to a bag of frames and cannot reliably answer "which event occurred first."

<a id="e07-06"></a>

#### E07-06: Rapid Transient Pulse Counting Collapse Under Downsampling

Generate 5 identical Gaussian transient pulses spaced $110\ \mathrm{ms}$ apart (FWHM width $35\ \mathrm{ms}$) on a $100\ \mathrm{Hz}$ ($10\ \mathrm{ms}$) envelope grid. Apply non-overlapping mean pooling down to output rates $\{100, 50, 12.5, 3\}\ \mathrm{Hz}$ and count strict local peaks above $35\%$ of the peak amplitude. Explain the physical sampling limit causing undercounting.

**Reference Answer**: Averaging over strides of $1, 2, 8$, and $33$ frames yields the following peak counts against the ground truth of $5$ events:

| Output Rate | Effective Stride | Counted Peaks | Diagnostic Verdict |
|---|---|---|---|
| $100\ \mathrm{Hz}$ | $10\ \mathrm{ms}$ | $5$ | Exact count |
| $50\ \mathrm{Hz}$ | $20\ \mathrm{ms}$ | $5$ | Exact count |
| $12.5\ \mathrm{Hz}$ | $80\ \mathrm{ms}$ | $2$ | Severe undercounting; adjacent peaks merge |
| $3\ \mathrm{Hz}$ | $330\ \mathrm{ms}$ | $1$ | Complete collapse into a single blob |

Resolving alternating peaks and valleys at $110\ \mathrm{ms}$ spacing demands frame strides well below half the period ($55\ \mathrm{ms}$, i.e., above $\approx 18.2\ \mathrm{Hz}$). Once an adapter pools down to $12.5\ \mathrm{Hz}$ or $3\ \mathrm{Hz}$, inter-pulse valleys vanish irreversibly before reaching the LLM.

<a id="e07-07"></a>

#### E07-07: Physical Prosody Extraction on Three Controlled SER Clips

Analyze the three $2.4\ \mathrm{s}$ ($16\ \mathrm{kHz}$) SER listening tracks synthesized with identical vowel trajectories and shared export gain $0.55$ (excited/fast, calm/slow, hesitant/pause). Using a $512$-sample window ($32\ \mathrm{ms}$), $160$-sample hop ($10\ \mathrm{ms}$), and $-18\ \mathrm{dB}$ active threshold, extract mean pitch $\bar{f}_0$, speaking rate, pause ratio, spectral centroid (Eq. (7-9)), and relative jitter (Eq. (7-8)).

**Reference Answer**: The measured acoustic descriptors separate the three paralinguistic profiles cleanly without any transcript changes:

| Listening Track | Mean Pitch $\bar{f}_0$ | Speaking Rate | Pause Ratio | Spectral Centroid | Relative Jitter |
|---|---|---|---|---|---|
| Excited / fast | $251.34\ \mathrm{Hz}$ | $4.58\ \mathrm{Hz}$ | $0.000$ | $1523.6\ \mathrm{Hz}$ | — |
| Calm / slow | $129.98\ \mathrm{Hz}$ | $2.08\ \mathrm{Hz}$ | $0.211$ | $674.7\ \mathrm{Hz}$ | — |
| Hesitant / pause | $167.16\ \mathrm{Hz}$ | — | $0.557$ | — | $0.0116$ |

Compared with calm delivery, excited speech roughly doubles both pitch and syllable rate, pushes spectral centroid to $1523.6\ \mathrm{Hz}$ (brighter high-frequency harmonics), and eliminates pauses. Hesitant delivery leaves $55.7\%$ of the clip silent with $1.16\%$ pitch jitter—cues completely invisible in plain ASR text.

<a id="e07-08"></a>

#### E07-08: SER Class Imbalance, Cross-Corpus Domain Shift, and z-Norm Repair

Simulate a 4-emotion imbalanced SER dataset (180 neutral, 60 happy, 45 angry, 45 sad; $N = 330$ per split, seed $2026$) in 4D prosody space using a nearest-centroid classifier. Apply an affine target-corpus shift of $\boldsymbol{\mu}_{\mathrm{shift}} = (1.25, 0.65, 0.75, -1.05)$ and scale $(1.25, 1.15, 0.85, 1.30)$. Compare Weighted Accuracy (WA) and Unweighted Accuracy (UA) for in-domain, raw transfer, and domain z-normalized transfer.

**Reference Answer**: Evaluating all three regimes highlights both metric sensitivity and normalization recovery:

| Evaluation Regime | Weighted Accuracy (WA) | Unweighted Accuracy (UA) | Change vs. In-Domain |
|---|---|---|---|
| In-domain test | $0.9152$ | $0.8875$ | Baseline |
| Raw cross-corpus transfer | $0.6970$ | $0.7042$ | $-21.82$ pp WA, $-18.33$ pp UA |
| Domain z-norm transfer | $0.9152$ | $0.8819$ | Near-complete recovery |

Because neutral utterances form $54.5\%$ of the dataset, reporting WA alone hides minority-emotion collapse. Baseline pitch and microphone-gain shifts push target features across fixed source centroids; applying per-speaker or per-corpus z-normalization realigns relative geometry and restores accuracy.

<a id="e07-09"></a>

#### E07-09: Critical Lexical-Shortcut Flip Threshold Under Sarcasm Conflict

Model a 3-class sarcasm conflict ("Great job." delivered angrily) over $\{0=\text{angry/sarcastic},\; 1=\text{happy},\; 2=\text{neutral}\}$. Acoustic logits are $\mathbf{z}_a = (2.4, -0.8, 0.2)^\top$ and lexical logits are $\mathbf{z}_t = (-1.0, 3.0, 0.1)^\top$, combined via $\mathbf{z}(\alpha) = (1 - \alpha)\mathbf{z}_a + \alpha \mathbf{z}_t$. Derive the critical threshold $\alpha^*$ from Eq. (7-10) and determine the predicted class at $\alpha \in \{0.35, 0.50, 0.70\}$.

**Reference Answer**: Compute the margin favoring class $0$ in acoustics and class $1$ in text:

$$
\Delta_a = z_{a,0} - z_{a,1} = 2.4 - (-0.8) = 3.2, \qquad
\Delta_t = z_{t,1} - z_{t,0} = 3.0 - (-1.0) = 4.0.
$$

Substituting into Eq. (7-10) yields the exact crossover point:

$$
\alpha^* = \frac{\Delta_a}{\Delta_a + \Delta_t} = \frac{3.2}{3.2 + 4.0} = \frac{4}{9} \approx 0.4444.
$$

At $\alpha = 0.35 < 4/9$, the model predicts class $0$ (acoustic truth); at $\alpha = 0.50$ and $\alpha = 0.70$, lexical bias overtakes vocal tone and flips the output to class $1$ (happy). Training without conflicting tone-text examples routinely pushes multimodal backbones past $\alpha^*$.

<a id="e07-10"></a>

#### E07-10: Acoustic-Attention Mass Decay Across Audio-CoT Lengths

Set audio prefix length $T_a = 200$ tokens, cross-modal logit gap $\Delta_{\mathrm{mod}} = 1.6$, and self-echo drift $\lambda_{\mathrm{echo}} = 0.004$. Using Eq. (7-11), evaluate both chain-averaged acoustic attention $\bar{A}_{\mathrm{aud}}(L_{\mathrm{cot}})$ and final-step attention $A_{\mathrm{aud}}(L_{\mathrm{cot}})$ over $L_{\mathrm{cot}} \in \{0, 20, 60, 120, 250, 500\}$.

**Reference Answer**: At step $s$, the fixed $T_a = 200$ audio keys compete against growing, self-reinforcing text keys weighted by $s\,\exp(1.6 + 0.004 s)$. Evaluating Eq. (7-11) produces the full decay schedule:

| CoT Length $L_{\mathrm{cot}}$ | Chain-Averaged Audio Attention $\bar{A}_{\mathrm{aud}}$ | Final-Step Audio Attention $A_{\mathrm{aud}}$ |
|---|---|---|
| $0$ | $1.0000$ | $1.0000$ |
| $20$ | $0.7964$ | $0.6508$ |
| $60$ | $0.5791$ | $0.3461$ |
| $120$ | $0.4114$ | $0.1723$ |
| $250$ | $0.2496$ | $0.0561$ |
| $500$ | $0.1381$ | $0.0108$ |

By $L_{\mathrm{cot}} = 500$, mean acoustic attention shrinks to $13.81\%$ and final-step attention plunges to $1.08\%$. The decoder effectively stops listening to the original audio and reasons exclusively over its own self-generated text surrogate.

<a id="e07-11"></a>

#### E07-11: Naive CoT Inverted Scaling vs. MGRD Positive Scaling

Retaining the attention parameters from `E07-10`, evaluate Eq. (7-12) over $L_{\mathrm{cot}} \in \{0, 20, 40, 60, 100, 200, 400\}$ with ideal grounded accuracy $p_{\mathrm{ideal}}(L) = 0.58 + 0.34(1 - e^{-L/45})$ and text-surrogate floor $p_{\mathrm{surr}} = 0.42$. Compare naive CoT against MGRD enforcing a grounding floor $g_{\mathrm{MGRD}}(L) = \max\bigl(g_{\mathrm{naive}}(L), 0.78\bigr)$. Report the naive peak, inverted drop, and MGRD gain at $L = 400$.

**Reference Answer**: Under naive Audio-CoT, early multi-hop reasoning gain lifts accuracy to a peak of $0.6613$ at $L^* = 40$. Beyond that optimum, collapsing acoustic attention drags accuracy back toward the $0.42$ text-surrogate floor, landing at $0.5044$ by $L_{\mathrm{cot}} = 400$—an inverted-scaling drop of $0.1569$ ($-15.69$ pp).

Enforcing the $0.78$ acoustic-grounding floor reverses this failure completely. MGRD climbs steadily to $0.8100$ at $L_{\mathrm{cot}} = 400$, outperforming naive CoT by $+0.3055$ ($+30.55$ pp). Test-time compute scaling in audio reasoning pays off only when acoustic grounding stays locked throughout the chain.

<a id="e07-12"></a>

#### E07-12: ★ Conceptual MGRD Acoustic-Grounding Trace Filter

Suppose an audio reasoning model samples 20 candidate traces: 12 yield the correct final answer (7 acoustically grounded with scores $0.88, 0.84, 0.79, 0.76, 0.91, 0.72, 0.82$, plus 5 low-grounding textual shortcuts with scores $0.21, 0.34, 0.18, 0.42, 0.29$), and 8 are wrong. With grounding threshold $\theta_g = 0.65$, compare outcome-only filtering against MGRD dual filtering on retained count and mean acoustic grounding.

**Reference Answer**: Outcome-only rejection sampling retains all $12$ answer-correct traces, but the 5 lucky shortcuts pull mean acoustic grounding down to

$$
\bar{g}_{\mathrm{naive}} = \frac{5.72 + 1.44}{12} = \frac{7.16}{12} \approx 0.5967.
$$

Applying the MGRD grounding gate ($\ge 0.65$) filters out all $5$ textual-surrogate shortcuts and keeps the $7$ genuinely grounded traces, raising mean grounding from $0.5967$ to $5.72 / 7 \approx 0.8171$ ($+0.2204$).

In verifiable-reward RL or distillation pipelines, discarding "right answer, wrong modality" traces is essential to stop models from reinforcing text-only shortcuts.

<a id="e07-13"></a>

#### E07-13: ★ Twelve-Layer Ridge Linear Probing and Deep Speaker Re-Emergence

Generate synthetic 12-layer hidden activations ($N = 240$, $d = 24$, 5 orthogonal 4D subspaces with 4 classes each, $65\%/35\%$ train/test split, seed $2026$) and fit closed-form Ridge linear probes ($\lambda = 0.5$) via Eqs. (7-13)–(7-14). Identify the peak accuracy layer for acoustics, prosody, phonetics, and semantics, and test whether speaker identity exhibits deep-layer re-emergence.

**Reference Answer**: Solving the closed-form normal equations layer by layer reveals a clean shallow-to-deep representational hierarchy:

- **Attribute peak layers** (1-indexed): low-level acoustics peak at Layer $2$, prosody at Layer $6$, phonetic structure at Layer $7$, and high-level semantics at Layer $11$.
- **U-shaped speaker re-emergence**: speaker linear accuracy starts high at Layer $1$ ($0.8452$), dips sharply in the linguistic middle at Layer $7$ ($0.2262$), and rebounds at Layer $12$ to $0.6429$ ($+0.4167$ above Layer 7, confirming re-emergence).

This probing profile guides downstream layer selection: speaker verification benefits from shallow or final layers, whereas prosodic and phonetic tasks peak in middle layers.

<a id="e07-14"></a>

#### E07-14: ★ Logit Lens Depth Convergence and LatentLens Hallucination Mismatch

Complete two mechanistic diagnostics:

1. Given a 6-layer state trajectory in $\mathbb{R}^6$ and unembedding matrix $\mathbf{W}_U = 2.5\mathbf{I}_6$, compute layerwise top-1 token IDs and KL divergence to the final layer via Eq. (7-15).
2. In an 8-frame LatentLens probe, frames 2–4 carry true alarm evidence (concept 0 probability $0.88$) while background frames carry ambient concept 3 ($0.70$). Attention weights are $(0.04, 0.06, 0.28, 0.32, 0.20, 0.05, 0.03, 0.02)$, yet the decoder emits $(0.08, 0.07, 0.80, 0.05)$ (hallucinating concept 2). Compute true-frame attention mass, concept cosine alignment, and Jensen–Shannon mismatch.

**Reference Answer**: Along the 6-layer Logit Lens trajectory, top-1 predictions shift from foil token $1$ in Layers 1–2 to target token $0$ across Layers 3–6 (sequence $[1, 1, 0, 0, 0, 0]$), while KL divergence to Layer 6 decays from $4.1672\ \mathrm{nats}$ to $0.0\ \mathrm{nats}$.

In the LatentLens hallucination test, cross-attention places $0.28 + 0.32 + 0.20 = 0.8000$ ($80\%$) mass directly on the true alarm frames. Yet cosine alignment between the attended frame concepts and the decoded distribution is only $0.1848$, with $\mathrm{JSD} = 0.3642\ \mathrm{nats}$.

This exposes a key failure mode: audio hallucinations frequently arise not from misdirected attention, but from strong text priors overriding correctly attended acoustic features.

<a id="e07-15"></a>

#### E07-15: ★ Causal Activation Patching and Indirect Effect $\mathrm{IE}(\ell)$

Evaluate Eq. (7-16) on a deterministic 6-layer audio-LLM residual circuit ($d = 12$, seed $2026$) where Layer 3 injects strong audio gain ($1.65$) relative to other layers. Using clean audio $\mathbf{e}_1$, corrupt audio $\mathbf{e}_2$, and prompt $0.3\mathbf{e}_3$, compute clean and corrupt logit margins, normalized indirect effects $\mathrm{IE}_{\mathrm{norm}}(\ell)$, the critical causal layer, and the degenerate zero-effect check ($\mathbf{x}_{\mathrm{corrupt}} = \mathbf{x}_{\mathrm{clean}}$).

**Reference Answer**: Forward passes yield clean margin $m_{\mathrm{clean}} = 1.9693$ and corrupt margin $m_{\mathrm{corrupt}} = -1.3541$ (total effect $3.3234$). Patching clean residual states one layer at a time produces the normalized restoration curve:

$$
\mathrm{IE}_{\mathrm{norm}}(1\text{–}6) = [0.0246,\; 0.0546,\; 0.7191,\; 0.9346,\; 0.9646,\; 1.0000].
$$

The largest marginal jump occurs at Layer $3$ ($\Delta\mathrm{IE}_{\mathrm{norm}} = 0.7191 - 0.0546 = 0.6645$), isolating Layer $3$ as the critical cross-modal routing layer. Under the degenerate identical-input check, maximum absolute indirect effect is exact $0.0$.

Unlike correlational probes, activation patching establishes causal necessity and tells engineers exactly which layer to target before applying sparse steering.

<a id="e07-16"></a>

#### E07-16: ★ AudioSAE Hallucination Clamping and SARSteer Orthogonal Projection

Verify two training-free activation interventions:

1. Superpose $12$ sparse acoustic factors ($k = 2$ active, concept $0$ representing a hallucination trigger) into $\mathbb{R}^8$ ($N = 320$, seed $2026$) and train an overcomplete ReLU AudioSAE ($d_{\mathrm{SAE}} = 20$, $\lambda_1 = 0.25$, $160$ Adam steps) per Eq. (7-17). Clamp the hallucination latent via residual-preserving Eq. (7-18) ($\alpha = -0.15$) on $100$ hallucination and $100$ clean-speech test vectors.
2. In $\mathbb{R}^8$ with 3D benign subspace $\mathbf{Q}_{\mathrm{safe}} = \mathbf{I}_{8\times 3}$ and refusal vector $(0.55, 0.35, 0.20, 0.70, 0.20, 0.10, 0, 0)^\top$ ($\eta = 1.0$), compare benign-subspace drift under naive steering vs. SARSteer Eq. (7-19).

**Reference Answer**: The trained AudioSAE attains reconstruction $R^2 = 0.9628$, mean sparsity $L_0 = 3.638$, and signed mean cosine correlation $\mathrm{MCC} = 0.9660$ against the ground-truth dictionary, cleanly disentangling superposed features.

Residual-preserving clamping cuts hallucination triggers from $1.000$ ($100\%$) down to $0.050$ ($5\%$—a $95.0\%$ relative reduction) while leaving clean-speech accuracy untouched at $1.000$ ($100\%$). Meanwhile, naive refusal steering induces a $0.6802$ drift inside the benign subspace, whereas SARSteer orthogonal projection reduces that drift to exact $0.0$.

Together, both results illustrate surgical model governance: isolate failure latents via sparse dictionaries, then protect benign utility through residual preservation and orthogonal subspace projection.

---

## Further Reading and Primary References

1. **Perception Corpora, Pretrained Encoders & CLAP**: Gemmeke, J. F. et al. (2017), *Audio Set: An Ontology and Human-Labeled Dataset for Audio Events*, IEEE ICASSP; Kim, C. D. et al. (2019), *AudioCaps: Generating Captions for Audios in The Wild*, NAACL (`N19-1011`); Drossos, K. et al. (2020), *Clotho* ([arXiv:1910.09387](https://arxiv.org/abs/1910.09387)); Mei, X. et al. (2023), *WavCaps* ([arXiv:2303.17395](https://arxiv.org/abs/2303.17395)); Gong, Y. et al. (2021), *AST* ([arXiv:2104.01778](https://arxiv.org/abs/2104.01778)); Koutini, K. et al. (2021), *PaSST* ([arXiv:2110.05069](https://arxiv.org/abs/2110.05069)); Chen, S. et al. (2022), *BEATs* ([arXiv:2212.09058](https://arxiv.org/abs/2212.09058)); Chen, W. et al. (2024), *EAT* ([arXiv:2401.03497](https://arxiv.org/abs/2401.03497)); Elizalde, B. et al. (2022/2023), *CLAP & MS-CLAP* ([arXiv:2206.04769](https://arxiv.org/abs/2206.04769), [arXiv:2309.05767](https://arxiv.org/abs/2309.05767)); Wu, Y. et al. (2022), *LAION-CLAP* ([arXiv:2211.06687](https://arxiv.org/abs/2211.06687)).
2. **Large Audio-Language Models (LALMs) & Benchmarks**: Gong, Y. et al. (2023), *LTU & LTU-AS* ([arXiv:2305.10790](https://arxiv.org/abs/2305.10790), [arXiv:2309.14405](https://arxiv.org/abs/2309.14405)); Deshmukh, S. et al. (2023), *Pengi* ([arXiv:2305.11834](https://arxiv.org/abs/2305.11834)); Tang, C. et al. (2023), *SALMONN* ([arXiv:2310.13289](https://arxiv.org/abs/2310.13289)); Chu, Y. et al. (2023/2024), *Qwen-Audio & Qwen2-Audio* ([arXiv:2311.07919](https://arxiv.org/abs/2311.07919), [arXiv:2407.10759](https://arxiv.org/abs/2407.10759)); Xu, J. et al. (2025) / Qwen Team (2026), *Qwen3-Omni & Qwen3.5-Omni* ([arXiv:2509.17765](https://arxiv.org/abs/2509.17765), [arXiv:2604.15804](https://arxiv.org/abs/2604.15804)); Ghosh, S. et al. (2024), *GAMA* ([arXiv:2406.11768](https://arxiv.org/abs/2406.11768)); Kong, Z. et al. (2024) / Ghosh, S. et al. (2025/2026) / Goel, A. et al. (2025), *Audio Flamingo 1, 2, 3 & Next* ([arXiv:2402.01831](https://arxiv.org/abs/2402.01831), [arXiv:2503.03983](https://arxiv.org/abs/2503.03983), [arXiv:2507.08128](https://arxiv.org/abs/2507.08128), [arXiv:2604.10905](https://arxiv.org/abs/2604.10905)); Lu, K.-H. et al. (2024/2025), *DeSTA2 & DeSTA2.5-Audio* ([arXiv:2409.20007](https://arxiv.org/abs/2409.20007), [arXiv:2507.02768](https://arxiv.org/abs/2507.02768)); Dinkel, H. et al. (2025) / Sun, X. et al. (2026) / Hu, J. et al. (2026), *MiDashengLM Trilogy* ([arXiv:2508.03983](https://arxiv.org/abs/2508.03983), [arXiv:2608.11804](https://arxiv.org/abs/2608.11804), [arXiv:2610.11156](https://arxiv.org/abs/2610.11156)); KimiTeam, Ding, D. et al. (2025), *Kimi-Audio Technical Report* ([arXiv:2504.18425](https://arxiv.org/abs/2504.18425)); Xiaomi MiMo Core Team, Zhang, D. et al. (2025), *MiMo-Audio: Audio Language Models are Few-Shot Learners* ([arXiv:2512.23808](https://arxiv.org/abs/2512.23808)); Tongyi Fun Team (2025), *Fun-Audio-Chat* ([arXiv:2512.20156](https://arxiv.org/abs/2512.20156)); Liu, A. H. et al. (2025), *Voxtral* ([arXiv:2507.13264](https://arxiv.org/abs/2507.13264)); Sakshi, S. et al. (2024), *MMAU* ([arXiv:2410.19168](https://arxiv.org/abs/2410.19168)); Ma, Z. et al. (2025), *MMAR* ([arXiv:2505.13032](https://arxiv.org/abs/2505.13032)); Kumar, S. et al. (2025), *MMAU-Pro* ([arXiv:2508.13992](https://arxiv.org/abs/2508.13992)); Wang, D. et al. (2025), *MMSU* ([arXiv:2506.04779](https://arxiv.org/abs/2506.04779)); Kulkarni, A. et al. (2026), *TEMPO* ([arXiv:2608.29999](https://arxiv.org/abs/2608.29999)); Dai, Y. et al. (2026), *TAG-Bench* ([arXiv:2609.01542](https://arxiv.org/abs/2609.01542)).
3. **Speech Emotion Recognition, Paralinguistics & General Suites**: Ma, Z. et al. (2023), *emotion2vec: Self-Supervised Pre-Training for Speech Emotion Representation* ([arXiv:2312.15185](https://arxiv.org/abs/2312.15185)); Xu, Y. et al. (2023), *SECap: Speech Emotion Captioning with Large Language Model* ([arXiv:2312.10381](https://arxiv.org/abs/2312.10381)); Cheng, Z. et al. (2024), *Emotion-LLaMA* ([arXiv:2406.11161](https://arxiv.org/abs/2406.11161)); Peng, X. et al. (2026), *Emotion-LLaMAv2 and MMEVerse* ([arXiv:2601.16449](https://arxiv.org/abs/2601.16449)); Yang, Q., Bai, D., Peng, Y.-X. et al. (2025), *Omni-Emotion* ([arXiv:2501.09502](https://arxiv.org/abs/2501.09502)); An, K. et al. (2024), *FunAudioLLM* (SenseVoice, [arXiv:2407.04051](https://arxiv.org/abs/2407.04051)); Geng, X. et al. (2025), *OSUM: Advancing Open Speech Understanding Models with Limited Resources in Academia* ([arXiv:2501.13306](https://arxiv.org/abs/2501.13306)); Huang, A. et al. (2025), *Step-Audio* ([arXiv:2502.11946](https://arxiv.org/abs/2502.11946)); Yang, Q. et al. (2024), *AIR-Bench* ([arXiv:2402.07729](https://arxiv.org/abs/2402.07729)); Wang, B. et al. (2024), *AudioBench* ([arXiv:2406.16020](https://arxiv.org/abs/2406.16020)); Chen, Y. et al. (2024), *VoiceBench* ([arXiv:2410.17196](https://arxiv.org/abs/2410.17196)).
4. **Acoustic Reasoning, Inverted Scaling, Long-Context & AV Conflict Benchmarks**: Ma, Z. et al. (2025), *Audio-CoT* ([arXiv:2501.07246](https://arxiv.org/abs/2501.07246)); Xie, Z. et al. (2025), *Audio-Reasoner* ([arXiv:2503.02318](https://arxiv.org/abs/2503.02318)); Li, G. et al. (2025), *R1-AQA* ([arXiv:2503.11197](https://arxiv.org/abs/2503.11197)); Rouditchenko, A. et al. (2025) / Zhong, H. et al. (2025) / Cheng, D. et al. (2026), *Omni-R1* ([arXiv:2505.09439](https://arxiv.org/abs/2505.09439), [arXiv:2505.20256](https://arxiv.org/abs/2505.20256), [arXiv:2601.09536](https://arxiv.org/abs/2601.09536)); Wu, S., Li, C., Wang, W. et al. (2025), *Audio-Thinker* ([arXiv:2508.08039](https://arxiv.org/abs/2508.08039)); Kong, Z., Goel, A. et al. (2025), *Audio Flamingo Sound-CoT* ([arXiv:2508.11818](https://arxiv.org/abs/2508.11818)); Tian, F. et al. (2025), *Step-Audio-R1* ([arXiv:2511.15848](https://arxiv.org/abs/2511.15848)); Zhang, Y. et al. (2026), *Step-Audio-R1.5* ([arXiv:2604.25719](https://arxiv.org/abs/2604.25719)); Lin, B. et al. (2026), *StepAudio 3 Realtime* ([arXiv:2609.14005](https://arxiv.org/abs/2609.14005)); He, X. et al. (2026), *Audio-DeepThinker* ([arXiv:2604.18187](https://arxiv.org/abs/2604.18187)); Jeong, J., Ravanelli, M., Wang, Z. et al. (2026), *Audio-R1* ([arXiv:2610.34609](https://arxiv.org/abs/2610.34609)); Yang, C.-K. et al. (2025), *SAKURA* ([arXiv:2505.13237](https://arxiv.org/abs/2505.13237)); Zhao, F. et al. (2026), *HalluAudio* ([arXiv:2604.19300](https://arxiv.org/abs/2604.19300)); Ahia, O. et al. (2025), *BLAB* ([arXiv:2505.03054](https://arxiv.org/abs/2505.03054)); He, P. et al. (2025), *AudioMarathon* ([arXiv:2510.07293](https://arxiv.org/abs/2510.07293)); Ye, J. et al. (2026), *VoiceGiraffe* ([arXiv:2605.27976](https://arxiv.org/abs/2605.27976)); Gosai, A. et al. (2025), *Audio MultiChallenge* ([arXiv:2512.14865](https://arxiv.org/abs/2512.14865)); Gong, K. et al. (2024), *AV-Odyssey Bench* ([arXiv:2412.02611](https://arxiv.org/abs/2412.02611)); Hong, J. et al. (2025), *WorldSense* ([arXiv:2502.04326](https://arxiv.org/abs/2502.04326)); Zhou, Z. et al. (2025), *Daily-Omni* ([arXiv:2505.17862](https://arxiv.org/abs/2505.17862)); Li, C. et al. (2025), *OmniVideoBench* ([arXiv:2510.10689](https://arxiv.org/abs/2510.10689)).
5. **Mechanistic Interpretability, AudioSAE & Steering**: Pasad, A. et al. (2021/2022), *Layer-wise Analysis of Self-Supervised Speech Representations* ([arXiv:2107.04734](https://arxiv.org/abs/2107.04734), [arXiv:2211.03929](https://arxiv.org/abs/2211.03929)); Glazer, N. et al. (2025), *Beyond Transcription: Mechanistic Interpretability in ASR* ([arXiv:2508.15882](https://arxiv.org/abs/2508.15882)); Ma, Y. et al. (2025), *Mechanistic Interpretability of LoRA-adapted Whisper for SER* ([arXiv:2509.08454](https://arxiv.org/abs/2509.08454)); Mariotte, T. et al. (2025), *Sparse Autoencoders Make Audio Foundation Models more Explainable* ([arXiv:2509.24793](https://arxiv.org/abs/2509.24793)); Lin, W. et al. (2025), *SARSteer* ([arXiv:2510.17633](https://arxiv.org/abs/2510.17633)); Huang, T. et al. (2025), *Rebellion* ([arXiv:2511.09682](https://arxiv.org/abs/2511.09682)); Krojer, B. et al. (2026), *LatentLens* ([arXiv:2602.00462](https://arxiv.org/abs/2602.00462)); Sun, T., Lv, M., Yu, C. et al. (2026), *From Attention to Semantics: Detecting and Mitigating Sound Event Hallucinations in Large Audio-Language Models* ([arXiv:2611.25789](https://arxiv.org/abs/2611.25789)); Maghsoudi, M., Mishra, A. et al. (2026), *Causal Subspaces in Brain-to-Speech Decoders* ([arXiv:2602.01247](https://arxiv.org/abs/2602.01247), [arXiv:2609.31992](https://arxiv.org/abs/2609.31992)); Aparin, G. et al. (2026), *AudioSAE* ([arXiv:2602.05027](https://arxiv.org/abs/2602.05027)) & *Whisper Hallucination Steering* ([arXiv:2606.07473](https://arxiv.org/abs/2606.07473)); Pluth, D. et al. (2026), *Interpretability of Whisper Encodings Using SAEs* ([arXiv:2605.12225](https://arxiv.org/abs/2605.12225)); Lin, T.-E., & Lee, H.-Y. (2026), *Steering Where to Listen* ([arXiv:2606.11400](https://arxiv.org/abs/2606.11400)).
