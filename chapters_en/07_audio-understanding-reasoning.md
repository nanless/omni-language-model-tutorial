# Chapter 7: General Audio Understanding, Paralinguistics, Acoustic Reasoning & Mechanistic Interpretability

🌐 [简体中文](../chapters/07_audio-understanding-reasoning.md) ｜ **English**

Imagine a ten-second street recording: an approaching siren rises over intensifying rain while someone drawls *"Great job"* with a sarcastic laugh. If a system crushes that waveform down to plain text, the sarcastic inflection, physical causal cues, and exact event ordering vanish permanently at the text bottleneck.

Previous chapters built the speech and omni-modal foundation: [Chapter 4](04_asr-translation-speaker.md) mastered listening and transcription, [Chapter 5](05_tts-speech-generation.md) mastered speech synthesis, and [Chapter 6](06_multistream-omni-architectures.md) fused them into multi-stream autoregressive, Thinker–Talker, and sparse-MoE omni backbones. This chapter tackles the next core capability: teaching models to comprehend environmental sounds and music structure, read paralinguistic emotion beyond literal words, stay anchored to acoustic evidence during long chain-of-thought reasoning, and open the black box to localize and steer hallucination circuits.

> **Prerequisites & Reading Guide**: This chapter belongs to **Gate 2b**, assuming Chapter 0 (cosine similarity, softmax, cross-entropy, linear algebra), Chapter 2 acoustic front-ends, and Chapter 6 omni backbones. Read **§7.1–§7.4** and **§7.6** on a first pass, saving `[★★ Advanced]` **§7.5** (mechanistic interpretability & AudioSAE) and proof drawers for a second pass. Verifiable-reward RL (RLVR) and GRPO are treated as black-box interfaces owned by [Chapter 13 §13.2](13_audio-reinforcement-learning.md#sec-13-2) and Appendix C §23.1. Zero-GPU scripts live in [`chapter07_experiments.py`](../codes/chapters/ch07/chapter07_experiments.py); full leaderboards and licenses reside in [`ecosystem.html`](../site_en/ecosystem.html), [HB-02](../codes/chapters/ch00/research_en/02_asr_tts_and_omni_models.md), and [HB-06](../codes/chapters/ch00/research_en/06_benchmarks_errata_and_licenses.md), alongside [Lab 1](../assets/readme/lab/lab01_mel_rvq_codec.html?lang=en) and [Lab 5](../assets/readme/lab/lab05_grpo_diffro_alignment.html?lang=en).

### Core Notation Quick Reference

| Symbol | Meaning & Engineering Role | Dimension / Units / Indexing |
|---|---|---|
| $\hat{\mathbf{a}}_i,\ \hat{\mathbf{t}}_j,\ T_{\mathrm{temp}}$ | Unit audio/text embeddings, contrastive temperature | $\in\mathbb{R}^d$ ($\Vert \cdot\Vert _2=1$), $T_{\mathrm{temp}}>0$ (CLAP default `0.07`) |
| $S_{ij},\ L_{ij},\ \mathcal{L}_{\mathrm{CLAP}}$ | Cosine similarity, scaled logits, symmetric loss | $S_{ij}\in[-1,1]$, $L_{ij}=S_{ij}/T_{\mathrm{temp}}$, units `nats` |
| $\mathbf{x}[\ell],\ \bar{\mathbf{x}},\ f_r$ | Frame-$\ell$ acoustic feature, temporal mean, frame rate | Frame index $\ell\in\{1,\dots,T\}$, frame rate in `Hz` |
| $f_0[\ell],\ \mathrm{Jitter}_{\mathrm{rel}},\ f_{\mathrm{cent}}[\ell]$ | Fundamental frequency, relative pitch jitter, active spectral centroid | $f_0, f_{\mathrm{cent}}$ in `Hz`; jitter dimensionless |
| $\alpha^*,\ \Delta_a,\ \Delta_t$ | Text-shortcut flip threshold, acoustic & text lead margins | $\alpha^*\in(0,1)$, $\Delta_a,\Delta_t>0$ |
| $T_a,\ s,\ L_{\mathrm{cot}},\ A_{\mathrm{aud}}(s)$ | Audio keys, decode step, CoT length, step audio attention | Calibrated $T_a=200,\ \Delta_{\mathrm{mod}}=1.6,\ \lambda_{\mathrm{echo}}=0.004$ |
| $\tilde{\mathbf{H}}^{(l)},\ \mathrm{IE}(l),\ \gamma$ | Layer-$l$ centered states, causal indirect effect, SAE suppression | Network layer $l\in\{1,\dots,L\}$ (distinct from frame $\ell$); $\gamma=1-\alpha$ |

---

<a name="sec-7-1"></a>

## 7.1 General Acoustic Perception & CLAP Contrastive Alignment

Before large audio language models, general audio understanding rested on four tasks of increasing temporal resolution: **Audio Tagging** answers which sounds exist in a clip (clip-level mAP across 527 AudioSet classes); **Sound Event Detection (SED)** pinpoints onset/offset timestamps (frame-level F1 and IoU); **Acoustic Scene Classification (ASC)** identifies the recording environment; and **Audio–Text Retrieval / Automated Audio Captioning (AAC)** bridges waveforms with open text (anchored by AudioCaps, Clotho, and WavCaps).

General acoustic encoders standardized around spectrogram patching and self-supervised masking: **AST** (`arXiv:2104.01778`) slices Mel spectrograms into $16\times 16$ patches for a pure Transformer; **PaSST** (`arXiv:2110.05069`) drops entire frequency/time bands during training (Patchout) to cut compute; **BEATs** (`arXiv:2212.09058`) iteratively trains discrete acoustic tokenizers for non-speech semantics; and **EAT** (`arXiv:2401.03497`) pairs utterance- and frame-level targets for fast pretraining.

To escape closed class lists, **Contrastive Language–Audio Pretraining (CLAP)** projects audio and text onto a shared unit hypersphere, turning zero-shot classification and cross-modal retrieval into a single dot product. The family grew from original CLAP (`2206.04769`) through HTSAT + variable-length fusion **LAION-CLAP** (`2211.06687`) to 4.6M-pair **MS-CLAP** (`2309.05767`).

<a name="sec-7-1-1"></a>

### 7.1.1 Symmetric In-Batch InfoNCE Loss, Hypersphere Gradients & Zero-Shot Queries

> **Intuition Anchor**: Picture a batch as a room holding $B$ vinyl records and $B$ liner notes. Symmetric contrastive learning aligns both spaces in three steps: first project every vector onto the unit sphere so only angles remain; next divide cosines by $T_{\mathrm{temp}}=0.07$—a **$1/0.07 \approx 14.3\times$ amplification** that stretches narrow cosine gaps in $[-1, 1]$ across $[-14.3, +14.3]$ so softmax produces sharp peaks; finally apply **bidirectional row-wise (audio-to-text) and column-wise (text-to-audio) normalization** and average both losses so neither modality can collapse one-sidedly.

Given $B$ audio–text pairs $\{\mathbf{a}_i\}_{i=1}^B, \{\mathbf{t}_j\}_{j=1}^B\subset\mathbb{R}^d$, unit normalization, temperature scaling, and symmetric InfoNCE read:

$$
\begin{aligned}
\hat{\mathbf{a}}_i &= \frac{\mathbf{a}_i}{\|\mathbf{a}_i\|_2}, \qquad
\hat{\mathbf{t}}_j = \frac{\mathbf{t}_j}{\|\mathbf{t}_j\|_2}, \qquad
S_{ij} = \hat{\mathbf{a}}_i^\top \hat{\mathbf{t}}_j, \qquad
L_{ij} = \frac{S_{ij}}{T_{\mathrm{temp}}}, \\
P^{(a\to t)}_{ij} &= \frac{\exp(L_{ij})}{\sum_{k=1}^{B}\exp(L_{ik})}, \qquad
P^{(t\to a)}_{ij} = \frac{\exp(L_{ji})}{\sum_{k=1}^{B}\exp(L_{ki})}, \\
\mathcal{L}_{\mathrm{CLAP}} &= \frac{1}{2}\left(
-\frac{1}{B}\sum_{i=1}^{B}\ln P^{(a\to t)}_{ii}
-\frac{1}{B}\sum_{i=1}^{B}\ln P^{(t\to a)}_{ii}
\right)
\end{aligned}
\tag{7-1}
$$

| Symbol | Role | Plain-English Meaning | Dimension / Units & Range |
|---|---|---|---|
| $\hat{\mathbf{a}}_i,\ \hat{\mathbf{t}}_j$ | Input | Unit-sphere embeddings of audio $i$ and text $j$ | $\in\mathbb{R}^d$, $\Vert \hat{\mathbf{a}}_i\Vert _2=\Vert \hat{\mathbf{t}}_j\Vert _2=1$ |
| $S_{ij},\ L_{ij}$ | State | Audio–text cosine similarity and temperature-scaled logit | $S_{ij}\in[-1,1]$, $L_{ij}\in\mathbb{R}$ |
| $T_{\mathrm{temp}}$ | Control | Contrastive temperature controlling softmax sharpness | $T_{\mathrm{temp}}>0$; CLAP default `0.07` |
| $P^{(a\to t)}_{ij},\ P^{(t\to a)}_{ij}$ | State | Row-wise (audio→text) and column-wise (text→audio) probabilities | $\in(0,1)$, summing to $1$ along retrieval axis |
| $\mathcal{L}_{\mathrm{CLAP}}$ | Target | Mean bidirectional InfoNCE loss (lower means tighter alignment) | Non-negative `nats`; random baseline $\ln B$ |

**30-Second Hand Calculation & Degenerate Limit**: Set $B=2$, $\hat{\mathbf{a}}_1=(1,0)^\top,\ \hat{\mathbf{a}}_2=(0,1)^\top$, and $\hat{\mathbf{t}}_1=(0.8,0.6)^\top,\ \hat{\mathbf{t}}_2=(0.6,0.8)^\top$. First build the $2\times 2$ cosine matrix $\mathbf{S}$:

$$
\mathbf{S} = \begin{pmatrix} S_{11} & S_{12} \\ S_{21} & S_{22} \end{pmatrix} = \begin{pmatrix} 0.8 & 0.6 \\ 0.6 & 0.8 \end{pmatrix}
$$

Here diagonal entries hold positive matches $S_{11}=S_{22}=0.8$ while off-diagonals hold hard negatives $S_{12}=S_{21}=0.6$ (margin $\Delta S=0.20$). By symmetry, each row reduces to $\ln(1+e^{-\Delta S/T_{\mathrm{temp}}})$; the table below compares four temperature settings on logit gap, match probability, and hard-negative repulsion $P_{12}/T_{\mathrm{temp}}$:

| Temperature $T_{\mathrm{temp}}$ | Scaled Gap $\Delta S/T_{\mathrm{temp}}$ | Positive Prob $P_{11}$ | Loss $\mathcal{L}_{\mathrm{CLAP}}$ (`nats`) | Hard-Neg Push $P_{12}/T_{\mathrm{temp}}$ | Behavioral Regime |
|---|---|---|---|---|---|
| `1.00` (too flat) | `0.2000` | `0.5498` | `0.5981` | `0.4502` | Near coin flip, weak gradients |
| `0.35` (moderate) | `0.5714` | `0.6391` | `0.447706` | `1.0312` | Separation builds up |
| `0.15644` (2-way peak) | `1.2784` | `0.7822` | `0.2457` | **`1.3923`** | Peak repulsion on hard negatives |
| **`0.07` (CLAP default)** | **`2.8571`** | **`0.9457`** | **`0.0558`** | `0.7759` | `14.3×` stretch locks true matches |

Degenerate check (`E07-01`): When $S_{ij}\equiv 0$ or $T_{\mathrm{temp}}\to\infty$, softmax collapses to uniform $1/B$ and loss equals exactly $\ln B$ ($B=4$: `1.386294 nats`, `0.0` error). In expectation, InfoNCE lower-bounds mutual information $I(A;T)\ge \ln B - \mathbb{E}[\mathcal{L}_{\mathrm{CLAP}}]$ (Appendix C §23.3).

**Why derive both gradients explicitly?** First, because $L_2$ normalization divides out vector length, inflating $\|\mathbf{a}_i\|_2$ cannot improve cosine similarity, so updates must remain strictly tangent to the sphere. Second, when $T_{\mathrm{temp}}$ is learnable, we need to see why gradient descent continually drives it toward $0^+$ and why implementations clamp a lower bound. Differentiating Eq. (7-1) and projecting back through $\frac{1}{\|\mathbf{a}_i\|_2}(\mathbf{I}-\hat{\mathbf{a}}_i\hat{\mathbf{a}}_i^\top)$ yields:

$$
\begin{aligned}
\frac{\partial \mathcal{L}_{\mathrm{CLAP}}}{\partial L_{mn}}
&= \frac{1}{2B}\left(P^{(a\to t)}_{mn} + P^{(t\to a)}_{nm} - 2\delta_{mn}\right), \\
\mathbf{g}_{\hat{\mathbf{a}}, i} &= \frac{1}{T_{\mathrm{temp}}}\sum_{j=1}^{B}\frac{\partial \mathcal{L}_{\mathrm{CLAP}}}{\partial L_{ij}}\,\hat{\mathbf{t}}_j, \qquad
\nabla_{\mathbf{a}_i}\mathcal{L}_{\mathrm{CLAP}} = \frac{\mathbf{g}_{\hat{\mathbf{a}}, i} - (\mathbf{g}_{\hat{\mathbf{a}}, i}^\top \hat{\mathbf{a}}_i)\hat{\mathbf{a}}_i}{\|\mathbf{a}_i\|_2}, \\
\frac{\partial \mathcal{L}_{\mathrm{CLAP}}}{\partial T_{\mathrm{temp}}} &= -\frac{1}{T_{\mathrm{temp}}^2}\sum_{i=1}^{B}\sum_{j=1}^{B}\frac{\partial \mathcal{L}_{\mathrm{CLAP}}}{\partial L_{ij}}\, S_{ij}
\end{aligned}
\tag{7-2}
$$

| Symbol | Role | Plain-English Meaning | Dimension / Units & Range |
|---|---|---|---|
| $\delta_{mn}$ | Index | Kronecker delta (`1` on matching diagonal, `0` off-diagonal) | Scalar $\in\{0,1\}$ |
| $\mathbf{g}_{\hat{\mathbf{a}}, i}$ | State | Upstream gradient with respect to unit audio embedding $\hat{\mathbf{a}}_i$ | $\in\mathbb{R}^d$, contains radial and tangent parts |
| $\nabla_{\mathbf{a}_i}\mathcal{L}_{\mathrm{CLAP}}$ | Target | Pure tangent-space gradient returned to raw audio embedding | $\in\mathbb{R}^d$, strictly orthogonal to $\hat{\mathbf{a}}_i$ |
| $\partial\mathcal{L}_{\mathrm{CLAP}}/\partial T_{\mathrm{temp}}$ | Target | Temperature scalar gradient; stays positive once positives lead | Real scalar; requires lower-bound clamping |

**Two-Sentence Geometric Intuition**: Picture raw gradient $\mathbf{g}_{\hat{\mathbf{a}},i}$ as an arrow poking obliquely outward from the unit sphere, whose radial shadow along $\hat{\mathbf{a}}_i$ is $(\mathbf{g}_{\hat{\mathbf{a}},i}^\top \hat{\mathbf{a}}_i)\hat{\mathbf{a}}_i$. Subtracting that radial shadow leaves an arrow gliding purely along the sphere tangent, rotating angles cleanly without stretching or shrinking vector norm. In `E07-02`, Eq. (7-2) matches central finite differences to `1.62e-9` (audio) and `3.75e-8` (temperature).

<details data-pdf-mode="open-compact">
<summary>Derivation Proof: 72.7× Hard-Negative Focus and Learnable Temperature Lower-Bound Clamping</summary>

The repulsion weight ratio between any two negatives in the same row is $P^{(a\to t)}_{ij}/P^{(a\to t)}_{ik}=\exp((S_{ij}-S_{ik})/T_{\mathrm{temp}})$. At $T_{\mathrm{temp}}=0.07$, a hard negative ($S_{ij}=0.35$) feels $e^{0.30/0.07}\approx 72.7\times$ stronger repulsion than an easy negative ($S_{ik}=0.05$).

Substituting line 1 into the temperature gradient gives $\frac{\partial\mathcal{L}_{\mathrm{CLAP}}}{\partial T_{\mathrm{temp}}}=\frac{1}{B T_{\mathrm{temp}}^2}\sum_{i=1}^{B}\bigl(S_{ii}-\frac{1}{2}\mathbb{E}_{P^{(a\to t)}_i}[S_{ij}]-\frac{1}{2}\mathbb{E}_{P^{(t\to a)}_i}[S_{ji}]\bigr)$. Whenever positives beat softmax-weighted averages, this derivative stays positive, driving $T_{\mathrm{temp}}\to 0^+$ (`E07-02` loss drops from `0.364548` at `0.50` to `1.1e-5` at `0.07` and `0.0` at `0.02`). Implementations therefore parameterize $\ln(1/T_{\mathrm{temp}})$ clamped at $\le \ln 100$ to avoid unstable gradients.

</details>

At inference, CLAP performs zero-shot classification without fine-tuning. A **prompt prototype** turns each candidate class into a full descriptive phrase (such as `"a sound of a dog barking"`) encoded once by the frozen text tower into a fixed unit-sphere landmark $\hat{\mathbf{t}}_c$; incoming audio maps onto the same sphere, assigning highest probability to the closest landmark:

$$
P(c \mid \mathbf{a}) = \frac{\exp\!\left(\hat{\mathbf{a}}^\top \hat{\mathbf{t}}_c / T_{\mathrm{temp}}\right)}{\sum_{c'=1}^{C}\exp\!\left(\hat{\mathbf{a}}^\top \hat{\mathbf{t}}_{c'} / T_{\mathrm{temp}}\right)}
\tag{7-3}
$$

> **Symbol Gloss**: $c\in\{1,\dots,C\}$ indexes candidate sound classes; $\hat{\mathbf{t}}_c\in\mathbb{R}^d$ is class $c$'s unit-sphere prompt prototype landmark; $P(c\mid\mathbf{a})$ is zero-shot posterior probability. In `E07-03`'s 6-class lab, Top-1 hits `1.0000`, yet spectrally similar `"alarm"` and `"siren"` compress minimum cosine margin to `0.3608` (vs. `0.6341` mean), showing why fine-grained acoustic descriptions matter.

![Figure 35: CLAP In-Batch Cosine Similarity Matrix and Mid/Late-Training InfoNCE Temperature Gradient Control](../figures_en/fig35_ch07_clap_infonce_matrix.png)

**Three Steps to Read Figure 35**: (1) Panel `(a)` pulls diagonal matches to `0.84–0.91`, while four red boxes highlight boundary-defining hard negatives (rain vs. footsteps `0.34/0.33`, bark vs. siren `0.31/0.30`). (2) Panel `(b)` sweeps 120 log-spaced temperatures across 6 candidates: mid-training (`0.55` pos / `0.35` hard neg) peaks gradient weight near $T_{\mathrm{temp}}\approx 0.118$, whereas converged late training (`0.85` / `0.34`) nears zero push at `0.07`. (3) Audit minimum confusable-class margins alongside Top-1 accuracy.

<a name="sec-7-1-2"></a>

### 7.1.2 Resolution Rift Between Clip Tagging & Frame-Level Event Detection

Clip-level contrastive vectors cannot replace Sound Event Detection (SED) because terminal **global temporal pooling** erases time coordinates. A quick tally makes this concrete: in a `40`-frame clip where a bark spans only `8` frames (`32` silent), broadcasting a positive clip tag across all `40` frames catches every true bark frame (`TP = 8, FN = 0`) while falsely flagging all `32` silent frames (`FP = 32`), slashing frame precision to `8/40 = 20%`, frame `IoU` to `0.20`, and `F1` to `0.3333`.

`E07-04` quantifies this split across six 40-frame clips: framewise predictions achieve clip `AP = 1.0000`, frame `F1 = 1.0000`, and `IoU = 1.0000`, whereas broadcast global max-pooling (`TP = 30, FP = 130` combined) keeps clip `AP = 1.0000` while crashing frame `F1` to **`0.3158`** and `IoU` to **`0.1875`**. Dual-encoder pooling also induces **bag-of-sounds collapse**, failing to distinguish *"bark then bell"* from *"bell then bark"* (CompA benchmark, [HB-06](../codes/chapters/ch00/research_en/06_benchmarks_errata_and_licenses.md) `D68`).

Before reading the LALM leaderboards in §7.2, here is a quick 3-row glossary of the chapter's core audio understanding benchmarks:

| Benchmark | Plain-English Translation | Core Capability Tested |
|---|---|---|
| **MMAU** | Massive Multi-Task Audio Understanding | Broad multiple-choice comprehension across speech, sound, and music |
| **MMAU-Pro** | Harder anti-shortcut upgrade of MMAU | Strips text-guessable shortcuts to expose true acoustic perception |
| **MMAR** | 1,000-item Multi-Hop Audio Reasoning | Chains multiple fine acoustic cues with multi-step world logic |

> **Section Failure Boundary**: Applying globally pooled CLAP embeddings directly to event localization, or training with batch size $B$ far below class cardinality, can sustain high clip mAP while collapsing frame IoU and near-synonym margins.

---

<a name="sec-7-2"></a>

## 7.2 Large Audio Language Models, Music Understanding & Three Structural Blind Spots

Compressing a clip into one CLAP vector blocks open-ended dialogue and multi-turn Audio Question Answering (AQA). **Large Audio Language Models (LALMs)** chain an acoustic encoder, an order-preserving projector, and an instruction LLM so audio frames enter autoregressive reasoning directly alongside text tokens.

![Figure 110: Typical LALM Architecture Flow for Audio Captioning and Audio QA with Key Perception Bottlenecks](../figures_en/fig110_concept_lalm_caption_aqa.png)

**Four Steps to Read Figure 110**: Trace a 10 s, 16 kHz *"siren + frustrated speech"* clip: (1) overlapping sources sum linearly in one waveform; (2) encoders evolved from dual-tower fusion (Whisper for speech + BEATs for events) to unified towers (AF-Whisper / AuT), outputting 500 frames (`50 Hz`); (3) an order-preserving projector stacks 4 frames into 125 tokens (`12.5 Hz`), shortening length `4×` while preserving time order; (4) the 125 audio vectors join text prompts inside the LLM to output captions, emotion, or timestamps.

<a name="sec-7-2-1"></a>

### 7.2.1 Four Architectural Milestones & the 2026-12 Landscape

From 2023 to 2026, audio understanding backbones solved four consecutive failures—**incomplete perception, task overfitting, short context, and text forgetting** (pioneers LTU/Pengi and 20+ model specs live in [`ecosystem.html`](../site_en/ecosystem.html) and [HB-02](../codes/chapters/ch00/research_en/02_asr_tts_and_omni_models.md)):

- **Dual-tower complementarity & activation tuning (SALMONN, `2310.13289`)**: Concatenated Whisper + BEATs framewise through a windowed Q-Former (`~0.33 s`/window; 17 frames = `0.34 s` at 50 Hz) and cured multi-task SFT overfitting with small-scale long-story activation tuning.
- **Natural instructions & fine-grained captioning (Qwen2-Audio / Qwen3-Omni-Captioner, `2407.10759` / `2509.17765`)**: Dropped rigid task tags; Apache-2.0 `Qwen3-Omni-30B-A3B-Captioner` became the go-to low-hallucination caption teacher for Chapters 11–12.
- **Long-window temporal grounding (Audio Flamingo 3 / AF-Next, `2507.08128` / `2604.10905`)**: Unified AF-Whisper + light MLP; **AF3** (`~8.2B` total effective params including AF-Whisper + 7B LLM) introduced long-audio reasoning, while **AF-Next** scaled continuous windows to **30 minutes** across **Captioner / Think / Instruct** variants (check NVIDIA OneWay non-commercial license `L12`).
- **Anti-forgetting & efficient 5 Hz open models (DeSTA2.5-Audio / MiDashengLM-7B / Fun-Audio-Chat)**: **DeSTA2.5-Audio** (`2507.02768`) used 5M self-generated alignment captions to protect text skills; **MiDashengLM-7B** (`2508.03983`, Apache-2.0) compressed audio to 5 Hz for `3.2×` throughput (batch 8) and up to `4×` faster TTFT vs. Qwen2.5-Omni-7B; **Fun-Audio-Chat** (`2512.20156`, Apache-2.0) uses 5 Hz dual-resolution coupling.
- **Late-2026 enterprise omni understanding**: **Amazon Nova 2 Omni** offers a 1M context jointly over 10-language speech, video, and documents (distinct from live-duplex Nova 2.5 Sonic); **Gemini 3.7 Flash** (2026-08) brings 1M context and tunable `low/medium/high` thinking; **AGIBOT WITA-Omni 1.0** reached **`86.22%`** on **Daily-Omni** (ahead of `Qwen3.8-Omni-Flash` `85.1%` and `Qwen3.5-Omni-Plus` `84.68%`).

<a name="sec-7-2-2"></a>

### 7.2.2 Same-Protocol Pareto Slice & MMAU Alignment Rules (2026-12-25)

Reading audio understanding leaderboards demands locking **split version**, **subset vs. total**, and **variant mode**:

- **Never substitute subsets for overall scores**: `MiMo-Audio-7B-Instruct` (`2512.23808` Table 8) scores **`74.7%` overall** on MMAU `v05.15.25` test-mini (`74.90%` in v1; `72.59%` full test)—`81.68%` is the Sound subset alone (`MMAU-Pro` **`53.35%`**, `Big-Bench Audio S2T` **`72.9%`**).
- **Closed reference anchor**: `GPT-4o Audio (2412)` logs **`62.5%`** on MMAU `v05.15.25` (Qwen3-Omni Table 7), **`52.5%`** on `MMAU-Pro`, **`63.5%`** on `MMAR`, and **`70.2%`** on `Big-Bench Audio (S2T)`.
- **Separate all three `AF-Next` variants**: `AF-Next-Captioner` (MMAU `75.76%` / MMAR `63.0%` / MMSU `63.3%`, no MMAU-Pro), `AF-Next-Think` (`MMAU-Pro 58.7%`, RoTE reasoning), and `AF-Next-Instruct` (MMAU `74.2%` / MMAU-Pro `56.9%` / MMAR `59.7%`), separate from `Audio Flamingo 3 (8.2B, +Think)` (MMAU `74.26%` / MMAR `60.1%` / re-eval MMAU-Pro `51.7%`).

Five Pareto anchors follow; the full 20+ model Matrix 4 lives in [`ecosystem.html`](../site_en/ecosystem.html) (truth source [`reports/snapshots/2026-12.json`](../reports/snapshots/2026-12.json)) and [HB-06](../codes/chapters/ch00/research_en/06_benchmarks_errata_and_licenses.md):

| Representative Model (Access, 2026-12-25) | MMAU (%) $\uparrow$ | MMAU-Pro (%) $\uparrow$ | MMAR (%) $\uparrow$ | Protocol & Positioning |
|---|---|---|---|---|
| **Qwen3.5-Omni-Plus** (Closed) | **82.2** (test-mini) | — | 80.0 | `2604.15804`; VoiceBench `93.1`, MMSU `82.8` |
| **Gemini 3.1 Pro** (Closed) | 81.1 (test-mini) | **72.2** | **83.7** | `2604.15804`; multi-hop reasoning & anti-shortcut leader |
| **Audio-DeepThinker** (Open) | **78.5** (v05.15) | — | **74.0** | `2604.18187`; Interspeech 2026 winner, 2-stage reasoning |
| **Fun-Audio-Chat-30B-A3B** (Open) | 77.9 | 59.9 | — | `2512.20156` (Apache-2.0); 5 Hz dual-resolution workhorse |
| **Step-Audio-R1** (32B Open) | 77.7 | — | — | `2511.15848`; Modality-Grounded Reasoning Distillation (MGRD) acoustic grounding, `Big-Bench Audio 98.7%` |

![Figure 36: 2025–2026 LALM Comparison on MMAU & MMAR and Step-Audio-R1 Five-Task Reasoning Jump](../figures_en/fig36_ch07_mmau_mmar_leaderboard.png)

**Two Steps to Read Figure 36**: (1) Panel `(a)` contrasts MMAU (blue) against 1,000-item multi-hop MMAR (brown, `2505.13032`): `AF3` (`74.3% → 60.1%`) and `Qwen2.5-Omni-7B` (`65.6% → 56.7%`) dip sharply on multi-hop reasoning, whereas `Gemini 3.1 Pro` (`83.7%`) and `Qwen3.5-Omni-Plus` (`80.0%`) hold above `80%`. (2) Panel `(b)` previews acoustic-grounded distillation: `Step-Audio-R1` leaps **`+39.6 pp`** on `Big-Bench Audio` (`59.1% → 98.7%`), lifting its 5-task average to **`83.6%`**.

<a name="sec-7-2-3"></a>

### 7.2.3 Three Structural Blind Spots: Temporal Blindness, Counting Collapse & Polyphonic Hallucination

Even models scoring past `75%` on MMAU must face dedicated tests for event ordering (`TEMPO` `2608.29999`, `TAG-Bench` `2609.01542`), pulse counting, and polyphonic overlap.

> **Intuition Anchor**: Time-averaging *"alarm then chime"* and *"chime then alarm"* is like blending two opposite-order meals in a food processor—total ingredient ratios stay identical, while temporal order vanishes completely.

For any feature sequence $\mathbf{x}[\ell]$ ($\ell=1,\dots,T$) containing events $A$ and $B$, commutative addition forces global mean pooling of reversed clips to output identical vectors:

$$
\bar{\mathbf{x}}_{A\to B} = \frac{1}{T}\sum_{\ell=1}^{T}\mathbf{x}_{A\to B}[\ell]
= \frac{1}{T}\sum_{\ell=1}^{T}\mathbf{x}_{B\to A}[\ell] = \bar{\mathbf{x}}_{B\to A}
\tag{7-4}
$$

| Symbol | Role | Plain-English Meaning | Dimension / Units & Range |
|---|---|---|---|
| $\mathbf{x}_{A\to B}[\ell],\ \mathbf{x}_{B\to A}[\ell]$ | Input | Frame-$\ell$ spectral features of opposite-order clips | $\in\mathbb{R}^F$, frame index $\ell\in\{1,\dots,T\}$ |
| $T$ | Structure | Total frame count in clip | Positive integer (`~120` frames for `1.2 s` at 100 Hz) |
| $\bar{\mathbf{x}}_{A\to B},\ \bar{\mathbf{x}}_{B\to A}$ | Target | Time-averaged "bag-of-acoustics" vectors | $\in\mathbb{R}^F$; cosine similarity identically `1` |

**30-Second Hand Check & Real Measurement**: Compare a minimal 2-frame toy spectrum—Clip 1 with $A=(2,0)^\top$ then $B=(0,2)^\top$, vs. Clip 2 with $B$ then $A$:

| Representation | Clip 1 ($A$ then $B$) | Clip 2 ($B$ then $A$) | Cosine Similarity |
|---|---|---|---|
| **Global mean pooling** | $(1, 1)^\top$ | $(1, 1)^\top$ | **`1.0000` (order-blind)** |
| **Order-preserving flatten** | $(2, 0, 0, 2)^\top$ | $(0, 2, 2, 0)^\top$ | **`0.0000` (orthogonal)** |

In `E07-05` on real speech halves of `ch07_temporal_order_ab_vs_ba.wav` (male→female vs. female→male), pooled cosine hits **`1.000000`** (total order blindness), while order-preserving flatten drops to **`0.2757`** with distinct low-minus-high band centroid shifts (**`-0.1063 s`** vs. **`-0.0154 s`**).

The second blind spot is **rapid-transient counting collapse**. Counting five pulses spaced $\Delta t=110\ \mathrm{ms}$ (`35 ms` width) requires at least `2 frames/cycle`—one frame on the peak and one in the quiet valley—so hop size cannot exceed half a cycle (`55 ms`), giving $f_r \ge 2/\Delta t \approx 18.2\ \mathrm{Hz}$. Downsampling to `12.5 Hz` (`80 ms`) or `3 Hz` (`330 ms`) fills inter-peak valleys (`E07-06` counts `5, 5, 2, 1` across `100/50/12.5/3 Hz`).

The third blind spot reflects **visual occlusion vs. linear acoustic superposition**: in photos, a foreground umbrella blocks background pixels so each pixel belongs to one object, whereas a microphone diaphragm records one summed pressure wave $x(t)=\sum_m s_m(t)$ where all sources pile on top of one another, letting broadband rain bury soft chimes or trigger text-prior thunder hallucinations.

![Figure 161: Multi-Rate Temporal Pooling Pulse Merge Curves & 2D Polyphonic Counting Accuracy Collapse Heatmap](../figures_en/fig161_ch07_event_counting_polyphonic_blindspot.png)

**Two Steps to Read Figure 161**: (1) Panel `(a)` shows 100 Hz and 50 Hz separating all 5 peaks clearly, while 12.5 Hz (8-frame mean) and 3 Hz (33-frame mean) fill valleys and drop counts to 2 and 1. (2) Panel `(b)` maps polyphonic collapse: solo $K=1$ dips from `100.0%` ($N=2$) to `60.0%` ($N=8$), while 4-track $K=4$ crashes to `17.22%` and `27.78%`.

> **Blind Listening Comparison (lower volume before playback)**: All three `2.400 s` real-recording mixture tracks share export gain `0.55` (no per-file peak normalization); spot overlapping sources first, then compare halves of track 3:

| Audio Clip (16 kHz, Shared Gain `0.55`) | RMS / Peak (dBFS) | Real Masters & Key Timestamps | Mechanism Demonstrated |
|---|---|---|---|
| [ch07_scene_alarm_plus_voice.wav](../codes/chapters/ch07/audio/ch07_scene_alarm_plus_voice.wav) | $-13.14$ / $-1.56$ | Real sweeping siren overlapping real English male speech | Linear overlap; clip tags lose timestamps and low rates miss fast transients |
| [ch07_scene_rain_plus_chime.wav](../codes/chapters/ch07/audio/ch07_scene_rain_plus_chime.wav) | $-19.64$ / $-6.30$ | Real natural rain ambience overlapping real Bach grand piano | Broadband background invites text-prior hallucination or masks soft notes |
| [ch07_temporal_order_ab_vs_ba.wav](../codes/chapters/ch07/audio/ch07_temporal_order_ab_vs_ba.wav) | $-18.28$ / $-4.20$ | First half real male `0.10–0.55 s` → female `0.65–1.10 s`; second half `1.30–1.75 s` female → `1.85–2.30 s` male | Exact opposite order yet Eq. (7-4) pooled cosine remains `1.000000` |

<a name="sec-7-2-4"></a>

### 7.2.4 Music Understanding Extension: Perception Rift Between Music-Flamingo & Symbolic ChatMusician

Music comprehension requires parsing harmony, modulation, polyphonic counterpoint, and song structure beyond speech encoders' phonetic bias, relying on music SSL front-ends such as **MERT** (`arXiv:2306.00107`)—which distills dual RVQ acoustic and Constant-Q Transform (CQT) pitch teachers, where CQT spaces bins logarithmically with equal bins per octave for musical semitones—and **MuQ / MuQ-MuLan** (`arXiv:2501.01108`, Mel residual quantization).

Contrasting symbolic music LM **ChatMusician** (`arXiv:2402.16153`, ABC notation on LLaMA-2) against raw-audio **Music-Flamingo** (`arXiv:2511.10289`, rotary time encoding on AF3 + `MF-Skills`/`MF-Think` music CoT + GRPO) reveals a clean structural rift:

| Comparison Axis | Symbolic Music LM (ABC / MIDI, e.g., ChatMusician) | Raw-Audio MLLM (e.g., Music-Flamingo) |
|---|---|---|
| **Pitch, chord & beat precision** | Exact discrete symbols (major third = 4 semitones, zero beat blur) | Implicit spectral inference; dense polyphony confuses inversions; `12.5 Hz` (`80 ms`) frames collide on 160 BPM 32nd notes (`60 s / 160 / 8 ≈ 46.9 ms`) |
| **Timbre, vocal style & mix** | **Completely blind** to breathiness, reverb space, and micro-groove | **Core strength**: hears timbral layers, vocal emotion, and mastering |

Production music-analysis pipelines combine symbolic conditions with raw audio frames (music generation, mastering, and `E08-09` frame-collision math live in [Chapter 8 §8.2](08_music-sfx-av-generation.md)).

> **Section Failure Boundary**: Whenever an LALM adapter pools wider than half an event interval ($f_r < 2/\Delta t_{\mathrm{event}}$), sub-second ordering, rapid pulse counts, and fast rhythmic subdivisions fail systematically regardless of caption fluency.

---

<a name="sec-7-3"></a>

## 7.3 Speech Emotion Recognition & Paralinguistics (Emotion2Vec, SECap & Omni-Emotion)

When *"I'm fine"* arrives with vocal tremor and long pauses, the true message is quiet anxiety. Everything conveyed outside literal words—emotion, sarcasm, laughs, sighs, sobs, and prosodic dynamics—constitutes **paralinguistics**.

<a name="sec-7-3-1"></a>

### 7.3.1 Emotion Taxonomies, Acoustic Physics & Evaluation Protocol

Emotion annotation pairs **discrete classes** (e.g., IEMOCAP 4-class: neutral, happy, angry, sad) with a **3D continuous space (Valence / Arousal / Dominance — abbreviated VAD in affect science, distinct from Voice Activity Detection)**. On the 2D valence–arousal plane, anger (high dominance, loud, tense glottis) and fear (low dominance, breathy tremor) overlap until dominance separates them.

> **Intuition Anchor**: Breath pressure, vocal-fold tension, and vocal-tract stiffness imprint directly onto the waveform—high arousal tightens folds to raise pitch $f_0$ and brighten high-frequency harmonics, whereas hesitation inserts long silences and cycle-to-cycle pitch jitter.

Two acoustic metrics directly separate vocal stability from timbral brightness. First, **relative pitch jitter** averages frame-to-frame pitch jumps and divides by mean pitch $\bar{f}_0$, removing baseline speaker pitch differences to isolate vocal tremor. Second, **spectral centroid** treats each frequency bin $f_k$ as a tick mark on a ruler and its power $|X[k,\ell]|^2$ as a hanging weight—the centroid is the balance point, shifting rightward toward brighter timbre whenever high-frequency weights grow heavier:

$$
\mathrm{Jitter}_{\mathrm{rel}} = \frac{1}{|\mathcal{V}_{\mathrm{pair}}|\,\bar{f}_0}\sum_{\ell \in \mathcal{V}_{\mathrm{pair}}} \left|f_0[\ell+1] - f_0[\ell]\right|, \qquad
f_{\mathrm{cent}}[\ell] = \frac{\sum_{k=0}^{N_{\mathrm{fft}}/2} f_k\, |X[k, \ell]|^2}{\sum_{k=0}^{N_{\mathrm{fft}}/2} |X[k, \ell]|^2 + \epsilon}
\tag{7-5}
$$

| Symbol | Role | Plain-English Meaning | Dimension / Units & Range |
|---|---|---|---|
| $\mathrm{Jitter}_{\mathrm{rel}}$ | Target | Relative pitch jitter measuring frame-to-frame $f_0$ fluctuation | Dimensionless $\ge 0$; at `10 ms` hop reflects both rapid glides and tremor |
| $f_0[\ell],\ \bar{f}_0$ | Input | Frame-$\ell$ pitch and mean voiced pitch | `Hz` (typical adult `80–350 Hz`) |
| $\mathcal{V}_{\mathrm{pair}},\ \lvert\mathcal{V}_{\mathrm{pair}}\rvert$ | Structure | Set of adjacent voiced frame pairs and its count | Integer indices, $\lvert\mathcal{V}_{\mathrm{pair}}\rvert\in\mathbb{Z}_{>0}$ |
| $X[k,\ell],\ f_k,\ N_{\mathrm{fft}},\ f_s$ | Input / Struct | Complex STFT bin $k$, frequency, FFT size, sample rate | $f_k=k f_s/N_{\mathrm{fft}}\in[0, f_s/2]$ (`Hz`), power $\lvert X[k,\ell]\rvert^2$ |
| $f_{\mathrm{cent}}[\ell],\ \epsilon$ | Target / Guard | Frame-$\ell$ spectral power centroid and tiny zero-guard | $f_{\mathrm{cent}}\in[0,f_s/2]\ \mathrm{Hz}$, $\epsilon=10^{-12}$ |

> **30-Second Dual Hand Check & Real-Voice Listening**: (1) **3-frame jitter check**: for voiced frames `[100, 108, 102] Hz`, mean pitch is $\bar{f}_0=310/3\approx 103.33\ \mathrm{Hz}$ and average jump is $(|108-100|+|102-108|)/2=7.0\ \mathrm{Hz}$, giving $\mathrm{Jitter}_{\mathrm{rel}}=7/103.33=21/310\approx\mathbf{6.77\%}$. (2) **Two-weight centroid check**: two tones (`500 Hz` and `1500 Hz`) at power ratio `3:1` balance at $(3\times 500+1\times 1500)/4=\mathbf{750\ \mathrm{Hz}}$, shifting to **`1250 Hz`** at `1:3` (white noise at `16 kHz` sits at $f_s/4=4000\ \mathrm{Hz}$). (3) Three `2.400 s` real-voice tracks at shared export gain `0.55` (`E07-07` measurements):

| Audio Clip (16 kHz, Shared Gain `0.55`) | RMS / Peak (dBFS) | $\bar{f}_0$ / Centroid (Hz) | Rate / Pause Ratio / $\mathrm{Jitter}_{\mathrm{rel}}$ | Paralinguistic Fingerprint |
|---|---|---|---|---|
| [ch07_ser_excited_fast.wav](../codes/chapters/ch07/audio/ch07_ser_excited_fast.wav) | $-17.93$ / $-3.26$ | $197.0$ / $685.3$ | $5.83\ \mathrm{Hz}$ / $0.114$ / — | High-arousal fast real speech, wide high pitch, minimal pauses |
| [ch07_ser_calm_slow.wav](../codes/chapters/ch07/audio/ch07_ser_calm_slow.wav) | $-21.79$ / $-5.92$ | $93.6$ / $665.2$ | $2.92\ \mathrm{Hz}$ / $0.342$ / — | Low-arousal slow real speech, steady low pitch, clear breaths |
| [ch07_ser_hesitant_pause.wav](../codes/chapters/ch07/audio/ch07_ser_hesitant_pause.wav) | $-24.85$ / $-5.92$ | $97.5$ / — | Broken phrasing / $0.570$ / `0.0607` | Hesitant real speech, over half silence with pitch micro-tremor |

> **Minimal Operational Metrics Box (SER Protocol; full details in Chapter 15)**: Because neutral clips often exceed 50% of emotion datasets, track all three metrics below:
>
> | Metric | Minimal Operational Definition | Engineering Guardrail |
> |---|---|---|
> | **WA (Weighted Accuracy)** | Micro-average accuracy over all clips | Easily inflated by majority neutral predictions |
> | **UA (Unweighted Accuracy)** | Equal-weight macro recall $\frac{1}{C}\sum_c \mathrm{TP}_c/N_c$ | Drops immediately when rare emotions fail; pair with Macro-F1 |
> | **CCC (Concordance Correlation)** | $\frac{2\rho\sigma_y\sigma_{\hat{y}}}{\sigma_y^2+\sigma_{\hat{y}}^2+(\mu_y-\mu_{\hat{y}})^2}$ | Pearson $\rho$ ignores a constant `+0.5` offset (`1.0`); CCC adds $(\mu_y-\mu_{\hat{y}})^2$ to penalize mean shift directly |

<a name="sec-7-3-2"></a>

### 7.3.2 Representative Lineage: From SSL Emotion Backbones to Multimodal Affect Reasoning

Modern paralinguistic understanding splits into audio SSL foundations and audiovisual reasoning. On audio alone, **emotion2vec / emotion2vec+** (`2312.15185`) distills utterance- and frame-level targets online for universal emotion and laughter representation, while **SECap** (`2312.10381`) bridges HuBERT and LLaMA via a Q-Former minimizing mutual information with lexical semantics for speech-grounded emotion captioning.

For audiovisual affect reasoning, **Emotion-LLaMA v1/v2** (`2406.11161`, `2601.16449`) and **Omni-Emotion** (`2501.09502`) fuse Whisper/HuBERT acoustics with fine-grained facial encoders for joint emotion attribution. Full-omni paralinguistic tagging (SenseVoice, OSUM, Step-Audio) is cataloged in [HB-02](../codes/chapters/ch00/research_en/02_asr_tts_and_omni_models.md).

<a name="sec-7-3-3"></a>

### 7.3.3 Two Production Pitfalls: Cross-Corpus Shift & Sarcastic Text Shortcuts

**Pitfall 1: Cross-Corpus Domain Gap**. Acted studio corpora (IEMOCAP), sitcoms (MELD), and podcasts (MSP-Podcast) differ radically in pitch baseline and gain, causing raw transfer UA to drop 15–30 pp. If a male calm baseline is `100±20 Hz` (angry `140 Hz`) and a female calm baseline is `200±20 Hz`, a fixed `150 Hz` threshold misclassifies both; per-speaker z-normalization ($z=(x-\mu)/\sigma$) shifts angry male to `+2.0σ` and calm female back to `0.0σ`. `E07-08` reproduces this on imbalanced 4D prosody (180 neutral): in-domain `UA = 0.8875` plunges to `0.7042` under shift and recovers without retraining to **`0.8819`** (`WA = 0.9152`) via in-domain z-norm.

**Pitfall 2: Text-Shortcut Hijacking on Sarcasm & Mutual-Information Disentanglement**.

> **Intuition Anchor**: When someone sneers *"Great job"*, text pulls toward `"happy"` while acoustics pull toward `"angry"`. In a balanced sarcastic set where literal words flip independently of true intent, text alone carries zero label information—and in multimodal fusion, once text weight crosses the ratio of modality margins, literal text overrides acoustic truth.

Eq. (7-6) splits into two parts: first pinpointing **when literal text overrides tone**, then giving **the information-bottleneck fix**.

First, form a convex combination of acoustic logits $\mathbf{z}_{\mathrm{aud}}$ and text logits $\mathbf{z}_{\mathrm{txt}}$: $\mathbf{z}(\alpha)=(1-\alpha)\mathbf{z}_{\mathrm{aud}}+\alpha\mathbf{z}_{\mathrm{txt}}$. Letting $\Delta_a = z_{\mathrm{aud},c_a}-z_{\mathrm{aud},c_t}>0$ and $\Delta_t = z_{\mathrm{txt},c_t}-z_{\mathrm{txt},c_a}>0$ be each modality's lead margin, set $z_{c_a}(\alpha)=z_{c_t}(\alpha)$ and solve the linear equation:

$$
\begin{aligned}
(1-\alpha)z_{\mathrm{aud},c_a} + \alpha z_{\mathrm{txt},c_a} &= (1-\alpha)z_{\mathrm{aud},c_t} + \alpha z_{\mathrm{txt},c_t} \\
\Longrightarrow\; (1-\alpha)\Delta_a = \alpha \Delta_t &\;\Longrightarrow\; \alpha^* = \frac{\Delta_a}{\Delta_a + \Delta_t}
\end{aligned}
$$

Here grouping matching terms shows the exact tie occurs when remaining acoustic weight times acoustic margin equals text weight times text bias. Second, for speech-emotion bridges like SECap with affect representation $\mathbf{z}_{\mathrm{emo}}$ and lexical vector $\mathbf{w}$: **minimizing conditional entropy $H(Y\mid \mathbf{z}_{\mathrm{emo}})$ keeps true vocal emotion sharp, while penalizing mutual information $I(\mathbf{z}_{\mathrm{emo}}; \mathbf{w})$ blindfolds the classifier to literal words so it must judge solely from prosody and tone**. Combining both yields:

$$
\alpha^* = \frac{\Delta_a}{\Delta_a + \Delta_t}, \qquad
\min_{\phi}\; H(Y \mid \mathbf{z}_{\mathrm{emo}}) + \lambda_{\mathrm{mi}}\, I(\mathbf{z}_{\mathrm{emo}};\, \mathbf{w})
\tag{7-6}
$$

| Symbol | Role | Plain-English Meaning | Dimension / Units & Range |
|---|---|---|---|
| $\mathbf{z}_{\mathrm{aud}},\ \mathbf{z}_{\mathrm{txt}}$ | Input | Acoustic and text emotion logit vectors | $\in\mathbb{R}^C$; fused via $\mathbf{z}(\alpha)=(1-\alpha)\mathbf{z}_{\mathrm{aud}}+\alpha\mathbf{z}_{\mathrm{txt}}$ |
| $\Delta_a,\ \Delta_t$ | Input | Acoustic and text lead logit margins | Positive reals ($\Delta_a,\Delta_t>0$) |
| $\alpha,\ \alpha^*$ | Control / Target | Text fusion weight and critical flip point overriding audio | $\alpha,\alpha^*\in(0,1)$; sarcasm fails whenever $\alpha>\alpha^*$ |
| $\phi,\ Y,\ \mathbf{z}_{\mathrm{emo}},\ \mathbf{w}$ | Params / Vars | Bridge parameters, true emotion label, affect state, lexical vector | $Y\in\{1,\dots,C\}$, $\mathbf{z}_{\mathrm{emo}}\in\mathbb{R}^{d_e}$, $\mathbf{w}\in\mathbb{R}^{d_w}$ |
| $H(Y\mid \mathbf{z}_{\mathrm{emo}})$ | Target | Conditional emotion entropy given acoustic affect representation | Non-negative `nats` (lower is sharper) |
| $I(\mathbf{z}_{\mathrm{emo}};\mathbf{w}),\ \lambda_{\mathrm{mi}}$ | Reg / Control | Mutual information between affect & text and penalty weight | $I\ge 0$ (`nats`), $\lambda_{\mathrm{mi}}>0$; SECap minimizes variational upper bound |

**30-Second Hand Calculation (`E07-09` Five-Tier $\alpha$ Table)**: Given angry acoustics $\mathbf{z}_{\mathrm{aud}}=(2.4,-0.8,0.2)^\top$ ($\Delta_a=3.2$) and upbeat text $\mathbf{z}_{\mathrm{txt}}=(-1.0,3.0,0.1)^\top$ ($\Delta_t=4.0$), Eq. (7-6) yields $\alpha^*=3.2/(3.2+4.0)=\mathbf{4/9\approx 0.4444}$:

| Text Weight $\alpha$ | Fused Logits `(Angry, Happy, Neutral)` | Angry minus Happy | Predicted Class |
|---|---|---|---|
| `0.00` (audio only) | `(2.400, -0.800, 0.200)` | `+3.200` | Correct angry sarcasm |
| `0.35` (below flip) | `(1.210, 0.530, 0.165)` | `+0.680` | Correct angry sarcasm |
| **`0.4444` (exact `4/9`)** | `(0.889, 0.889, 0.156)` | **`0.000`** | Exact tie boundary |
| `0.50` (above flip) | `(0.700, 1.100, 0.150)` | `-0.400` | Hijacked to happy |
| `0.70` (text-heavy) | `(0.020, 1.860, 0.130)` | `-1.840` | High-confidence error |

Limit check: as $\Delta_a\to 0$, $\alpha^*\to 0$ and text blindly dominates.

![Figure 37: Text-Only Neutral Collapse, Prosody-Restored Confusion Matrix & Continuous Valence–Arousal Space (Mechanism Simulation)](../figures_en/fig37_ch07_ser_prosody_confusion.png)

**Three Steps to Read Figure 37 (Mechanism Simulation)**: (1) Panel `(a)` strips audio and watches `41%` happy, `36%` angry, and `44%` sad collapse into a "neutral black hole". (2) Panel `(b)` restores $f_0$, energy, and tempo to lift per-class recall to `84%–87%`. (3) Panel `(c)` shows vertical arousal anchored in acoustics while horizontal valence depends jointly on semantics, proving why both modalities must complement each other without text shortcuts.

> **Section Failure Boundary**: Deploying SER across corpora without per-speaker z-normalization or same-text/opposite-emotion sarcasm pairs drops unseen-speaker UA by >15 pp and yields high-confidence sarcasm errors whenever $\alpha > \alpha^*$.

---

<a name="sec-7-4"></a>

## 7.4 Acoustic Reasoning, Long-CoT Inverted Scaling & Test-Time Compute

Text reasoning runs over discrete, unambiguous tokens, whereas acoustic reasoning must bind logic to continuous, noisy, overlapping waveforms—tackling sub-second ordering, pulse counting, polyphony, physical acoustics (reverb room size, Doppler motion), and music theory.

> **RL Black-Box Interface Micro-Bridge**: Three post-training tools referenced here are formally owned by [Chapter 13](13_audio-reinforcement-learning.md): (1) **RLVR** awards hard `1/0` scores via exact answer or timestamp-IoU verifiers; (2) **GRPO** samples multiple reasoning traces per clip and reinforces those above the group mean (§13.2.1); (3) **MGRD** (Modality-Grounded Rejection-Sampling Distillation) runs a dual-gate filter before self-distillation, rejecting even correct answers whose intermediate audio descriptions contradict acoustic evidence (§13.3.2).

<a name="sec-7-4-1"></a>

### 7.4.1 From Early Audio-CoT to the "Inverted Scaling" Anomaly

First-wave 2025 reasoning models (`Audio-CoT`, `Audio-Reasoner`, `R1-AQA` `2503.11197` at MMAU `64.5%`, `Audio-Thinker`, `Omni-R1`) exposed an anomaly rarely seen in pure text: **letting an audio LLM write longer `<think>` chains often lowers accuracy**. **Step-Audio-R1** (`2511.15848`) termed this **Inverted Scaling**, diagnosing **Textual Surrogate Reasoning (TSR**—renamed from the paper's `STT` to avoid colliding with speech-to-text) vs. its cure, **Acoustic-Driven Thinking (ATT)**.

<a name="sec-7-4-2"></a>

### 7.4.2 Master Audio-Attention Dilution Equation & the Inverted-Scaling Turning Point

> **Intuition Anchor**: Think of the audio prefix as $T_a$ slightly blurry spectrogram evidence cards on a desk. Every `<think>` text token piles a crisp, backbone-friendly note card on top. As self-reinforcing text notes accumulate, attention looking back at the raw audio cards shrinks exponentially until the model argues inside its own fabricated text script.

Prose, SVG diagrams, and zero-GPU labs `E07-10`/`E07-11` share one exact master equation and calibration. Start directly from the softmax numerator and denominator at step $s$, splitting all keys into $T_a$ audio keys (baseline logit `0`, weight $e^0=1$) and $s$ generated text keys (logit advantage plus self-echo drift $\Delta_{\mathrm{mod}} + \lambda_{\mathrm{echo}} s$):

$$
\begin{aligned}
Z_{\mathrm{aud}} &= \sum_{j=1}^{T_a} e^0 = T_a, \qquad
Z_{\mathrm{txt}}(s) = \sum_{k=1}^{s} e^{\Delta_{\mathrm{mod}} + \lambda_{\mathrm{echo}} s} = s\,\exp\!\left(\Delta_{\mathrm{mod}} + \lambda_{\mathrm{echo}} s\right)
\end{aligned}
$$

Here dividing the audio exp-sum by the combined audio-plus-text total yields step-$s$ audio attention $A_{\mathrm{aud}}(s)$ and chain-average grounding $\bar{A}_{\mathrm{aud}}(L_{\mathrm{cot}})$:

$$
A_{\mathrm{aud}}(s) = \frac{T_a}{T_a + s\,\exp\!\left(\Delta_{\mathrm{mod}} + \lambda_{\mathrm{echo}} s\right)}, \qquad
\bar{A}_{\mathrm{aud}}(L_{\mathrm{cot}}) = \frac{1}{L_{\mathrm{cot}}}\sum_{s=1}^{L_{\mathrm{cot}}} A_{\mathrm{aud}}(s)
\tag{7-7}
$$

| Symbol | Role | Plain-English Meaning | Dimension / Units & Unified Calibration |
|---|---|---|---|
| $T_a$ | Structure | Number of input audio prefix keys (`16 s` at `12.5 Hz`) | Positive integer, unified **$T_a = 200$** |
| $s,\ L_{\mathrm{cot}}$ | Variable | Current decode step and total chain-of-thought length | Non-negative tokens; $\bar{A}_{\mathrm{aud}}(0)=1$ |
| $\Delta_{\mathrm{mod}}$ | Param | Cross-modal logit advantage of text keys over audio keys | Real scalar, unified **$\Delta_{\mathrm{mod}} = 1.6$** |
| $\lambda_{\mathrm{echo}}$ | Param | Self-echo drift slope as autoregressive text grows | Real scalar, unified **$\lambda_{\mathrm{echo}} = 0.004$** |
| $A_{\mathrm{aud}}(s),\ \bar{A}_{\mathrm{aud}}$ | Target | Single-step and chain-mean attention mass on audio keys | $\in(0,1]$, dimensionless probability mass |

**30-Second Stepwise Table (`E07-10` exact parity)**: With $T_a=200,\ \Delta_{\mathrm{mod}}=1.6,\ \lambda_{\mathrm{echo}}=0.004$, watch audio attention collapse across five decode steps:

| Decode Step $s$ | Exp Factor $e^{1.6+0.004s}$ | Text Term $s\,e^{1.6+0.004s}$ | Step Share $A_{\mathrm{aud}}(s)$ | Chain Mean $\bar{A}_{\mathrm{aud}}(s)$ |
|---|---|---|---|---|
| `1` | `4.973` | `4.97` | **`97.57%`** | `97.57%` |
| `20` | `5.366` | `107.31` | **`65.08%`** | **`79.64%`** |
| `60` | `6.297` | `377.79` | **`34.61%`** | **`57.91%`** |
| `150` | `9.025` | `1,353.75` | **`12.87%`** | `35.88%` |
| **`500`** | **`36.598`** | **`18,299.12`** | **`1.08%`** | **`13.81%`** |

Counterfactual check: disabling self-echo ($\lambda_{\mathrm{echo}}=0$) leaves `7.5%` at $s=500$, proving exponential decay comes from echo drift. For non-uniform group logits, replace arithmetic means with logsumexp mean $m_G=\ln(\sum_{j\in G}e^{z_j})-\ln|G|$ (e.g., audio `(0,0)` vs. text `(-2,2)` yields true share `0.2100`, not `0.5`).

![Figure 7-SVG: Long-CoT Audio Attention Dilution & Temporal Mean-Pooling Blind Spot](../figures_en/svg/svg_ch07_attn_dilution.svg)

**Three Questions to Read Figure 7-SVG**:

1. **What does the left panel compare?** Under Eq. (7-7) ($T_a=200,\ \Delta_{\mathrm{mod}}=1.6$), red self-echo ($\lambda_{\mathrm{echo}}=0.004$) decays exponentially, orange no-echo ($\lambda_{\mathrm{echo}}=0$) decays slowly as $O(1/s)$ (`7.5%` at $s=500$), while green ATT acoustic re-anchoring holds step attention $\ge 45\%$ (the shaded peak band $L^* \approx 44$ matches the exact analytic peak `44` of Eq. (7-8), with coarse-grid peak `40`). Bottom bars at `s=1 / 60 / 500` show audio mass falling from `97.6% → 34.6% → 1.08%`, detaching sarcasm from raw audio amid `98.9%` text echo.
2. **How does the right panel illustrate Eq. (7-4)?** Two opposite 6 s clips—Sample A *"laugh then scold"* (`+0.85 → -0.85`) and Sample B *"scold then laugh"* (`-0.85 → +0.85`)—cancel identically to `0.00` neutral under commutative time-averaging, showing why frame order and time positional encodings are indispensable.
3. **What shared engineering rule emerges?** Whether input pooling erases order or long TSR chains dilute decoding attention, severing causal ties to ordered acoustic frames degrades models into text-prior guessing.

Combining Eq. (7-7)'s grounding $g(L_{\mathrm{cot}})$ with diminishing reasoning gain $G(L_{\mathrm{cot}})=1-\exp(-L_{\mathrm{cot}}/L_0)$—where fully grounded accuracy is $p_{\mathrm{ideal}}(L_{\mathrm{cot}})=p_0+\Delta p_{\mathrm{reason}}\,G(L_{\mathrm{cot}})$ and ungrounded text guessing is $p_{\mathrm{surr}}<p_0$—yields expected accuracy:

$$
\mathrm{Acc}(L_{\mathrm{cot}}) = g(L_{\mathrm{cot}})\, p_{\mathrm{ideal}}(L_{\mathrm{cot}}) + \left(1 - g(L_{\mathrm{cot}})\right) p_{\mathrm{surr}}
\tag{7-8}
$$

| Symbol | Role | Plain-English Meaning | Dimension / Units & Calibration (`E07-11`) |
|---|---|---|---|
| $g(L_{\mathrm{cot}})$ | State | Effective acoustic grounding probability at length $L_{\mathrm{cot}}$ | Naive TSR: $\bar{A}_{\mathrm{aud}}(L_{\mathrm{cot}})$; MGRD: $\max(\bar{A}_{\mathrm{aud}}, 0.78)$ |
| $p_{\mathrm{ideal}}(L_{\mathrm{cot}})$ | State | Ideal multi-hop accuracy when fully grounded in audio | $p_0=0.58,\ \Delta p_{\mathrm{reason}}=0.34,\ L_0=45\ \mathrm{tok}$ |
| $p_{\mathrm{surr}}$ | Baseline | Accuracy from text priors alone once decoupled from audio | $p_{\mathrm{surr}}=0.42 < p_0$ |
| $\mathrm{Acc}(L_{\mathrm{cot}})$ | Target | Expected QA accuracy vs. CoT length | $\in[0,1]$; inverted-U for naive TSR, monotonic for MGRD |

**30-Second Hand Check & Turning-Point Verification (`E07-11`)**: The table below compares naive TSR against MGRD across key chain lengths (at $L=400$, $p_{\mathrm{ideal}}(400)\approx 0.9200$ so MGRD reaches $0.78\times 0.9200+0.22\times 0.42=\mathbf{0.8100}$, beating naive long CoT by **`+30.55 pp`** unrounded):

| Length $L_{\mathrm{cot}}$ | Chain Mean $\bar{A}_{\mathrm{aud}}(L)$ | Ideal Cap $p_{\mathrm{ideal}}(L)$ | Naive TSR Accuracy | MGRD Grounded (`0.78` floor) |
|---|---|---|---|---|
| `0` | `1.0000` | `0.5800` | `0.5800` | `0.5800` |
| `20` | `0.7964` | `0.7020` | `0.6446` | `0.6446` |
| **`40` (coarse grid peak)** | `0.6700` | `0.7802` | **`0.6613`** | `0.7010` |
| **`44` (exact discrete peak)** | `0.6495` | `0.7921` | **`0.6617`** | `0.7102` |
| `400` (long CoT) | `0.1689` | `0.9200` | **`0.5044` (-15.69 pp)** | **`0.8100` (+30.55 pp)** |

> **Two-Convention Quick Card (Keeping Figures & Equations Aligned)**:
>
> | Convention Pair | Figures (Fig. 7-SVG / Fig. 38b / Fig. 111) | Equations (Eq. 7-8 / Lab `E07-11`) |
> |---|---|---|
> | **Grounding floor** | Single-step audio attention $A_{\mathrm{aud}}(s)$ floor **$\ge 45\%$** (instantaneous look-back) | Chain-average grounding $\bar{A}_{\mathrm{aud}}(L_{\mathrm{cot}})$ floor **`0.78`** (whole-chain mean) |
> | **Turning-point peak** | Fig. 7-SVG shades the analytic peak **`L* ≈ 44`** (coarse 7-point grid peak sits at `L = 40`, `0.6613`) | Exact token-by-token discrete peak at **`L* = 44`** (`0.6617`, `0.0004` apart) |
> | **Fig. 38(a) simulation** | Independent pedagogical curve peaks near **`48–50 tokens`** | Matches Eq. `(7-8)`'s inverted-U regime around `44` |

<details data-pdf-mode="open-compact">
<summary>Derivation Proof: First-Order Stationary Turning Point & Two-Regime Limits</summary>

Setting $\frac{\mathrm{d}\mathrm{Acc}}{\mathrm{d}L}=g(L)\,p'_{\mathrm{ideal}}(L)+g'(L)\bigl(p_{\mathrm{ideal}}(L)-p_{\mathrm{surr}}\bigr)=0$ pits exponentially decaying reasoning gain $p'_{\mathrm{ideal}}(L)=\frac{\Delta p_{\mathrm{reason}}}{L_0}e^{-L/L_0}>0$ against negative grounding loss $g'(L)(p_{\mathrm{ideal}}-p_{\mathrm{surr}})<0$.

For short chains ($L\ll L_0$), the first term dominates and accuracy rises; past exact discrete peak $L^*=44$ (coarse grid peak $L=40$), the second term dominates and accuracy slides toward $p_{\mathrm{surr}}=0.42$. With floor $g_{\mathrm{MGRD}}(L)\ge g_{\mathrm{floor}}$, $g'(L)=0$ for long chains so accuracy climbs monotonically to $g_{\mathrm{floor}}(p_0+\Delta p_{\mathrm{reason}})+(1-g_{\mathrm{floor}})p_{\mathrm{surr}}=0.8100$.

</details>

![Figure 38: Audio-CoT Inverted Scaling vs. Grounded Positive Scaling and Long-Chain Audio Attention Dilution Simulation](../figures_en/fig38_ch07_audio_cot_inverted_scaling.png)

**Two Steps to Read Figure 38**: (1) Panel `(a)` plots an independent accuracy simulation whose ungrounded TSR peak near `~50 tok` (`48 tok` discrete) mirrors Eq. (7-8)'s $L^*=44$ inversion, while MGRD scales monotonically upward. (2) Panel `(b)`'s dashed red TSR curve is computed straight from Eq. (7-7) ($T_a=200,\ \Delta_{\mathrm{mod}}=1.6,\ \lambda_{\mathrm{echo}}=0.004$): step attention $A_{\mathrm{aud}}(s)$ drops to `65.1% / 12.9% / 2.0%` at $s=20 / 150 / 400$, crossing `10%` at step `179`. Distinguish right-panel step attention $A_{\mathrm{aud}}(s)$ (green ATT floor $\ge 45\%$) from Eq. (7-8)'s chain-mean grounding $\bar{A}_{\mathrm{aud}}(L_{\mathrm{cot}})$ ($g_{\mathrm{floor}}=0.78$).

<a name="sec-7-4-3"></a>

### 7.4.3 Four 2025–2026 Routes Breaking Inverted Scaling

- **Modality-Grounded Rejection-Sampling Distillation (`Step-Audio-R1 / R1.5`, `2511.15848` / `2604.25719`)**: Open 32B R1 uses dual-gate MGRD to discard right-answer text shortcuts (`E07-12` filters 5/12 shortcuts, lifting retained mean grounding from `0.5967` to **`0.8171`**), jumping 5-task S2T average from `68.3%` to **`83.6%`** (`Big-Bench Audio 98.7%`, near Gemini 3 Pro `85.1%`). Follow-up **R1.1** introduced dual-brain streaming, while closed **R1.5** shifted to rubric-based generative audio RLHF to remove rigid exam style (8-bench avg `77.97`, `Audio MultiChallenge 41.15%`, separate protocol).
- **Two-stage emergent reasoning (`Audio-DeepThinker / Audio-Cogito`)**: **Audio-DeepThinker** (`2604.18187`, Interspeech 2026 winner) skips long-CoT SFT cold start to reach MMAU **`78.5%`** and MMAR **`74.0%`** (routing shifts concentrate in upper MoE layers); **Audio-Cogito** (`2604.12527`) adds acoustic reflection for MMAR **`71.7%`**.
- **Waveform-grounded dynamic rubrics (`AudioRubrics-7B`, `2608.02831`)**: Derives per-clip rubrics directly from waveforms with group-dynamic weights, hitting MMAU **`78.0%`** and MMAR **`65.8%`** at 7B scale.
- **Zero-label self-supervised verifiable rewards (`Audio-R1`, `2610.34609`)**: Turns speaker/sound identity, masked acoustic repair, and segment reordering into free hard rewards, hitting MMAR **`70.3%`** with zero-shot open-QA transfer.

![Figure 111: Textual Surrogate Reasoning Failure on Sarcastic Audio & Step-Audio-R1 Three-Step MGRD Loop](../figures_en/fig111_concept_inverted_scaling_mgrd.png)

**Two Steps to Read Figure 111**: (1) Top red panel shows *"Great, overtime again"* hijacked as happy under TSR, with bars `65% / 13% / 2%` matching Eq. (7-7) step attention $A_{\mathrm{aud}}(s)$ at $s=20 / 150 / 400$ (`65.1% / 12.9% / 2.0%` rounded). (2) Bottom green panel closes **`① SFT cold start → ② Dual-gate acoustic filter → ③ Iterative SFT + GRPO`**, locking $\ge 45\%$ step ATT re-anchoring to lift test accuracy from `59.1%` to `98.7%`.

<a name="sec-7-4-4"></a>

### 7.4.4 Hour-Scale Multi-Hop, AV Conflicts & MISHAP-Bench Open Hallucinations

Pushing reasoning past 30 minutes or into live audiovisual streams exposes three newer walls. The full 15-benchmark catalog—including BLAB, AudioMarathon, VoiceGiraffe, SAKURA, HalluAudio, WorldSense, and OmniVideoBench—lives in [`ecosystem.html`](../site_en/ecosystem.html) and [HB-06](../codes/chapters/ch00/research_en/06_benchmarks_errata_and_licenses.md):

- **Long-window grounding & multi-hop breaks**: **AF-Next** (30 min Temporal Audio CoT) pins steps to `[t_start, t_end]` anchors; hour-long **VoiceGiraffe** (`2605.27976`, avg `55.2 min`) and single/multi-hop **SAKURA** (`2505.13237`) show models often hear single-hop attributes yet fail step-2 world-knowledge chaining.
- **Visual hijacking of audio**: 1 s of 2 FPS video emits hundreds of visual tokens vs. just `12.5–25` audio tokens. Analogous to Eq. (7-6), whenever misleading visual + text margins satisfy $\beta_{\mathrm{vis}}\Delta_v + \beta_{\mathrm{txt}}\Delta_t > \beta_{\mathrm{aud}}\Delta_a$, models hallucinate sound from sight. While **Daily-Omni** (`2505.17862`) reached **`86.22%`** (**AGIBOT WITA-Omni 1.0**), complex **WorldSense** remains around `62.8%–65.5%`.
- **Unsolved open-ended hallucination (MISHAP-Bench)**: Multiple-choice tests hide fabricated details behind lucky option picks. **MISHAP-Bench** pairs 12,000 open-ended audio QA items with human rubrics separating **context hallucinations** (non-existent sounds) from **knowledge hallucinations** (false external claims); even 1M-context **Gemini 3.7 Flash** still logs a **`36.5%`** open-ended hallucination rate.

<a name="sec-7-4-5"></a>

### 7.4.5 Test-Time Compute Scaling: Counterfactual Verifiers, Audio Replay Tools & Live Thinking

Three orthogonal 2026 strategies scale test-time compute beyond single-chain TSR: (1) **Acoustic counterfactual verifiers** mask target vs. equal-length control spans to measure true **audio gain** rather than majority voting ([Not All Audio Counts, `2612.13543v1`](https://arxiv.org/html/2612.13543v1) Table 3 shows some LoRA gains persist even with audio muted); (2) **Tool-augmented Audio CoT** scans globally at low frame rate, then invokes `replay_segment(t1, t2, fps=100)`, `spectrogram_crop`, or Chapter 8 source separation to defeat `E07-06` counting collapse; (3) **Streaming think-while-speaking** (`Step-Audio-R1.1`, `StepAudio 3 Realtime` `2609.14005`, `Gemini 3.8 / 4 Live`) pairs low TTFA with asynchronous thinking or tunable `thinking_level` (Chapters 9–10).

> **Section Failure Boundary**: At fixed model, query, and compute budget, if a longer CoT improves original accuracy yet retains the same answer after masking or replacing the key audio span, its gain comes from text or visual shortcuts rather than acoustic reasoning.

---

<a name="sec-7-5"></a>

## 7.5 `[★★ Advanced]` Mechanistic Interpretability: Probes, Causal Patching & AudioSAE

The previous four sections diagnosed blind spots externally. This section opens the black box using **layerwise linear probes, Logit/LatentLens, causal activation patching, and Audio Sparse Autoencoders (AudioSAE)** to locate internal circuits and apply training-free inference steering (detailed derivations live in proof drawers).

<a name="sec-7-5-1"></a>

### 7.5.1 Layerwise Ridge Linear Probes & Deep Speaker Re-Emergence

> **Intuition Anchor**: To see which layer linearly disentangles a property across an $L$-layer encoder, freeze the backbone and fit a minimal linear ruler (ridge regression) to layer $l$'s hidden states—then subtract accuracy on shuffled random labels to separate real disentanglement from high-dimensional memorization.

On layer-$l$ centered hidden states $\tilde{\mathbf{H}}^{(l)}\in\mathbb{R}^{N\times d}$ and centered one-hot labels $\tilde{\mathbf{Y}}\in\mathbb{R}^{N\times C}$, write the ridge regression objective first—fitting linear predictions to true labels while tying weights down with an $L_2$ rubber band of strength $\lambda>0$ against memorization:

$$
\min_{\mathbf{W}\in\mathbb{R}^{d\times C}}\; \left\|\tilde{\mathbf{H}}^{(l)}\mathbf{W} - \tilde{\mathbf{Y}}\right\|_F^2 + \lambda \|\mathbf{W}\|_F^2
$$

Here $\|\cdot\|_F$ denotes the Frobenius norm (square root of summed squared entries). Setting the gradient to zero yields the unique positive-definite closed form, paired with a random-label control to define selectivity $S_{\mathrm{sel}}(l)$:

$$
\mathbf{W}^{*(l)} = \left(\tilde{\mathbf{H}}^{(l)\top}\tilde{\mathbf{H}}^{(l)} + \lambda \mathbf{I}_d\right)^{-1} \tilde{\mathbf{H}}^{(l)\top}\tilde{\mathbf{Y}}, \qquad
S_{\mathrm{sel}}(l) = \mathrm{Acc}_{\mathrm{task}}(l) - \mathrm{Acc}_{\mathrm{ctrl}}(l)
\tag{7-9}
$$

| Symbol | Role | Plain-English Meaning | Dimension / Units & Range |
|---|---|---|---|
| $\tilde{\mathbf{H}}^{(l)},\ \tilde{\mathbf{Y}}$ | Input | Layer-$l$ mean-centered states and one-hot labels | $\in\mathbb{R}^{N\times d}$, $\in\mathbb{R}^{N\times C}$ ($N$ samples, $d$ dims, $C$ classes) |
| $\lambda,\ \mathbf{I}_d,\ \mathbf{W}^{*(l)}$ | Control / Target | $L_2$ regularization, $d\times d$ identity, unique probe weights | $\lambda>0$ guarantees invertibility; $\mathbf{W}^{*(l)}\in\mathbb{R}^{d\times C}$ |
| $\mathrm{Acc}_{\mathrm{task}}(l),\ \mathrm{Acc}_{\mathrm{ctrl}}(l)$ | State | Layer-$l$ real-task accuracy and random-label control accuracy | $\in[0,1]$; control measures spurious memorization |
| $S_{\mathrm{sel}}(l)$ | Target | True linear disentanglement selectivity | $\in[-1,1]$; high accuracy requires high selectivity |

> **30-Second 1D Check & 12-Layer Hierarchy (`E07-13` & Fig. 39a)**: Take 2 scalar samples $\tilde{\mathbf{h}}=(-1,+1)^\top$, $\tilde{\mathbf{y}}=(-1,+1)^\top$, and $\lambda=1$: then $\tilde{\mathbf{h}}^\top\tilde{\mathbf{h}}=2$, $\tilde{\mathbf{h}}^\top\tilde{\mathbf{y}}=2$, and Eq. `(7-9)` gives $w^*=2/(2+1)=\mathbf{2/3\approx 0.667}$ (vs. `1.0` at $\lambda=0$, shrinking weights while keeping the denominator strictly non-zero). Across 12-layer encoders (Pasad et al. `2107.04734`, LoRA-Whisper `2509.08454`, and `E07-13` $\lambda=0.5$), acoustics peak at L2, prosody at L6, phonetics at L7, semantics at **L11**, and speaker identity rebounds in a U-curve: `L1 0.8452 → L7 0.2262 → L12 0.6429` (**`+0.4167`**).

<details data-pdf-mode="open-compact">
<summary>Derivation Proof: Ridge Intercept Decoupling, Positive Definiteness & Regularization Limits</summary>

Setting $\partial/\partial\mathbf{b}=0$ on uncentered $\min_{\mathbf{W},\mathbf{b}}\|\mathbf{H}^{(l)}\mathbf{W}+\mathbf{1}\mathbf{b}^\top-\mathbf{Y}\|_F^2+\lambda\|\mathbf{W}\|_F^2$ yields $\mathbf{b}^{*(l)}=\bar{\mathbf{y}}-\mathbf{W}^{*(l)\top}\bar{\mathbf{h}}^{(l)}$, collapsing directly to Eq. (7-9).

For any $\mathbf{v}\ne\mathbf{0}$, $\mathbf{v}^\top(\tilde{\mathbf{H}}^{(l)\top}\tilde{\mathbf{H}}^{(l)}+\lambda\mathbf{I}_d)\mathbf{v}=\|\tilde{\mathbf{H}}^{(l)}\mathbf{v}\|_2^2+\lambda\|\mathbf{v}\|_2^2\ge\lambda\|\mathbf{v}\|_2^2>0$, proving strict invertibility. Limits: $\lambda\to 0^+$ ($d\ge N$) memorizes random labels; $\lambda\to\infty$ shrinks $\mathbf{W}^{*(l)}\to\mathbf{0}$ back to class priors $\bar{\mathbf{y}}$.

</details>

<a name="sec-7-5-2"></a>

### 7.5.2 Logit Lens & `LatentLens`: Seeing "Looked Right, Spoke Wrong"

> **Intuition Anchor**: Why can an intermediate layer-$l$ vector multiply directly against the final unembedding matrix $\mathbf{W}_U$? Because a Transformer's residual stream acts as a shared conveyor belt running through all $L$ layers—each layer simply adds an update $\mathbf{h}^{(l)}=\mathbf{h}^{(l-1)}+\Delta\mathbf{h}^{(l)}$ in the same coordinate space, letting us read out provisional word probabilities at any intermediate stop.

**Logit Lens** projects intermediate layer-$l$ states through RMSNorm and shared unembedding $\mathbf{W}_U\in\mathbb{R}^{V\times d}$ to inspect early lexical beliefs and KL convergence to final layer $L$:

$$
\mathbf{p}^{(l)} = \operatorname{Softmax}\!\left(\mathbf{W}_U\,\operatorname{RMSNorm}\!\left(\mathbf{h}^{(l)}\right)\right), \qquad
d_{\mathrm{KL}}^{(l)} = D_{\mathrm{KL}}\!\left(\mathbf{p}^{(L)} \,\|\, \mathbf{p}^{(l)}\right)
\tag{7-10}
$$

| Symbol | Role | Plain-English Meaning | Dimension / Units & Range |
|---|---|---|---|
| $\mathbf{h}^{(l)},\ l,\ L$ | Input | Layer-$l$ residual stream vector and total decoder depth | $\mathbf{h}^{(l)}\in\mathbb{R}^d$, $l\in\{1,\dots,L\}$ |
| $\mathbf{W}_U,\ V$ | Structure | Shared output unembedding matrix and vocabulary size | $\mathbf{W}_U\in\mathbb{R}^{V\times d}$, maps states to word scores |
| $\mathbf{p}^{(l)}$ | State | Layer-$l$ provisional vocabulary probability distribution | $V$ non-negative entries summing to `1` |
| $d_{\mathrm{KL}}^{(l)}$ | Target | KL divergence gap from layer $l$ to final distribution $\mathbf{p}^{(L)}$ | Non-negative `nats`; `E07-14` drops `4.1672` (L1) to `0.0` (L6) |

Porting **LatentLens** (`2602.00462`) to AF3 and Qwen2.5-Omni, Sun et al. (`2611.25789`) revealed that hallucinated and real events can receive similar audio attention totals, yet attention-weighted concept mixture $\mathbf{q}_{\mathrm{att}}=\sum_t\alpha_t\mathbf{q}_t$ diverges sharply from decoded $\mathbf{p}_{\mathrm{dec}}$. In `E07-14`, `80%` attention lands on alarm frames while decoding outputs `80%` on a hallucinated class (Jensen–Shannon Divergence, JSD—a symmetric bounded distribution distance—hits **`0.3642 nats`**, cosine alignment only **`0.1848`**):

| Sound Class | Class 0 (True Alarm) | Class 1 (Distractor A) | Class 2 (Hallucinated) | Class 3 (Background) |
|---|---|---|---|---|
| **Attention-weighted concept $\mathbf{q}_{\mathrm{att}}$** | **`0.724`** | `0.052` | `0.052` | `0.172` |
| **Decoded output $\mathbf{p}_{\mathrm{dec}}$** | `0.080` | `0.070` | **`0.800`** | `0.050` |

<a name="sec-7-5-3"></a>

### 7.5.3 Causal Activation Patching & Indirect Effect $\mathrm{IE}(l)$

> **Intuition Anchor**: A linear probe proves information is *stored* at layer $l$, not that the model *uses* it. Causal activation patching works like circuit-board troubleshooting: feed a corrupted clip so the model fails, swap only layer $l$'s state with the clean clip's cache, and check whether the decision snaps back.

Define output logit margin $m=\operatorname{logit}(y_{\mathrm{true}})-\operatorname{logit}(y_{\mathrm{foil}})$. Overwriting layer $l$ during the corrupted forward pass with clean state $\mathbf{h}_{\mathrm{clean}}^{(l)}$ yields $m_{\mathrm{patch}}^{(l)}$, defining indirect effect, normalized recovery, and per-layer marginal write:

$$
\mathrm{IE}(l) = m_{\mathrm{patch}}^{(l)} - m_{\mathrm{corrupt}}, \qquad
\mathrm{IE}_{\mathrm{norm}}(l) = \frac{m_{\mathrm{patch}}^{(l)} - m_{\mathrm{corrupt}}}{m_{\mathrm{clean}} - m_{\mathrm{corrupt}}}, \qquad
\Delta\mathrm{IE}(l) = \mathrm{IE}(l) - \mathrm{IE}(l - 1)
\tag{7-11}
$$

| Symbol | Role | Plain-English Meaning | Dimension / Units & Range |
|---|---|---|---|
| $m_{\mathrm{clean}},\ m_{\mathrm{corrupt}}$ | Baseline | Clean and corrupted output logit margins | Real scalars, typically $m_{\mathrm{clean}}>0>m_{\mathrm{corrupt}}$ |
| $m_{\mathrm{patch}}^{(l)}$ | State | Output margin after patching clean state into layer $l$ | Real scalar |
| $\mathrm{IE}(l),\ \mathrm{IE}(0)$ | Target / Init | Layer-$l$ unnormalized causal indirect effect and layer-0 baseline | Real scalar, convention $\mathrm{IE}(0)=0$ |
| $\mathrm{IE}_{\mathrm{norm}}(l),\ \Delta\mathrm{IE}(l)$ | Target | Cumulative normalized recovery and layer-$l$ marginal write | $\mathrm{IE}_{\mathrm{norm}}(L)=1$; normalized step $\Delta\mathrm{IE}_{\mathrm{norm}}(l)=\mathrm{IE}_{\mathrm{norm}}(l)-\mathrm{IE}_{\mathrm{norm}}(l-1)$ |

**30-Second Hand Check & Degenerate Limit**: For a 3-layer network with $m_{\mathrm{clean}}=+2.0,\ m_{\mathrm{corrupt}}=-1.0$ (total gap `3.0`), layerwise patching cleanly isolates layer 2 via its `+86.7%` jump:

| Patched Layer $l$ | Patched Margin $m_{\mathrm{patch}}^{(l)}$ | Raw Effect $\mathrm{IE}(l)$ | Cumulative $\mathrm{IE}_{\mathrm{norm}}(l)$ | Marginal Write $\Delta\mathrm{IE}_{\mathrm{norm}}(l)$ |
|---|---|---|---|---|
| `0` (corrupt base) | `-1.0` | `0.0` | `0.0%` | — |
| `1` | `-0.9` | `+0.1` | `3.3%` | `+3.3%` |
| **`2` (causal hub)** | **`+1.7`** | **`+2.7`** | **`90.0%`** | **`+86.7%`** |
| `3` (final layer) | `+2.0` | `+3.0` | `100.0%` | `+10.0%` |

In `E07-15`'s 6-layer circuit, layer 3 jumps **`+0.6645`** (`0.0546 → 0.7191`); when clean equals corrupt, $\mathrm{IE}(l)\equiv 0$ (`0.0` error).

<details data-pdf-mode="open-compact">
<summary>Derivation Proof: Denoising (Sufficiency) vs. Noising (Necessity) Patching & Hydra Compensation</summary>

Because residual streams accumulate $\mathbf{h}^{(l)}=\mathbf{h}^{(l-1)}+\Delta\mathbf{h}_{\mathrm{attn}}^{(l)}+\Delta\mathbf{h}_{\mathrm{mlp}}^{(l)}$, patching an entire layer includes all prior writes, so marginal jumps $\Delta\mathrm{IE}(l)$ or per-head patching isolate individual contributors. Injecting clean into corrupt (denoising) tests causal **sufficiency**; injecting corrupt into clean (noising) tests **necessity** (though parallel backup heads in OR-gate circuits can mask single-head noising via Hydra compensation). Related cross-mode causal subspaces appear in neural speech decoding (`2602.01247`, `2609.31992`).

</details>

<a name="sec-7-5-4"></a>

### 7.5.4 `AudioSAE` Feature Disentanglement & Training-Free Representation Steering

> **Intuition Anchor**: Individual neurons suffer **polysemantic superposition**—like squeezing 3 sparse concepts at $120^\circ$ into a 2D plane—so zeroing raw coordinates hurts clean speech. An overcomplete Sparse Autoencoder (SAE) lifts activations into a wider dictionary ($d_{\mathrm{sae}}\gg d_{\mathrm{model}}$), giving laughter, whispers, and silence hallucinations separate drawers so hallucinations can be excised cleanly.

For activation $\mathbf{x}\in\mathbb{R}^{d_{\mathrm{model}}}$, an overcomplete ReLU SAE minimizes reconstruction plus $L_1$ sparsity under unit decoder columns:

$$
\begin{aligned}
\mathbf{z} &= \operatorname{ReLU}\!\left(\mathbf{W}_{\mathrm{enc}}(\mathbf{x} - \mathbf{b}_{\mathrm{dec}}) + \mathbf{b}_{\mathrm{enc}}\right) \in \mathbb{R}_{\ge 0}^{d_{\mathrm{sae}}}, \qquad
\hat{\mathbf{x}} = \mathbf{W}_{\mathrm{dec}}\mathbf{z} + \mathbf{b}_{\mathrm{dec}}, \\
\mathcal{L}_{\mathrm{SAE}}(\mathbf{x}) &= \|\mathbf{x} - \hat{\mathbf{x}}\|_2^2 + \lambda_1 \|\mathbf{z}\|_1, \qquad
\|\mathbf{W}_{\mathrm{dec}, :, j}\|_2 = 1 \;\;\forall j
\end{aligned}
\tag{7-12}
$$

| Symbol | Role | Plain-English Meaning | Dimension / Units & Range |
|---|---|---|---|
| $\mathbf{x},\ \hat{\mathbf{x}},\ d_{\mathrm{model}}$ | Input / Struct | Original hidden state, SAE reconstruction, backbone width | $\mathbf{x},\hat{\mathbf{x}}\in\mathbb{R}^{d_{\mathrm{model}}}$; residual is $\mathbf{x}-\hat{\mathbf{x}}$ |
| $\mathbf{z},\ d_{\mathrm{sae}}$ | Target / Struct | Sparse non-negative monosemantic latents and dictionary width | $\mathbf{z}\in\mathbb{R}_{\ge 0}^{d_{\mathrm{sae}}}$, typically $4\times\text{–}16\times d_{\mathrm{model}}$ |
| $\mathbf{W}_{\mathrm{enc}},\ \mathbf{b}_{\mathrm{enc}}$ | Params | Encoder projection matrix and bias | $\mathbf{W}_{\mathrm{enc}}\in\mathbb{R}^{d_{\mathrm{sae}}\times d_{\mathrm{model}}}$, $\mathbf{b}_{\mathrm{enc}}\in\mathbb{R}^{d_{\mathrm{sae}}}$ |
| $\mathbf{W}_{\mathrm{dec}},\ \mathbf{b}_{\mathrm{dec}}$ | Params | Decoder dictionary and centering bias | $\mathbf{W}_{\mathrm{dec}}\in\mathbb{R}^{d_{\mathrm{model}}\times d_{\mathrm{sae}}}$; unit columns block rescaling cheats |
| $\mathcal{L}_{\mathrm{SAE}}(\mathbf{x}),\ \lambda_1$ | Target / Control | Reconstruction MSE + $L_1$ sparsity penalty and weight | Non-negative scalar, $\lambda_1>0$ |

Inference steering splits into two targeted surgeries: **residual-preserving AudioSAE anti-hallucination** and **`SARSteer` orthogonal safety steering**.

First, when AudioSAE scales hallucination latent $z_{j^*}$ to $\alpha z_{j^*}$ (suppression $\gamma\triangleq 1-\alpha$), replacing $\mathbf{x}$ with lossy reconstruction $\hat{\mathbf{x}}$ would degrade audio fidelity. Adding back the unreconstructed residual $(\mathbf{x}-\hat{\mathbf{x}})$ cancels $\hat{\mathbf{x}}$ exactly in two algebraic lines, preserving fine acoustic detail while removing only the hallucination drawer:

$$
\begin{aligned}
\tilde{\mathbf{x}} &= \bigl(\mathbf{W}_{\mathrm{dec}}\mathbf{z}' + \mathbf{b}_{\mathrm{dec}}\bigr) + (\mathbf{x} - \hat{\mathbf{x}}) \\
&= \hat{\mathbf{x}} + (\alpha - 1)z_{j^*}\mathbf{W}_{\mathrm{dec}, :, j^*} + (\mathbf{x} - \hat{\mathbf{x}}) = \mathbf{x} - \gamma\, z_{j^*}\,\mathbf{W}_{\mathrm{dec}, :, j^*}
\end{aligned}
$$

Here $\mathbf{z}'$ modifies only entry $j^*$ from $z_{j^*}$ to $\alpha z_{j^*}$. Second, **`SARSteer`** (`2510.17633`) prevents over-refusal on benign speech: imagine the benign safe subspace $\mathbf{Q}_{\mathrm{safe}}$ as a flat tabletop and raw refusal vector $\mathbf{v}_{\mathrm{ref}}$ as a tilted stick; subtracting its shadow $\mathbf{Q}_{\mathrm{safe}}\mathbf{Q}_{\mathrm{safe}}^\top\mathbf{v}_{\mathrm{ref}}$ on the tabletop and renormalizing leaves $\mathbf{v}_\perp$ strictly perpendicular to the table, steering refusals without nudging benign inputs. Both interventions read:

$$
\tilde{\mathbf{x}} = \mathbf{x} - \gamma\, z_{j^*}\, \mathbf{W}_{\mathrm{dec}, :, j^*}, \qquad
\mathbf{v}_{\perp} = \frac{\left(\mathbf{I} - \mathbf{Q}_{\mathrm{safe}}\mathbf{Q}_{\mathrm{safe}}^\top\right)\mathbf{v}_{\mathrm{ref}}}{\left\|\left(\mathbf{I} - \mathbf{Q}_{\mathrm{safe}}\mathbf{Q}_{\mathrm{safe}}^\top\right)\mathbf{v}_{\mathrm{ref}}\right\|_2}, \qquad
\mathbf{h}' = \mathbf{h} + \eta\,\mathbf{v}_{\perp}
\tag{7-13}
$$

| Symbol | Role | Plain-English Meaning | Dimension / Units & Range |
|---|---|---|---|
| $\tilde{\mathbf{x}},\ j^*,\ z_{j^*}$ | Target / Index | Steered activation, target hallucination latent index & magnitude | $\tilde{\mathbf{x}}\in\mathbb{R}^{d_{\mathrm{model}}}$, $j^*\in\{1,\dots,d_{\mathrm{sae}}\}$, $z_{j^*}\ge 0$ |
| $\alpha,\ \gamma=1-\alpha$ | Control | Latent retention factor and effective suppression strength | $\gamma=0$ noop, $\gamma=1$ zeroing; sweet spot $\gamma\in[1.15,1.25]$ |
| $\mathbf{I},\ \mathbf{Q}_{\mathrm{safe}}$ | Structure | Identity matrix and orthonormal basis of benign safe subspace | $\mathbf{Q}_{\mathrm{safe}}\in\mathbb{R}^{d_{\mathrm{model}}\times r}$ ($\mathbf{Q}_{\mathrm{safe}}^\top\mathbf{Q}_{\mathrm{safe}}=\mathbf{I}_r$) |
| $\mathbf{v}_{\mathrm{ref}},\ \mathbf{v}_{\perp}$ | Input / Target | Raw refusal vector and orthogonally cleaned unit steering vector | $\in\mathbb{R}^{d_{\mathrm{model}}}$, $\Vert \mathbf{v}_{\perp}\Vert _2=1$, $\mathbf{Q}_{\mathrm{safe}}^\top\mathbf{v}_{\perp}=\mathbf{0}$ |
| $\mathbf{h},\ \mathbf{h}',\ \eta$ | In / Out / Ctrl | Pre/post-steering hidden states and steering step size | $\mathbf{h},\mathbf{h}'\in\mathbb{R}^{d_{\mathrm{model}}}$, $\eta\ge 0$ |

**30-Second Hand Check (2D $L_1$ Shrinkage Table & `E07-16`)**: Suppose $\mathbf{x}=(1.0,2.0)^\top$ combines orthogonal hallucination $(1,0)^\top$ and speech $(0,1)^\top$, and $L_1$ shrinks SAE codes by `0.2` to $z_{j^*}=0.8,\ z_1=1.8$:

| Suppression $\gamma$ ($\alpha=1-\gamma$) | Steered State $\tilde{\mathbf{x}}$ | Residual Hallucination | Speech Fidelity | Practical Outcome |
|---|---|---|---|---|
| `0.00` ($\alpha=1.00$, off) | `(1.0, 2.0)` | `1.0` (untouched) | `2.0` (intact) | Hallucination fires normally |
| `1.00` ($\alpha=0.00$, hard zero) | `(0.2, 2.0)` | `0.2` ($L_1$ bias leftover) | `2.0` (intact) | Incomplete suppression |
| **`1.25` ($\alpha=-0.25$, Fig. 39b)** | **`(0.0, 2.0)`** | **`0.0` (eliminated)** | **`2.0` (intact)** | Cancels shrinkage with zero damage |

In `E07-16` (20D SAE, $R^2=0.9628$, $\mathrm{MCC}=0.9660$), Mean Correlation Coefficient (MCC) measures average best cosine alignment between learned dictionary atoms and true concept directions, where values near `1` indicate cleaner disentanglement. Setting $\gamma=1.15$ ($\alpha=-0.15$) slashes hallucinations from `1.000` to **`0.050`** (**`-95.0%`**) at `1.000` clean speech accuracy, while `SARSteer` zeroes benign subspace drift from `0.6802` to **`0.000000`**.

<details data-pdf-mode="open-compact">
<summary>Extended Details: L1 Shrinkage Bias, Dead Features & 2025–2026 Audio SAE Research</summary>

Without unit-norm columns in Eq. (7-12), rescaling $(c\mathbf{W}_{\mathrm{dec},:,j}, z_j/c)$ ($c\to\infty$) cheats $L_1$ toward zero. Under orthogonal atoms, soft-thresholding yields $z_j^*=\max(0,\mathbf{W}_{\mathrm{dec},:,j}^\top(\mathbf{x}-\mathbf{b}_{\mathrm{dec}})-\lambda_1/2)$, proving systematic $\lambda_1/2$ shrinkage. Excessive $L_1$ also creates dead features (`dead_frac = 0.05` in `E07-16`), motivating Top-$K$ or JumpReLU SAEs at scale.

- **AudioSAE** (Aparin et al., EACL 2026, `2602.05027`): cuts Whisper non-speech hallucinations by `~70%` at virtually unchanged WER; HuBERT latents correlate strongly with human auditory EEG.
- **Whisper SAE Steering** (`2606.07473`) & **Pluth et al.** (`2605.12225`): confirm linear disentanglement and training-free steering of frame-level hallucination and cross-lingual phoneme latents.
- **Mariotte et al.** (`2509.24793`) & **Steering Where to Listen** (`2606.11400`): analyze vocal-attribute compression and redirect temporal attention without retraining.

</details>

![Figure 39: 12-Layer Audio Encoder Probing Gradient & AudioSAE Inference Anti-Hallucination Steering Trade-off](../figures_en/fig39_ch07_mech_interp_probing_sae.png)

![Figure 112: Audio LLM Mechanistic Interpretability Workflow: Layerwise Probing, Causal Patching & AudioSAE Monosemantic Steering](../figures_en/fig112_concept_audio_sae_patching.png)

**Three Steps Across Figures 39 & 112**: (1) Fig. 39(a) traces the 12-layer gradient from acoustics ($l=2$) → phonetics ($l=7$) → semantics ($l=11$, matching `E07-13`). (2) Fig. 39(b) sweeps suppression $\gamma=1-\alpha$: operating point `γ = 1.25` cancels $L_1$ shrinkage for `~70%` hallucination reduction at intact WER, whereas `γ > 1.8` degrades clean speech. (3) Fig. 112 chains probing/Logit Lens localization → causal patching verification → AudioSAE/SARSteer low-side-effect surgery.

> **Section Failure Boundary**: Editing high-probe layers without verifying causal $\mathrm{IE}(l)>0$, or applying hard zeroing amid heavy $L_1$ shrinkage and dead features, damages ordinary phonetic and paralinguistic fidelity.

---

<a name="sec-7-6"></a>

## 7.6 Failure Boundaries, Engineering Selection & 16 Zero-GPU Exercises (E07-01 – E07-16)

<a name="sec-7-6-1"></a>

### 7.6.1 One-Line Falsifiable Failure-Boundary Ledger

- **CLAP global-pooling time blindness**: Applying time-pooled embeddings to localization sustains clip mAP near `1.0` while collapsing frame IoU below `0.25` and holding reversed $A\to B$ vs. $B\to A$ cosine near `1.0`.
- **Pulse & rapid-note pooling collapse**: Whenever $f_r < 2/\Delta t_{\mathrm{event}}$, mean pooling fills inter-peak valleys, causing systematic under-counting and rhythmic collisions.
- **MMAU split, subset & variant mixing**: Mixing original test-mini with `v05.15.25`, quoting Sound-subset scores as totals, or blending `AF-Next` variants creates spurious 5–7 pp gaps.
- **SER domain shift & sarcasm hijacking**: Omitting per-speaker z-norm drops cross-corpus UA >15 pp; setting $\alpha>\Delta_a/(\Delta_a+\Delta_t)$ without contrastive sarcasm pairs lets literal text override tone.
- **Ungrounded TSR inversion & open hallucinations**: Ungrounded `<think>` past $L^*=44$ tokens scores worse than short chains; MCQ benchmarks mask open-ended hallucinations (MISHAP-Bench).
- **Correlation-as-causation & safety over-refusal**: Steering probed layers without $\mathrm{IE}(l)>0$ or injecting unprojected refusal vectors harms normal benign comprehension.

<a name="sec-7-6-2"></a>

### 7.6.2 Engineering Selection Matrix (Cutoff 2026-12-25)

| Production Need & Constraints | Recommended Starting Track | Key Config & Failure Guardrails | Cross-Chapter Link |
|---|---|---|---|
| **Zero-shot audio retrieval & scoring** | LAION-CLAP / MS-CLAP | Large negative batches + clamped temperature; detailed prompts for near-synonyms | Ch. 8 reranking |
| **Open captioning, long audio & music** | MiDashengLM-7B / Qwen3-Omni-Captioner (Apache-2.0) / AF-Next (NC) / Music-Flamingo / Nova 2 Omni | Keep $\ge 12.5\ \mathrm{Hz}$ & timestamps for counting; avoid NC `L12` commercially | Ch. 8 music gen; [`ecosystem.html`](../site_en/ecosystem.html) |
| **Emotion & paralinguistics** | emotion2vec+ + SECap / Emotion-LLaMA v2 / Omni-Emotion | Track UA + Macro-F1; enable rolling per-speaker z-norm | Ch. 4 rich ASR; Ch. 15 |
| **Multi-hop & live reasoning** | Step-Audio-R1 / Audio-DeepThinker / AudioRubrics-7B / Audio-R1 / Gemini 4 Live | Use MGRD, counterfactual verifiers, or high-fps replay tools against TSR | Ch. 9–10 duplex; Ch. 13 RL |
| **Hallucination audit & training-free fixes** | Ridge probe + LatentLens + Causal Patching + AudioSAE + SARSteer | Verify $\Delta\mathrm{IE}$ first; steer with residual preservation at $\gamma\in[1.15,1.25]$ | Ch. 4 hallucinations; Ch. 16 |

<a name="sec-7-6-3"></a>

### 7.6.3 16 Zero-GPU Hands-On Exercises (5 Core + 11 Extended)

Run both commands from the repository root to reproduce all 16 deterministic labs (`codes/chapters/ch07/core/`) in `~0.36 s` on CPU and verify all 6 WAV tracks:

```bash
.venv/bin/python -m codes.chapters.ch07.chapter07_experiments
.venv/bin/python -m codes.chapters.ch07.examples.generate_ch07_audio --check
```

The **5 core exercises** (`E07-01`, `E07-05`, `E07-09`, `E07-10`, `E07-11`) appear inline, while the **11 extended and advanced exercises** sit in ordered drawers preserving monotonic anchors `E07-01..E07-16`.

<a id="e07-01"></a>

#### E07-01 `[Core · Paper]`: Symmetric CLAP InfoNCE Hand Calculation & Orthogonal Limit

Let $B=2$, $\hat{\mathbf{a}}_1=(1,0)^\top,\ \hat{\mathbf{a}}_2=(0,1)^\top$, $\hat{\mathbf{t}}_1=(0.8,0.6)^\top,\ \hat{\mathbf{t}}_2=(0.6,0.8)^\top$, and $T_{\mathrm{temp}}=0.5$. Compute audio-to-text loss, text-to-audio loss, total $\mathcal{L}_{\mathrm{CLAP}}$, and single-batch MI estimate $\ln B-\mathcal{L}_{\mathrm{CLAP}}$ via Eq. (7-1); then compute exact loss for orthogonal $B=4$ ($S_{ij}\equiv 0,\ T_{\mathrm{temp}}=0.07$).

<details>
<summary>Hint</summary>

Compute $2\times 2$ cosine matrix $\mathbf{S}=\hat{\mathbf{A}}\hat{\mathbf{T}}^\top$, then simplify $-\ln\frac{e^a}{e^a+e^b}=\ln(1+e^{-(a-b)})$.

</details>

<details>
<summary>Key Step</summary>

$S_{11}=S_{22}=0.8,\ S_{12}=S_{21}=0.6$; dividing by $T_{\mathrm{temp}}=0.5$ gives $L_{11}=1.6,\ L_{12}=1.2$ (gap `0.4`).

</details>

<details>
<summary>Final Answer</summary>

Both directions equal $\mathcal{L}_{\mathrm{CLAP}}=\ln(1+e^{-0.4})\approx\mathbf{0.513015\ \mathrm{nats}}$, giving single-batch MI estimate $\ln 2-0.513015=\mathbf{0.180132\ \mathrm{nats}}$. Orthogonal $B=4$ yields exact $\ln 4\approx\mathbf{1.386294\ \mathrm{nats}}$ (`0.0` error).

</details>

<details>
<summary>Extended Exercises: E07-02 to E07-04 (CLAP Hypersphere Gradients, Zero-Shot Margins & SED Pooling Rift)</summary>

<a id="e07-02"></a>

#### E07-02 `[Extended · Zero-GPU]`: CLAP Analytic Hypersphere Gradients & Temperature Sweep

In `chapter07_experiments.py` (seed `2026`, $5\times 6$ random matrices, $T_{\mathrm{temp}}=0.07$), verify Eq. (7-2) tangent audio and temperature gradients against $10^{-6}$ central finite differences, and compare $4\times 4$ aligned losses at $T_{\mathrm{temp}}\in\{0.02,0.07,0.50\}$.

<details>
<summary>Hint</summary>

Tangent gradients must be orthogonal to $\hat{\mathbf{a}}_i$, requiring subtraction of radial component $(\mathbf{g}^\top\hat{\mathbf{a}}_i)\hat{\mathbf{a}}_i$.

</details>

<details>
<summary>Key Step</summary>

Verify $(\mathbf{g}_{\hat{\mathbf{a}},i}-(\mathbf{g}_{\hat{\mathbf{a}},i}^\top\hat{\mathbf{a}}_i)\hat{\mathbf{a}}_i)^\top\hat{\mathbf{a}}_i\equiv 0$.

</details>

<details>
<summary>Final Answer</summary>

Max gradient errors: audio **`1.62e-9`**, temperature **`3.75e-8`**; losses across temperatures: $0.02\to\mathbf{0.000000}$, $0.07\to\mathbf{0.000011}$, $0.50\to\mathbf{0.364548}\ \mathrm{nats}$.

</details>

<a id="e07-03"></a>

#### E07-03 `[Extended · Zero-GPU]`: Six-Class Zero-Shot Retrieval & Confusable-Class Margin

In $\mathbb{R}^{12}$, build 6 prototypes with siren mixing alarm ($\mathbf{t}_6=0.85\mathbf{q}_6+0.35\mathbf{q}_1$) and Gaussian noise std `0.18` ($T_{\mathrm{temp}}=0.07$). Hand-compute clean siren–alarm cosine and verify Eq. (7-3) Top-1, Recall@1, and min/mean margins.

<details>
<summary>Hint</summary>

With $\mathbf{q}_1\perp\mathbf{q}_6$, $\|\mathbf{t}_6\|_2=\sqrt{0.85^2+0.35^2}$.

</details>

<details>
<summary>Key Step</summary>

Clean siren–alarm cosine equals $0.35/\sqrt{0.845}\approx\mathbf{0.3808}$.

</details>

<details>
<summary>Final Answer</summary>

Top-1 and bidirectional Recall@1 equal **`1.0000`**; mean margin is **`0.6341`**, while alarm–siren narrows min margin to **`0.3608`**.

</details>

<a id="e07-04"></a>

#### E07-04 `[Extended · Paper]`: Clip-Level mAP vs. Frame-Level SED IoU Rift

Across six 40-frame clips (first 4 positive spans $[6,14),[18,28),[24,30),[4,10)$, last 2 negative), compare framewise predictions (`0.85` active / `0.12` inactive, threshold `0.5`) against broadcast global max-pooling on clip AP, frame F1, and frame IoU.

<details>
<summary>Hint</summary>

Neither F1 nor IoU includes true negatives (`TN`) in its denominator.

</details>

<details>
<summary>Key Step</summary>

True positives total $8+10+6+6=\mathbf{30}$ frames; broadcast marks all `160` frames of the 4 positive clips (`TP=30, FP=130, FN=0`).

</details>

<details>
<summary>Final Answer</summary>

Both get clip `AP = 1.0000`; framewise gets `F1 = IoU = 1.0000`, while broadcast pooling collapses to $\mathrm{F1}=60/190\approx\mathbf{0.3158}$ and $\mathrm{IoU}=30/160=\mathbf{0.1875}$.

</details>

</details>

<a id="e07-05"></a>

#### E07-05 `[Core · Zero-GPU]`: Temporal-Order Blindness Diagnosis ($A\to B$ vs. $B\to A$)

Split `ch07_temporal_order_ab_vs_ba.wav` (`2.4 s, 16 kHz`) at its midpoint into halves (first half: real male speech at `0.10–0.55 s` → female speech at `0.65–1.10 s`; second half: female at `1.30–1.75 s` → male at `1.85–2.30 s`). Explain via Eq. (7-4) why pooled cosine approaches `1.0`, and verify STFT (`win=400, hop=160`) pooled cosine, order-preserving `temporal_cosine`, and low-band (`350–1200 Hz`) minus high-band (`>=2000 Hz`) energy-centroid time differences.

<details>
<summary>Hint</summary>

Time-averaging commutes over frame permutations, erasing order completely.

</details>

<details>
<summary>Key Step</summary>

By Eq. (7-4), $\bar{\mathbf{x}}_{A\to B}=\bar{\mathbf{x}}_{B\to A}$ whenever both halves share the same multiset of frames.

</details>

<details>
<summary>Final Answer</summary>

Global mean-pooled cosine reaches **`1.000000`**, while order-preserving `temporal_cosine` drops to **`0.2757`**; swapping halves shifts the low-minus-high centroid difference from **`-0.1063 s`** to **`-0.0154 s`**.

</details>

<details>
<summary>Extended Exercises: E07-06 to E07-08 (Pulse-Counting Collapse, SER Prosody Extraction & Cross-Corpus z-norm)</summary>

<a id="e07-06"></a>

#### E07-06 `[Extended · Paper]`: Rapid Pulse-Counting Collapse Under Low-Rate Pooling

A `100 Hz` envelope carries 5 Gaussian pulses spaced $\Delta t=110\ \mathrm{ms}$ (`35 ms` width). Average-pool to $\{100,50,12.5,3\}\ \mathrm{Hz}$ and count local maxima above `35%` peak. Estimate the 2-frames-per-cycle reference rate and verify counts.

<details>
<summary>Hint</summary>

Half-period hop $\Delta t/2=55\ \mathrm{ms}$ corresponds to $2/0.110\approx 18.18\ \mathrm{Hz}$.

</details>

<details>
<summary>Key Step</summary>

Non-overlapping pooling strides are `1, 2, 8, 33` frames (`10 / 20 / 80 / 330 ms`).

</details>

<details>
<summary>Final Answer</summary>

Detected counts are **`5, 5, 2, 1`** (true `5`); strides exceeding `55 ms` erase inter-peak valleys irreversibly.

</details>

<a id="e07-07"></a>

#### E07-07 `[Extended · Zero-GPU]`: Prosodic Physics Extraction on Three Controlled Real-Voice SER Tracks

Apply Eq. (7-5) (`win=512, hop=160`, active threshold `-18 dB`) to the three shared-gain (`0.55`) real-voice SER tracks to extract $\bar{f}_0$, speech rate, pause ratio, active spectral centroid, and $\mathrm{Jitter}_{\mathrm{rel}}$.

<details>
<summary>Hint</summary>

High arousal maps to high $\bar{f}_0$, fast rate, and bright centroid; hesitation maps to high pause ratio.

</details>

<details>
<summary>Key Step</summary>

Run `chapter07_experiments.py` and cross-check `E07-07` against §7.3.1's table.

</details>

<details>
<summary>Final Answer</summary>

Excited: $\bar{f}_0=\mathbf{197.03\ \mathrm{Hz}}$, rate `5.83 Hz`, centroid `685.3 Hz`, pause `0.114`; Calm: **`93.57 Hz`** / `2.92 Hz` / `665.2 Hz` / **`0.342`**; Hesitant: **`97.52 Hz`**, pause ratio **`0.570`**, $\mathrm{Jitter}_{\mathrm{rel}}=\mathbf{0.0607}$.

</details>

<a id="e07-08"></a>

#### E07-08 `[Extended · Zero-GPU]`: Cross-Corpus SER Shift Under Class Imbalance & Per-Speaker z-norm Recovery

On a 4-class imbalanced set (neutral `180`, happy `60`, angry `45`, sad `45`; total `330`) with affine domain shift, hand-compute all-neutral WA vs. UA and compare source, raw-transfer, and z-normed WA/UA in `E07-08`.

<details>
<summary>Hint</summary>

Affine transform $x'=sx+b$ ($s>0$) maps back identically to $(x-\mu)/\sigma$ under z-norm.

</details>

<details>
<summary>Key Step</summary>

Always predicting neutral yields $\mathrm{WA}=180/330\approx\mathbf{0.5455}$ vs. $\mathrm{UA}=1/4=\mathbf{0.2500}$.

</details>

<details>
<summary>Final Answer</summary>

Source `WA=0.9152, UA=0.8875`; raw transfer falls to `WA=0.6970, UA=0.7042` (`-18.33 pp` UA); in-domain z-norm restores **`WA=0.9152, UA=0.8819`** without retraining.

</details>

</details>

<a id="e07-09"></a>

#### E07-09 `[Core · Paper]`: Critical Text-Shortcut Flip Threshold on Sarcastic Speech

For 3-class sarcasm (`0` angry, `1` happy, `2` neutral) with $\mathbf{z}_{\mathrm{aud}}=(2.4,-0.8,0.2)^\top$, $\mathbf{z}_{\mathrm{txt}}=(-1.0,3.0,0.1)^\top$, and $\mathbf{z}(\alpha)=(1-\alpha)\mathbf{z}_{\mathrm{aud}}+\alpha\mathbf{z}_{\mathrm{txt}}$, compute $\alpha^*$ via Eq. (7-6) and evaluate $\mathbf{z}(\alpha)$ and predictions at $\alpha\in\{0.35,0.50,0.70\}$.

<details>
<summary>Hint</summary>

Compute acoustic margin $\Delta_a$ favoring class 0 over 1 and text margin $\Delta_t$ favoring class 1 over 0.

</details>

<details>
<summary>Key Step</summary>

$\Delta_a=2.4-(-0.8)=3.2$, $\Delta_t=3.0-(-1.0)=4.0$.

</details>

<details>
<summary>Final Answer</summary>

Critical flip point $\alpha^*=3.2/7.2=\mathbf{4/9\approx 0.4444}$. $\alpha=0.35$ gives $(\mathbf{1.21},\ 0.53,\ 0.165)$ → class `0` (correct); $\alpha=0.50$ gives $(0.70,\ \mathbf{1.10},\ 0.15)$ → false class `1`; $\alpha=0.70$ gives $(0.02,\ \mathbf{1.86},\ 0.13)$ → high-confidence false class `1`.

</details>

<a id="e07-10"></a>

#### E07-10 `[Core · Derivation]`: Audio Attention-Mass Decay Along Long Acoustic CoT

Using unified parameters $T_a=200,\ \Delta_{\mathrm{mod}}=1.6,\ \lambda_{\mathrm{echo}}=0.004$, hand-compute Eq. (7-7) $A_{\mathrm{aud}}(s)$ at $s=20$ and $s=500$, and verify $\bar{A}_{\mathrm{aud}}$ and terminal $A_{\mathrm{aud}}$ across $L_{\mathrm{cot}}\in\{0,20,60,120,250,500\}$.

<details>
<summary>Hint</summary>

Denominator text term is $s\exp(1.6+0.004s)$; at $s=500$, $e^{3.6}\approx 36.5982$.

</details>

<details>
<summary>Key Step</summary>

$s=20$: $20 e^{1.68}\approx 107.31\Rightarrow A_{\mathrm{aud}}(20)\approx\mathbf{0.6508}$; $s=500$: $500 e^{3.6}\approx 18{,}299.1\Rightarrow A_{\mathrm{aud}}(500)\approx\mathbf{0.0108}$.

</details>

<details>
<summary>Final Answer</summary>

Across $L_{\mathrm{cot}}\in\{0,20,60,120,250,500\}$, chain means $\bar{A}_{\mathrm{aud}}$ are `[1.0000, 0.7964, 0.5791, 0.4114, 0.2496, 0.1381]` and terminal step shares are `[1.0000, 0.6508, 0.3461, 0.1723, 0.0561, 0.0108]`—at `1.08%`, decoding is detached from audio.

</details>

<a id="e07-11"></a>

#### E07-11 `[Core · Derivation]`: Naive Long-CoT Inverted Scaling vs. MGRD Positive Scaling

Keeping `E07-10`'s exact Eq. (7-7) parameters ($T_a=200,\ \Delta_{\mathrm{mod}}=1.6,\ \lambda_{\mathrm{echo}}=0.004$), evaluate Eq. (7-8) with $p_{\mathrm{ideal}}(L)=0.58+0.34(1-e^{-L/45})$, $p_{\mathrm{surr}}=0.42$, and $g_{\mathrm{MGRD}}(L)=\max(\bar{A}_{\mathrm{aud}}(L),0.78)$ across $L_{\mathrm{cot}}\in\{0,20,40,60,100,200,400\}$. Hand-compute MGRD at $L=400$, and find naive TSR peak $L^*$, drop, and MGRD gain.

<details>
<summary>Hint</summary>

At $L=400$, $e^{-400/45}\approx 0.000138$ and $\bar{A}_{\mathrm{aud}}(400)<0.78$, so $g_{\mathrm{MGRD}}(400)=0.78$.

</details>

<details>
<summary>Key Step</summary>

$p_{\mathrm{ideal}}(400)\approx 0.91995 \Rightarrow 0.78\times 0.91995+0.22\times 0.42=\mathbf{0.8100}$.

</details>

<details>
<summary>Final Answer</summary>

Naive TSR peaks on the coarse grid at **$L=40$ tokens** (**`0.6613`**; exact discrete peak $L^*=44$ at `0.6617`) then falls to **`0.5044`** at $L=400$ (**`-15.69 pp`** drop); MGRD rises monotonically to **`0.8100`**, beating naive long CoT by **`+30.55 pp`** (unrounded).

</details>

<details>
<summary>Extended Exercises: E07-12 to E07-16 (MGRD Dual-Gate Filter & §7.5 Mechanistic Interpretability Challenges)</summary>

<a id="e07-12"></a>

#### E07-12 `[Extended · Paper]`: ★ Conceptual MGRD Acoustic-Grounding Trajectory Filter

Out of 20 candidate CoTs, 12 answer correctly (7 high-grounding `0.88,0.84,0.79,0.76,0.91,0.72,0.82` + 5 low-grounding shortcuts `0.21,0.34,0.18,0.42,0.29`) and 8 fail. At threshold $\theta_g=0.65$, compare naive vs. MGRD retention and mean grounding.

<details>
<summary>Hint</summary>

MGRD requires both exact correctness AND $g\ge 0.65$.

</details>

<details>
<summary>Key Step</summary>

The 7 high-grounding scores sum to `5.72`; the 5 shortcuts sum to `1.44`.

</details>

<details>
<summary>Final Answer</summary>

Naive keeps 12 trajectories at mean `7.16/12 = 0.5967`; MGRD rejects all 5 shortcuts, keeping 7 at mean `5.72/7 =` **`0.8171`** (**`+0.2204`** gain).

</details>

<a id="e07-13"></a>

#### E07-13 `[Challenge ★ · Mech Lab]`: 12-Layer Ridge Linear Probing & Deep Speaker Re-Emergence

Run `E07-13` (Eq. 7-9, $N=240, d=24, \lambda=0.5$) on 12-layer synthetic features to locate acoustic, prosody, phonetic, and semantic peak layers and speaker U-curve rebound.

<details>
<summary>Hint</summary>

Adding $\lambda\mathbf{I}_d$ keeps all Gram eigenvalues $\ge\lambda>0$ for a unique solution.

</details>

<details>
<summary>Key Step</summary>

Inspect the 5 layerwise curves returned by `chapter07_experiments.py`.

</details>

<details>
<summary>Final Answer</summary>

Peaks sit at acoustics **L2**, prosody **L6**, phonetics **L7**, semantics **L11**; speaker identity rebounds in a U-curve `L1 0.8452 → L7 0.2262 → L12 0.6429` (**`+0.4167`**).

</details>

<a id="e07-14"></a>

#### E07-14 `[Challenge ★ · Mech Lab]`: Logit Lens Convergence & LatentLens Hallucination Diagnosis

(1) Run 6-layer Logit Lens (Eq. 7-10) for Top-1 trace and KL decay; (2) for 8 audio frames with alarm `(0.88,0.04,0.04,0.04)` on 0-based frames 2–4, background `(0.10,0.10,0.10,0.70)` elsewhere, attention `(0.04,0.06,0.28,0.32,0.20,0.05,0.03,0.02)`, and hallucinated $\mathbf{p}_{\mathrm{dec}}=(0.08,0.07,0.80,0.05)$, compute alarm attention mass, $\mathbf{q}_{\mathrm{att}}$, cosine alignment, and JSD.

<details>
<summary>Hint</summary>

Frames 2–4 sum to `0.80` attention; the remaining 5 frames sum to `0.20`.

</details>

<details>
<summary>Key Step</summary>

$\mathbf{q}_{\mathrm{att}}=0.80(0.88,0.04,0.04,0.04)+0.20(0.10,0.10,0.10,0.70)=(0.724,0.052,0.052,0.172)$.

</details>

<details>
<summary>Final Answer</summary>

Logit Lens Top-1 is `[1,1,0,0,0,0]` with KL dropping `4.1672 → 0.0`; LatentLens logs **`0.8000`** real-frame attention yet only **`0.1848`** cosine alignment and **`0.3642 nats`** JSD.

</details>

<a id="e07-15"></a>

#### E07-15 `[Challenge ★ · Mech Lab]`: Causal Activation Patching & Indirect Effect $\mathrm{IE}(l)$ Localization

Run `E07-15` (Eq. 7-11) on the 6-layer audio circuit, verify $\mathrm{IE}(l)\equiv 0$ when clean equals corrupt and $\mathrm{IE}_{\mathrm{norm}}(L)=1$, and locate the core causal layer via $\Delta\mathrm{IE}_{\mathrm{norm}}(l)$.

<details>
<summary>Hint</summary>

Cumulative recovery always ends at `1.0`; the true causal write layer creates the largest adjacent jump.

</details>

<details>
<summary>Key Step</summary>

$m_{\mathrm{clean}}=+1.9693,\ m_{\mathrm{corrupt}}=-1.3541$ (total effect `3.3234`).

</details>

<details>
<summary>Final Answer</summary>

Normalized recovery `[0.0246, 0.0546, 0.7191, 0.9346, 0.9646, 1.0000]` jumps **`+0.6645`** at layer 3, locking the core causal hub (`0.0` degenerate error).

</details>

<a id="e07-16"></a>

#### E07-16 `[Challenge ★ · Mech Lab]`: AudioSAE Hallucination Clamping & SARSteer Orthogonal Projection

(1) Train the 20D SAE on 8D activations (Eqs. 7-12–7-13) and clamp the hallucination latent at $\alpha=-0.15$ ($\gamma=1.15$); (2) with benign subspace $\mathbf{Q}_{\mathrm{safe}}=\mathbf{I}_{8\times 3}$ and $\mathbf{v}_{\mathrm{ref}}=(0.55,0.35,0.20,0.70,0.20,0.10,0,0)^\top$, compute naive vs. SARSteer drift inside the benign subspace.

<details>
<summary>Hint</summary>

$\|\mathbf{v}_{\mathrm{ref}}\|_2=\sqrt{1.005}\approx 1.0025$; first-3-dim norm is $\sqrt{0.465}\approx 0.6819$.

</details>

<details>
<summary>Key Step</summary>

$(\mathbf{I}-\mathbf{Q}_{\mathrm{safe}}\mathbf{Q}_{\mathrm{safe}}^\top)\mathbf{v}_{\mathrm{ref}}$ zeroes the first 3 safe dimensions identically.

</details>

<details>
<summary>Final Answer</summary>

AudioSAE reaches $R^2=\mathbf{0.9628},\ L_0=\mathbf{3.638},\ \mathrm{MCC}=\mathbf{0.9660}$, cutting hallucinations `1.000 → 0.050` (**`-95.0%`**) at `1.000` clean accuracy; SARSteer zeroes benign drift from `0.6819/1.0025=` **`0.6802`** to **`0.000000`**.

</details>

</details>

---

## Primary Sources & Further Reading

1. **Acoustic Encoders, Corpora & CLAP Family**: Gemmeke et al. (2017), *AudioSet* (ICASSP); Kim et al. (2019), *AudioCaps* (`N19-1011`); Drossos et al. (2020), *Clotho* ([arXiv:1910.09387](https://arxiv.org/abs/1910.09387)); Mei et al. (2023), *WavCaps* ([arXiv:2303.17395](https://arxiv.org/abs/2303.17395)); Gong et al. (2021), *AST* ([arXiv:2104.01778](https://arxiv.org/abs/2104.01778)); Koutini et al. (2021), *PaSST* ([arXiv:2110.05069](https://arxiv.org/abs/2110.05069)); Chen et al. (2022), *BEATs* ([arXiv:2212.09058](https://arxiv.org/abs/2212.09058)); Chen et al. (2024), *EAT* ([arXiv:2401.03497](https://arxiv.org/abs/2401.03497)); Elizalde et al. (2022/2023), *CLAP & MS-CLAP* ([arXiv:2206.04769](https://arxiv.org/abs/2206.04769), [arXiv:2309.05767](https://arxiv.org/abs/2309.05767)); Wu et al. (2022), *LAION-CLAP* ([arXiv:2211.06687](https://arxiv.org/abs/2211.06687)).
2. **LALMs, Music Understanding & Benchmarks**: Tang et al. (2023), *SALMONN* ([arXiv:2310.13289](https://arxiv.org/abs/2310.13289)); Chu et al. (2024), *Qwen2-Audio* ([arXiv:2407.10759](https://arxiv.org/abs/2407.10759)); Xu et al. (2025) / Qwen Team (2026), *Qwen3-Omni & Qwen3.5-Omni* ([arXiv:2509.17765](https://arxiv.org/abs/2509.17765), [arXiv:2604.15804](https://arxiv.org/abs/2604.15804)); Goel et al. (2025) / Ghosh et al. (2025/2026), *Audio Flamingo 3, Music-Flamingo & AF-Next* ([arXiv:2507.08128](https://arxiv.org/abs/2507.08128), [arXiv:2511.10289](https://arxiv.org/abs/2511.10289), [arXiv:2604.10905](https://arxiv.org/abs/2604.10905)); Li et al. (2023), *MERT* ([arXiv:2306.00107](https://arxiv.org/abs/2306.00107)); Yuan et al. (2024), *ChatMusician* ([arXiv:2402.16153](https://arxiv.org/abs/2402.16153)); Zhu et al. (2025), *MuQ* ([arXiv:2501.01108](https://arxiv.org/abs/2501.01108)); Lu et al. (2025), *DeSTA2.5-Audio* ([arXiv:2507.02768](https://arxiv.org/abs/2507.02768)); Dinkel et al. (2025), *MiDashengLM* ([arXiv:2508.03983](https://arxiv.org/abs/2508.03983)); Tongyi Fun Team (2025), *Fun-Audio-Chat* ([arXiv:2512.20156](https://arxiv.org/abs/2512.20156)); Xiaomi MiMo Core Team (2025), *MiMo-Audio* ([arXiv:2512.23808](https://arxiv.org/abs/2512.23808)); Sakshi et al. (2024), *MMAU* ([arXiv:2410.19168](https://arxiv.org/abs/2410.19168)); Ma et al. (2025), *MMAR* ([arXiv:2505.13032](https://arxiv.org/abs/2505.13032)); Kumar et al. (2025), *MMAU-Pro* ([arXiv:2508.13992](https://arxiv.org/abs/2508.13992)); Kulkarni et al. (2026), *TEMPO* ([arXiv:2608.29999](https://arxiv.org/abs/2608.29999)); Dai et al. (2026), *TAG-Bench* ([arXiv:2609.01542](https://arxiv.org/abs/2609.01542)); AWS *Amazon Nova 2 Omni* & Google DeepMind *Gemini 3.7 Flash* / *MISHAP-Bench* (2026).
3. **Paralinguistics & Acoustic Reasoning**: Ma et al. (2023), *emotion2vec* ([arXiv:2312.15185](https://arxiv.org/abs/2312.15185)); Xu et al. (2023), *SECap* ([arXiv:2312.10381](https://arxiv.org/abs/2312.10381)); Cheng et al. (2024) / Peng et al. (2026), *Emotion-LLaMA v1/v2* ([arXiv:2406.11161](https://arxiv.org/abs/2406.11161), [arXiv:2601.16449](https://arxiv.org/abs/2601.16449)); Yang et al. (2025), *Omni-Emotion* ([arXiv:2501.09502](https://arxiv.org/abs/2501.09502)); Li et al. (2025), *R1-AQA* ([arXiv:2503.11197](https://arxiv.org/abs/2503.11197)); Tian et al. (2025) / Zhang et al. (2026), *Step-Audio-R1 & R1.5* ([arXiv:2511.15848](https://arxiv.org/abs/2511.15848), [arXiv:2604.25719](https://arxiv.org/abs/2604.25719)); Lin et al. (2026), *StepAudio 3 Realtime* ([arXiv:2609.14005](https://arxiv.org/abs/2609.14005)); He et al. (2026), *Audio-DeepThinker* ([arXiv:2604.18187](https://arxiv.org/abs/2604.18187)); *Audio-Cogito* ([arXiv:2604.12527](https://arxiv.org/abs/2604.12527)); Yu et al. (2026), *AudioRubrics* ([arXiv:2608.02831](https://arxiv.org/abs/2608.02831)); Jeong et al. (2026), *Audio-R1* ([arXiv:2610.34609](https://arxiv.org/abs/2610.34609)); Yang et al. (2025), *SAKURA* ([arXiv:2505.13237](https://arxiv.org/abs/2505.13237)); Zhou et al. (2025), *Daily-Omni* ([arXiv:2505.17862](https://arxiv.org/abs/2505.17862)); Ye et al. (2026), *VoiceGiraffe* ([arXiv:2605.27976](https://arxiv.org/abs/2605.27976)); *Not All Audio Counts* ([arXiv:2612.13543](https://arxiv.org/abs/2612.13543)).
4. **Mechanistic Interpretability, AudioSAE & Steering**: Pasad et al. (2021), *Layer-wise Analysis of SSL Speech* ([arXiv:2107.04734](https://arxiv.org/abs/2107.04734)); Ma et al. (2025), *LoRA-Whisper SER Interpretability* ([arXiv:2509.08454](https://arxiv.org/abs/2509.08454)); Mariotte et al. (2025), *Audio Foundation Model SAEs* ([arXiv:2509.24793](https://arxiv.org/abs/2509.24793)); Lin et al. (2025), *SARSteer* ([arXiv:2510.17633](https://arxiv.org/abs/2510.17633)); Krojer et al. (2026), *LatentLens* ([arXiv:2602.00462](https://arxiv.org/abs/2602.00462)); Sun et al. (2026), *From Attention to Semantics* ([arXiv:2611.25789](https://arxiv.org/abs/2611.25789)); Maghsoudi et al. (2026), *Causal Subspaces in Brain-to-Speech* ([arXiv:2602.01247](https://arxiv.org/abs/2602.01247), [arXiv:2609.31992](https://arxiv.org/abs/2609.31992)); Aparin et al. (2026), *AudioSAE & Whisper Steering* ([arXiv:2602.05027](https://arxiv.org/abs/2602.05027), [arXiv:2606.07473](https://arxiv.org/abs/2606.07473)); Pluth et al. (2026), *Whisper SAEs* ([arXiv:2605.12225](https://arxiv.org/abs/2605.12225)); Lin & Lee (2026), *Steering Where to Listen* ([arXiv:2606.11400](https://arxiv.org/abs/2606.11400)).
