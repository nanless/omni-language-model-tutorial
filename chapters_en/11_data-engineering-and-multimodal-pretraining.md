# Chapter 11: Audio Data Engineering, Dataset Curation, and Multimodal Pretraining

🌐 [简体中文](../chapters/11_data-engineering-and-multimodal-pretraining.md) ｜ **English**

The first ten chapters unpacked acoustic front-ends, discrete neural codecs, multistream omni backbones, and real-time interaction objectives for single-stream listening, speech generation, and full-duplex voice agents. In industrial deployments, however, the decisive gap in both model capability ceilings and commercial legality rarely comes from local attention tweaks. Instead, it comes from **data engineering, corpus compliance governance, and multimodal pretraining scheduling**.

> **Beginner End-to-End Anchor: Five Ingestion Gates for One 30-Second Podcast Track**
>
> Suppose you are training a commercial Chinese-English speech foundation model and download a 30-second web podcast clip. Its opening 5 seconds carry background music, two hosts talk over each other in the middle, the ending leaves 3 seconds of silence, and the repository advertises `MIT` code while the audio is licensed under `CC-BY-NC-4.0`. Feeding this track straight into GPUs hits five reefs in sequence.
>
> 1. **Compute scaling tax (§11.1)**: Unrolled through a `50 Hz` 8-codebook codec, it emits `400` tokens per second—114 times the length of equivalent text.
> 2. **License taint (§11.2)**: Mixing even one hour of non-commercial audio taints the commercial boundary of the resulting weights.
> 3. **Curation and packing waste (§11.3)**: Without vocal separation, diarization, quality filtering, and unpadded packing, over half of GPU compute spins on `<PAD>` tokens and noise.
> 4. **Duplicates and collapse (§11.4)**: Cross-platform reposts, shared speakers spanning train and test splits, or eight generations of low-temperature TTS self-iteration flatten prosody into monotone cadence.
> 5. **Cross-modal forgetting (§11.5)**: Joint training with high-frame-rate video without balancing gradients, temperature mixing, and text replay rapidly erodes original math and coding capability.

> **Prerequisites and Dual-Track Reading Guide**: This chapter sits at **Gate 2b** and assumes familiarity with Chapter 0 log-likelihood, KL divergence, and cross-entropy, along with Chapters 2–3 acoustic front-ends and neural codecs, Chapter 6 multistream backbones, and Chapters 9–10 real-time interaction goals. It is this book's sole primary treatment of **speech scaling laws, open corpora and four-layer license governance, wild-audio curation and packing, acoustic deduplication and decontamination, audiovisual synchronization, and temperature-scaled multi-domain mixing**. Following the linear core from [Chapters 9–10](09_full-duplex-dialogue.md), it establishes the pretraining base for multimodal SFT and preference optimization in [Chapter 12](12_multimodal-sft-and-preference.md).
>
> The full 88-corpus ledger lives in the [Ecosystem Dashboard](../site_en/ecosystem.html) and Layer-2 Handbook [HB-06](../codes/chapters/ch00/research_en/06_benchmarks_errata_and_licenses.md), while curation and LoRA scripts live in [HB-03](../codes/chapters/ch00/research_en/03_training_sft_and_rl_recipes.md) and [HB-07 Workshop 2](../codes/chapters/ch00/research_en/07_capstone_voice_agent_and_omni_sft.md). Pair this chapter with [Lab 1](../assets/readme/lab/lab01_mel_rvq_codec.html?lang=en) and [Lab 2](../assets/readme/lab/lab02_delay_pattern_tmrope.html?lang=en) to experience bitrate and context inflation firsthand. This chapter includes **8 zero-GPU exercises** (`E11-01`–`E11-08`; [`chapter09_experiments.py`](../codes/chapters/ch09/chapter09_experiments.py) also ships 4 CLI extensions `E11-09`–`E11-12`) and **4 deterministic comparison audio clips** ([`MANIFEST.json`](../codes/chapters/ch09/audio/MANIFEST.json)).

| Reading Track | Recommended Coverage | Companion Labs, Audio, and Handbooks |
|---|---|---|
| **Core Engineering Track (Track A/B)** | §11.1 Scaling laws → §11.2 Pillar corpora & 4-layer licensing → §11.3 Curation & packing → §11.4 Dedup & synthetic defenses → §11.5 Four-modality pretraining & temperature mixing | Core exercises, 4 audio clips, Sim-09 simulator, and `HB-07` Workshop 2 |
| **Data Infrastructure Deep Dive (Track C)** | Full chapter including all collapsed derivations, shard IOPS & `cu_seqlens` packing, acoustic LSH/AV sync math, and all 8+4 labs | Pair with `HB-03 §4` (`Emilia-Pipe`/`Lhotse` CLI) and `HB-06 §1A` |

### Chapter Highlights Quick Index

| Chapter Highlight | Equations | Figures / Simulators | Exercises |
|---|---|---|---|
| Speech scaling laws, semantic bit efficiency, and SALAD distillation ([§11.1](#sec-11-1)) | Eqs. (11-1)–(11-2) | Fig. 155 | [`E11-01`](#e11-01) |
| Pillar corpora, four-layer commercial license gate, and wild curation/packing ([§11.2–§11.3](#sec-11-2)) | Eqs. (11-3)–(11-4) | Fig. 11-SVG, Fig. 54, Fig. 148 | [`E11-02`](#e11-02), [`E11-04`](#e11-04), [`E11-08`](#e11-08) |
| Acoustic MinHash+LSH dedup, AV sync, and recursive synthetic collapse defenses ([§11.4](#sec-11-4)) | Eqs. (11-5)–(11-7) | Fig. 156 | [`E11-03`](#e11-03)–[`E11-06`](#e11-06) |
| Four-modality loss balancing, ARIA interleaving, and temperature mixing / text replay ([§11.5](#sec-11-5)) | Eqs. (11-8)–(11-12) | Fig. 122, Fig. 55, Sim-09 | [`E11-07`](#e11-07), [`E11-08`](#e11-08) |

---

<a name="sec-11-1"></a>

## 11.1 Speech and Omni-Modal Pretraining Scaling Laws and Data Bottlenecks

In pure-text foundation models, scaling parameter counts and token budgets translates smoothly into emergent reasoning along predictable power laws. Once we bypass text and pretrain a **textless speech language model** from scratch over discrete acoustic tokens, however, compute efficiency suffers a steep cliff.

<a name="sec-11-1-1"></a>

### 11.1.1 How Much More Compute Do Textless Speech Models Need?

Start with an everyday length comparison: 10 seconds of spoken English correspond to roughly 35 text subwords. Passing that same 10-second recording through a `50 Hz` 8-layer residual vector quantization codec inflates it to `50 × 8 × 10 = 4,000` acoustic tokens—**114 times** longer than text. Extrapolations by Cuervo and Marxer (`arXiv:2404.00685`) on BLiMP syntax discrimination and Topic/Story Cloze semantics indicate that matching text-model linguistic performance can require up to roughly 1,000 times more training compute for textless speech models, depending on task, subword tokenization, and target score.

The underlying physical reason is direct: text records almost purely lexical content, whereas acoustic codes simultaneously encode speaker timbre, room reverberation, pauses, and pitch. We first compute the share of acoustic bits carrying linguistic semantics $\eta_{\mathrm{sem}}$, then convert raw acoustic token volume $D_{\mathrm{raw}}$ into effective semantic volume $D_{\mathrm{sem}}$:

$$
\eta_{\mathrm{sem}} = \frac{H_{\mathrm{text}}}{f_r \cdot Q_{\mathrm{eff}} \cdot \log_2 V}, \qquad
D_{\mathrm{sem}} = D_{\mathrm{raw}} \cdot \eta_{\mathrm{sem}}
$$

Here $\eta_{\mathrm{sem}}$ denotes the fraction of acoustic bits carrying text semantics and $D_{\mathrm{sem}}$ denotes the diluted semantic reading volume. Coupling both steps into the Chinchilla law gives the diluted speech scaling law:

$$
L_{\mathrm{speech}}(N, D_{\mathrm{raw}}) = E + A N^{-\alpha} + B \bigl(D_{\mathrm{raw}}\,\eta_{\mathrm{sem}}\bigr)^{-\beta}, \qquad
\eta_{\mathrm{sem}} = \frac{H_{\mathrm{text}}}{f_r \cdot Q_{\mathrm{eff}} \cdot \log_2 V}
\tag{11-1}
$$

Reading the three right-hand terms makes the bottleneck concrete: $E$ is the irreducible entropy floor of natural language, $A N^{-\alpha}$ is the model-capacity bottleneck from having too few parameters, and $B(D_{\mathrm{raw}}\eta_{\mathrm{sem}})^{-\beta}$ is the effective-data bottleneck—because only fraction $\eta_{\mathrm{sem}}$ of acoustic bits carry lexical meaning, processing $D_{\mathrm{raw}}$ raw speech tokens delivers only $D_{\mathrm{raw}}\eta_{\mathrm{sem}}$ tokens of semantic substance.

| Symbol | Role | Plain-English Meaning | Dimensions, Units, and Range |
|---|---|---|---|
| $L_{\mathrm{speech}}(N, D_{\mathrm{raw}})$ | Target | Converged cross-entropy loss at given parameter and raw speech token scale | Dimensionless scalar (nats), bounded below by $E$ |
| $E,\ A,\ B,\ \alpha,\ \beta$ | Structure | Irreducible floor, parameter/data scaling coefficients, and exponents | Positive reals; Chinchilla reference $E=1.69, A=406.4, B=410.7, \alpha=0.34, \beta=0.28$ |
| $N,\ D_{\mathrm{raw}},\ D_{\mathrm{sem}}$ | Input | Model parameter count, raw acoustic token budget, and effective semantic volume | Positive scalars; $C \approx 6 N D_{\mathrm{raw}}\ \mathrm{FLOPs}$ and $D_{\mathrm{sem}} = D_{\mathrm{raw}}\eta_{\mathrm{sem}}$ |
| $\eta_{\mathrm{sem}}$ | Output | Share of acoustic stream bits carrying linguistic text semantics | Scalar $\in (0, 1]$; dilution multiplier $\kappa = 1/\eta_{\mathrm{sem}}$ |
| $H_{\mathrm{text}}$ | Physical quantity | Linguistic text entropy rate per unit time of speech | Positive scalar in $\mathrm{bit/s}$; English reference `30.0 bit/s` |
| $f_r,\ Q_{\mathrm{eff}},\ V$ | Structure | Codec frame rate, effective AR codebook streams, and per-layer vocab size | $f_r$ in $\mathrm{Hz}$; $Q_{\mathrm{eff}} \ge 1$; $V \ge 2$ carrying $\log_2 V\ \mathrm{bit/token}$ |

> **30-Second Plug-In Check**: Take 1,000 hours ($3.6 \times 10^6\ \mathrm{s}$) of English speech at `3.5 tok/s` (`12.60M` text subwords) and $H_{\mathrm{text}} = 30.0\ \mathrm{bit/s}$. (1) **12.5 Hz 8-codebook Mimi** ($V = 2048 \implies 11\ \mathrm{bit/token}$): `100 tok/s`, bitrate `1,100.0 bit/s`, giving $\eta_{\mathrm{sem}} = 30/1100 = \mathbf{2.73\%}$ and $\kappa = \mathbf{36.67\times}$. (2) **50 Hz 8-codebook RVQ** ($V = 1024 \implies 10\ \mathrm{bit/token}$): bitrate `4,000.0 bit/s`, $\eta_{\mathrm{sem}} = \mathbf{0.75\%}$, $\kappa = \mathbf{133.33\times}$; 75 Hz 8-codebook EnCodec drops further to `0.50%`. (3) Compressing to a **12.5 Hz 1-codebook semantic stream** ($V = 2048$): bitrate `137.5 bit/s`, $\eta_{\mathrm{sem}} = \mathbf{21.82\%}$, $\kappa = \mathbf{4.58\times}$—a **`29.09×`** drop vs. 50 Hz 8-codebook RVQ.

| Speech Representation (`1,000 h` Baseline) | Bitrate $f_r Q_{\mathrm{eff}} \log_2 V$ | `1,000 h` Token Total | Semantic Bit Efficiency $\eta_{\mathrm{sem}}$ | Equal-Loss Budget Multiplier $1/\eta_{\mathrm{sem}}$ |
|---|---:|---:|---:|---:|
| **Pure Text Transcript** (`3.5 tok/s`) | `30.0 bit/s` | `12.60M` tokens | `100.00%` | `1.00×` |
| **12.5 Hz 1-Codebook Semantic** ($V=2048$) | `137.5 bit/s` | `45.00M` tokens | **`21.82%`** | **`4.58×`** |
| **12.5 Hz 8-Codebook Mimi** ($V=2048$) | `1,100.0 bit/s` | `360.00M` tokens | **`2.73%`** | **`36.67×`** |
| **50.0 Hz 8-Codebook RVQ** ($V=1024$) | `4,000.0 bit/s` | `1,440.00M` tokens | **`0.75%`** | **`133.33×`** |

At fixed compute $C = 10^{21}\ \mathrm{FLOPs}$ (`E11-01`), severe dilution forces the optimizer to pour budget into long acoustic sequences, shrinking optimal model size **`9.113×`** while stalling converged loss:

| Fixed-Compute Comparison ($C = 10^{21}\ \mathrm{FLOPs}$) | Optimal Params $N^*$ | Raw Budget $D_{\mathrm{raw}}^*$ | Effective Semantic $D_{\mathrm{sem}}^*$ | Optimal Loss $L^*$ |
|---|---:|---:|---:|---:|
| **Pure Text Baseline** ($\kappa = 1.00\times$) | **`1.824 B`** | `91.363 B` | `91.363 B` | **`2.3289`** |
| **50 Hz 8-Codebook Speech** ($\kappa = 133.33\times$) | **`0.200 B`** (`9.11×` smaller) | `832.57 B` | **`6.244 B`** | **`3.0443`** |

<details data-pdf-mode="open-compact">
<summary>Expand Derivation: KKT Optimal Allocation Under Dilution and Degenerate-Limit Check (Eq. 11-1)</summary>

Under this chapter's modeling assumption, let $\kappa = 1/\eta_{\mathrm{sem}}$ be the dilution multiplier and define effective semantic token volume $D_{\mathrm{sem}} = D_{\mathrm{raw}} / \kappa$ (note that bitrate alone does not dictate equal-loss compute; $D_{\mathrm{sem}}$ establishes a fixed-compute comparison model). Substituting into Eq. `(11-1)` yields an effective data coefficient $B_{\mathrm{eff}} = B\kappa^\beta$. Under fixed compute $C = 6 N D_{\mathrm{raw}}$, substituting $D_{\mathrm{raw}} = C/(6N)$ and setting $\mathrm{d}L/\mathrm{d}N = 0$ produces the KKT balance $\alpha A (N^*)^{-\alpha} = \beta B_{\mathrm{eff}} (D_{\mathrm{raw}}^*)^{-\beta}$. Combining with $N^* D_{\mathrm{raw}}^* = C/6$ gives:

- $N^* \propto \kappa^{-\beta / (\alpha + \beta)}$ and $D_{\mathrm{raw}}^* \propto \kappa^{+\beta / (\alpha + \beta)}$. With $\alpha = 0.34, \beta = 0.28$ ($\beta/(\alpha+\beta) = 28/62 \approx 0.4516$), dilution $\kappa = 133.33$ yields $133.33^{-0.4516} = 0.1097$, shrinking parameters **`9.113×`** while inflating $D_{\mathrm{raw}}^*/N^*$ by **`83.0×`** (`50.08` to `4,159.1`).
- **Degenerate limits**: $\kappa = 1$ recovers the pure-text Chinchilla law exactly; as $\kappa \to \infty$, $N^* \to 0$.

</details>

> **Failure Boundary**: When a model uses parallel codebook prediction—such as Mimi's lightweight Depth Transformer sub-network—the main backbone no longer pays $6 N D_{\mathrm{raw}}$ across flattened acoustic codebooks, so the linear dilution factor of Eq. `(11-1)` no longer applies directly.

<a name="sec-11-1-2"></a>

### 11.1.2 Text-Backbone Initialization, Word-Level Interleaving, and Sample-Efficient Alignment

The standard route around textless cold-start scaling taxes is **pretrained text-backbone initialization**, paired with low-frame-rate semantic compression and speech-text interleaving. Three foundational studies established warm-starting and word-level interleaving: **TWIST** (`arXiv:2305.13009`) showed that text warm-starting consistently beats cold-start speech models at matched compute; **AudioPaLM** (`arXiv:2306.12925`) merged text and discrete audio in one autoregressive backbone to transfer multilingual translation priors; and **Spirit LM** (`arXiv:2402.05755`) interleaved aligned text and speech spans at word boundaries (e.g., `[TXT: The] [AUD: u_41, u_19] [TXT: weather] [AUD: u_12]`) so reading and listening share one reasoning circuit.

Subsequent data-centric and distillation work shrank speech data needs even further. **SpeLangy** (`arXiv:2510.20860`) reached a `51.8%` average across three spoken QA benchmarks with a 3.8B model versus `41.6%` for 10.5B Kimi-Audio (a `10.2` percentage-point gap). **SALAD** (`arXiv:2510.13632`) combined active sample selection with cross-modal teacher distillation to match comparator understanding using less than one-tenth the public speech volume.

Why is cross-modal forward KL distillation so much more data-efficient than standard one-hot cross-entropy? On `"The capital of France is ___"`, a one-hot target delivers only one hard bit `[1, 0, 0, 0]`, whereas a frozen text teacher running on the transcript outputs a soft probability vector such as `[0.92, 0.04, 0.02, 0.02]` encoding similarity structure across alternatives. Forward KL acts like grading by the teacher's priorities: it weights each token's log-ratio gap $\ln(p_{\mathrm{LLM}}(v)/p_\theta(v))$ by teacher probability $p_{\mathrm{LLM}}(v)$, heavily penalizing the audio student whenever it under-predicts a word the text teacher values. The SALAD cross-modal alignment objective writes this as:

$$
\mathcal{L}_{\mathrm{SALAD}}(\theta)
= \mathbb{E}_{(x_a, x_t, y) \sim \mathcal{B}_{\mathrm{active}}}\!\left[
D_{\mathrm{KL}}\!\left(p_{\mathrm{LLM}}(\cdot \mid x_t)\,\Big\|\,p_\theta(\cdot \mid x_a)\right)
+ \lambda_{\mathrm{ce}}\,\mathcal{L}_{\mathrm{CE}}(\theta; x_a, y)
\right]
\tag{11-2}
$$

| Symbol | Role | Plain-English Meaning | Dimensions, Units, and Range |
|---|---|---|---|
| $\mathcal{L}_{\mathrm{SALAD}}(\theta)$ | Target | Joint cross-modal distillation and supervised loss for the audio student | Scalar (nats); lower indicates tighter alignment with the text teacher |
| $\mathcal{B}_{\mathrm{active}}$ | Input | High-information audio-text batch selected by text-teacher uncertainty | Set of triples $(x_a, x_t, y)$ with batch size $B$ |
| $x_a,\ x_t,\ y$ | Input | Audio input, matching text transcript, and next-token label | Audio stream $x_a$; text stream $x_t$; label $y \in \{1,\dots,V\}$ |
| $p_{\mathrm{LLM}}(\cdot \mid x_t)$ | Anchor | Soft probability distribution from the frozen text backbone on $x_t$ | Probability vector of length $V$ (non-negative, summing to 1; frozen) |
| $p_\theta(\cdot \mid x_a)$ | Prediction | Audio-conditioned student output distribution parameterized by $\theta$ | Probability vector of length $V$ (non-negative, summing to 1; trainable) |
| $\lambda_{\mathrm{ce}},\ \mathcal{L}_{\mathrm{CE}}$ | Control / term | Supervised cross-entropy weight and standard cross-entropy loss | $\lambda_{\mathrm{ce}} \ge 0$ (typically `0.25`); $\mathcal{L}_{\mathrm{CE}} = -\ln p_\theta(y \mid x_a)$ |

> **30-Second Plug-In Check**: The 4-word toy `[Paris, Lyon, located, other]` unpacks row by row below. Supervised cross-entropy watches only `Paris`, yielding $-\ln 0.60 \approx \mathbf{0.511}$ and gradient `[-0.40, +0.25, +0.10, +0.05]`, pushing `Lyon` all the way toward zero. Forward KL sums to **`0.2694`** (`~0.269`) with logit gradient $p_\theta - p_{\mathrm{LLM}}$, halting pressure on `Lyon` once it returns to `0.04`. On `E11-01`'s deterministic 6-vocab micro-batch ($B = 4, \lambda_{\mathrm{ce}} = 0.25$), teacher entropy is **`2.1541 bit`**, forward KL **`0.17932`**, supervised CE **`1.17729`**, combined loss **`0.47364`**, and finite-difference gradient error **`1.556e-12`**.

| Candidate Token $v$ | Teacher $p_{\mathrm{LLM}}(v)$ | Student $p_\theta(v)$ | Per-Token KL $p_{\mathrm{LLM}}\ln(p_{\mathrm{LLM}}/p_\theta)$ | Forward-KL Gradient $p_\theta - p_{\mathrm{LLM}}$ |
|---|---:|---:|---:|---:|
| **`Paris` (Target)** | `0.92` | `0.60` | `+0.3932` | **`-0.32`** (strong pull up) |
| `Lyon` | `0.04` | `0.25` | `-0.0733` | `+0.21` (stops at `0.04`) |
| `located` | `0.02` | `0.10` | `-0.0322` | `+0.08` (mild push down) |
| `other` | `0.02` | `0.05` | `-0.0183` | `+0.03` (slight push down) |

<details data-pdf-mode="open-compact">
<summary>Expand Derivation: Forward-KL Logit Gradient and Why Not Reverse KL (Eq. 11-2)</summary>

Expand forward KL as $D_{\mathrm{KL}}(p_{\mathrm{LLM}} \| p_\theta) = \sum_v p_{\mathrm{LLM}}(v)\ln p_{\mathrm{LLM}}(v) - \sum_v p_{\mathrm{LLM}}(v)\ln p_\theta(v)$. Because the first term does not depend on student logits $\mathbf{z}_s$, differentiating w.r.t. $\mathbf{z}_s$ yields $\nabla_{\mathbf{z}_s} D_{\mathrm{KL}} = \mathbf{p}_\theta - \mathbf{p}_{\mathrm{LLM}}$—structurally identical to cross-entropy gradient $\mathbf{p}_\theta - \mathbf{e}_y$, with sparse one-hot $\mathbf{e}_y$ replaced by dense teacher distribution $\mathbf{p}_{\mathrm{LLM}}$.

Averaging over batch size $B$ gives $(\mathbf{p}_\theta - \mathbf{p}_{\mathrm{LLM}})/B + \lambda_{\mathrm{ce}}(\mathbf{p}_\theta - \mathbf{e}_y)/B$. Engineering pipelines prefer forward KL over reverse KL $D_{\mathrm{KL}}(p_\theta \| p_{\mathrm{LLM}})$ because forward KL is mode-covering across all high-probability teacher continuations, whereas reverse KL is mode-seeking and drops valid alternatives.

</details>

> **Failure Boundary**: If $\lambda_{\mathrm{ce}} = 0$ and transcript $x_t$ strips sarcasm, lexical stress, or background acoustic cues, pure forward KL forces the student to imitate an audio-blind text teacher and erases paralinguistic discrimination.

![Figure 155: Speech vs. text pretraining compute-dilution scaling tax (kappa=1× to 133.33×), optimal parameter shrinkage under fixed budget, and text-initialized interleaving gains](../figures_en/fig155_ch09_scaling_laws_bit_penalty.png)

Read Figure 155 from left to right. In panel `(a)`, increasing representation dilution $\kappa$ from pure text (`1.00×`) to 50 Hz 8-codebook RVQ (`133.33×`) at $C = 10^{21}\ \mathrm{FLOPs}$ shrinks optimal parameter count $N^*$ to **`0.11×`** of text ($1.824\ \mathrm{B} \to 0.200\ \mathrm{B}$) and leaves loss elevated at `3.0443`. Panel `(b)` shows how combining low-frame-rate semantic codebooks, text-backbone warm-starting, and interleaved distillation brings effective semantic learning efficiency back near text-scale budgets without paying a hundredfold compute penalty.

---

<a name="sec-11-2"></a>

## 11.2 Flagship Open Corpora Pillars and Four-Layer Data License Governance

The first gate governing both omni capability ceilings and commercial viability is selecting clean corpora by engineering role while enforcing four-layer license boundaries. The complete 88-corpus ledger and interactive filters live in the **[Ecosystem Dashboard](../site_en/ecosystem.html)** and Layer-2 Handbook **[HB-06 (Datasets and Licensing Atlas)](../codes/chapters/ch00/research_en/06_benchmarks_errata_and_licenses.md)**; the sections below distill five core pillars and high-frequency compliance hazards.

<a name="sec-11-2-1"></a>

### 11.2.1 Five Pillar Corpus Stacks and 2026-12 Frontier Alignment

As of `2026-12-25`, open speech and omni training stacks have grown well beyond read-speech ASR into million-hour full-band self-supervised audio, long-context podcast dialogues, long-audio reasoning, and explicit conversational chain-of-thought synthesis. The table below distills five representative pillars; full metadata and version lineage reside in the [Ecosystem Dashboard](../site_en/ecosystem.html) and [HB-06 §1A](../codes/chapters/ch00/research_en/06_benchmarks_errata_and_licenses.md).

| Engineering Pillar Role | Representative Corpora and Verified Sources | Scale and Acoustic Profile | License Boundary and Operational Notes |
|---|---|---|---|
| **Multilingual Full-Band & Crowdsourced Base** | **YODAS v3** (`2609.29448`), **Granary** (`2505.13404`), **Common Voice v28.0** (`1912.06670`, `2026-12-14`) | YODAS v3 >1.1M h (`48 kHz` stereo); Granary ~`643k` h ASR + ~`351k` h AST into EN (`25` EU langs; multi-task hours are non-additive); **Common Voice v28.0 covers `296` langs, `42,540` h (>32M clips)** | YODAS `CC-BY-3.0`, Granary **`YODAS-Granary CC-BY-3.0 / MOSEL CC-BY-4.0`** (verify raw audio separately), Common Voice **`CC0-1.0`**; continuously check takedown lists |
| **Long-Context Read & Commercial Conversational** | **LibriHeavy** (`2309.08105`), **Emilia-YODAS** (`2501.15907`), **The People's Speech** (`2111.09344`) | LibriHeavy `50k` h w/ casing, punctuation & prior context; Emilia-YODAS `114k+` h curated speech (`24 kHz`); People's Speech `30k+` h | LibriHeavy and `Emilia-YODAS/` are **`CC-BY-4.0`**; strip `CC-BY-SA-4.0` subsets from People's Speech |
| **Full-Duplex, Long Podcasts & Paralinguistics** | **Emilia2** (`2611.13614`), **DuplexChat** (`2607.04941`), **NonSpeech7k** (DOI `10.1049/sil2.12233`), **SynParaSpeech** (`2509.14946`) | Emilia2 `229k` h (`44.1 kHz`, `4.77M` control instructions & `933k` nonverbals); DuplexChat `415k` h dual-track manifests; NonSpeech7k `7,014` real human clips; SynParaSpeech `118.75` h ZH timestamped paralinguistics | Emilia2 data `CC-BY-NC-4.0`; DuplexChat manifest `MIT` without audio redistribution; keep NonSpeech7k (**`CC-BY-NC-SA-4.0`**, non-commercial) separate from synthetic corpora |
| **Environmental Sound, Long Audio & Reasoning** | **AudioSetCaps** (`2411.18953`), **AudioSkills-XL** & **LongAudio-XL** (Audio Flamingo 3, `2507.08128`) | AudioSetCaps `1.9M` single-set / `6.0M` full captions; AudioSkills-XL ~`10M` acoustic QA; **LongAudio-XL** spans `30 s–10 min` long audio (~`1M` QA) | AudioSet YouTube link rot exceeds `15%–25%`; AF3 series uses **NVIDIA OneWay Non-Commercial** (text QA only; fetch audio separately) |
| **Conversational CoT & Omni Instructions** | **COT-TTS** (`2609.22697`), **Audio-CoT** (`2501.07246`), **OmniInstruct** (`2409.15272`), **AR-Omni-Instruct** (`2601.17761`), **UltraVoice** (`2510.22588`) | **COT-TTS** ~**`9M` conversational CoT synthetic samples** (incl. `1M` curated subset from ~`100k` h bilingual dialogues); OmniInstruct tri-modal; AR-Omni-Instruct single-stream any-to-any; UltraVoice `830+` h | UltraVoice `MIT` and VoiceAssistant-400K `Apache-2.0` are commercially usable; Audio-CoT warns long text thinking dilutes audio attention (inverse scaling in Ch. 7) |

Four operational traps require explicit ingestion guards:

- **Mixed-repo non-commercial shards**: `Emilia-YODAS` shares one Hugging Face repository with original non-commercial `Emilia` (`2407.05361`, `101.7k` h, `CC-BY-NC-4.0`). Commercial loaders must restrict pulls strictly to the `Emilia-YODAS/` subdirectory as in `HB-03 §4.1`.
- **Mixed-source captions and YouTube link rot**: `WavCaps` (`2303.17395`) embeds non-commercial BBC Sound Effects clips that must be stripped via per-item `source_license`. For `AudioSet` (ICASSP 2017) and `AudioSetCaps`, pin manifest SHA-256 digests and report exact downloaded clip counts.
- **Clinical ethics and specialized domain shift**: Clinical corpus **SAP** (`2507.22047`, `415` h, `524` speakers across `5` dysarthria etiologies) is governed by strict ethics data use agreements (DUA). Bioacoustic **BirdSet** (`2403.10380`, `6,800+` h, `CC-BY-NC-4.0`) and **Seamless Interaction** (`2506.22554`, `4,000+` h, Meta Research License) likewise require site-level or gated-protocol isolation.

<a name="sec-11-2-2"></a>

### 11.2.2 Four-Layer License Governance and Voice-Consent Provenance Gate

The most subtle compliance hazard in open speech engineering arises when a **code repository carries `Apache-2.0` or `MIT` while upstream audio splits or teacher weights carry non-commercial or copyleft restrictions**. Following the **Four-Layer License Audit Framework** in Chapter 1 §1.4.5 and `HB-06 §3`, every corpus shard must pass four compile-time CI gates before ingestion:

- **Layer 1 (Curation and training code license)**: Permissive tooling such as `Emilia-Pipe` (MIT) or `Lhotse` (Apache-2.0) never grants commercial rights over processed audio outputs.
- **Layer 2 (Teacher pseudo-labeler and preprocessing weights)**: Commercial pipelines should prefer `Streaming Sortformer v2` (`2507.18446`, `CC-BY-4.0`; `v2.1` uses the NVIDIA Open Model License) or `pyannote/speaker-diarization-3.1` (`MIT`; `community-1` is `CC-BY-4.0`), avoiding earlier non-commercial offline `Sortformer v1`.
- **Layer 3 (Upstream raw audio and annotation splits)**: Original `Emilia` (`CC-BY-NC-4.0`) propagates non-commercial taint to `F5-TTS` and `X-Codec 2.0` weights (`L05`); Meta `EARS` (`2406.06185`, `CC-BY-NC-4.0`) placed `Voxtral-4B-TTS-2603` under NC terms; `WavCaps` (BBC SFX) and `LibriMix` (WHAM!) both carry subset NC hazards (`L17`).
- **Layer 4 (Speaker informed consent and withdrawal provenance)**: Log recording origin, authorized scope, and a withdrawal index per split. A file license label alone does not prove speaker consent to voice cloning; repository review must separately audit third-party `embedded_deps`.

> **Ingestion Precheck Sample**: Under this conservative precheck rule, packaging verifies `code`, `teacher_weights`, `raw_audio_split`, and `consent_proof` under `license_layers`. Missing, unknown, or conflicting entries halt ingestion, rejecting `NC`, `ND`, `GPL-3.0`, `AGPL-3.0`, and `LDC-Academic` (see [HB-07 Workshop 2 §3.1](../codes/chapters/ch00/research_en/07_capstone_voice_agent_and_omni_sft.md)). Below is the sample manifest fixture (production pipelines must bind consent IDs to an independent authorization ledger):

```json
{"license_layers": {"code": "Apache-2.0", "teacher_weights": "Apache-2.0", "raw_audio_split": "CC-BY-4.0", "consent_proof": "demo-consent-001"}}
```

Consider six candidate audio sources totaling `127,922.3 h` assuming code and teacher weights are cleared. Applying the item-level rules below computes clean commercial duration (`E11-04` expands the LibriSpeech base from `360 h` to `960 h`, totaling `128,522.3 h`):

| Corpus Source | Raw Hours | L3/L4 License & Consent | Hard Gate Verdict | Clean Commercial Hours | Remediation Action |
|---|---:|---|---|---:|---|
| **LibriSpeech (`train-clean-360`)** | `360.0` | `CC-BY-4.0` · Pass | **`PASS`** | **`360.00`** | Retain training split; exclude `test-clean/other` |
| **Emilia (Original)** | `101,654.0` | `CC-BY-NC-4.0` · Fail | **`BLOCK`** | `0.00` | Ban full package; switch to isolated `Emilia-YODAS/` |
| **WenetSpeech** | `10,000.0` | `CC-BY-NC-4.0` · Fail | **`BLOCK`** | `0.00` | Ban commercially; swap to licensed commercial ZH set |
| **AudioSet** | `5,800.0` | `CC-BY-4.0` meta + YT ToS · Fail | **`BLOCK`** | `0.00` | Ban scraped audio; replace with `CC0/CC-BY` Freesound |
| **GigaSpeech** | `10,000.0` | `Academic-NonCommercial` · Fail | **`BLOCK`** | `0.00` | Ban commercially; replace with Granary / LibriHeavy / YODAS v3 |
| **FSD50K** | `108.3` | Mixed `CC0/CC-BY/CC-BY-NC` · Pass | **`CONDITIONAL`** | **`84.47`** | Strip ~`22%` `CC-BY-NC` clips via per-file metadata |

Naive mixing triggers logical-`AND` taint (`naive_mix_commercial_safe = False`). Filtering retains only `360 + 108.3 × 0.78 = 444.474 h` (`0.35%`) while blocking `127,477.826 h`; with the `960 h` LibriSpeech base in `E11-04`, retention is `1,044.474 h` (`0.8127%`). Recommended commercially clean starting bases—verifying every individual split before sharding—pair `LibriHeavy` / `LibriSpeech train-960` (`CC-BY-4.0`) for long-context English, isolated `Emilia-YODAS/` + `Common Voice v28.0` (`CC0-1.0`) + `Granary` (`YODAS-Granary CC-BY-3.0 / MOSEL CC-BY-4.0`, verify raw audio separately) for multilingual speech, and `UltraVoice` (`MIT`) + `VoiceAssistant-400K` (`Apache-2.0`) for style-controlled SFT.

---

<a name="sec-11-3"></a>

## 11.3 Industrial Wild-Audio Curation Funnel and Streaming Packing Infrastructure

> **Minimal Operational Metric Box (Full Protocols and Evaluation Boundaries in [Chapter 15 §15.2](15_evaluation-benchmarks-selection.md#sec-15-2))**
>
> - **Clipping Rate ($\downarrow$)**: Fraction of waveform samples hitting full-scale amplitude limits, indicating hardware overload truncation.
> - **Overlap Ratio ($\downarrow$)**: Fraction of clip duration with simultaneous multi-speaker speech; lower is better for single-speaker clean-speech curation.
> - **Signal-to-Noise Ratio (SNR, $\uparrow$)**: $10\log_{10}(P_{\mathrm{sig}}/P_{\mathrm{noise}})$ in `dB`; higher denotes cleaner speech within identical measurement windows.
> - **DNSMOS / UTMOS ($\uparrow$)**: Reference-free perceptual speech quality proxies (DNSMOS OVRL predicts overall quality); compare only within the same model and version, never as a substitute for human blind listening.
> - **Word Error Rate (WER, $\downarrow$)**: Substitutions plus deletions plus insertions divided by reference word count after unified text normalization; disagreement between two recognizers serves only as a filtering proxy, not ground-truth WER.

<a name="sec-11-3-1"></a>

### 11.3.1 Six-Stage Wild-Audio Curation Architecture

Web podcasts and video tracks mix background music, speaker crosstalk, ambient noise, broken containers, and transcription repetition loops. **Emilia-Pipe** (`arXiv:2407.05361`) and its long-form successor **Emilia2** (`arXiv:2611.13614`) established a six-stage cascaded curation funnel:

1. **Format and loudness standardization (`S1`)**: Decode into lossless waveforms (`24 kHz` mono in `Emilia-Pipe`, `44.1 kHz` float32 in `Emilia2`, `48 kHz` stereo in `YODAS v3`), normalize integrated loudness to `-23 LUFS`, and discard corrupted or heavily clipped files (clipping rate $\ge 0.10\%$).
2. **Vocal–music source separation (`S2`)**: Strip background music (BGM) using **BS-RoFormer** (`arXiv:2309.02612`) or UVR models, rescuing expressive conversational speech depressed by music at minimal duration loss.
3. **Speaker diarization and crosstalk removal (`S3`)**: Segment single-speaker turns with commercially clean **`Streaming Sortformer v2`** (`arXiv:2507.18446`) or **`pyannote.audio 3.1`** (`arXiv:1911.01255`), discarding heavy overlap (e.g., overlap ratio $> 0.20$).
4. **Fine-grained VAD slicing (`S4`)**: Cut along natural pauses into **3–30 s** training windows (expanding to 1–5 min for long-form podcasts), trimming leading/trailing dead air and brief cough fragments.
5. **Reference-free acoustic quality gate (`S5`)**: Combine **DNSMOS** (`2010.15258` / `2110.01763`), **UTMOS** (`2204.02152`), and SNR thresholds; standard pretraining elbows sit at $\mathrm{DNSMOS\ OVRL} \ge \tau_{\mathrm{dns}} = 3.0$ and $\mathrm{SNR} \ge 10\text{–}15\ \mathrm{dB}$.
6. **Multi-ASR cross-verification and hallucination filtering (`S6`)**: Align words with **WhisperX** (`2303.00747`) and cross-check high-value splits with a second recognizer (Whisper vs. CTC/TDT) to reject silence repetition loops and abnormal speaking-rate outliers.

Cascaded filtering obeys multiplicative attrition: even an `85%` pass rate at every stage drops overall yield to $0.85^6 \approx 37.7\%$. Given raw crawl duration $H_0$, final clean duration and residual noise contamination satisfy:

$$
H_{\mathrm{clean}} = H_0 \prod_{k=1}^{6} r_k, \qquad
\mathrm{Contam}_6 = 1 - \frac{1}{|\mathcal{S}_6|}\sum_{i \in \mathcal{S}_6} c_i
\tag{11-3}
$$

| Symbol | Role | Plain-English Meaning | Dimensions, Units, and Range |
|---|---|---|---|
| $H_{\mathrm{clean}},\ H_0$ | Target / input | Final curated clean duration and raw crawled duration | Positive scalars in $\mathrm{h}$ (or $\mathrm{s}$) |
| $r_k$ | Structure | Conditional duration pass ratio at stage $k$ ($H_k / H_{k-1}$) | Scalar $\in [0, 1]$, $k \in \{1,\dots,6\}$ |
| $\mathcal{S}_6$ | State | Set of clips surviving all six stages | Finite set with cardinality $\lvert \mathcal{S}_6 \rvert \ge 1$ |
| $c_i$ | Label | Binary indicator of whether clip $i$ is truly clean and usable | $c_i \in \{0, 1\}$ (`1` for truly clean) |
| $\mathrm{Contam}_6$ | Output | Residual noisy-clip contamination share in the surviving pool | Scalar $\in [0, 1]$, equal to $1 - \mathrm{Prec}_6$ |

> **30-Second Plug-In Check**: (1) **500k-hour engineering budget** (`E11-02`): With $H_0 = 500{,}000\ \mathrm{h}$ and stage pass ratios $(0.95, 0.97, 0.76, 0.75, 0.78, 0.88)$, cumulative survival is `0.360535`, yielding $H_{\mathrm{clean}} = \mathbf{180{,}267.52\ \mathrm{h}}$. (2) **10-clip trace (`180.0 s`, table below)**: Stage pass ratios are $r_1 = 165/180 = 0.9167$, $r_2 = 149/165 = 0.9030$, $r_3 = 127/149 = 0.8523$, $r_4 = 125/127 = 0.9843$, $r_5 = 85/125 = 0.6800$, and $r_6 = 65/85 = 0.7647$. Their product equals **`36.1111%`** (`65.0 s`, retaining `C02/C09/C10`, product identity error `3.469e-18`), with $\mathrm{Contam}_6 = \mathbf{0.0}$.
>
> **Perceptual dB Scale Quick Guide**: SNR measures speech-to-noise power ratio logarithmically—**`0 dB`** means equal speech and noise power (`1:1`), **`10 dB`** means speech carries **`10×`** the noise power (mildly noisy yet intelligible, matching the `S5` floor), **`20 dB`** reaches **`100×`** (quiet indoor conversation), and **`30 dB+`** exceeds **`1,000×`** (near-studio clarity).

> **Failure Boundary**: Production runs apply lightweight acoustic gating (`S5`) before compute-heavy ASR (`S6`) to save GPU hours. Reordering two gates preserves the exact final intersection only when each clip's stage predicates are fixed and independent, while intermediate yields and GPU budgets still shift substantially.

| Clip and Acoustic Archetype (Duration) | Clipping / BGM | Pre→Post `S2` SNR (dB) | Pre→Post `S2` DNSMOS | Overlap / WER | Final Funnel Fate ($\tau_{\mathrm{dns}}=3.0$) |
|---|---|---|---|---|---|
| `C01` Clipped broken MP3 (`15.0 s`) | `0.45%` / No | `18.0 → 18.0` | `3.40 → 3.40` | `0.04` / `8%` | **`S1` Drop** (clipping $\ge 0.10\%$) |
| `C02` **Podcast w/ BGM** (`20.0 s`) | `0.02%` / Yes | **`6.5 → 18.0`** | **`2.45 → 3.45`** | `0.05` / `9%` | **`S2` Rescued → Kept** |
| `C03` Loud concert chorus (`16.0 s`) | `0.05%` / Yes | `-4.0 → 1.2` | `1.50 → 1.95` | `0.10` / `62%` | **`S2` Drop** (post-sep `<2 dB`) |
| `C04` Dual-host crosstalk (`22.0 s`) | `0.01%` / No | `16.5 → 16.5` | `2.90 → 2.90` | **`0.42`** / `34%` | **`S3` Drop** (overlap `>20%`) |
| `C05` 2 s cough fragment (`2.0 s`) | `0.00%` / No | `19.0 → 19.0` | `3.30 → 3.30` | `0.02` / `12%` | **`S4` Drop** (shorter than `3 s`) |
| `C06` / `C07` Noisy & reverberant (`20.0 s` ea.) | `0.03%` / No | `10.5` / `11.5` | **`2.25` / `2.78`** | `0.05` / `20%` | **`S5` Drop** (DNSMOS `<3.0`) |
| `C08` Whisper repetition loop (`20.0 s`) | `0.01%` / No | `17.0 → 17.0` | `3.35 → 3.35` | `0.03` / **`55%`** | **`S6` Drop** (WER `>25%`) |
| `C09` **Expressive warm voice** (`21.0 s`) | `0.01%` / No | `18.5 → 18.5` | **`3.20 → 3.20`** | `0.03` / `6%` | **Kept** (dropped at $\tau_{\mathrm{dns}}=3.5$) |
| `C10` Studio clear lecture (`24.0 s`) | `0.00%` / No | `24.0 → 24.0` | `3.85 → 3.85` | `0.01` / `4%` | **Kept** (high-fidelity anchor) |

![Figure 11-SVG: Six-stage audio curation funnel and DNSMOS false-rejection inflection point](../figures_en/svg/svg_ch11_data_funnel.svg)

**Three Questions to Read Figure 11-SVG**:

1. **What multiplicative attrition do the strictly linear bars in panel `(a)` show?** Starting from `1,000,000 h (100.0%)` raw crawl, passing sequentially through VAD slicing (`×76%`), speaker clustering (`×75%`), DNSMOS denoising after BGM separation (`×65%`), dual-ASR alignment (`×77%`), and MinHash/LSH deduplication (`×80%`) leaves **`228,228 h (22.8%)`** (lower than the ~`36%` S1–S6 yield because step 6 folds in deduplication). Running `S2` vocal separation ahead of quality gating rescues music-backed clips like `C02` back into the clean pool.
2. **Why does panel `(b)` mark $\tau_{\mathrm{dns}} = 3.5$ as a false-rejection inflection?** Raising the cutoff from `3.0` to `3.5` trims red-dashed residual noise by just **`5.4 pp`** and barely touches studio read speech (`C10: 3.85`), yet collapses orange expressive/paralinguistic retention (laughter, coughs, emotion) to **`31%`**—a **`52 pp`** drop.
3. **What dual-track prescription follows directly?** Hold general pretraining in the `2.8–3.2` sweet spot (default $\tau_{\mathrm{dns}} = 3.0$), and relax the emotional, podcast, and full-duplex paralinguistic track to `2.6` guarded by ASR confidence and human spot-checks rather than flattening natural laughter, sighs, and breaths.

**Comparison Audio Group 1: Real Speech Under Noisy Clipped Interference vs. Clean Reference (lower volume before playback)**. The [generator script](../codes/chapters/ch09/examples/generate_ch09_audio.py) takes real Mandarin female speech (`zh_female_clean.wav`, `16 kHz` mono) as the clean reference, while the degraded track mixes real cafe babble (`env_cafe_babble_real.wav`), real piano (`music_harmonic_real.wav`), and 60 Hz hum before hard-clipping. Both tracks share export gain `1.463915` ([`MANIFEST.json`](../codes/chapters/ch09/audio/MANIFEST.json)); they illustrate target interference rather than running real separation.

| Audio Clip (`16 kHz` Mono, Shared Gain `1.463915`) | Duration | RMS / Peak (dBFS) | Timestamped Listening Cues and Acoustic Measurements |
|---|---:|---|---|
| [ch09_wild_noisy_bgm_clipped.wav](../codes/chapters/ch09/audio/ch09_wild_noisy_bgm_clipped.wav) | `3.20 s` | `-10.860` / `-1.421` | **`0.26–2.18 s`** Real female speech masked by cafe babble, piano bed, and 60 Hz hum (pre-clipping SNR **`-2.20 dB`**, **`0.92%`** samples clipped); **`2.18–3.20 s`** trailing `1.02 s` pure background |
| [ch09_emilia_cleaned_speech.wav](../codes/chapters/ch09/audio/ch09_emilia_cleaned_speech.wav) | `1.92 s` | `-17.391` / `-1.412` | **`0.00–1.92 s`** Trimmed clean real-speech reference (SNR **`44.48 dB`**); compare consonant onset crispness and vowel formant clarity |

<a name="sec-11-3-2"></a>

### 11.3.2 Yield–Purity Elbow Under Noisy Perceptual Proxies

Both DNSMOS and UTMOS are noisy proxy predictors of human perception. Let clip $i$ carry latent true quality $q_i$ with proxy observation $\hat{q}_i = q_i + \epsilon_i$, where $\epsilon_i \sim \mathcal{N}(0, \sigma_q^2)$ (typically $\sigma_q \approx 0.18$). Breaking the gate at threshold $\tau_{\mathrm{dns}}$ (subscripted explicitly to distinguish from global flow time $\tau \in [0, 1]$) into two steps makes false-rejection behavior immediate:

- **Step 1: Per-clip pass probability**. Clearing $\hat{q}_i \ge \tau_{\mathrm{dns}}$ means random jitter $\epsilon_i$ does not pull the score below cutoff. By symmetry of the standard normal bell curve (right tail past $-z$ equals left tail below $+z$), two lines flip the inequality into the CDF $\Phi(\cdot)$:

$$
\begin{aligned}
P(\hat{q}_i \ge \tau_{\mathrm{dns}} \mid q_i)
&= P(q_i + \epsilon_i \ge \tau_{\mathrm{dns}})
= P\!\left(\frac{\epsilon_i}{\sigma_q} \ge \frac{\tau_{\mathrm{dns}} - q_i}{\sigma_q}\right) \\
&= 1 - \Phi\!\left(\frac{\tau_{\mathrm{dns}} - q_i}{\sigma_q}\right)
= \Phi\!\left(\frac{q_i - \tau_{\mathrm{dns}}}{\sigma_q}\right)
\end{aligned}
$$

Here $\epsilon_i/\sigma_q$ is standard normal, so a wider quality margin $q_i - \tau_{\mathrm{dns}}$ drives pass probability smoothly toward `1`.

- **Step 2: Batch-level clean share (Bayesian posterior purity)**. Given pre-`S5` clean prior share $\pi_c$ and class-average pass rates $\mu_1(\tau_{\mathrm{dns}})$ (clean, $c=1$) and $\mu_0(\tau_{\mathrm{dns}})$ (noisy, $c=0$), posterior purity divides admitted clean clips by all admitted clips (clean plus leaked noise):

$$
\begin{aligned}
P(\hat{q}_i \ge \tau_{\mathrm{dns}} \mid q_i) &= \Phi\!\left(\frac{q_i - \tau_{\mathrm{dns}}}{\sigma_q}\right), \quad
\mu_y(\tau_{\mathrm{dns}}) \triangleq \mathbb{E}\!\left[\Phi\!\left((q - \tau_{\mathrm{dns}})/\sigma_q\right) \mid c = y\right],\ y \in \{0, 1\}, \\
\mathrm{Prec}(\tau_{\mathrm{dns}}) &= \frac{\pi_c\,\mu_1(\tau_{\mathrm{dns}})}{\pi_c\,\mu_1(\tau_{\mathrm{dns}}) + (1 - \pi_c)\,\mu_0(\tau_{\mathrm{dns}})}
\end{aligned}
\tag{11-4}
$$

| Symbol | Role | Plain-English Meaning | Dimensions, Units, and Range |
|---|---|---|---|
| $q_i,\ \hat{q}_i$ | Physical / input | True perceptual quality and proxy score observation of clip $i$ | Real scalars (MOS `1–5`), $\hat{q}_i = q_i + \epsilon_i$ |
| $\tau_{\mathrm{dns}}$ | Control | `S5` DNSMOS admission threshold | Real scalar (`1–5`), default pretraining elbow `3.0` |
| $\sigma_q$ | Physical | Standard deviation of zero-mean Gaussian proxy jitter | Positive scalar (MOS units), typically `0.18` |
| $\Phi(\cdot)$ | Structure | Standard normal cumulative distribution function | $\Phi(z) \in (0, 1)$, strictly increasing |
| $\pi_c,\ \mu_y(\tau_{\mathrm{dns}})$ | State | Pre-`S5` clean prior share and class-$y$ expected pass rate | Both $\in [0, 1]$; $y=1$ clean, $y=0$ noisy |
| $m_1, s_1;\ m_0, s_0$ | Population params | Mean and std of true quality for clean ($c=1$) and noisy ($c=0$) pools | MOS units; worked case $(3.55, 0.28)$ and $(2.45, 0.32)$ |
| $\mathrm{Prec}(\tau_{\mathrm{dns}})$ | Output | Posterior purity (precision) of the retained set | Scalar $\in [0, 1]$ |

> **30-Second Plug-In Check**: Two compact tables separate per-clip rejection from batch purity. For the single clip `C09`, take true quality $q_i = 3.20$ and proxy jitter $\sigma_q = 0.18$. For the batch population, take clean prior $\pi_c = 0.65$, clean-pool true quality mean/std $m_1 = 3.55, s_1 = 0.28$, and noisy-pool mean/std $m_0 = 2.45, s_0 = 0.32$, evaluated via $\Phi((m_y - \tau_{\mathrm{dns}})/\sqrt{s_y^2 + \sigma_q^2})$:

| Single Clip: Expressive `C09` ($q_i=3.20, \sigma_q=0.18$) | Standardized Margin $z$ | Pass Rate $\Phi(z)$ | False Rejection $1 - \Phi(z)$ | `E11-02` 10-Clip Recall |
|---|---:|---:|---:|---:|
| **Recommended Elbow $\tau_{\mathrm{dns}} = 3.0$** | `+1.111` | **`86.67%`** | **`13.33%`** | `100.00%` |
| **Over-Strict Gate $\tau_{\mathrm{dns}} = 3.5$** | `-1.667` | **`4.78%`** | **`95.22%`** | **`33.33%`** |

| Batch Bayesian Purity ($\pi_c=0.65$, Clean $3.55\pm 0.28$, Noisy $2.45\pm 0.32$) | Clean Recall $\mu_1$ | Noise Leak $\mu_0$ | Posterior Purity $\mathrm{Prec}$ | Trade-Off vs. `3.0` |
|---|---:|---:|---:|---|
| **Recommended Elbow $\tau_{\mathrm{dns}} = 3.0$** | **`95.08%`** | `6.71%` | **`96.34%`** | Balanced yield-purity elbow |
| **Over-Strict Gate $\tau_{\mathrm{dns}} = 3.5$** | **`55.97%`** | `0.21%` | `99.80%` | Drops `39.11 pp` recall for `+3.46 pp` purity |

<details data-pdf-mode="open-compact">
<summary>Expand Derivation: Closed-Form Gaussian Population Marginalization and Degenerate Limits (Eq. 11-4)</summary>

When class-conditional true qualities follow $q \mid (c=y) \sim \mathcal{N}(m_y, s_y^2)$ independently of proxy noise $\epsilon \sim \mathcal{N}(0, \sigma_q^2)$, observed scores obey $\hat{q} \mid (c=y) \sim \mathcal{N}(m_y, s_y^2 + \sigma_q^2)$. The expectation in Eq. `(11-4)` therefore simplifies analytically to $\mu_y(\tau_{\mathrm{dns}}) = \Phi\bigl((m_y - \tau_{\mathrm{dns}})/\sqrt{s_y^2 + \sigma_q^2}\bigr)$, showing how jitter $\sigma_q$ broadens variance and enlarges clean-noisy overlap. Degenerate limits: $\sigma_q \to 0^+$ recovers a noise-free hard gate, whereas $\sigma_q \to \infty$ forces $\mu_1 = \mu_0 = 0.5$ and $\mathrm{Prec}(\tau_{\mathrm{dns}}) \equiv \pi_c$, eliminating purification.

</details>

> **Failure Boundary**: If the perceptual proxy carries systematic negative bias $\mathbb{E}[\epsilon_i] < 0$ on whispered, deep-voiced, or heavily accented speech, aggregate purity conceals wholesale deletion of minority acoustic cohorts, requiring stratified audits of rejected clips.

![Figure 54: Six-stage Emilia-Pipe wild-audio curation survival, residual noise decay, and DNSMOS threshold sweep curves](../figures_en/fig54_ch11_emilia_data_funnel.png)

Figure 54 uses seed `2026` across `4,000` simulated clips (~`15.22 h`, shared with Chapter 12 `E12-04/05`). In the left panel, `S1` to `S2` reduces retention from `95.42%` to `92.47%` (`3,702` clips), drops contamination from `47.00%` to `45.11%`, and lifts mean SNR from `13.1 dB` to `16.3 dB`. In the right panel, raising the threshold from `2.5` to `3.0` trims retention gently from `39.76%` to `36.24%` while lifting purity from `93.89%` to `98.57%` (dual-axis curve crossing carries no optimality meaning). Above `3.5` purity reaches `100%`, yet `3.9` and `4.0` leave only `311` and `188` clips (`6.95%` and `4.15%` duration).

<a name="sec-11-3-3"></a>

### 11.3.3 Sequential Sharded Streaming I/O, Dynamic Bucketing, and Unpadded Packing

Curated million-hour corpora occupy tens to hundreds of tebibytes (TiB). Feeding millions of loose `.wav` files directly into a `DataLoader` immediately hits two systems walls: **POSIX random metadata IOPS exhaustion**, and **quadratic self-attention padding waste** when short and long utterances share a batch.

**(1) Sequential `.tar` sharding breaks the IOPS wall (`E11-08`)**: Take `100,000` clips averaging `256 KiB` (`25,000 MiB ≈ 24.41 GiB`), where POSIX elapsed time satisfies $t_{\mathrm{POSIX}} = \max(N_{\mathrm{clip}}\cdot\mathrm{IOPS}_{\mathrm{file}}/\mathrm{IOPS}_{\max},\, V_{\mathrm{tot}}/B_{\mathrm{seq}})$. Three random metadata ops per file under a `3,000 IOPS` cap consume `100 s`, pinning effective bandwidth at **`250.00 MiB/s`**.

Packing `1,000` clips and JSON metadata per sequential shard via **WebDataset / Lhotse Shar** (`arXiv:2110.12561`, `100` shards at `0.5 ms` open each) gives $t_{\mathrm{WDS}} = V_{\mathrm{tot}}/B_{\mathrm{seq}} + (N_{\mathrm{clip}}/S_{\mathrm{shard}})t_{\mathrm{open}} = 25{,}000/1{,}200 + 0.05 = \mathbf{20.8833\ \mathrm{s}}$. Metadata operations plunge **`3,000×`** and effective bandwidth climbs to **`1,197.13 MiB/s`** (a **`4.79×`** speedup). Tiny shards ($S_{\mathrm{shard}} < 10$) regress toward IOPS saturation, whereas multi-GiB shards weaken multi-GPU shuffle randomness.

| Storage Pipeline (`100,000` Clips, `25,000 MiB`) | Metadata Ops | Total Load Time | Effective Bandwidth | Speedup vs. POSIX |
|---|---:|---:|---:|---:|
| **Loose `.wav` Files (POSIX)** | `300,000` ops | `100.00 s` | `250.00 MiB/s` | `1.00×` (IOPS-bound) |
| **WebDataset / Shar (`100` Shards)** | **`100` ops** (`3,000×` cut) | **`20.88 s`** | **`1,197.13 MiB/s`** | **`4.79×`** (near seq cap) |

**(2) Dynamic bucketing and unpadded `varlen` sequence packing**: Take four clips `[4 s, 6 s, 5 s, 40 s]` (`12.5 Hz` token lengths `[50, 75, 63, 500]`, `688` valid tokens). Naive padding stretches all four to `500` (`2,000` total tokens), wasting **`65.60%`** on `<PAD>` and consuming $4 \times 500^2 = 1{,}000{,}000$ attention ops versus $50^2+75^2+63^2+500^2 = 262{,}094$ true intra-clip ops—a **`3.82×`** overhead.

Using **Lhotse `DynamicCutSampler`** (8 buckets) and **FlashAttention `varlen` unpadded packing** (with `cu_seqlens = [0, 500, 575, 638, 688]`, per-segment RoPE resets, and masking strictly on $\mathrm{doc}(u) = \mathrm{doc}(v) \land u \ge v$) delivers the gains tabulated below on `E11-08`'s `512` heavy-tailed clips (Chapter 12 `E12-07` measures `0.90%` waste analogously). Omitting `cu_seqlens` on `[A(4), B(3), C(3)]` under uniform logits lets `B0` attend to itself plus all 4 tokens of `A` (`5` slots total), leaking **`4 / 5 = 80.0%`** into `A`; `C0` sees itself plus `7` prior tokens from `A+B`, leaking **`7 / 8 = 87.5%`**.

| Batching / Packing Strategy (`E11-08`, `512` Heavy-Tailed Clips) | Padding Waste | Compute Speedup | Cross-Sample Leakage |
|---|---:|---:|---:|
| **Naive Fixed Padding** | `69.35%` | `1.00×` | `0.0` (isolated) |
| **Lhotse 8-Bucket Dynamic Sampling** | `17.13%` | `4.40×` | `0.0` |
| **FlashAttention `varlen` Packing (w/ `cu_seqlens`)** | **`2.15%`** (`-67.21 pp`) | **`6.57×`** | **`0.0`** (`80.0%–87.5%` if omitted) |

![Figure 148: Unpadded sequence packing and cu_seqlens block-diagonal causal attention mask preventing cross-sample leakage](../figures_en/fig148_concept_packing_block_diag_mask.png)

Read Figure 148 in three steps. Top-left `(a)` shows gray `<PAD>` tokens eating nearly seventy percent of compute in heavy-tailed batches. Bottom-left `(b)` concatenates three utterances tightly into one 1D sequence governed solely by `cu_seqlens = [0, 4, 7, 10]` with per-segment RoPE resets. Right panel `(c)` inspects the `10×10` block-diagonal causal mask—green lower triangles allow intra-segment history while red cross-segment blocks stay at $-\infty$, preventing stranger timbre leakage.

---

<a name="sec-11-4"></a>

## 11.4 Acoustic Deduplication, Benchmark Decontamination, Audiovisual Sync, and Synthetic Collapse Defenses

Audio pretraining faces four subtle data pathologies: cross-platform transcoded near-duplicates, shared speakers leaking across train and test splits, audiovisual desynchronization, and multi-generation synthetic prosody collapse. This section builds quantitative defenses for each.

<a name="sec-11-4-1"></a>

### 11.4.1 Large-Scale Acoustic MinHash LSH Deduplication and Speaker-Disjoint Decontamination

Reposted podcasts and short videos undergo MP3/Opus transcoding, slight tempo shifts, or edge trimming, breaking waveform MD5 hashes and exact text matching. Production pipelines run dual codec-invariant tracks: spectral peak fingerprints catch exact reposts, while `12.5–25 Hz` Layer-1 semantic tokens are shingled into overlapping $n$-grams (typically $n = 4$) and indexed via **MinHash Locality-Sensitive Hashing (LSH)**.

Build intuition on a 10-token toy stream (`E11-03`): original $A = (12, 45, 7, 99, 3, 18, 42, 7, 55, 11)$, transcoded drift $B = (\dots, 55, 88)$, and unrelated $C = (91, 4, 62, 18, 42, 7, 55, 33, 8, 19)$. Both $A$ and $B$ form 7 four-grams with 6 shared and union 8, so exact Jaccard similarity is $s(A, B) = 6/8 = 0.7500$ while $s(A, C) = 1/13 \approx 0.0769$.

**Why does one MinHash row collide with probability exactly $s$? (Shuffled-deck first-card view)** Imagine printing every possible 4-gram shingle onto a deck of cards, shuffling thoroughly, and flipping cards to record the earliest card appearing in $A$ and in $B$. Only cards inside $A \cup B$ compete for first place; under a uniform shuffle, the chance that the earliest card belongs to $A \cap B$—yielding matching signatures—is exactly $\lvert A \cap B \rvert / \lvert A \cup B \rvert = s$.

Partitioning $K = b \cdot r$ independent rows into $b$ bands of $r$ rows turns that linear slope into a steep S-curve via a four-step chain:

$$
p_{\mathrm{row}} = s \;\longrightarrow\;
p_{\mathrm{band}} = s^r \;\longrightarrow\;
p_{\mathrm{miss\_all}} = (1 - s^r)^b \;\longrightarrow\;
P_{\mathrm{hit}} = 1 - (1 - s^r)^b
$$

Here $p_{\mathrm{row}}$ is single-row collision, $p_{\mathrm{band}}$ requires all $r$ rows in a band to match (AND), $p_{\mathrm{miss\_all}}$ is all $b$ bands missing, and $P_{\mathrm{hit}}$ is at least one band hitting (OR). Setting $s^r = 1/b$ solves for threshold $s^* = (1/b)^{1/r}$, where $P_{\mathrm{hit}}(s^*) = 1 - (1 - 1/b)^b \to 1 - e^{-1} \approx \mathbf{63.2\%}$ as $b$ grows (`64.39%` at $b=16$, not `50%`). Writing both together ($\tau_{\mathrm{lsh}} \equiv s^*$):

$$
P_{\mathrm{hit}}(s; b, r) = 1 - \left(1 - s^r\right)^b, \qquad
s^* \approx \left(\frac{1}{b}\right)^{1/r}
\tag{11-5}
$$

| Symbol | Role | Plain-English Meaning | Dimensions, Units, and Range |
|---|---|---|---|
| $P_{\mathrm{hit}}(s; b, r)$ | Target | LSH candidate collision recall probability for a clip pair | Scalar $\in [0, 1]$; miss rate $\mathrm{FNR} = 1 - P_{\mathrm{hit}}$ |
| $s$ | Input | Exact Jaccard similarity of semantic 4-gram shingle sets | Scalar $\in [0, 1]$, $s = \lvert A \cap B \rvert / \lvert A \cup B \rvert$ |
| $b,\ r$ | Control | Number of LSH bands (OR) and rows per band (AND) | Positive integers with total signature length $K = b \cdot r$ (typically `128`) |
| $s^*$ ($\tau_{\mathrm{lsh}}$) | Structure | Approximate S-curve inflection threshold (~`63.2%` recall) | Scalar $\in (0, 1)$, distinct from global flow time $\tau$ |

> **30-Second Plug-In Check**: Fix $K = 128$ and compare Setup A ($b = 16, r = 8$, $s^* = 16^{-1/8} = \mathbf{0.7071}$, $P_{\mathrm{hit}}(s^*) = 64.39\%$, true half-height `0.6736`, exact inflection `0.6961`) against Setup B ($b = 32, r = 4$, $s^* = \mathbf{0.4204}$) from `E11-03`. On transcoded pair $s = 0.75$, 128-hash empirical similarity is `0.7578` (`1/16` band matched). Setup B nearly eliminates misses yet pushes unrelated-speech false hits at $s = 0.30$ to **`22.91%`**, dropping over a fifth of clean clips:

| Clip Pair & Exact Jaccard $s$ | Setup A ($b=16, r=8, s^*=0.7071$) | Setup B ($b=32, r=4, s^*=0.4204$) | Engineering Verdict |
|---|---:|---:|---|
| Strong near-duplicate ($s = 0.85$) | **`99.38%`** (FNR `0.62%`) | `100.00%` | Both catch reliably |
| Typical near-duplicate ($s = 0.80$) | **`94.70%`** (FNR `5.30%`) | `100.00%` | Setup A misses ~`5%` |
| Transcoded boundary ($s = 0.75$) | **`81.51%`** (FNR `18.49%`) | `99.9995%` | Setup A leaks edge reposts |
| Unrelated speech ($s = 0.30$) | **`0.105%`** (near-zero false hit) | **`22.91%`** (severe false drop) | Setup B discards >20% clean data |

> **Failure Boundary**: Shingle length $n \le 2$ triggers widespread collisions across frequent phonemes, while $n \ge 8$ allows one bit flip to break $n$ shingles—making $n = 4$ the industrial sweet spot. Tempo stretches exceeding `5%` still cause systematic fixed-stride shingle drift unless CTC repeat-frame collapsing is applied first.

**Benchmark decontamination requires two tiers**. First, pre-index `LibriSpeech`, `VoxPopuli`, `GigaSpeech test`, `Seed-TTS-Eval`, `MMAU`, `VoiceBench`, and `AudioSet` test splits into a read-only LSH band table to block direct copies. Second, enforce **Speaker-Disjoint Splitting**. In `E11-04`'s 6-clip audit (`2` leaks, raw leakage `33.33%`), one leak is a copy while the second is the same speaker reading a different sentence (voiceprint cosine `0.999`, zero 4-gram overlap). Clip-level LSH catches only the copy, leaving **`20.00%`** speaker leakage among the 5 survivors; adding WavLM / ECAPA-TDNN speaker clustering (blocking cosine $\ge 0.75$) drops residual leakage to exact **`0.00%`**.

<a name="sec-11-4-2"></a>

### 11.4.2 Audiovisual Spatio-Temporal Sync Filtering and General-Audio Re-Captioning

Crawled web videos frequently suffer lip-sync drift, off-screen voiceovers, or hard editorial shot cuts. **Sign convention locked up front**: this subsection uses cross-correlation lag $\Delta\tau = t_{\mathrm{audio}} - t_{\mathrm{video}}$ as its primary variable (positive means audio arrives later than video; negative means audio arrives early), converting to ITU-R BT.1359-1 audio-lead offset $\Delta_{\mathrm{AV}} = -\Delta\tau$ only when mapping to broadcast tolerance tables. Production pipelines first split shots via `PySceneDetect`, then run **SyncNet** or **Synchformer** (`arXiv:2401.16423`, suited to general sparse cues) across search window $[-\tau_{\max}, \tau_{\max}]$ to find peak cross-correlation lag $\Delta\hat{\tau}$ and synchronization margin:

$$
\begin{aligned}
S(\Delta\tau) &= \frac{1}{T}\sum_{t=1}^{T} \frac{\langle \mathbf{v}_t, \mathbf{a}_{t+\Delta\tau}\rangle}{\|\mathbf{v}_t\|_2\,\|\mathbf{a}_{t+\Delta\tau}\|_2}, \\
\Delta\hat{\tau} &= \arg\max_{\Delta\tau \in [-\tau_{\max}, \tau_{\max}]} S(\Delta\tau), \qquad
\mathrm{SyncMargin} = S(\Delta\hat{\tau}) - \operatorname{median}_{\Delta\tau} S(\Delta\tau)
\end{aligned}
\tag{11-6}
$$

| Symbol | Role | Plain-English Meaning | Dimensions, Units, and Range |
|---|---|---|---|
| $\Delta\tau$ ($\tau_{\mathrm{lag}}$) | Input | Cross-correlation search lag $t_{\mathrm{audio}} - t_{\mathrm{video}}$ (positive = audio lags) | Discrete offset in $\mathrm{ms}$; equals $-\Delta_{\mathrm{AV}}$, distinct from flow time $\tau \in [0, 1]$ |
| $\mathbf{v}_t,\ \mathbf{a}_{t+\Delta\tau}$ | Input | Frame-$t$ visual sync embedding and $\Delta\tau$-shifted audio embedding | $d$-dim real vectors (`E11-05` uses $d = 16$), non-zero norm |
| $T,\ \tau_{\max}$ | Structure | Valid overlapping frame count and maximum search lag radius | $T = T_{\mathrm{tot}} - \lvert \Delta k \rvert$; `40 ms`/frame at `25 fps` ($\Delta k = \Delta\tau / 40\ \mathrm{ms}$) |
| $S(\Delta\tau),\ \Delta\hat{\tau}$ | Target | Mean cosine similarity at lag $\Delta\tau$ and detected peak lag | $S \in [-1, 1]$; $\Delta\hat{\tau} \in [-\tau_{\max}, \tau_{\max}]$ |
| $\mathrm{SyncMargin}$ | Gate | Peak prominence above the global median baseline | Scalar $\in [0, 2]$; default gate $\ge 0.20$ (median resists periodic sidelobes) |

> **30-Second Plug-In Check**: Under the book's unified **ITU-R BT.1359-1** broadcast sync window, because light arrives virtually instantaneously while sound travels at `340 m/s`, human perception tolerates audio arriving up to `125 ms` late yet flags audio arriving over `45 ms` early. Audio-lead offset $\Delta_{\mathrm{AV}} = t_{\mathrm{video}} - t_{\mathrm{audio}} \in [-125, +45]\ \mathrm{ms}$ is equivalent to cross-correlation lag $\tau_{\mathrm{lag}} = -\Delta_{\mathrm{AV}} \in [-45, +125]\ \mathrm{ms}$ (frame shifts `{-1, 0, +1, +2, +3}`, i.e., `-40..+120 ms` at `25 fps`). In `E11-05` ($T = 80, d = 16$), all 5 talking-head lags `[-240, -120, 0, +80, +200] ms` are recovered 100% exactly (minimum margin `0.8986`), admitting only `0 ms` (peak `0.9383`) and `+80 ms` lag ($\Delta_{\mathrm{AV}} = -80\ \mathrm{ms}$, peak `0.9416`) to tight AV sync. The off-screen voiceover has noise floor $1/\sqrt{80 \times 16} = 0.028$; even though its spurious peak lands at `+80 ms` (`0.026`), `SyncMargin = 0.0205 < 0.20` routes it cleanly to audio-only shards.

| Video Clip Archetype (`E11-05`, `25 fps`) | Lag $\tau_{\mathrm{lag}}$ ($\Delta_{\mathrm{AV}}$) | Detected Peak $\Delta\hat{\tau}$ | Peak $S(\Delta\hat{\tau})$ | $\mathrm{SyncMargin}$ | Final Pipeline Routing |
|---|---:|---:|---:|---:|---|
| Severe / mild early audio | `-240` / `-120 ms` (`+240` / `+120 ms`) | `-240` / `-120 ms` | `0.943` / `0.939` | `0.899` / `0.944` | **`REJECT_OR_RESYNC`** (exceeds `+45 ms` limit) |
| Exact sync / mild late audio | **`0` / `+80 ms`** (`0` / `-80 ms`) | **`0` / `+80 ms`** | **`0.938` / `0.942`** | `0.924` / `0.949` | **`KEEP_AV_SYNC`** (inside ITU window) |
| Severe late audio | `+200 ms` (`-200 ms`) | `+200 ms` | `0.941` | `0.937` | **`REJECT_OR_RESYNC`** (exceeds `-125 ms` limit) |
| Off-screen voiceover | None | `+80 ms` (spurious) | `0.026` | **`0.021`** | **`ROUTE_AUDIO_ONLY`** (low margin reroute) |

> **Failure Boundary**: Listener-reaction shots (pushing valid speech out of tight AV sync) and strong periodic percussion (creating equal-height sidelobes that flatten `SyncMargin`) both cause misrouting unless paired with active-speaker face detection.

Environmental sound re-captioning can leverage `AudioSetCaps` (`2411.18953`) and `Qwen3-Omni-Captioner`. For cross-window deduplication on long recordings, [Qwen-Audio-3.1-Captioner](https://arxiv.org/html/2612.14740v1) segments speech, sound events, and background layers independently on a shared `160 ms` grid, assigning boundary-crossing events solely to their ending window. For instance, if the second window starts at `60 s`, a local interval `[-0.32, 0.48] s` shifts to `[59.68, 60.48] s`; clipping negative starts to zero loses the opening `0.32 s`, and grid resolution alone does not guarantee sub-bin localization error.

<a name="sec-11-4-3"></a>

### 11.4.3 Recursive Synthetic Model Collapse and Prosody Homogenization Defenses

Because organic archives lack massive multi-turn voice-assistant chats, explicit conversational prosody CoT (such as `COT-TTS` 9M samples), and natural barge-in tracks, continual pretraining and post-training lean heavily on TTS synthesis. Yet **recursive synthetic model collapse** (Shumailov et al., *Nature* 2024, DOI `10.1038/s41586-024-07566-y`) hits acoustic prosody sharply through two compounding contractions: low-temperature or nucleus decoding trims expressive tails by $\gamma_{\mathrm{dec}} \in (0, 1)$, and finite-sample **clustering shrinkage**—computing variance over $n_{\mathrm{eff}}$ synthetic draws pulls the sample mean toward the batch itself, shrinking spread systematically by $(1 - 1/n_{\mathrm{eff}})$. Both combine into per-generation contraction $\alpha \triangleq \gamma_{\mathrm{dec}}(1 - 1/n_{\mathrm{eff}}) < 1$.

This model assumes denominator-$n$ variance over $n > 1$ i.i.d. draws (whereas $n - 1$ is unbiased) and substitutes $n_{\mathrm{eff}}$ for $n$. Assuming equal real and synthetic means—otherwise the law of total variance adds $\rho_{\mathrm{real}}(1-\rho_{\mathrm{real}})(m_1 - m_2)^2$—mixing fraction $\rho_{\mathrm{real}}$ of human anchor speech each generation gives the top recurrence below. Setting steady state $\mathbb{E}[\sigma_g^2] = \mathbb{E}[\sigma_{g-1}^2] = \sigma_\infty^2$, moving $(1-\rho_{\mathrm{real}})\alpha\,\sigma_\infty^2$ to the left to form $[1 - (1-\rho_{\mathrm{real}})\alpha]\sigma_\infty^2 = \rho_{\mathrm{real}}\sigma_0^2$, and dividing through solves directly for the fixed point:

$$
\begin{aligned}
\mathbb{E}\!\left[\sigma_g^2\right] &= \rho_{\mathrm{real}}\,\sigma_0^2 + (1 - \rho_{\mathrm{real}})\,\gamma_{\mathrm{dec}}\!\left(1 - \frac{1}{n_{\mathrm{eff}}}\right)\mathbb{E}\!\left[\sigma_{g-1}^2\right], \\
\sigma_\infty^2 &= \frac{\rho_{\mathrm{real}}}{1 - (1 - \rho_{\mathrm{real}})\,\gamma_{\mathrm{dec}}\!\left(1 - 1/n_{\mathrm{eff}}\right)}\,\sigma_0^2
\end{aligned}
\tag{11-7}
$$

| Symbol | Role | Plain-English Meaning | Dimensions, Units, and Range |
|---|---|---|---|
| $\mathbb{E}[\sigma_g^2],\ \sigma_0^2$ | Target / base | Expected prosody variance at generation $g$ and original human variance | Positive scalars (normalized $\sigma_0^2 = 1.0$), $g \in \mathbb{N}$ |
| $\rho_{\mathrm{real}}$ | Control | Share of original human anchor speech mixed in each generation | Scalar $\in [0, 1]$; typical engineering floor $\ge 0.25$ |
| $\gamma_{\mathrm{dec}}$ | Physical | Single-generation prosody contraction from low-temp/nucleus TTS decoding | Scalar $\in (0, 1)$, reference `0.85` |
| $n_{\mathrm{eff}}$ | Structure | Effective independent sample size per synthetic generation | Scalar $> 1$ (worked case `100`); $\alpha = \gamma_{\mathrm{dec}}(1 - 1/n_{\mathrm{eff}})$ |
| $\sigma_\infty^2$ | Output | Asymptotic steady-state prosody variance floor as $g \to \infty$ | Scalar $\in [0, \sigma_0^2]$; vanishes at $\rho_{\mathrm{real}} = 0$ |

> **30-Second Plug-In Check**: (1) With `E11-06` parameters $\sigma_0^2 = 1.0, \gamma_{\mathrm{dec}} = 0.85, n_{\mathrm{eff}} = 100 \implies \alpha = 0.85 \times 0.99 = \mathbf{0.8415}$, a pure synthetic loop ($\rho_{\mathrm{real}} = 0$) has half-life $g_{1/2} = \ln(0.5)/\ln(0.8415) = \mathbf{4.02}$ generations, dropping to **`25.14%`** at Gen 8, **`17.80%`** at Gen 10, and `0` asymptotically; mixing **`25%`** or **`50%`** human speech locks the steady state at **`67.77%`** and **`86.32%`** (generation trace below). (2) On the $\alpha = 0.82$ extension (`E11-06`), $\rho_{\mathrm{real}} = 0$ leaves $0.82^8 = \mathbf{20.44\%}$ at Gen 8, while $\rho_{\mathrm{real}} = 0.30$ lifts the fixed point to $0.30/(1 - 0.70 \times 0.82) = 0.30/0.426 = \mathbf{70.42\%}$.

| Generation $g$ ($\alpha=0.8415$) | $\rho_{\mathrm{real}} = 0.00$ (Pure Synthetic) | $\rho_{\mathrm{real}} = 0.25$ (`25%` Human) | $\rho_{\mathrm{real}} = 0.50$ (`50%` Human) |
|---|---:|---:|---:|
| **Gen 0** | `1.0000` | `1.0000` | `1.0000` |
| **Gen 2** | `0.7081` | `0.8061` | `0.8874` |
| **Gen 5** | `0.4220` | `0.7100` | `0.8650` |
| **Gen 8** | **`0.2514`** | `0.6858` | `0.8633` |
| **Gen 10** | **`0.1780`** | **`0.6810`** | **`0.8632`** |
| **Steady-State Fixed Point $\sigma_\infty^2$** | **`0.0000`** | **`0.6777`** | **`0.8632`** |

<details data-pdf-mode="open-compact">
<summary>Expand Derivation: Closed-Form Geometric Series for Generation g and Decay Attribution (Eq. 11-7)</summary>

Set $q \triangleq (1 - \rho_{\mathrm{real}})\alpha$ and define residual $\Delta_g \triangleq \mathbb{E}[\sigma_g^2] - \sigma_\infty^2$. Subtracting fixed-point identity $\sigma_\infty^2 = \rho_{\mathrm{real}}\sigma_0^2 + q\sigma_\infty^2$ from the top line of Eq. `(11-7)` cancels the constant term to give $\Delta_g = q\Delta_{g-1} = q^g\Delta_0$, yielding closed-form $\mathbb{E}[\sigma_g^2] = \sigma_\infty^2 + (\sigma_0^2 - \sigma_\infty^2)[(1-\rho_{\mathrm{real}})\alpha]^g$ (maximum floating-point difference vs. iteration `1.11e-16`). Even as $n_{\mathrm{eff}} \to \infty$, decoding shrinkage $\gamma_{\mathrm{dec}} = 0.85$ still drives ~`94%` of per-generation decay.

</details>

> **Failure Boundary**: Positive aggregate variance does not automatically protect rare dialects, intense emotions, or nonverbal sighs from tail truncation. When mixing synthetic datasets such as `COT-TTS`, teams must monitor domain-specific tail expressiveness and real-versus-synthetic separability alongside human anchor ratios.

**Comparison Audio Group 2: 8-Pass Recursive Degradation of Real Expressive Speech (lower volume before playback)**. Both `16 kHz` mono clips come from the same real expressive English recording (`en_expressive_fast.wav`) and share export gain `1.089744` ([`MANIFEST.json`](../codes/chapters/ch09/audio/MANIFEST.json)). `Gen 8` applies 8 passes of recursive low-pass rolloff, dynamic compression, and STFT spectro-temporal smearing to illustrate prosody flattening (retained variance $(0.79/44.15)^2 \approx 0.032\%$, read separately from the Figure 156 recurrence prediction).

| Audio Clip (`16 kHz` Mono, Shared Gain `1.089744`) | Duration | RMS / Peak (dBFS) | Timestamped Listening Cues and Acoustic Measurements |
|---|---:|---|---|
| [ch09_collapse_gen0_natural_prosody.wav](../codes/chapters/ch09/audio/ch09_collapse_gen0_natural_prosody.wav) | `2.56 s` | `-16.179` / `-1.412` | **`0.00–2.56 s`** Real expressive English speech ($f_0$ std **`44.15 Hz`**) preserving natural pitch dynamics and **`0.59%`** consonant energy `>3 kHz` |
| [ch09_collapse_gen8_monotone.wav](../codes/chapters/ch09/audio/ch09_collapse_gen8_monotone.wav) | `2.56 s` | `-16.534` / `-5.024` | **`0.00–2.56 s`** 8-pass recursively degraded monotone speech ($f_0$ std collapses to **`0.79 Hz`**, **`99.97%`** variance drop), with `>3 kHz` energy falling to **`0.0%`** |

![Figure 156: Acoustic MinHash LSH collision S-curve threshold inflection and 8-generation recursive synthetic f0 variance collapse vs. human-anchor steady-state curves](../figures_en/fig156_ch09_lsh_scurve_synthetic_collapse.png)

Read Figure 156 side by side. Left panel `(a)` shows that at $b = 16, r = 8$, the nominal threshold $s^* = 0.7071$ reaches only **`64.39%`** recall—missing over one-third of near-duplicates unless tuned leftward for target recall. Right panel `(b)` tracks 8-generation decay via Eq. `(11-7)`: pure synthetic loops drop to **`25.14%`** (leaving only `0.15%` in the $2\sigma$ tail), whereas mixing `20%` and `50%` human anchors stabilizes steady-state floors at **`61.2%`** and **`86.32%`**.

---

<a name="sec-11-5"></a>

## 11.5 Four-Modality Omni Pretraining, Temperature Mixing, and Anti-Forgetting Scheduling

Once clean, compliant corpora are sharded, the decisive engineering challenge becomes **multi-stage freeze/unfreeze curricula, cross-modal gradient balancing, and mixture scheduling**: unifying text, image, audio, and video streams whose token rates span two orders of magnitude so listening and speaking emerge without eroding native text intelligence.

<a name="sec-11-5-1"></a>

### 11.5.1 Five-Stage Progressive Pretraining Curriculum and Flagship Omni Blueprints

Industrial omni systems from 2024 to 2026 converged on a five-stage progressive curriculum—gradual unfreezing, comprehension before generation, and likelihood before alignment. This chapter focuses on Stages 1–3 pretraining, while Stage 4 multistream SFT loss masks and five anti-forgetting defenses are detailed in [Chapter 12 Figure 166](12_multimodal-sft-and-preference.md#sec-12-2-2). The table below summarizes module freeze/train states and typical learning rates:

| Training Stage | Audio / Vision Encoder | Cross-Modal Projector | Text Backbone (Thinker) | Speech Output Head (Talker) | Text Replay and Main LR |
|---|---|---|---|---|---|
| **Stage 1: Alignment** | Frozen or low LR | **Full train** (`2e-4`) | **Fully frozen** | Detached | Pure cross-modal alignment (`0%` text) |
| **Stage 2: Interleaved CPT** | Low-LR unfreeze | Mid-LR unfreeze | **Unfrozen** (`3e-5`) | Detached or semantic only | **`45%–55%` pure text replay** |
| **Stage 3: Talker Pretrain** | Frozen | Frozen | **Frozen** (blocks shock) | **Full train** (RVQ / flow matching) | Protects zero Thinker drift |
| **Stage 4: Multimodal SFT** | Frozen or LoRA | Fine-tuned | **LoRA / light unfreeze** | Joint instruction & turn timing | Mix `20%–50%` text instructions |
| **Stage 5: Preference & RL** | Frozen | Frozen | **DPO/GRPO/GSPO** | **DiffRO / Flow-GRPO** | KL anchor + acoustic guardrails |

The next table distills verified pretraining recipes across six representative omni families; full architectural analyses of 11 systems reside in [Chapter 6](06_multistream-omni-architectures.md) and the [Ecosystem Dashboard](../site_en/ecosystem.html).

| Representative System and Verified Source | Pretraining Scale and Stages 1–3 Curriculum | Interleaving and Anti-Forgetting Mechanism |
|---|---|---|
| **Moshi / GLM-4-Voice** (`2410.00037` / `2412.02612`) | Moshi `7M` h audio + `50%` pure text; GLM-4-Voice continual pretraining to `1T` tokens | Time-aligned Inner Monologue text prefix; lightweight synthesizer emits discrete speech directly |
| **Phi-4-Multimodal** (`2503.01743`) | Freeze `3.8B` text backbone; pretrain encoder and projector on ~`2M` h 8-language ASR | **MoLoRA** modality routing guarantees strictly zero drift on pure-text pathways |
| **Kimi-Audio / MiMo-Audio** (`2504.18425` / `2512.23808`) | Kimi `>13M` h; MiMo crosses **`100M` h** (Stage 2 ~`5T`: `2.6T` text / `2.4T` audio) | `12.5 Hz` hybrid streams or `5–6.25 Hz` low rates unlock emergent audio ICL beyond `100M` h |
| **Qwen2.5 / 3 / 3.5-Omni** (`2503.20215` / `2509.17765` / `2604.15804`) | Qwen2.5 `>1.2T` multimodal tokens; Qwen3 `30B-A3B` MoE; Qwen3.5 `3:1 Gated DeltaNet` `256K` context | Thinker–Talker gradient isolation, sparse expert separation, and **ARIA adaptive interleaving** |
| **Gemini 1.5 / 2.5** (`2403.05530` / `2507.06261`) | Native four-modality sparse MoE supporting **`1M–2M`** context (~`11–19 h` audio) | End-to-end native audio token I/O; `>99%` single-window multi-hour audio needle retrieval |
| **MiniCPM-o 4.5** (`2604.27393`) | `9B` edge audiovisual full-duplex training (SigLIP2 + Whisper-medium + Qwen3-8B + CosyVoice2) | `1 Hz` audiovisual time-division multiplexing (TDM) unifies live visual-audio duplex clocks |

![Figure 122: Emilia-Pipe curation input feeding the five-stage omni freeze/unfreeze training matrix and multimodal data-mix proportions](../figures_en/fig122_concept_five_stage_training.png)

Read Figure 122 in three steps. First, top ribbon `(a)` chains the `S1 → S6` wild curation funnel (~`36%` multiplicative survival). Second, main panel `(b)` progresses left to right through five freeze/unfreeze stages: **Stage 1 (Alignment)** freezes the LLM and trains projectors so large initial gradients do not destabilize language weights; **Stage 2 (Four-Modality Interleaved CPT)** unfreezes the backbone with `45%–55%` pure text replay while expanding context to `32k–1M`; **Stage 3 (Talker Pretraining)** freezes Thinker to train Talker or acoustic heads, handing off to Chapters 12–13 for **Stage 4 (Multimodal SFT)**—integrating `OmniInstruct`, `AR-Omni-Instruct`, `LongAudio-XL`, and `COT-TTS`—and **Stage 5 (Preference & RL)**. Third, the bottom bars contrast text and audio data-mix shifts across stages.

<a name="sec-11-5-2"></a>

### 11.5.2 Four-Modality Token Budgeting, Loss Reweighting, and ARIA Adaptive Rate Interleaving

In a four-modality joint batch, a 10-second conversational video clip without a static image uses roughly `35` text tokens and `125` audio tokens at `12.5 Hz`, while `2 fps` video at `256` visual tokens/frame consumes `5,120` tokens—**`96.97%`** of the `5,280`-token sequence. Under uniform global token averaging, static visual background patches overwhelm text reasoning and sparse acoustic events.

Modern omni pretraining therefore applies **active-modality balanced loss reweighting**: filtering to non-empty active modalities $\mathcal{M}_{\mathrm{act}}$ (preventing $0^{-\gamma}$ singularities when `img = 0`) and dividing every token in modality $m$ by $N_m^\gamma$. Where does the exponent $1 - \gamma$ in $Z_{\mathrm{omni}}$ come from? Writing per-token loss $\ell_t \triangleq -\ln \pi_\theta(x_t \mid x_{<t})$ and modality mean $\bar{\mathcal{L}}_m = \frac{1}{N_m}\sum_{t\in\mathcal{I}_m}\ell_t$, multiplying and dividing by $N_m$ makes it transparent:

$$
\frac{1}{N_m^{\gamma}}\sum_{t \in \mathcal{I}_m} \ell_t
= \frac{N_m}{N_m^{\gamma}}\!\left(\frac{1}{N_m}\sum_{t \in \mathcal{I}_m} \ell_t\right)
= N_m^{1 - \gamma}\,\bar{\mathcal{L}}_m
$$

Here each token receives weight $1/N_m^\gamma$, and summing across all $N_m$ tokens gives modality $m$ total share $N_m \cdot N_m^{-\gamma} = N_m^{1-\gamma}$: $\gamma = 0$ votes by raw headcount $N_m$, $\gamma = 0.5$ compromises at $\sqrt{N_m}$, and $\gamma = 1$ gives every active modality an equal $N_m^0 = 1$ share. Putting this into the main equation:

$$
\begin{aligned}
\mathcal{L}_{\mathrm{omni}}(\theta) &= \sum_{m \in \mathcal{M}_{\mathrm{act}}} \frac{\omega_m}{Z_{\mathrm{omni}}\, N_m^{\gamma}} \sum_{t \in \mathcal{I}_m}\bigl(-\ln \pi_\theta(x_t \mid x_{<t})\bigr), \\
\mathcal{M}_{\mathrm{act}} &= \{m \in \{\mathrm{txt}, \mathrm{img}, \mathrm{aud}, \mathrm{vid}\} : N_m > 0\}, \quad
Z_{\mathrm{omni}} = \sum_{m \in \mathcal{M}_{\mathrm{act}}} \omega_m\, N_m^{1 - \gamma}
\end{aligned}
\tag{11-8}
$$

| Symbol | Role | Plain-English Meaning | Dimensions, Units, and Range |
|---|---|---|---|
| $\mathcal{L}_{\mathrm{omni}}(\theta)$ | Target | Balanced cross-entropy step loss across all active modalities | Non-negative scalar (nats), convex combination of modality means $\bar{\mathcal{L}}_m$ |
| $\mathcal{M}_{\mathrm{act}},\ \mathcal{I}_m,\ N_m$ | State | Active batch modalities, index positions, and token count of modality $m$ | $N_m = \lvert \mathcal{I}_m \rvert \ge 1$ over active modalities only |
| $\omega_m$ | Control | Task priority weight for modality $m$ | Positive scalar (default $\omega_m = 1$) |
| $\gamma$ | Control | Length-decay exponent (`0` token-equal, `0.5` sqrt, `1` modality-equal) | Scalar $\in [0, 1]$; production workhorse typically `0.5` |
| $Z_{\mathrm{omni}}$ | Structure | Normalizer keeping total modality shares summing to `1` | Positive scalar; modality share $s_m(\gamma) = \omega_m N_m^{1-\gamma}/Z_{\mathrm{omni}}$ |
| $\pi_\theta(x_t \mid x_{<t})$ | Prediction | Autoregressive predicted probability of ground-truth token $x_t$ | Scalar $\in (0, 1]$ |

> **30-Second Plug-In Check**: Compare both 10-second video batches from `E11-07` ($\omega_m = 1$, absent `img = 0` omitted from $\mathcal{M}_{\mathrm{act}}$). At $\gamma = 0.5$, $\sqrt{N_m}$ evaluates to `5.92 / 11.18 / 71.55` (sum `88.65`) on Batch 1 and `6.325 / 11.180 / 50.596` (sum `68.101`) on Batch 2 (per-token text-to-video ratio `12.1×` on Batch 1):

| 10 s Video Batch (`txt / img / aud / vid`) | $\gamma = 0$ (Vid / Txt+Aud) | $\gamma = 0.5$ (Vid / Txt+Aud) | $\gamma = 1.0$ (Per Active Modality) | Txt+Aud Boost (`0 → 0.5`) |
|---|---:|---:|---:|---:|
| **Batch 1: `35 / 0 / 125 / 5120`** | `96.97%` / `3.03%` | `80.71%` / **`19.29%`** | `33.33%` each | **`6.4×`** |
| **Batch 2: `40 / 0 / 125 / 2560`** | `93.94%` / `6.06%` | `74.30%` / **`25.70%`** | `33.33%` each | **`4.25×`** |

> **Failure Boundary**: At $\gamma = 1.0$, a batch with `2` noisy text tokens paired against `5,120` video tokens magnifies individual text-token gradients **`2,560×`**, inducing training spikes. Production runs generally choose $\gamma = 0.5$ paired with gradient accumulation and spatial video pooling.

For streaming speech-text interleaving, **Qwen3.5-Omni** (`arXiv:2604.15804`) introduced **Adaptive Rate Interleaving Alignment (ARIA)** to avoid skipped words during fast speech and decoding stalls during slow pauses under fixed ratios. ARIA scales acoustic chunk lengths dynamically with instantaneous speaking rate and clamps the ratio inside safe bounds:

$$
\begin{aligned}
\rho_{\mathrm{interleave}}(k) &= \operatorname{clip}\!\left(\frac{f_r}{r_{\mathrm{spk}}(k)},\, \rho_{\min},\, \rho_{\max}\right), \\
n_{\mathrm{aud}}(k) &= \left\lceil \rho_{\mathrm{interleave}}(k)\, n_{\mathrm{txt}}(k) \right\rceil, \qquad n_{\mathrm{txt}}(k) \triangleq \Delta w_k
\end{aligned}
\tag{11-9}
$$

| Symbol | Role | Plain-English Meaning | Dimensions, Units, and Range |
|---|---|---|---|
| $\rho_{\mathrm{interleave}}(k)$ | Intermediate | Clamped safe audio-to-text interleaving ratio for rate chunk $k$ | Real scalar $\in [\rho_{\min}, \rho_{\max}]$ (audio tokens per text subword) |
| $f_r,\ r_{\mathrm{spk}}(k)$ | Physical | Audio codec frame rate and instantaneous speaking rate of chunk $k$ | $f_r$ in $\mathrm{Hz}$ (e.g., `12.5 Hz`); $r_{\mathrm{spk}}$ in $\mathrm{tok/s}$ |
| $\rho_{\min},\ \rho_{\max}$ | Control | Lower bound against fast elision and upper bound against stall latency | Positive reals, typically `[2.0, 6.0]` |
| $n_{\mathrm{txt}}(k),\ n_{\mathrm{aud}}(k)$ | Input / output | Chunk-$k$ text subword count ($\Delta w_k$) and allocated audio token count | Positive integers; $\lceil \cdot \rceil$ denotes ceiling |

> **30-Second Plug-In Check**: Set $f_r = 12.5\ \mathrm{Hz}$ (`80 ms` per audio token), $n_{\mathrm{txt}} = 4$ per chunk, safe clamp `[2.0, 6.0]`, and four chunk rates `(5.0, 3.5, 1.5, 8.0) tok/s` (`E11-08`). Total sequence length is `16 + 57 = 73` tokens (without the upper cap, Chunk 3 would stretch to `34` tokens / `2,720 ms`):

| Rate Chunk $k$ ($n_{\mathrm{txt}}=4$) | Speaking Rate $r_{\mathrm{spk}}$ | Raw Ratio $f_r / r_{\mathrm{spk}}$ | Clamped $\rho_{\mathrm{interleave}}$ | Audio Tokens $n_{\mathrm{aud}}$ | Chunk Wait & Protection |
|---|---:|---:|---:|---:|---|
| Chunk 1 (brisk normal) | `5.0 tok/s` | `2.50` | `2.50` | **`10`** | `800 ms` (in bounds) |
| Chunk 2 (standard pace) | `3.5 tok/s` | `3.57` | `3.57` | **`15`** ($\lceil 14.29 \rceil$) | `1,200 ms` (in bounds) |
| Chunk 3 (slow pause) | `1.5 tok/s` | `8.33` | **`6.00`** (upper cap) | **`24`** | **`1,920 ms`** (avoids `2,720 ms` stall) |
| Chunk 4 (rapid elision) | `8.0 tok/s` | `1.56` | **`2.00`** (lower floor) | **`8`** | **`640 ms`** (prevents word drop) |

> **Failure Boundary**: During long silent pauses without spoken words (e.g., `5 s` of contemplation), relying solely on local rate clamping without explicit silence tokens forces leftover acoustic frames to spill over and misalign the next semantic chunk.

<a name="sec-11-5-3"></a>

### 11.5.3 Temperature-Scaled Multi-Domain Mixing, Bimodal Harmonic Mean, and Anti-Forgetting Bounds

This chapter is the book's sole primary treatment of **temperature-scaled multi-domain mixing and the bimodal text-replay Pareto knee** (Chapter 12 §12.1 extends only to Stage 4 SFT linear relaxation dynamics). During Stage 2 full-parameter continual pretraining, teams coordinate three scheduling relationships: the drift upper bound under replay and isolation, domain mixing temperature $T_{\mathrm{mix}}$, and the pure-text replay share $\rho_{\mathrm{txt}}$ maximizing bimodal balance.

**(1) Anti-forgetting upper bound under text replay and structural isolation (pedagogical heuristic upper-bound model)**: A second-order spring stiffness-displacement model explains Eq. `(11-10)` directly. Near the original text minimum $\theta_0$, text replay (stiffness $\rho_{\mathrm{txt}}\kappa_{\mathrm{rep}}$) and structural isolation ($\mu_{\mathrm{iso}}$) act as a spring of effective stiffness $k_{\mathrm{eff}} = \rho_{\mathrm{txt}}\kappa_{\mathrm{rep}} + \mu_{\mathrm{iso}}$, while audio updates pull outward with force $F \propto \sqrt{1 - \rho_{\mathrm{txt}}}\,\bar{g}_{a\to t}$.

By Hooke's law, equilibrium displacement is $\Delta\theta \approx F / k_{\mathrm{eff}}$, so stored spring energy (text loss increase) scales as $\frac{1}{2}k_{\mathrm{eff}}(\Delta\theta)^2 \propto F^2 / k_{\mathrm{eff}} = \frac{1 - \rho_{\mathrm{txt}}}{\rho_{\mathrm{txt}}\kappa_{\mathrm{rep}} + \mu_{\mathrm{iso}}}\bar{g}_{a\to t}^2$. Adding the explicit KL anchor yields this **pedagogical heuristic upper-bound model**:

$$
\Delta \mathcal{L}_{\mathrm{txt}}
\le \frac{1 - \rho_{\mathrm{txt}}}{\rho_{\mathrm{txt}}\,\kappa_{\mathrm{rep}} + \mu_{\mathrm{iso}}}\,\bar{g}_{a\to t}^{2}
+ \beta_{\mathrm{anchor}}\, D_{\mathrm{KL}}\!\left(\pi_\theta(\cdot \mid \mathbf{X}_t)\,\|\,\pi_0(\cdot \mid \mathbf{X}_t)\right)
\tag{11-10}
$$

| Symbol | Role | Plain-English Meaning | Dimensions, Units, and Range |
|---|---|---|---|
| $\Delta \mathcal{L}_{\mathrm{txt}}$ | Target | Pure-text benchmark cross-entropy loss drift after continual pretraining | Non-negative scalar (nats); smaller means less forgetting |
| $\rho_{\mathrm{txt}},\ \kappa_{\mathrm{rep}}$ | Control / physical | Pure-text replay share and replay restoring stiffness | $\rho_{\mathrm{txt}} \in [0, 1]$; $\kappa_{\mathrm{rep}} > 0$ (worked case `4.0`) |
| $\mu_{\mathrm{iso}}$ | Architecture | Parameter structural isolation stiffness (`0` full-param, $\to\infty$ MoLoRA) | Non-negative scalar $\in [0, +\infty]$ |
| $\bar{g}_{a\to t}^{2}$ | Physical | Mean gradient interference energy of audio updates on the text subspace | Non-negative scalar (worked case `0.64`) |
| $\beta_{\mathrm{anchor}},\ D_{\mathrm{KL}}$ | Control / reg. | KL anchor weight and divergence of updated $\pi_\theta$ from frozen $\pi_0$ on $\mathbf{X}_t$ | $\beta_{\mathrm{anchor}} \ge 0$ (worked case `0.10`); $D_{\mathrm{KL}} \ge 0$ (nats) |

> **30-Second Plug-In Check**: Plug `E11-07` parameters—$\kappa_{\mathrm{rep}} = 4.0$, $\bar{g}_{a\to t}^2 = 0.64$, $\beta_{\mathrm{anchor}} = 0.10$, and KL scaled as $0.05(1-\rho_{\mathrm{txt}})$—into Eq. `(11-10)` to compare four regimes below. Full-parameter pipelines can pair replay with **DiVA** (`2410.02678`) and **DeSTA2.5-Audio** (`2507.02768`) self-generated distillation to suppress the KL term further.

| Scheduling Regime (`E11-07`) | Isolation $\mu_{\mathrm{iso}}$ | Interference Term | KL Term | Drift Upper Bound $\Delta\mathcal{L}_{\mathrm{txt}}$ |
|---|---:|---:|---:|---:|
| Full-param, zero replay ($\rho_{\mathrm{txt}} = 0.00$) | `0` | $+\infty$ (no restoring spring) | `0.0050` | **`+∞`** (severe forgetting) |
| Full-param, low replay ($\rho_{\mathrm{txt}} = 0.10$) | `0` | `0.90×0.64/0.40 = 1.4400` | `0.0045` | **`1.4445`** |
| **Full-param, `50%` replay ($\rho_{\mathrm{txt}} = 0.50$)** | `0` | `0.50×0.64/2.00 = 0.1600` | `0.0025` | **`0.1625`** (nearly `9×` lower) |
| **MoLoRA frozen base (e.g., Phi-4)** | $+\infty$ | **`0.0000`** | `0.0000` | **`0.0000`** (zero drift) |

> **Failure Boundary**: Eq. `(11-10)` is a pedagogical heuristic upper-bound model valid within a local second-order smooth neighborhood. If early Stage 2 learning rates trigger gradient explosions, even `50%` text replay cannot prevent text capability degradation.

**(2) Temperature-scaled multi-domain corpus mixing (book-wide primary treatment)**: Imagine drawing training batches from five pools of vastly unequal size—English at `50%` down to a rare dialect at `2%`. Natural sampling starves the rare dialect, whereas naive uniform sampling exhausts small pools and causes rote memorization. Temperature scaling $p_i \propto D_i^{1/T_{\mathrm{mix}}}$ interpolates smoothly between natural and uniform proportions using log-shifting to avoid trillion-scale floating-point overflow:

$$
p_i(T_{\mathrm{mix}}) = \frac{D_i^{1/T_{\mathrm{mix}}}}{\sum_{j=1}^{M} D_j^{1/T_{\mathrm{mix}}}} = \frac{\exp\!\left(\frac{1}{T_{\mathrm{mix}}}(\ln D_i - \ln D_{\max})\right)}{\sum_{j=1}^{M}\exp\!\left(\frac{1}{T_{\mathrm{mix}}}(\ln D_j - \ln D_{\max})\right)}, \qquad
\kappa_i(T_{\mathrm{mix}}) = \frac{p_i(T_{\mathrm{mix}})}{D_i / \sum_{j=1}^{M} D_j}
\tag{11-11}
$$

| Symbol | Role | Plain-English Meaning | Dimensions, Units, and Range |
|---|---|---|---|
| $p_i(T_{\mathrm{mix}})$ | Target | Temperature-reweighted sampling probability of corpus domain $i$ | Scalar $\in (0, 1)$ with $\sum_{i=1}^{M} p_i = 1$ |
| $D_i,\ D_{\max}$ | Input | Raw size of domain $i$ and largest domain size in the pool | Positive scalars (tokens or hours); $D_{\max} = \max_j D_j$ |
| $M$ | Structure | Total number of corpus domains in joint pretraining | Positive integer (Fig. 55(a) uses $M = 5$) |
| $T_{\mathrm{mix}}$ | Control | Corpus mixing temperature (`1` = natural, $\to\infty$ = uniform) | Positive scalar; industrial pretraining typically `1.5–3.0` |
| $\kappa_i(T_{\mathrm{mix}})$ | Output | Oversampling multiplier of domain $i$ relative to natural share | Positive scalar; $> 1$ for rare domains, $< 1$ for dominant ones |

> **30-Second Plug-In Check**: Apply Eq. `(11-11)` to the five-domain natural shares `[50%, 25%, 15%, 8%, 2%]` from Figure 55(a) and `E11-07` ($T_{\mathrm{mix}}=2$ square roots `7.071, 5.000, 3.873, 2.828, 1.414`, sum `20.186`), with epoch count $E_i = B p_i / D_i$ (`E11-10`):

| Mixing Temp $T_{\mathrm{mix}}$ | English Share | Rare Dialect Share | Oversampling $\kappa_5$ | Rare-Domain Epochs & Status (`E11-10`) |
|---|---:|---:|---:|---|
| `1.0` (natural) | `50.00%` | `2.00%` | `1.00×` | Rare dialect starved |
| **`2.0` (sqrt)** | `35.03%` | **`7.01%`** | **`3.50×`** | Balanced sweet spot |
| **`3.0` (typical cap)** | `29.87%` | **`10.21%`** | **`5.11×`** | `3.83` epochs (inside 4-epoch limit) |
| `5.0` (over-heated) | `25.8%` | `13.6%` | `6.8×` | **`5.08` epochs** (memorization alert) |

> **Failure Boundary**: Setting $T_{\mathrm{mix}}$ high enough to push rare-domain epochs past $E_i > 4$ shifts learning from cross-lingual generalization to rote utterance memorization. Conversely, $T_{\mathrm{mix}} \to 0^+$ collapses sampling onto the single largest domain (or splits $1/m$ equally among $m$ tied largest domains).

![Figure 55: Temperature-scaled multi-domain mixing proportions, rare-dialect oversampling multipliers, and text-replay voice-tax Pareto knee curves](../figures_en/fig55_ch11_multistage_curriculum_mix.png)

Read Figure 55 across both panels. Left panel `(a)` illustrates Eq. `(11-11)` on `[50%, 25%, 15%, 8%, 2%]`, with the upper red dashed curve tracking rare-dialect oversampling from `1.0×` ($T_{\mathrm{mix}} = 1$) through `3.5×` ($T_{\mathrm{mix}} = 2$) and `5.1×` ($T_{\mathrm{mix}} = 3$) to `6.8×` ($T_{\mathrm{mix}} = 5$). Right panel `(b)` pairs with the bimodal replay curve below: the dark-green harmonic mean forms a broad arch across the **`0.45–0.60`** shaded band and peaks at **`70.86%`** (`rho_txt = 0.55`), while the top purple dotted line (`MoLoRA 78.0%`) marks strict zero-drift parameter isolation.

**(3) Bimodal harmonic mean and pure-text replay Pareto knee (book-wide primary treatment)**: Pure-text replay share $\rho_{\mathrm{txt}} \in [0, 1]$ creates a direct trade-off: zero replay incurs severe text voice tax, while `100%` replay yields zero audio capability. Why pick the optimal knee via the **harmonic mean** rather than the arithmetic mean? An arithmetic average still scores `50%` when one modality hits `100%` and the other collapses to `0%`, whereas the harmonic mean severely penalizes weak links and pulls the composite score toward zero whenever either modality collapses:

$$
H_{\mathrm{bi}}(\rho_{\mathrm{txt}}) = \frac{2\,\mathrm{Acc}_{\mathrm{txt}}(\rho_{\mathrm{txt}})\,\mathrm{Acc}_{\mathrm{aud}}(\rho_{\mathrm{txt}})}{\mathrm{Acc}_{\mathrm{txt}}(\rho_{\mathrm{txt}}) + \mathrm{Acc}_{\mathrm{aud}}(\rho_{\mathrm{txt}})}, \qquad
\rho_{\mathrm{txt}}^{*} = \arg\max_{\rho_{\mathrm{txt}} \in [0, 1]} H_{\mathrm{bi}}(\rho_{\mathrm{txt}})
\tag{11-12}
$$

| Symbol | Role | Plain-English Meaning | Dimensions, Units, and Range |
|---|---|---|---|
| $H_{\mathrm{bi}}(\rho_{\mathrm{txt}})$ | Target | Text-audio bimodal harmonic mean at given text replay share | Scalar $\in [0, 1]$ (or `%`); defined as `0` when both terms vanish |
| $\rho_{\mathrm{txt}},\ \rho_{\mathrm{txt}}^{*}$ | Control / output | Stage 2 pure-text replay share and optimal Pareto knee share | Scalars $\in [0, 1]$; industrial consensus sits in `0.45–0.55` |
| $\mathrm{Acc}_{\mathrm{txt}}(\rho_{\mathrm{txt}})$ | State | Pure-text benchmark accuracy retained after $S$ continual steps | Scalar $\in [0, 1]$, monotonically concave-increasing in $\rho_{\mathrm{txt}}$ |
| $\mathrm{Acc}_{\mathrm{aud}}(\rho_{\mathrm{txt}})$ | State | Audio understanding benchmark accuracy gained after $S$ steps | Scalar $\in [0, 1]$, monotonically increasing in $1 - \rho_{\mathrm{txt}}$ |

> **30-Second Plug-In Check**: Plug the 1,000-step trajectory from Figure 55(b) and `E11-07` (text baseline `78.00%`) into Eq. `(11-12)`; the optimal knee `0.55` aligns closely with Moshi (`50%`) and MiMo-Audio (`52%`):

| Pure-Text Replay $\rho_{\mathrm{txt}}$ | Text Accuracy $\mathrm{Acc}_{\mathrm{txt}}$ | Audio Accuracy $\mathrm{Acc}_{\mathrm{aud}}$ | Harmonic Mean $H_{\mathrm{bi}}$ | Engineering Regime |
|---|---:|---:|---:|---|
| `0.00` (audio-only) | `34.35%` (`-43.65 pp`) | `85.29%` | `48.98%` | Severe voice-tax forgetting |
| **`0.50` (`50%` replay)** | **`64.49%`** | **`78.20%`** | **`70.69%`** | Near-optimal plateau |
| **`0.55` (optimal $\rho_{\mathrm{txt}}^*$)** | `66.31%` | `76.08%` | **`70.86%`** | **Pareto harmonic peak** |
| `1.00` (text-only) | `78.00%` | `0.00%` | **`0.00%`** | Audio capability vanishes |

<details data-pdf-mode="open-compact">
<summary>Expand Mechanism: Why Text-Replay Curves Form a Smooth Arch Across 0.45 to 0.60 (Eq. 11-12)</summary>

When text restoration outpaces forgetting—for example, linear relaxation parameters $\gamma_r = 0.0060 > \gamma_f = 0.0024$ ($\eta_r = 2.5$) shared by `E11-07` and Chapter 12—steady-state text retention forms a strictly concave curve in $\rho_{\mathrm{txt}}$. The first `30%–50%` of replay recovers most text loss, while audio acquisition $1 - e^{-\gamma_a(1-\rho_{\mathrm{txt}})S}$ drops steeply only at high replay shares. Combining two oppositely monotonic concave curves through Eq. `(11-12)` produces a broad, flat plateau across `0.45–0.60`, making production schedules forgiving of modest ratio drift (full closed-form ODE derivation in [Chapter 12 §12.1.3](12_multimodal-sft-and-preference.md#sec-12-1-3)).

</details>

> **Failure Boundary**: When two benchmarks have disparate ceilings or random-chance baselines (such as 4-way multiple choice vs. open-ended math), raw harmonic mean favors the higher-baseline metric. Production model selection should normalize scores first or add a hard floor constraint such as text drop $\le 1.5\ \mathrm{pp}$.

<div class="sim-embed-card" data-sim-src="../assets/readme/lab/sim09_data_mix_replay.html?lang=en&embed=1" data-sim-title="Sim-09 Interactive Micro-Simulator: Temperature-Scaled Multi-Domain Mixing and Text-Replay Anti-Forgetting Scheduler">
  <div class="sim-embed-bar">
    <div class="sim-embed-info">
      Micro-Simulator: Sim-09 Multi-Domain Temperature Mixing and Text-Replay Anti-Forgetting Lab
      <span class="sim-embed-sub">Drag mixing temperature T_mix, rare-domain scale D_5, and text-replay ratio rho_txt (steps S 100–2000) to observe effective Shannon entropy H(p), rare-domain boost, L_1 distance, the bimodal harmonic-mean arch, and the frozen-backbone (μ_iso = ∞) zero-drift baseline</span>
    </div>
    <div class="sim-embed-actions">
      <button type="button" class="sim-activate-btn" aria-expanded="false">Expand Interactive Micro-Simulator</button>
      <a class="btn-link" href="../assets/readme/lab/sim09_data_mix_replay.html?lang=en">Open Fullscreen</a>
    </div>
  </div>
  <div class="sim-embed-stage"></div>
</div>

---

<a name="sec-11-6"></a>

## 11.6 Failure-Boundary Ledger and Eight Zero-GPU Hands-On Exercises

<a name="sec-11-6-1"></a>

### 11.6.1 Data Engineering and Pretraining Failure-Boundary Ledger

| Failure Mode | Trigger Condition (Falsifiable Boundary) | Typical Production Consequence | Standardized Engineering Mitigation |
|---|---|---|---|
| **Textless cold-start compute tax** | Pretraining language capability from scratch above `25 Hz` multi-codebook streams | `50 Hz` 8-codebook bitrate implies ~`133×` text budget and `9.1×` smaller optimal $N^*$ | Compare low-rate semantic codebooks, text initialization, and interleaving on fixed tasks |
| **Mixed-repo NC / SA taint** | Loading full `Emilia-Dataset`, `People's Speech`, or `WavCaps` unfiltered | Commercial weights tainted by `CC-BY-NC`, `SA`, or BBC SFX terms | Enforce 4-layer CI gate; restrict paths to `Emilia-YODAS/` and verified `CC-BY` splits |
| **Over-strict DNSMOS pruning** | Setting pretraining gate to $\tau_{\mathrm{dns}} \ge 3.5\text{–}4.0$ | Duration survival falls to `4%–22%`; `q=3.20` warm expressive speech loses `95.22%` | Hold pretraining at the $\tau_{\mathrm{dns}} = 3.0$ elbow; audit rejected clips by voice cohort |
| **Acoustic duplicates & speaker leaks** | Deduplicating only filenames or transcripts without LSH or speaker clustering | Inflated eval benchmarks; zero-shot cloning degrades on unseen speakers | Deploy $b=16, r=8$ 4-gram MinHash plus speaker-disjoint splits at cosine $\ge 0.75$ |
| **AV desync & off-screen narration** | Omitting shot detection and ITU-R BT.1359-1 ($\Delta_{\mathrm{AV}} \in [-125, +45]\ \mathrm{ms}$) gating | Models ignore AV alignment or generate drifting lip motion | Run `PySceneDetect` plus `Synchformer` with `SyncMargin >= 0.20` routing |
| **Recursive synthetic prosody collapse** | Pure closed-loop synthetic iteration ($\rho_{\mathrm{real}} = 0, 0 < \alpha < 1$) | Prosody variance decays as $\alpha^g$ (`25.14%` by Gen 8), erasing cadence and breaths | Mix $\ge 25\%\text{–}50\%$ human anchor speech and audit per-domain tail diversity |
| **Temperature overfitting & text loss** | $T_{\mathrm{mix}} \ge 5$ driving rare domains past 4 epochs, or `5%` replay in full CPT | Rare pools memorized verbatim; `1,000` steps drop text by `39.20 pp` | Keep $T_{\mathrm{mix}} \in [1.5, 3.0]$ and pair full CPT with `45%–55%` replay or MoLoRA |

> **Pre-Training Verification Checklist**: Check every shard against its authorization ledger and withdrawal index; inspect packed batches to verify `cu_seqlens` delivery and per-segment RoPE resets; test decontamination using both exact copies and held-out speakers reading new utterances; measure realized text-replay and human-speech ratios and tune them against validation metrics.

<a name="sec-11-6-2"></a>

### 11.6.2 Eight Zero-GPU Hands-On Exercises (`E11-01`–`E11-08`)

The standalone pure-NumPy zero-GPU kernel lives in [`data_pretraining.py`](../codes/chapters/ch09/core/data_pretraining.py) with its unified CLI runner in [`chapter09_experiments.py`](../codes/chapters/ch09/chapter09_experiments.py). The chapter covers `E11-01`–`E11-08` while the CLI includes four additional extension labs `E11-09`–`E11-12` (inspect with `--list`):

```bash
# Run all 12 labs (8 textbook exercises + 4 CLI extensions)
.venv/bin/python -m codes.chapters.ch09.chapter09_experiments --lang en
# Run one exercise with step-by-step intermediate variable trace (e.g., E11-01)
.venv/bin/python -m codes.chapters.ch09.chapter09_experiments --exercise E11-01 --trace --lang en
# Filter by difficulty tier or export deterministic JSON
.venv/bin/python -m codes.chapters.ch09.chapter09_experiments --tier 2 --trace --lang en
.venv/bin/python -m codes.chapters.ch09.chapter09_experiments --json --lang en
```

Five core production exercises (`E11-01`, `E11-02`, `E11-04`, `E11-07`, `E11-08`) appear expanded below, and three focused topical exercises (`E11-03`, `E11-05`, `E11-06`) reside in the collapsible drawer that follows.

| Exercise Tier | IDs | Target Section and Equations | Learning Objective and Skill Focus |
|---|---|---|---|
| **T1 Warmup** | `E11-01` | §11.1, Eqs. `(11-1)`–`(11-2)` | Quantify speech bit efficiency, Chinchilla scaling tax, and SALAD KL gradient |
| **T2 Derivation** | `E11-02`–`E11-04` | §11.2–§11.4.1, Eqs. `(11-3)`–`(11-5)` | Hand-derive 10-clip curation funnel, 4-gram MinHash LSH, and 4-layer license gate |
| **T3 Mechanism Lab** | `E11-05`–`E11-07` | §11.4.2–§11.5, Eqs. `(11-6)`–`(11-12)` | Verify AV sync window, 10-gen synthetic collapse, 4-modality balance, and replay knee |
| **T4 System Design** | `E11-08` | §11.3.3, §11.5.2, Eq. `(11-9)` | Budget ARIA rate-interleaving bounds, WebDataset IOPS throughput, and `varlen` packing |

<a id="e11-01"></a>

#### E11-01: `[T1 Warmup · Paper + Script]` Speech vs. Text Information Density, Scaling-Law Budget, and SALAD Forward KL Alignment

Using a 1,000-hour English baseline (`3.5 tok/s` text, $H_{\mathrm{text}} = 30.0\ \mathrm{bit/s}$) with Eqs. `(11-1)` and `(11-2)`: (1) compare $\eta_{\mathrm{sem}}$, total tokens, and equal-loss compute multiplier across 12.5 Hz 1-codebook ($V=2048$), 12.5 Hz 8-codebook Mimi ($V=2048$), and 50.0 Hz 8-codebook RVQ ($V=1024$); (2) under $C = 6 N D = 10^{21}\ \mathrm{FLOPs}$ (Chinchilla $E=1.69, A=406.4, B=410.7, \alpha=0.34, \beta=0.28$), compare pure-text optimal $(N^*, D^*, L^*)$ vs. 50 Hz 8-codebook pure speech; (3) verify SALAD combined loss and analytic logit-gradient error on the deterministic `(B=4, V=6)` batch ($\lambda_{\mathrm{ce}} = 0.25$). Reproduce: `.venv/bin/python -m codes.chapters.ch09.chapter09_experiments --exercise E11-01 --trace --lang en`.

<details>
<summary>Hint / Key Step / Final Answer</summary>

- **Hint**: 1,000 h equals $3.6 \times 10^6\ \mathrm{s}$ (`12.60M` text tokens); $V = 2048 \Rightarrow 11\ \mathrm{bit/token}$ and $V = 1024 \Rightarrow 10\ \mathrm{bit/token}$; remember to multiply by codebook depth $Q_{\mathrm{eff}}$.
- **Information density summary**: 12.5 Hz 1-codebook gives `137.5 bit/s`, `45.00M` tokens, $\eta_{\mathrm{sem}} = 21.82\%$ (**`4.5833×`**); 12.5 Hz Mimi gives `1,100.0 bit/s`, `360.00M` tokens, $\eta_{\mathrm{sem}} = 2.73\%$ (**`36.6667×`**); 50 Hz 8-codebook gives `4,000.0 bit/s`, `1,440.00M` tokens, $\eta_{\mathrm{sem}} = 0.75\%$ (**`133.3333×`**). Compressing 50 Hz 8-codebook to 12.5 Hz 1-codebook cuts budget by **`29.09×`**.
- **Final Answer**: At $C = 10^{21}\ \mathrm{FLOPs}$, pure text yields $N^* = \mathbf{1.8242\ \mathrm{B}}$, $D^* = \mathbf{91.3634\ \mathrm{B}}$, and $L^* = \mathbf{2.32888}$, whereas 50 Hz pure speech stalls at **`3.04426`** (`6.244 B` effective semantic tokens). SALAD teacher entropy is **`2.1541 bit`**, forward KL **`0.17932`**, CE **`1.17729`**, total loss **`0.47364`**, and analytic vs. central finite-difference error **`1.556e-12`**.

</details>

<a id="e11-02"></a>

#### E11-02: `[T2 Derivation · Paper + Script]` 10-Clip Emilia `S1–S6` Wild-Audio Curation Funnel and DNSMOS Proxy Error

Run `S1–S6` on the 10 simulated clips `C01`–`C10` (`180.0 s` / `0.0500 h`) from §11.3.1 (clipping `<0.10%`, post-sep `SNR >= 2 dB`, overlap `<= 0.20`, duration `3–30 s`, `DNSMOS >= tau_dns` and `SNR >= 10 dB`, `WER <= 0.25`): (1) at $\tau_{\mathrm{dns}} = 3.0$, trace per-stage retention, $r_k$, Eq. `(11-3)` product identity, and precision/recall/F1; (2) sweep $\tau_{\mathrm{dns}} \in \{2.0, 2.5, 3.0, 3.5, 4.0\}$ and compute Eq. `(11-4)` false-rejection rates for $q = 3.20$ ($\sigma_q = 0.18$) at `3.0` vs. `3.5`; (3) compute clean hours from `500,000 h` raw crawl with pass ratios `(0.95, 0.97, 0.76, 0.75, 0.78, 0.88)`. Reproduce: `.venv/bin/python -m codes.chapters.ch09.chapter09_experiments --exercise E11-02 --trace --lang en`.

<details>
<summary>Hint / Key Step / Final Answer</summary>

- **Hint**: Run separation before scoring (`C02` climbs from `2.45` to `3.45` in `S2`); false-rejection rate equals $1 - \Phi((q - \tau_{\mathrm{dns}})/\sigma_q)$.
- **Key Step**: At $\tau_{\mathrm{dns}} = 3.0$, cumulative retention traces `180.0 → 165.0 → 149.0 → 127.0 → 125.0 → 85.0 → 65.0 s` (`0.018056 h`, retaining `C02/C09/C10`), giving **`36.1111%`** total survival (product identity error `3.469e-18`) and precision/recall/F1 all **`1.0000`**.
- **Final Answer**: Sweep precision/recall pairs are `2.0` (`60.0%/100.0%`), `2.5` (`75.0%/100.0%`), **`3.0` (`100.0%/100.0%`, `q=3.20` false-reject `13.33%`)**, `3.5` (`100.0%/33.33%`, `C02/C09` dropped, Eq. 11-4 false-reject **`95.22%`**), and `4.0` (`0.0%/0.0%`). The `500,000 h` budget yields **`180,267.52 h`**.

</details>

<a id="e11-04"></a>

#### E11-04: `[T2 Derivation · Paper + Script]` 6-Source Multimodal 4-Layer License Taint and Decontamination Audit

Apply §11.2.2 screening rules with LibriSpeech expanded to `960 h`, totaling `128,522.3 h` across six sources (`LibriSpeech 960`, `Emilia 101,654`, `WenetSpeech 10,000`, `AudioSet 5,800`, `GigaSpeech 10,000`, `FSD50K 108.3 h` at `78%` clean). Also audit 6 candidate clips containing 1 exact test copy and 1 different utterance from the same test speaker (voiceprint cosine `0.999`, cutoff `0.75`). Compute naive mixing safety, filtered commercial clean share, and two-stage residual leakage. Reproduce: `.venv/bin/python -m codes.chapters.ch09.chapter09_experiments --exercise E11-04 --trace --lang en`.

<details>
<summary>Hint / Key Step / Final Answer</summary>

- **Hint**: License taint is logical `AND`; once LSH removes the exact copy, the remaining denominator drops to `5` (`1/5 = 20.00%`, not `1/6`).
- **Key Step**: `naive_mix_commercial_safe = False` (`1` `PASS`, `1` `CONDITIONAL_FILTER`, `4` `BLOCK`). Unfiltered clean hours are `960.0 h`; adding filtered `FSD50K` (`84.474 h`) gives **`1,044.474 h`** (**`0.8127%`**, blocking `127,477.826 h`). Script field `extension_five_sources` additionally audits a 5-source `741,000 h` pool retaining `96,034 h` (`12.96%`).
- **Final Answer**: Raw leakage `2/6 = 33.33%` drops to **`1/5 = 20.00%`** after clip-level LSH alone, then reaches **`0.00%`** across the 4 survivors after speaker clustering at cosine `0.75` (raising the cutoff to `1.0` misses the same speaker and leaves `20.00%`).

</details>

<a id="e11-07"></a>

#### E11-07: `[T3 Mechanism Lab · Paper + Script]` Four-Modality Loss Reweighting, Temperature Mixing, and Text-Replay Pareto Knee

Verify Eqs. `(11-8)`, `(11-10)`, `(11-11)`, and `(11-12)` together: (1) compare text+audio gradient shares and boosts across $\gamma \in \{0, 0.5, 1.0\}$ on `35/0/125/5120` and `40/125/2560` batches; (2) sweep $\rho_{\mathrm{txt}} \in \{0.00, 0.10, 0.25, 0.50, 0.75, 1.00\}$ for text accuracy, voice tax, bimodal harmonic mean, and Eq. `(11-10)` drift bound vs. MoLoRA ($\mu_{\mathrm{iso}} \to \infty$); (3) compute rare-dialect oversampling multipliers on `[50%, 25%, 15%, 8%, 2%]` at $T_{\mathrm{mix}} = 2, 3$. Reproduce: `.venv/bin/python -m codes.chapters.ch09.chapter09_experiments --exercise E11-07 --trace --lang en`.

<details>
<summary>Hint / Key Step / Final Answer</summary>

- **Hint**: Exclude absent modality `img = 0` from $\mathcal{M}_{\mathrm{act}}$ first to prevent $0^{-\gamma}$ singularities; with $\omega_m \equiv 1$, shares scale as $N_m^{1-\gamma}$.
- **Key Step**: On `35/0/125/5120`, video takes `96.97%` at $\gamma = 0$ (text+audio `3.03%`), rising to **`19.29%`** at $\gamma = 0.5$ and `33.33%` per active modality at $\gamma = 1.0$. On `40/125/2560`, text+audio rises from `6.06%` to **`25.70%`** (**`4.2451×`** boost).
- **Final Answer**: At $\rho_{\mathrm{txt}} = 0$, text falls to **`34.35%`** (`-43.65 pp` voice tax) and the bound diverges; `0.10` gives bound **`1.4445`**; `0.50` gives text **`64.49%`**, audio **`78.20%`**, harmonic mean **`70.69%`**, and bound **`0.1625`**. The fine-grid optimum is **$\rho_{\mathrm{txt}}^* = 0.55$** (peak harmonic **`70.86%`**), while MoLoRA sets drift strictly to **`0.0`**. The `2%` rare dialect lifts **`3.50×`** (`7.01%`) at $T_{\mathrm{mix}} = 2$ and **`5.11×`** (`10.21%`) at $T_{\mathrm{mix}} = 3$.

</details>

<a id="e11-08"></a>

#### E11-08: `[T4 System Design · Paper + Script]` ARIA Adaptive Rate Interleaving and WebDataset / `varlen` Packing Calculator

Budget three systems metrics: (1) **ARIA (Eq. `11-9`)** at $f_r = 12.5\ \mathrm{Hz}$, four chunks of $n_{\mathrm{txt}} = 4$, clamp `[2.0, 6.0]`, rates `(5.0, 3.5, 1.5, 8.0) tok/s`—find per-chunk audio tokens, total length, and worst wait; (2) **Storage throughput** on `100,000` clips of `256 KiB` comparing POSIX (`3` IOPS/file, `3,000 IOPS` cap) vs. WebDataset (`1,000` clips/shard, `1,200 MiB/s`, `0.5 ms` open); (3) **`varlen` packing** on `[4, 6, 5, 40] s` (`12.5 Hz`) and `512` heavy-tailed clips (`2048` bins) for waste, speedup, and cross-sample leakage. Reproduce: `.venv/bin/python -m codes.chapters.ch09.chapter09_experiments --exercise E11-08 --trace --lang en`.

<details>
<summary>Hint / Key Step / Final Answer</summary>

- **Hint**: ARIA applies ceiling $\lceil \cdot \rceil$ (Chunk 2 yields `15`); first-fit decreasing `[500, 75, 63, 50]` produces prefix sums `cu_seqlens`.
- **Final Answer**: (1) ARIA allocates **`[10, 15, 24, 8]`** (total **`73`** tokens), cutting worst single-chunk wait from **`2,720.0 ms`** to **`1,920.0 ms`**. (2) WebDataset drops metadata ops from `300,000` to `100` (**`3,000×`** reduction), lifting throughput from **`250.00 MiB/s`** to **`1,197.13 MiB/s`** (**`4.7885×`** speedup). (3) The 4-clip toy incurs **`65.60%`** naive waste, `cu_seqlens = [0, 500, 575, 638, 688]`, and **`3.8154×`** attention speedup; on `512` heavy-tailed clips, waste drops from **`69.35%`** → 8-bucket **`17.13%`** (`4.40×`) → `varlen` **`2.15%`** (`67.21 pp` net drop, **`6.57×`** speedup) with exact **`0.0`** cross-sample leakage.

</details>

<details>
<summary>Extended Exercises: Acoustic Deduplication, Audiovisual Sync, and Recursive Synthetic Collapse (3 Exercises: E11-03, E11-05, E11-06)</summary>

<a id="e11-03"></a>

#### E11-03: `[T2 Derivation · Paper + Script]` Audio-Token 4-Gram Shingle Jaccard and MinHash LSH Band Recall Curves

Given $A = (12, 45, 7, 99, 3, 18, 42, 7, 55, 11)$, $B = (12, 45, 7, 99, 3, 18, 42, 7, 55, 88)$, and $C = (91, 4, 62, 18, 42, 7, 55, 33, 8, 19)$, compute exact 4-gram Jaccard similarities and use Eq. `(11-5)` to compare Setup A ($b=16, r=8$) vs. Setup B ($b=32, r=4$) at $s \in \{0.85, 0.80, 0.75, 0.30\}$. Reproduce: `.venv/bin/python -m codes.chapters.ch09.chapter09_experiments --exercise E11-03 --trace --lang en`.

- **Reference Answer**: $s(A, B) = 6/8 = \mathbf{0.750000}$ and $s(A, C) = 1/13 = \mathbf{0.076923}$; 128-hash empirical estimates are $\hat{J}(A, B) = \mathbf{0.7578}$ (`1/16` band matched) and $\hat{J}(A, C) = 0.0625$ (`0/16` bands). Setup A gives $s^* = \mathbf{0.707107}$ and $P_{\mathrm{hit}} = \mathbf{99.3842\% / 94.7049\% / 81.5070\% / 0.1049\%}$. Setup B gives $s^* = \mathbf{0.420448}$ and $P_{\mathrm{hit}} = 0.999999999945 / 0.9999999525 / 0.9999948294$, but false hits at $s = 0.30$ spike to **`22.9145%`**.

<a id="e11-05"></a>

#### E11-05: `[T3 Mechanism Lab · Script]` Synchformer 5-Lag Audiovisual Alignment Filter and ITU-R BT.1359 Sync Window

Build `25 fps`, 80-frame 16-D audiovisual streams via Eq. `(11-6)` for 5 talking-head videos at lags $\tau_{\mathrm{lag}} \in \{-240, -120, 0, +80, +200\}\ \mathrm{ms}$ (audio-lead offsets $\Delta_{\mathrm{AV}} \in \{+240, +120, 0, -80, -200\}\ \mathrm{ms}$, noise std `0.35`) plus 1 off-screen voiceover, gated by $\Delta_{\mathrm{AV}} \in [-125, +45]\ \mathrm{ms}$ and `SyncMargin >= 0.20`. Reproduce: `.venv/bin/python -m codes.chapters.ch09.chapter09_experiments --exercise E11-05 --trace --lang en`.

- **Reference Answer**: All 5 true lags recover 100% exactly (minimum margin **`0.8986`**, `0 ms` peak `0.9383`, `+80 ms` peak `0.9416`); the ITU mask is `[False, False, True, True, False]`, passing only `0 ms` and `+80 ms` lag (`n_passed = 2`). The off-screen voiceover has a spurious peak at `+80 ms` (`0.026`), yet **`SyncMargin = 0.0205 < 0.20`** routes it cleanly to **`ROUTE_AUDIO_ONLY`**.

<a id="e11-06"></a>

#### E11-06: `[T3 Mechanism Lab · Paper + Script]` Recursive Synthetic Model Collapse Gen 0 to Gen 10 Evolution and Fixed Point

Under Eq. `(11-7)` with $\sigma_0^2 = 1.0, \gamma_{\mathrm{dec}} = 0.85, n_{\mathrm{eff}} = 100$, track 10-generation trajectories and steady-state fixed points for $\rho_{\mathrm{real}} \in \{0.00, 0.25, 0.50\}$, and verify the $\alpha = 0.82$ case at Gen 8 ($\rho = 0$) and steady state ($\rho = 0.30$). Reproduce: `.venv/bin/python -m codes.chapters.ch09.chapter09_experiments --exercise E11-06 --trace --lang en`.

- **Reference Answer**: $\alpha_{\mathrm{eff}} = \mathbf{0.8415}$; at $\rho = 0.00$, Gen 10 is **`0.178050`** and fixed point **`0.000000`**; at $\rho = 0.25$, Gen 10 is **`0.680968`** vs. fixed point **`0.677736`** (gap `0.003231`); at $\rho = 0.50$, Gen 10 is **`0.863209`** vs. fixed point **`0.863185`** (gap `2.40e-05`); max closed-form vs. recursive error is **`1.11e-16`**. At $\alpha = 0.82$, Gen 8 ($\rho = 0$) is **`20.4414%`** and steady state ($\rho = 0.30$) is **`70.4225%`**.

</details>

> **Handbook Bridges and Next-Chapter Navigation**: For end-to-end bilingual curation, acoustic MinHash, four-layer licensing, and `ms-swift` LoRA execution, proceed to **[HB-07 Workshop 2](../codes/chapters/ch00/research_en/07_capstone_voice_agent_and_omni_sft.md)**; consult the **[Ecosystem Dashboard](../site_en/ecosystem.html)** and **[HB-06 §1A](../codes/chapters/ch00/research_en/06_benchmarks_errata_and_licenses.md)** for the 88-corpus ledger and **[HB-03 §4](../codes/chapters/ch00/research_en/03_training_sft_and_rl_recipes.md)** for distributed curation scripts. Next, move into **[Chapter 12: Multimodal SFT, Anti-Forgetting Defenses, and Offline Preference Optimization](12_multimodal-sft-and-preference.md)**, followed by **[Chapter 13](13_audio-reinforcement-learning.md)** on online audio reinforcement learning and full-duplex `DuplexPO`.

---

## Primary References and Further Reading

1. **Speech Scaling Laws and Sample-Efficient Alignment**: Cuervo, S. & Marxer, R. (2024), *Scaling Properties of Speech Language Models* ([arXiv:2404.00685](https://arxiv.org/abs/2404.00685)); Hassid, M. et al. (2023), *TWIST* ([arXiv:2305.13009](https://arxiv.org/abs/2305.13009)); Rubenstein, P. K. et al. (2023), *AudioPaLM* ([arXiv:2306.12925](https://arxiv.org/abs/2306.12925)); Nguyen, T. A. et al. (2024), *Spirit LM* ([arXiv:2402.05755](https://arxiv.org/abs/2402.05755)); Udandarao, V. et al. (2025), *SpeLangy* ([arXiv:2510.20860](https://arxiv.org/abs/2510.20860)); Cuervo, S. et al. (2025), *SALAD* ([arXiv:2510.13632](https://arxiv.org/abs/2510.13632)).
2. **Flagship Open Speech, Dialogue, Long-Audio, CoT, and Instruction Corpora**: Gemmeke, J. F. et al. (2017), *Audio Set* (ICASSP 2017); Ardila, R. et al. (2019), *Common Voice* ([arXiv:1912.06670](https://arxiv.org/abs/1912.06670), v28.0 released 2026-12-14 on Mozilla Data Collective); Wang, C. et al. (2020), *CoVoST 2* ([arXiv:2007.10310](https://arxiv.org/abs/2007.10310)); Zhang, B. et al. (2021), *WenetSpeech* ([arXiv:2110.03370](https://arxiv.org/abs/2110.03370)); Galvez, D. et al. (2021), *The People's Speech* ([arXiv:2111.09344](https://arxiv.org/abs/2111.09344)); Mei, X. et al. (2023), *WavCaps* ([arXiv:2303.17395](https://arxiv.org/abs/2303.17395)); Kang, W. et al. (2023), *Libriheavy* ([arXiv:2309.08105](https://arxiv.org/abs/2309.08105)); Rashid, M. M. et al. (2023), *NonSpeech7k*, *IET Signal Processing* ([DOI:10.1049/sil2.12233](https://doi.org/10.1049/sil2.12233)); Rauch, L. et al. (2024), *BirdSet* ([arXiv:2403.10380](https://arxiv.org/abs/2403.10380)); Ma, L. et al. (2024), *WenetSpeech4TTS* ([arXiv:2406.05763](https://arxiv.org/abs/2406.05763)); Richter, J. et al. (2024), *EARS* ([arXiv:2406.06185](https://arxiv.org/abs/2406.06185)); He, H. et al. (2024/2025), *Emilia & Emilia-YODAS* ([arXiv:2407.05361](https://arxiv.org/abs/2407.05361), [arXiv:2501.15907](https://arxiv.org/abs/2501.15907)); Xie, Z. & Wu, C. (2024), *VoiceAssistant-400K* ([arXiv:2408.16725](https://arxiv.org/abs/2408.16725)); Li, Y. et al. (2024), *OmniBench & OmniInstruct* ([arXiv:2409.15272](https://arxiv.org/abs/2409.15272)); Bai, J. et al. (2024), *AudioSetCaps* ([arXiv:2411.18953](https://arxiv.org/abs/2411.18953)); Ma, Z. et al. (2025), *Audio-CoT* ([arXiv:2501.07246](https://arxiv.org/abs/2501.07246)); Koluguri, N. R. et al. (2025), *Granary* ([arXiv:2505.13404](https://arxiv.org/abs/2505.13404)); Agrawal, V. et al. (2025), *Seamless Interaction* ([arXiv:2506.22554](https://arxiv.org/abs/2506.22554)); Goel, A. et al. (2025), *Audio Flamingo 3 / AudioSkills-XL / LongAudio-XL* ([arXiv:2507.08128](https://arxiv.org/abs/2507.08128)); Zheng, X. et al. (2025), *SAP* ([arXiv:2507.22047](https://arxiv.org/abs/2507.22047)); Bai, B. et al. (2025), *SynParaSpeech* ([arXiv:2509.14946](https://arxiv.org/abs/2509.14946)); Tu, W. et al. (2025), *UltraVoice* ([arXiv:2510.22588](https://arxiv.org/abs/2510.22588)); Cheng, D. et al. (2026), *AR-Omni & AR-Omni-Instruct* ([arXiv:2601.17761](https://arxiv.org/abs/2601.17761)); Nakata, W. et al. (2026), *DuplexChat* ([arXiv:2607.04941](https://arxiv.org/abs/2607.04941)); HKUSTAudio (2026), *COT-TTS* ([arXiv:2609.22697](https://arxiv.org/abs/2609.22697)); Chen, W. et al. (2026), *YODAS v3* ([arXiv:2609.29448](https://arxiv.org/abs/2609.29448)); Ni, Q. et al. (2026), *Emilia2* ([arXiv:2611.13614](https://arxiv.org/abs/2611.13614)).
3. **Curation Funnels, Streaming I/O, Audiovisual Sync, and Model Collapse**: Chung, J. S. & Zisserman, A. (2016), *SyncNet* (ACCV 2016); Bredin, H. et al. (2019), *pyannote.audio* ([arXiv:1911.01255](https://arxiv.org/abs/1911.01255)); Reddy, C. K. A. et al. (2020/2021), *DNSMOS* ([arXiv:2010.15258](https://arxiv.org/abs/2010.15258), [arXiv:2110.01763](https://arxiv.org/abs/2110.01763)); Żelasko, P. et al. (2021), *Lhotse* ([arXiv:2110.12561](https://arxiv.org/abs/2110.12561)); Saeki, T. et al. (2022), *UTMOS* ([arXiv:2204.02152](https://arxiv.org/abs/2204.02152)); Bain, M. et al. (2023), *WhisperX* ([arXiv:2303.00747](https://arxiv.org/abs/2303.00747)); Lu, W.-T. et al. (2023), *BS-RoFormer* ([arXiv:2309.02612](https://arxiv.org/abs/2309.02612)); Iashin, V. et al. (2024), *Synchformer* ([arXiv:2401.16423](https://arxiv.org/abs/2401.16423)); Shumailov, I. et al. (2024), *AI models collapse when trained on recursively generated data*, *Nature* 631:755–759 ([DOI:10.1038/s41586-024-07566-y](https://doi.org/10.1038/s41586-024-07566-y)); Medennikov, I. et al. (2025), *Streaming Sortformer* ([arXiv:2507.18446](https://arxiv.org/abs/2507.18446)); Qwen-Audio-3.1-Captioner (2026, [arXiv:2612.14740](https://arxiv.org/abs/2612.14740)).
4. **Four-Modality Pretraining Curricula and Anti-Forgetting Flagship Systems**: Gemini Team (2024/2025), *Gemini 1.5 / 2.5* ([arXiv:2403.05530](https://arxiv.org/abs/2403.05530), [arXiv:2507.06261](https://arxiv.org/abs/2507.06261)); Défossez, A. et al. (2024), *Moshi* ([arXiv:2410.00037](https://arxiv.org/abs/2410.00037)); Held, W. et al. (2024), *DiVA* ([arXiv:2410.02678](https://arxiv.org/abs/2410.02678)); Zeng, A. et al. (2024), *GLM-4-Voice* ([arXiv:2412.02612](https://arxiv.org/abs/2412.02612)); Abouelenin, A. et al. (2025), *Phi-4-Multimodal* ([arXiv:2503.01743](https://arxiv.org/abs/2503.01743)); Xu, J. et al. (2025), *Qwen2.5-Omni / Qwen3-Omni* ([arXiv:2503.20215](https://arxiv.org/abs/2503.20215), [arXiv:2509.17765](https://arxiv.org/abs/2509.17765)); KimiTeam (2025), *Kimi-Audio* ([arXiv:2504.18425](https://arxiv.org/abs/2504.18425)); Lu, K.-H. et al. (2025), *DeSTA2.5-Audio* ([arXiv:2507.02768](https://arxiv.org/abs/2507.02768)); Xiaomi MiMo-Audio Core Team (2025), *MiMo-Audio* ([arXiv:2512.23808](https://arxiv.org/abs/2512.23808)); Qwen Team (2026), *Qwen3.5-Omni* ([arXiv:2604.15804](https://arxiv.org/abs/2604.15804)); Cui, J. et al. (2026), *MiniCPM-o 4.5* ([arXiv:2604.27393](https://arxiv.org/abs/2604.27393)).
