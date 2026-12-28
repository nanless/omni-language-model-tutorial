# Chapter 11: Audio Data Engineering, Dataset Curation, and Multimodal Pretraining

🌐 [简体中文](../chapters/11_data-engineering-and-multimodal-pretraining.md) ｜ **English**

> **Estimated Reading Time**: **35 minutes** for the first pass (read §11.1–§11.5 and work through every integer mental-math check); **55 minutes** for a deep dive (expand the collapsible derivations and run `toy 08` and `Sim-09`).
>
> **Skip-to-Audio-Delta (for LLM Engineers)**: If you already know Chinchilla scaling laws, MinHash deduplication, and `varlen` packing for text pretraining, focus on **four audio-specific deltas** and skim the shared plumbing:
>
> - **Delta 1 (§11.1)**: A `50 Hz` 8-codebook codec inflates 10 seconds of speech by **114×** over text. Cold-starting a speech LM pays a steep compute tax, so production systems rely on **text-backbone initialization, low-frame-rate semantic codebooks, and forward-KL distillation**.
> - **Delta 2 (§11.2)**: Open audio carries a **four-layer license taint chain**. An `MIT` repository does not make teacher weights or upstream raw recordings commercially clean; mixing even 1% non-commercial audio taints the resulting weights.
> - **Delta 3 (§11.3–§11.4)**: Curation must separate background music and avoid over-strict DNSMOS pruning. Deduplication requires **acoustic MinHash LSH plus speaker-disjoint splits**, and synthetic speech pools need **`25%–50%` human anchors** to block multi-generation prosody collapse.
> - **Delta 4 (§11.5)**: In four-modality training, video can claim over 90% of tokens and drown out text and audio. Reweight losses by $\sqrt{N_m}$ and hold roughly **`50%` pure-text replay** when unfreezing the backbone in Stage 2.

The first ten chapters covered acoustic front-ends, discrete neural codecs, multistream backbones, and real-time voice interaction. In industrial deployments, however, the real gap in capability ceilings and commercial legality comes from **data engineering, license governance, and multimodal pretraining schedules**. Take one 30-second web podcast clip: five seconds of intro music, crosstalk in the middle, trailing silence, and `MIT` code wrapped around `CC-BY-NC-4.0` audio. Feeding it straight to GPUs hits five reefs in order: 114× token inflation (§11.1), non-commercial taint (§11.2), padding and noise waste (§11.3), repost leakage and synthetic prosody collapse (§11.4), and four-modality imbalance plus text forgetting (§11.5).

> **Resource Map** (**Gate 2b**; builds on Chapters 0, 2–3, and 6): Code lives under the legacy path `codes/chapters/ch09/`. Per-corpus hours and license ledgers for all 88 datasets live in the [Ecosystem Dashboard](../site_en/ecosystem.html#tab-sota) and [HB-06 §1](../codes/chapters/ch00/research_en/06_benchmarks_errata_and_licenses.md#sec-1). Multi-GPU training and curation scripts live in [HB-03 §4](../codes/chapters/ch00/research_en/03_training_sft_and_rl_recipes.md#sec-4) and [HB-07 Workshop 3](../codes/chapters/ch00/research_en/07_capstone_voice_agent_and_omni_sft.md#ws-03).

### Chapter Quick Index

| Chapter Highlight | Core Equations | Figures & Practice |
|---|---|---|
| Scaling laws and cross-modal distillation ([§11.1](#sec-11-1)) | Eqs. (11-1)–(11-2) | Fig. 155, `E11-01` |
| Corpus pillars, four-layer licensing, and curation/packing ([§11.2–§11.3](#sec-11-2)) | Eqs. (11-3)–(11-4) | Fig. 11-SVG-1, Fig. 11-ARCH-1, Fig. 54, Fig. 148, `E11-02`/`04`/`08` |
| Acoustic LSH, AV sync, and synthetic collapse defenses ([§11.4](#sec-11-4)) | Eqs. (11-5)–(11-7) | Fig. 156, `toy 08`, `E11-03`–`06` |
| Five-stage curriculum, loss balancing, and text replay ([§11.5](#sec-11-5)) | Eqs. (11-8)–(11-9), (11-11)–(11-12) | Fig. 122, Fig. 55, Sim-09, `E11-07`/`08` |

---

<a name="sec-11-1"></a>

## 11.1 Speech and Omni-Modal Pretraining Scaling Laws and Data Bottlenecks

In pure-text LLMs, scaling parameters and tokens buys emergent reasoning along smooth power laws. Skip text and pretrain a **textless speech language model** from scratch on discrete acoustic tokens, and compute efficiency hits a wall.

<a name="sec-11-1-1"></a>

### 11.1.1 How Much Extra Compute Does a Textless Speech Model Pay?

Ten seconds of spoken English map to roughly 35 text subwords. Run that same 10-second clip through a `50 Hz` 8-layer residual vector quantization (RVQ) codec, and it explodes into `50 × 8 × 10 = 4,000` acoustic tokens—**114× longer** than text. Extrapolations by Cuervo and Marxer (`arXiv:2404.00685`) on BLiMP syntax and Topic/Story Cloze semantics show that matching text-model linguistic performance can demand up to roughly 1,000× more training compute for a textless speech LM, depending on the task and target score.

The physical cause is simple. Text encodes mostly lexical meaning, while acoustic codes also carry speaker timbre, room reverb, pauses, and pitch. Compute the share of acoustic bits carrying linguistic semantics $\eta_{\mathrm{sem}}$, convert raw acoustic token budget $D_{\mathrm{raw}}$ into effective semantic reading volume $D_{\mathrm{sem}} = D_{\mathrm{raw}}\eta_{\mathrm{sem}}$, and plug it into the Chinchilla law to obtain an **effective information-discount model** for fixed-compute comparison:

$$
L_{\mathrm{speech}}(N, D_{\mathrm{raw}}) = E + A N^{-\alpha} + B \bigl(D_{\mathrm{raw}}\,\eta_{\mathrm{sem}}\bigr)^{-\beta}, \qquad
\eta_{\mathrm{sem}} = \frac{H_{\mathrm{text}}}{f_r \cdot Q_{\mathrm{eff}} \cdot \log_2 V}
\tag{11-1}
$$

Here $N$ is the parameter count, and $E, A, B, \alpha, \beta$ are Chinchilla floor and scaling constants (typically $E=1.69, A=406.4, B=410.7, \alpha=0.34, \beta=0.28$). The numerator $H_{\mathrm{text}}$ is spoken lexical entropy rate (roughly `30 bit/s` for English), and the denominator $f_r \cdot Q_{\mathrm{eff}} \cdot \log_2 V$ is codec bitrate (frame rate × effective autoregressive codebooks × bits per token). Its inverse $\kappa = 1/\eta_{\mathrm{sem}}$ is the dilution multiplier.

> **Quick Mental Math (Bitrate Dilution Tax)**: Anchor on **`30 bit/s`** for spoken English semantics and price three codecs in your head:
>
> - **`50 Hz` 8-codebook RVQ** (`V = 1024`, `10 bit/token`): bitrate is $50 \times 8 \times 10 = \mathbf{4{,}000\ bit/s}$, semantic share is $30 / 4000 \approx \mathbf{0.75\%}$, and dilution exceeds **133×**.
> - **`12.5 Hz` 8-codebook Mimi** (`V = 2048`, `11 bit/token`): bitrate is $12.5 \times 8 \times 11 = \mathbf{1{,}100\ bit/s}$, semantic share is **`2.7%`**, and dilution drops to **37×**.
> - **`12.5 Hz` single-codebook semantic stream** (`V = 2048`): bitrate is $12.5 \times 11 \approx \mathbf{138\ bit/s}$, semantic share jumps to **`22%`**, and dilution falls under **5×**—nearly 30× lighter than `50 Hz` 8-codebook RVQ.

At a fixed compute budget of $C = 10^{21}\ \mathrm{FLOPs}$ (`E11-01`), severe dilution forces the optimizer to spend almost everything reading long acoustic sequences. Imagine studying for an exam with fixed hours while someone pads your textbook to 133× its original length: just to finish one pass, you slash your working capacity by nine-tenths. Optimal model size $N^*$ shrinks from **`1.82 B`** (pure text) to **`0.20 B`** (roughly **9× smaller**), and converged loss stalls at `3.04` versus `2.33` for text. Note the boundary: when a system predicts residual codebooks in parallel through a lightweight Depth Transformer, the main backbone no longer pays $6 N D_{\mathrm{raw}}$ on flattened residual streams, reducing the dilution tax.

<details data-pdf-mode="open-compact">
<summary>Expand Derivation: KKT Optimal Allocation Under Dilution and Degenerate Limits (Eq. 11-1)</summary>

Let $\kappa = 1/\eta_{\mathrm{sem}}$ and $D_{\mathrm{sem}} = D_{\mathrm{raw}} / \kappa$. Substituting into Eq. `(11-1)` gives an effective data constant $B_{\mathrm{eff}} = B\kappa^\beta$. Under fixed compute $C = 6 N D_{\mathrm{raw}}$, substitute $D_{\mathrm{raw}} = C / (6N)$ and set $\mathrm{d}L / \mathrm{d}N = 0$ to obtain $\alpha A (N^*)^{-\alpha} = \beta B_{\mathrm{eff}} (D_{\mathrm{raw}}^*)^{-\beta}$.

Combining with $N^* D_{\mathrm{raw}}^* = C/6$ yields $N^* \propto \kappa^{-\beta / (\alpha + \beta)}$ and $D_{\mathrm{raw}}^* \propto \kappa^{+\beta / (\alpha + \beta)}$. For $\alpha = 0.34, \beta = 0.28$ ($\beta/(\alpha+\beta) \approx 0.45$), dilution $\kappa = 133$ gives $133^{-0.45} \approx 0.11$, shrinking $N^*$ by ~9×. Degenerate limits: $\kappa = 1$ recovers the pure-text Chinchilla law exactly, and $N^* \to 0$ as $\kappa \to \infty$.

</details>

<a name="sec-11-1-2"></a>

### 11.1.2 Text-Backbone Initialization, Word-Level Interleaving, and Forward-KL Distillation

The industry route around textless cold-start taxes combines **pretrained text-backbone initialization**, low-frame-rate semantic compression, and speech-text interleaving. Three early milestones set this pattern: **TWIST** (`arXiv:2305.13009`) showed that text warm-starting beats cold-start speech LMs at matched compute. Next, **AudioPaLM** (`arXiv:2306.12925`) merged text and discrete audio in one backbone to transfer multilingual priors. Finally, **Spirit LM** (`arXiv:2402.05755`) alternated word-aligned text and speech spans (such as `[TXT: The] [AUD: u_41, u_19]`) so reading and listening share one reasoning circuit.

Recent data-centric distillation compresses audio sample needs even further: **SpeLangy** (`arXiv:2510.20860`) achieved a `51.8%` average across three spoken QA benchmarks with a 3.8B model, outperforming 10.5B Kimi-Audio (`41.6%`). Meanwhile, **SALAD** (`arXiv:2510.13632`) paired active sample selection with cross-modal teacher distillation to match comparator understanding using less than one-tenth the public speech volume.

| Paradigm (1-2-1 Compact Card) | Core Mechanism | Two Key Gains / Budgets | One Failure Boundary |
|---|---|---|---|
| **AudioPaLM** (`2306.12925`) | Merges text and w2v-BERT/AudioLM acoustic tokens into one PaLM-2 vocabulary | Inherits multilingual translation priors; preserves speaker timbre in zero-shot speech translation | `25–50 Hz` frame rates still inflate long-audio memory overhead |
| **Spirit-LM** (`2402.05755`) | Interleaves text and HuBERT acoustic/prosodic units at word boundaries (`[TXT][AUD]`) | Unifies reading and listening circuits; Expressive variant transfers pitch and emotion style | Relies on forced word alignment, which breaks during overlapped speech |
| **SALAD** (`2510.13632`) | Actively selects high-entropy samples via a frozen text teacher for forward-KL distillation | Matches comparator understanding with `< 1/10` public speech volume via smooth soft gradients | Setting $\lambda_{\mathrm{ce}}=0$ on transcript-only distillation drops sarcasm and ambient cues |

Why does forward-KL distillation beat one-hot cross-entropy so decisively? Given `"The capital of France is ___"`, a hard label supplies one bit (`[1, 0, 0, 0]`), whereas a frozen text teacher outputs a rich soft distribution such as `[0.92, 0.04, 0.02, 0.02]`. Forward KL weights each token's log-ratio gap by the teacher's probability $p_{\mathrm{LLM}}(v)$: whenever the audio student under-predicts a word the text teacher values, the penalty rises sharply and pulls the entire student distribution into alignment:

$$
\mathcal{L}_{\mathrm{SALAD}}(\theta)
= \mathbb{E}_{(x_a, x_t, y) \sim \mathcal{B}_{\mathrm{active}}}\!\left[
D_{\mathrm{KL}}\!\left(p_{\mathrm{LLM}}(\cdot \mid x_t)\,\Big\|\,p_\theta(\cdot \mid x_a)\right)
+ \lambda_{\mathrm{ce}}\,\mathcal{L}_{\mathrm{CE}}(\theta; x_a, y)
\right]
\tag{11-2}
$$

Here $\mathcal{B}_{\mathrm{active}}$ is an uncertainty-selected batch of audio-transcript pairs $(x_a, x_t)$ with next-token target $y$. The distribution $p_{\mathrm{LLM}}(\cdot \mid x_t)$ comes from the frozen text teacher, $p_\theta(\cdot \mid x_a)$ is the trainable audio student, and $\lambda_{\mathrm{ce}} \ge 0$ (typically `0.25`) balances distillation against supervised cross-entropy $\mathcal{L}_{\mathrm{CE}}$.

> **Quick Mental Math (Logit Gradient of Forward KL)**: Over a 4-word vocabulary `[Paris, Lyon, located, other]`, let the teacher give `[0.92, 0.04, 0.02, 0.02]` and the student give `[0.60, 0.25, 0.10, 0.05]`. The forward-KL gradient with respect to student logits is simply **`student − teacher`**, yielding `[-0.32, +0.21, +0.08, +0.03]`. It pushes `Paris` up strongly while easing `Lyon` back toward `0.04` instead of crushing every plausible runner-up to zero. Watch the boundary: if $\lambda_{\mathrm{ce}} = 0$ and the transcript $x_t$ strips out sarcasm, emphasis, or ambient sound, pure forward KL forces the student to imitate a deaf text teacher—so always keep a supervised audio term.

<details data-pdf-mode="open-compact">
<summary>Expand Derivation: Forward-KL Logit Gradient vs. Reverse KL (Eq. 11-2)</summary>

Expand $D_{\mathrm{KL}}(p_{\mathrm{LLM}} \| p_\theta) = \sum_v p_{\mathrm{LLM}}(v)\ln p_{\mathrm{LLM}}(v) - \sum_v p_{\mathrm{LLM}}(v)\ln p_\theta(v)$. The first term does not depend on student logits $\mathbf{z}_s$. Differentiating gives $\nabla_{\mathbf{z}_s} D_{\mathrm{KL}} = \mathbf{p}_\theta - \mathbf{p}_{\mathrm{LLM}}$, matching the form of cross-entropy gradient $\mathbf{p}_\theta - \mathbf{e}_y$ with a dense teacher vector replacing the one-hot target. Production pipelines favor forward KL over reverse KL $D_{\mathrm{KL}}(p_\theta \| p_{\mathrm{LLM}})$ because forward KL is mass-covering across valid continuations, whereas reverse KL collapses onto a single mode.

</details>

![Figure 155: Speech vs. text pretraining compute scaling tax (dilution 1× to 133.33×), optimal parameter shrinkage under fixed FLOPs, and text-initialized interleaving gains](../figures_en/fig155_ch09_scaling_laws_bit_penalty.png)

In Figure 155(a), raising dilution $\kappa$ from `1×` (text) to `133×` (`50 Hz` 8-codebook speech) at $C = 10^{21}\ \mathrm{FLOPs}$ shrinks optimal model size $N^*$ to `0.11×` (`1.82 B → 0.20 B`) and stalls loss at `3.04`. Panel `(b)` contrasts that cold-start compute tax against the efficiency leap from text initialization and interleaved distillation. Skip textless cold starts in production and standardize on text-backbone init, low-rate semantic streams, and forward-KL distillation.

---

<a name="sec-11-2"></a>

## 11.2 Flagship Open Corpus Pillars and Four-Layer License Governance

Before tuning a single hyperparameter, pretraining teams must assemble clean corpora by functional role and defend a four-layer licensing boundary. Per-corpus hours, language coverage, release versions, and granular license ledgers for all **88 open audio and multimodal corpora** are maintained in the **[Ecosystem Dashboard](../site_en/ecosystem.html#tab-license)** and **[HB-06 §1](../codes/chapters/ch00/research_en/06_benchmarks_errata_and_licenses.md#sec-1)**. This section distills the five corpus pillars and recurring ingestion traps.

<a name="sec-11-2-1"></a>

### 11.2.1 Five Corpus Pillars and High-Frequency Ingestion Traps

Think of an omni-modal pretraining data stack as a **five-group balanced diet**. Multilingual broadband staples establish coverage, read and spontaneous speech teach fluent cadence and paralinguistics, and environmental plus dialogue chain-of-thought corpora unlock cross-modal reasoning:

| Corpus Pillar Role | Core Capability Contribution | Representative Open Ecosystems (Ledgers in [Ecosystem Dashboard](../site_en/ecosystem.html#tab-license)) |
|---|---|---|
| **1. Multilingual & Broadband Base** | Broad acoustic coverage across dozens to hundreds of languages | **YODAS v3** (`2609.29448`), **Granary** (`2505.13404`), **Common Voice** (`1912.06670`) |
| **2. Long-Context Read & Commercial Speech** | Punctuated long-context prosody and commercially safe spoken fluency | **LibriHeavy** (`2309.08105`), **Emilia-YODAS** (`2501.15907`), **The People's Speech** (`2111.09344`) |
| **3. Full-Duplex, Podcasts & Paralinguistics** | Natural barge-ins, laughter, sighs, and long dual-speaker rhythm | **Emilia2** (`2611.13614`), **DuplexChat** (`2607.04941`), **NonSpeech7k** (DOI `10.1049/sil2.12233`), **SynParaSpeech** (`2509.14946`) |
| **4. Sound Events & Long-Audio Reasoning** | 30-second to 10-minute cross-event understanding and audio captioning | **AudioSetCaps** (`2411.18953`), **AudioSkills-XL** & **LongAudio-XL** (Audio Flamingo 3, `2507.08128`) |
| **5. Dialogue CoT & Omni Instructions** | Bridges into Stage 4 instruction following and prosodic chain of thought | **COT-TTS** (`2609.22697`), **Audio-CoT** (`2501.07246`), **OmniInstruct** (`2409.15272`), **UltraVoice** (`2510.22588`) |

Three subtle traps repeatedly derail real ingestion jobs:

- **Mixed-license repositories**: `Emilia-YODAS` (`CC-BY-4.0`) shares a repository with non-commercial `Emilia` (`CC-BY-NC-4.0`); restrict downloads strictly to the `Emilia-YODAS/` subdirectory. Likewise, `The People's Speech` mixes `CC-BY-SA-4.0` entries that must be stripped item by item.
- **Hidden non-commercial sources and link rot**: `WavCaps` contains non-commercial BBC Sound Effects items that must be filtered via `source_license`. YouTube-backed datasets like `AudioSet` and `AudioSetCaps` already suffer `15%–25%` link rot, so pin manifest SHA-256 hashes and log realized clip counts.
- **Gated ethical and domain corpora**: Clinical datasets like **SAP** (`2507.22047`), bioacoustics like **BirdSet** (`2403.10380`), and **Seamless Interaction** (`2506.22554`) must stay physically isolated from general commercial pools.

<a name="sec-11-2-2"></a>

### 11.2.2 Four-Layer License Governance and Speaker Consent Provenance

The most dangerous compliance trap in open audio is **an `MIT` or `Apache-2.0` code repository sitting on top of non-commercial audio splits or restricted teacher weights**. Extending Chapter 1 §1.4.5 and [HB-06 §3](../codes/chapters/ch00/research_en/06_benchmarks_errata_and_licenses.md#sec-3), every ingested shard must clear four hard gates—any `NC`, `ND`, `GPL-3.0`, `AGPL-3.0`, or unknown tag blocks commercial ingestion:

1. **L1 Curation and training code license**: Tools like `Emilia-Pipe` (`MIT`) and `Lhotse` (`Apache-2.0`) are permissive, but permissive scripts never launder restricted data.
2. **L2 Teacher pseudo-labeling and preprocessing weights**: Commercial pipelines should prefer `Streaming Sortformer v2` (`2507.18446`, `CC-BY-4.0`) or `pyannote/speaker-diarization-3.1` (`MIT`), avoiding legacy non-commercial offline weights.
3. **L3 Upstream raw audio and label split license**: Original `Emilia` and Meta `EARS` (`2406.06185`, `CC-BY-NC-4.0`) propagate non-commercial constraints into pretrained weights. Multi-source mixing follows logical-AND weakest-link taint: one non-commercial shard invalidates the commercial cleanliness of the entire checkpoint (see full ledgers and `E11-04` in the [Ecosystem Dashboard](../site_en/ecosystem.html#tab-license)).
4. **L4 Speaker informed consent and withdrawal index**: A permissive file license does not automatically grant voice-cloning rights. Bind every shard manifest to a consent proof and withdrawal identifier:

```json
{"license_layers": {"code": "Apache-2.0", "teacher_weights": "Apache-2.0", "raw_audio_split": "CC-BY-4.0", "consent_proof": "demo-consent-001"}}
```

A clean commercial starting stack—verifying every shard individually—pairs `LibriHeavy` / `LibriSpeech` (`CC-BY-4.0`) for long-context reading, isolated `Emilia-YODAS/` + `Common Voice` (`CC0-1.0`) + `Granary` for multilingual speech, and `UltraVoice` (`MIT`) + `VoiceAssistant-400K` (`Apache-2.0`) for style-controlled SFT.

---

<a name="sec-11-3"></a>

## 11.3 Industrial Wild-Audio Curation Funnel and Streaming Packing Infrastructure

> **Minimal Operational Metrics Box (Full Definitions in [Chapter 15 §15.2](15_evaluation-benchmarks-selection.md#sec-15-2))**
>
> - **Clipping rate ($\downarrow$)**: Fraction of waveform samples hitting amplitude rails; **overlap rate ($\downarrow$)**: fraction of duration with simultaneous speakers.
> - **SNR ($\uparrow$)**: $10\log_{10}(P_{\mathrm{sig}}/P_{\mathrm{noise}})$ in `dB`—`10 dB` is a `10×` speech-power entry floor, `20 dB` is quiet indoor speech, and `30 dB+` approaches studio quality.
> - **DNSMOS / UTMOS ($\uparrow$)**: Reference-free perceptual quality proxies (`1–5`) valid only for same-version relative comparisons, never as substitutes for human blind listening; **WER ($\downarrow$)**: normalized word error rate.

<a name="sec-11-3-1"></a>

### 11.3.1 Six-Stage Wild-Audio Curation Architecture

Web podcasts and video soundtracks are packed with background music, crosstalk, hum, broken containers, and ASR repetition hallucinations. **Emilia-Pipe** (`arXiv:2407.05361`) and its long-audio successor **Emilia2** (`arXiv:2611.13614`) established a six-stage cascaded curation funnel:

1. **Format and loudness standardization (`S1`)**: Resample and decode to a uniform target (such as `24 kHz` mono or `44.1/48 kHz`), normalize loudness to `-23 LUFS`, and reject corrupt streams or clips with clipping rate $\ge 0.1\%$.
2. **Music and vocal source separation (`S2`)**: Strip background music (BGM) using **BS-RoFormer** (`arXiv:2309.02612`), rescuing rich conversational podcasts that raw SNR gates would discard.
3. **Speaker diarization and crosstalk removal (`S3`)**: Isolate single-speaker turns using commercially clean **`Streaming Sortformer v2`** (`2507.18446`) or **`pyannote.audio 3.1`** (`1911.01255`), dropping segments with `> 20%` overlap.
4. **Fine-grained VAD segmentation (`S4`)**: Cut along natural pauses into **3–30 s** training windows (or 1–5 min for long-form podcasts), stripping long leading/trailing silences and isolated coughs.
5. **Reference-free acoustic quality gating (`S5`)**: Filter with **DNSMOS** (`2010.15258` / `2110.01763`), **UTMOS** (`2204.02152`), and SNR. The pretraining sweet spot sits at $\mathrm{DNSMOS\ OVRL} \ge \tau_{\mathrm{dns}} = 3.0$ and $\mathrm{SNR} \ge 10\text{–}15\ \mathrm{dB}$.
6. **Multi-ASR cross-check and hallucination filtering (`S6`)**: Run **WhisperX** (`2303.00747`) for word-level alignment; on high-value pools, compare two ASR backends to catch silence-loop hallucinations and impossible speaking rates.

Let raw ingested duration be $H_0$, let stage $k$ pass fraction $r_k \in [0, 1]$ of surviving duration, and let $\mathcal{S}_6$ be the final set of surviving clips with true clean indicator $c_i \in \{0, 1\}$. Surviving clean duration and residual contamination obey:

$$
H_{\mathrm{clean}} = H_0 \prod_{k=1}^{6} r_k, \qquad
\mathrm{Contam}_6 = 1 - \frac{1}{|\mathcal{S}_6|}\sum_{i \in \mathcal{S}_6} c_i
\tag{11-3}
$$

Here $H_{\mathrm{clean}}$ is net surviving duration after all six stages, $r_k$ is each stage's conditional survival ratio, $|\mathcal{S}_6|$ is the surviving clip count, and $\mathrm{Contam}_6$ is the remaining noisy fraction.

> **Quick Mental Math (Multiplicative Funnel Loss)**: Suppose five sequential quality gates each look generous, keeping **`80%`** of audio and trimming only 20%. How much survives all five? Multiply straight through:
> $$0.8 \times 0.8 = 64\% \;\to\; 0.8^3 \approx 51\% \;\to\; 0.8^4 \approx 41\% \;\to\; 0.8^5 \approx \mathbf{33\%}$$
> **One million raw hours enter, and roughly 330,000 hours come out.** Real six-stage runs typically retain `25%–36%` (`E11-02` turns `500k h` into roughly `180k h`), so budget **3–4× raw crawl overhead** up front. In production, place cheap acoustic quality gates ahead of GPU-heavy ASR to avoid transcribing garbage tracks.

![Figure 11-SVG-1: Six-stage wild-audio curation funnel and the DNSMOS paralinguistic over-pruning elbow](../figures_en/svg/svg_ch11_data_funnel.svg)

In Figure 11-SVG-1(a), `1M h` of raw crawl drops through `S1–S6` to **`361k h` (`36.1%`)**, then passes an independent `S7` MinHash/LSH deduplication pass (`×80%`) to store **`288k h` (`28.8%`)**. Panel `(b)` exposes $\tau_{\mathrm{dns}} = 3.5$ as the over-pruning elbow: tightening the gate from `3.0` to `3.5` trims residual noise by only `5.4 pp` while slashing emotional, laughing, and natural-breath paralinguistic survival to **`31%` (a `52 pp` collapse)**. Split the threshold by track—hold `2.8–3.2` (default `3.0`) for general pretraining, and relax to `2.6` with ASR confidence plus human spot-checks for expressive and duplex pools.

**Comparative Audio Set 1: Noisy Clipped Web Audio vs. Clean Reference (lower volume before playback)**. The [generation script](../codes/chapters/ch09/examples/generate_ch09_audio.py) pairs a clean female reference with a noisy version mixing cafe chatter, piano BGM, `60 Hz` hum, and hard clipping at shared gain `1.46` ([`MANIFEST.json`](../codes/chapters/ch09/audio/MANIFEST.json)):

| Audio Clip (`16 kHz` Mono) | Duration | Listening Cues & Acoustic Measurements |
|---|---:|---|
| [ch09_wild_noisy_bgm_clipped.wav](../codes/chapters/ch09/audio/ch09_wild_noisy_bgm_clipped.wav) | `3.20 s` | `0.26–2.18 s` speech masked by BGM and crowd noise (SNR `-2.2 dB`, `0.92%` clipping); `2.18–3.20 s` pure noise tail |
| [ch09_emilia_cleaned_speech.wav](../codes/chapters/ch09/audio/ch09_emilia_cleaned_speech.wav) | `1.92 s` | `0.00–1.92 s` clean female reference (SNR `44.5 dB`); compare consonant onsets and formant clarity |

<a name="sec-11-3-2"></a>

### 11.3.2 Yield-vs-Purity Elbow Under Noisy Perceptual Proxies

DNSMOS and UTMOS are noisy estimators of human judgment. Model a clip's latent quality as $q_i$ and its proxy reading as $\hat{q}_i = q_i + \epsilon_i$, where $\epsilon_i \sim \mathcal{N}(0, \sigma_q^2)$ (typically $\sigma_q \approx 0.18$). By symmetry of the standard normal CDF $\Phi$, a clip clears threshold $\tau_{\mathrm{dns}}$ (subscripted to distinguish it from flow time $\tau \in [0, 1]$) with probability $\Phi\bigl((q_i - \tau_{\mathrm{dns}})/\sigma_q\bigr)$. Combining the pre-gate clean prior $\pi_c$ with class-conditional pass rates $\mu_1, \mu_0$ gives posterior corpus purity:

$$
\begin{aligned}
P(\hat{q}_i \ge \tau_{\mathrm{dns}} \mid q_i) &= \Phi\!\left(\frac{q_i - \tau_{\mathrm{dns}}}{\sigma_q}\right), \quad
\mu_y(\tau_{\mathrm{dns}}) \triangleq \mathbb{E}\!\left[\Phi\!\left((q - \tau_{\mathrm{dns}})/\sigma_q\right) \mid c = y\right],\ y \in \{0, 1\}, \\
\mathrm{Prec}(\tau_{\mathrm{dns}}) &= \frac{\pi_c\,\mu_1(\tau_{\mathrm{dns}})}{\pi_c\,\mu_1(\tau_{\mathrm{dns}}) + (1 - \pi_c)\,\mu_0(\tau_{\mathrm{dns}})}
\end{aligned}
\tag{11-4}
$$

Here $\Phi(\cdot)$ is the standard normal CDF, $y=1$ denotes truly clean clips, $y=0$ denotes noisy clips, $\pi_c$ is the clean prior entering `S5`, and $\mathrm{Prec}(\tau_{\mathrm{dns}}) \in [0, 1]$ is the clean precision of the accepted pool.

Consider a warm, expressive voice with true quality $q = 3.2$ under proxy noise $\sigma_q \approx 0.18$. At $\tau_{\mathrm{dns}} = 3.0$, it sits more than $+1\sigma_q$ above the bar and passes **`87%`** of the time. Raise the bar blindly to `3.5`, and it falls nearly $1.7\sigma_q$ below the threshold: pass rate plunges below **`5%`** (over `95%` wrongly discarded). Across a full batch ($\pi_c = 65\%$), raising $\tau_{\mathrm{dns}}$ from `3.0` to `3.5` lifts purity by only `+3.5 pp` (`96.3% → 99.8%`) while slashing clean recall by `39 pp` (`95.1% → 56.0%`). Worse still, systematic negative scorer bias against whispers, deep male voices, or regional accents can wipe out entire speaker cohorts without visibly hurting aggregate purity.

<details data-pdf-mode="open-compact">
<summary>Expand Derivation: Gaussian Population Marginalization and Degenerate Limits (Eq. 11-4)</summary>

When clean and noisy latent qualities follow $\mathcal{N}(m_y, s_y^2)$ independently of proxy jitter $\epsilon \sim \mathcal{N}(0, \sigma_q^2)$, variances add as $s_y^2 + \sigma_q^2$, giving closed-form pass rates $\mu_y(\tau_{\mathrm{dns}}) = \Phi\bigl((m_y - \tau_{\mathrm{dns}})/\sqrt{s_y^2 + \sigma_q^2}\bigr)$. Degenerate limits: $\sigma_q \to 0^+$ recovers an exact noiseless cutoff; $\sigma_q \to \infty$ drives $\mu_1 = \mu_0 = 0.5$ and $\mathrm{Prec}(\tau_{\mathrm{dns}}) \equiv \pi_c$, destroying all filtering power.

</details>

![Figure 54: Emilia-Pipe six-stage survival rates, residual noise decay, and DNSMOS threshold sweep](../figures_en/fig54_ch11_emilia_data_funnel.png)

Figure 54 (seed `2026`, `4,000` simulated clips) reproduces the original Emilia-Pipe stage order (`S5` ASR before `S6` DNSMOS), which commutes by set intersection with the compute-saving production order and yields identical final survival. In panel `(a)`, `S1 → S2` trims survival slightly (`95.4% → 92.5%`) while lifting mean SNR from `13.1 dB` to `16.3 dB`. In panel `(b)`, raising $\tau_{\mathrm{dns}}$ from `2.5` to `3.0` trims survival gently (`39.8% → 36.2%`) while reaching `98.6%` purity; past `3.5` lies a sharp cliff, with survival collapsing to `4.2%` at `4.0`.

<a name="sec-11-3-3"></a>

### 11.3.3 Sequential Shard Streaming, Dynamic Bucketing, and Pad-Free Sequence Packing

Million-hour curated corpora span tens to hundreds of TiB. Pointing a standard `DataLoader` at loose `.wav` files slams straight into two systems walls: **POSIX random-metadata IOPS** and **heterogeneous padding waste**.

- **Sequential `.tar` shards break the IOPS wall (`E11-08`)**: Reading `100,000` loose `256 KiB` clips (`~24.4 GiB`) with 3 metadata lookups per file on a `3,000 IOPS` disk stalls for **`100 s`** just opening files, pinning throughput at `250 MiB/s`. Packing 1,000 clips per sequential `.tar` shard via **WebDataset / Lhotse Shar** (`arXiv:2110.12561`) cuts metadata lookups **3,000×**, slashing wall time to **`20.9 s`** and unlocking **`1,197 MiB/s`** (**`4.8×` faster**). Keep shards balanced: tiny shards (`< 10` clips) regress to the IOPS wall, while multi-GiB shards weaken multi-GPU shuffling.
- **Quick mental math on padding waste and `varlen` packing**: Take four clips of durations **`[4 s, 6 s, 5 s, 40 s]`**. Naive padding stretches all four to `40 s` (`4 × 40 = 160 s` total) even though valid audio is only `4 + 6 + 5 + 40 = 55 s`—a massive **`66%` `<PAD>` waste** and nearly **`4×` quadratic self-attention overhead**. **FlashAttention `varlen` packing** concatenates the four clips into one 1D stream, passes an integer boundary array `cu_seqlens`, and resets RoPE per segment. On the 512 heavy-tailed clips in `E11-08`, `varlen` cuts padding waste from `69.4%` to **`2.2%`** and accelerates attention **`6.6×`**. **Hard red line**: omit `cu_seqlens` on packed `[A(4), B(3), C(3)]`, and token `B0` leaks **`4/5 = 80%`** of its attention onto unrelated clip `A` (`C0` leaks **`7/8 = 87.5%`**), causing severe cross-utterance timbre bleed.

![Figure 148: Pad-free sequence packing and cu_seqlens block-diagonal causal attention masking against cross-utterance bleed](../figures_en/fig148_concept_packing_block_diag_mask.png)

Figure 148(a) shows gray `<PAD>` tokens devouring nearly 70% of compute in heavy-tailed batches. Panel `(b)` packs three clips into one dense 1D stream governed solely by `cu_seqlens = [0, 4, 7, 10]` with per-segment RoPE resets, while panel `(c)` displays the `10×10` block-diagonal mask whose green lower triangles permit intra-clip attention and red cross-clip blocks stay sealed at $-\infty$.

![Figure 11-ARCH-1: WebDataset to Lhotse varlen dynamic packing and five-stage multimodal pretraining freeze/unfreeze routing](../figures_en/svg/svg_arch_ch11_lhotse_varlen_5stage_pretrain.svg)

**Clean handoff from Figure 11-SVG-1 (zero duplicate funnel)**: Whereas Figure 11-SVG-1 (`svg_ch11_data_funnel.svg`) handles `S1–S7` wild-audio curation and deduplication, Figure 11-ARCH-1 picks up the curated archive directly. Its left half traces sequential WebDataset `.tar` shards (1,000 clips/shard, cutting IOPS `3,000×` to `1.2 GiB/s`), Lhotse 8-bucket dynamic sampling, and FlashAttention `varlen` + `cu_seqlens` (cutting padding from `69.4%` to `2.2%`). Its right half hands straight into §11.5's five-stage freeze/unfreeze curriculum—locking the text backbone in Stage 1, locking Thinker in Stage 3 against acoustic back-bleed, and injecting `50%` pure-text replay during Stage 2.

#### Case-03: Side-by-Side End-to-End Trace (Surviving vs. Rejected Samples)

Running two real audio assets through the exact same `S1–S7 → WebDataset .tar` pipeline shows what gets rescued and what gets rejected outright (lower volume before playback):

| Pipeline Stage | Sample A: Surviving Asset (Noisy Speech + BGM) | Sample B: Rejected Control (Cafe Babble / Eval Repost) |
|---|---|---|
| **Raw Input Asset** | [ch09_wild_noisy_bgm_clipped.wav](../codes/chapters/ch09/audio/ch09_wild_noisy_bgm_clipped.wav) (`3.20 s`, BGM + noise at `-2.2 dB` SNR, `0.92%` clipping) | Noise control: [env_cafe_babble_real.wav](../assets/audio/real_voice/downloaded/env_cafe_babble_real.wav) (`4.00 s` crowd babble); mixed control: [hero_cafe_mix_snr5db.wav](../assets/audio/v2/hero/hero_cafe_mix_snr5db.wav) (`3.20 s`, `5 dB` multi-speaker cafe mix) |
| **S1–S2 Format & BGM Removal** | Resampled to `24 kHz / -23 LUFS`; BS-RoFormer strips piano BGM and rescues the lead voice | `env_cafe_babble_real` has no lead speaker; `hero_cafe_mix_snr5db` suffers speech-on-speech masking where BGM separation fails |
| **S3–S4 Diarization & VAD** | Splits 2 clean single-speaker clips (compare clean reference [ch09_emilia_cleaned_speech.wav](../codes/chapters/ch09/audio/ch09_emilia_cleaned_speech.wav), `1.92 s`, `44.5 dB` SNR) and trims the noise tail | Exceeds `20%` multi-speaker overlap cap or yields `< 3 s` single-speaker spans; flagged red immediately |
| **S5 Quality & Decontamination** | Clears `DNSMOS OVRL >= 3.0`, dual-ASR consensus, and both LSH and speaker-embedding blocklists | Dropped at **S4/S5 (`DNSMOS < 3.0`)**; suspected eval reposts (13-gram hit or voiceprint cosine `cos > 0.85`) are likewise vetoed |
| **Final Destination** | Packed into `shard_0042.tar` + Lhotse Shar index and streamed via `cu_seqlens` into `varlen` batches | Logged to the reject-audit manifest for human spot-checks against false pruning; never enters `.tar` shards |

---

<a name="sec-11-4"></a>

## 11.4 Acoustic Deduplication, Decontamination, AV Sync, and Collapse Defenses

Audio pretraining faces four hidden data pathologies: re-encoded reposts, cross-split speaker leakage, audiovisual desync, and multi-generation synthetic prosody collapse. This section builds four quantitative defenses.

<a name="sec-11-4-1"></a>

### 11.4.1 Large-Scale Acoustic MinHash LSH and Speaker-Disjoint Decontamination

When web clips undergo MP3/Opus re-encoding, mild tempo shifts, or trimmed edges, file MD5 hashes miss every duplicate. Production pipelines slice `12.5–25 Hz` Layer-1 semantic tokens into overlapping 4-grams and index them with **MinHash locality-sensitive hashing (LSH)**.

**Card-shuffle intuition (why single-row collision equals Jaccard similarity $s$)**: Print every unique 4-gram from clips $A$ and $B$ onto a deck of cards and shuffle randomly. Flipping cards from the top, both clips reveal the exact same first card if and only if the earliest card in the union $A \cup B$ happens to lie in the intersection $A \cap B$. That probability is exact: $s = \lvert A \cap B \rvert / \lvert A \cup B \rvert$.

Partition $K = b \cdot r$ independent signature rows into $b$ bands of $r$ rows each. All $r$ rows in one band match (AND) with probability $s^r$, all $b$ bands miss with probability $(1 - s^r)^b$, and taking the complement yields the S-shaped capture curve (OR):

$$
P_{\mathrm{hit}}(s; b, r) = 1 - \left(1 - s^r\right)^b, \qquad
s^* \approx \left(\frac{1}{b}\right)^{1/r}
\tag{11-5}
$$

Here $s \in [0, 1]$ is the 4-gram Jaccard similarity, $b$ is the band count, $r$ is rows per band, and $s^*$ is the steep inflection threshold where capture rate sits near $1 - e^{-1} \approx 63\%$ (not `50%`).

> **Quick Mental Math (`s = 0.5, r = 2, b = 4` AND/OR Amplifier)**:
>
> - **Step 1 (Within-band AND suppresses noise)**: At similarity $s = 0.5$, bundling `r = 2` rows per band drops a single band's hit probability to $0.5^2 = \mathbf{25\%}$ (one in four).
> - **Step 2 (Across-band OR boosts recall)**: Running `b = 4` parallel bands catches a duplicate if any band matches. The miss rate falls to $(1 - 0.25)^4 = (3/4)^4 \approx 32\%$, lifting capture rate straight to **`68%`**.
> - **Check unrelated clips ($s = 0.1$)**: Within-band AND crushes false collisions to $0.1^2 = 1\%$, keeping total 4-band false positives near **`4%`**.
>
> Standard production setups split `K = 128` rows into **$b=16, r=8$** ($s^* \approx 0.71$): near-duplicates ($s = 0.80$) are caught **`94.7%`** of the time while unrelated speech ($s = 0.30$) suffers only **`0.1%`** false deletion. Aggressive $b=32, r=4$ drives false deletion up to **`22.9%`**. Note that tempo edits beyond `5%` shift fixed 4-grams unless you first apply CTC repeat-frame collapsing.

**Two-tier benchmark decontamination is mandatory**. Tier 1 loads `LibriSpeech`, `Seed-TTS-Eval`, `MMAU`, and `VoiceBench` into a read-only LSH blocklist to catch reposts. Tier 2 enforces **speaker-disjoint splits**: when the same speaker reads a new sentence, 4-gram Jaccard is `0` and LSH lets it right through, yet voiceprint cosine similarity hits `0.99`. Layering WavLM or ECAPA-TDNN speaker clustering (blocking pairs with cosine $\ge 0.75$, as in `E11-04`) is required to eliminate cross-split speaker leaks.

<a name="sec-11-4-2"></a>

### 11.4.2 Audiovisual Spatio-Temporal Sync and General-Audio Recaptioning

Web videos frequently suffer lip desync, off-screen voiceovers, or hard scene cuts. Define cross-correlation lag $\Delta\tau = t_{\mathrm{audio}} - t_{\mathrm{video}}$ (positive means audio arrives late, equal to $-\Delta_{\mathrm{AV}}$ in ITU notation). Pipelines split shots with `PySceneDetect`, then run **SyncNet** or **Synchformer** (`arXiv:2401.16423`) across search window $[-\tau_{\max}, \tau_{\max}]$ to compute mean cosine alignment and peak prominence margin:

$$
\begin{aligned}
S(\Delta\tau) &= \frac{1}{T}\sum_{t=1}^{T} \frac{\langle \mathbf{v}_t, \mathbf{a}_{t+\Delta\tau}\rangle}{\|\mathbf{v}_t\|_2\,\|\mathbf{a}_{t+\Delta\tau}\|_2}, \\
\Delta\hat{\tau} &= \arg\max_{\Delta\tau \in [-\tau_{\max}, \tau_{\max}]} S(\Delta\tau), \qquad
\mathrm{SyncMargin} = S(\Delta\hat{\tau}) - \operatorname{median}_{\Delta\tau} S(\Delta\tau)
\end{aligned}
\tag{11-6}
$$

Here $\mathbf{v}_t$ and $\mathbf{a}_{t+\Delta\tau}$ are frame-$t$ visual and lag-shifted audio embeddings, $T$ is the overlapping frame count, $\Delta\hat{\tau}$ is the estimated lag, and $\mathrm{SyncMargin}$ subtracts the window median to reject periodic sidelobes (typical gate $\ge 0.20$).

Under broadcast standard **ITU-R BT.1359-1**, human perception tolerates late audio up to **`125 ms`** (sound travels slower than light) but dislikes early audio beyond **`45 ms`**. That defines the strong-sync acceptance window $\Delta\tau \in [-45, +125]\ \mathrm{ms}$—just frame shifts `{-1, 0, +1, +2, +3}` at `25 fps`. In `E11-05`, lags of `0 ms` and `+80 ms` enter the synced AV pool, `-120 ms` or `+200 ms` trigger realignment or rejection, and off-screen narration gets routed to the audio-only pool because its `SyncMargin ≈ 0.02 < 0.20` fails the prominence gate. For long environmental recaptioning, pair `AudioSetCaps` with [Qwen-Audio-3.1-Captioner](https://arxiv.org/html/2612.14740v1) (`160 ms` grid; assign cross-window events strictly to their ending window and never clamp negative local starts to zero).

<a name="sec-11-4-3"></a>

### 11.4.3 Recursive Synthetic Model Collapse and Prosody Homogenization Defenses

Real-world datasets lack massive multi-turn spoken QA and prosodic chains of thought (like `COT-TTS`), so post-training relies heavily on synthetic TTS. Yet **recursive model collapse** (Shumailov et al., *Nature* 2024, DOI `10.1038/s41586-024-07566-y`) hits acoustic prosody especially hard. Low-temperature or nucleus decoding clips rare pitch contours every generation ($\gamma_{\mathrm{dec}} < 1$), and finite-sample estimation pulls variance inward by $(1 - 1/n_{\mathrm{eff}})$, giving per-generation contraction $\alpha = \gamma_{\mathrm{dec}}(1 - 1/n_{\mathrm{eff}})$.

Mix a fixed fraction $\rho_{\mathrm{real}}$ of human anchor speech into every generation (assuming matched means). Setting steady-state variance $\mathbb{E}[\sigma_g^2] = \mathbb{E}[\sigma_{g-1}^2] = \sigma_\infty^2$ solves immediately for the asymptotic variance floor:

$$
\begin{aligned}
\mathbb{E}\!\left[\sigma_g^2\right] &= \rho_{\mathrm{real}}\,\sigma_0^2 + (1 - \rho_{\mathrm{real}})\,\gamma_{\mathrm{dec}}\!\left(1 - \frac{1}{n_{\mathrm{eff}}}\right)\mathbb{E}\!\left[\sigma_{g-1}^2\right], \\
\sigma_\infty^2 &= \frac{\rho_{\mathrm{real}}}{1 - (1 - \rho_{\mathrm{real}})\,\gamma_{\mathrm{dec}}\!\left(1 - 1/n_{\mathrm{eff}}\right)}\,\sigma_0^2
\end{aligned}
\tag{11-7}
$$

Here $\sigma_0^2$ is original human prosody variance (normalized to `1`), $\rho_{\mathrm{real}} \in [0, 1]$ is the real-speech anchor fraction, and $\sigma_\infty^2$ is the infinite-generation variance floor.

> **Quick Mental Math (20% Per-Generation Shrink vs. 25% Human Anchor)**:
>
> - **Pure synthetic loop ($\rho_{\mathrm{real}} = 0$, keeping `80%` variance per generation)**: Gen 1 keeps `80%`, Gen 2 keeps `64%`, **Gen 3 drops to $0.8^3 \approx \mathbf{51\%}$ (cut in half)**, Gen 8 falls below `17%`, and the limit hits zero.
> - **Mix in `25%` human speech ($\rho_{\mathrm{real}} = 0.25$)**: Steady state solves $v = 0.25 + 0.75 \times 0.8\,v = 0.25 + 0.6\,v \implies 0.4\,v = 0.25 \implies v = \mathbf{62.5\%}$. Just one-quarter human speech holds prosody variance above 60% forever (under `E11-06`'s $\alpha \approx 0.84$, `25%` and `50%` human anchors hold **`67.8%`** and **`86.3%`**).
> - **Hear it in 10 seconds (`toy 08`)**: Run `.venv/bin/python scripts/omni_lab.py toy 08` (supports `--in your_voice.wav`) to hear 8-generation pure synthetic collapse flatten into dull monotone versus `50%` human anchoring preserving lively cadence.

<details data-pdf-mode="open-compact">
<summary>Expand Derivation: Closed-Form Generation-g Geometric Solution (Eq. 11-7)</summary>

Let $q \triangleq (1 - \rho_{\mathrm{real}})\alpha$ and $\Delta_g \triangleq \mathbb{E}[\sigma_g^2] - \sigma_\infty^2$. Subtracting $\sigma_\infty^2 = \rho_{\mathrm{real}}\sigma_0^2 + q\sigma_\infty^2$ from the recursion yields $\Delta_g = q\Delta_{g-1} = q^g\Delta_0$, so $\mathbb{E}[\sigma_g^2] = \sigma_\infty^2 + (\sigma_0^2 - \sigma_\infty^2)q^g$. Caveat: positive aggregate variance does not guarantee rare dialects or sighs survive truncation, so audit tail diversity and real-vs-synthetic separability per domain.

</details>

**Comparative Audio Set 2: 8-Generation Recursive Prosody Collapse (lower volume before playback)**. Both clips start from the same expressive English voice at shared gain `1.09` ([`MANIFEST.json`](../codes/chapters/ch09/audio/MANIFEST.json)), illustrating prosody and high-frequency decay across 8 deterministic degradation passes:

| Audio Clip (`16 kHz` Mono) | Duration | Listening Cues & Acoustic Measurements |
|---|---:|---|
| [ch09_collapse_gen0_natural_prosody.wav](../codes/chapters/ch09/audio/ch09_collapse_gen0_natural_prosody.wav) | `2.56 s` | Natural expressive English speech ($f_0$ std `44.2 Hz`) with crisp high-frequency consonants |
| [ch09_collapse_gen8_monotone.wav](../codes/chapters/ch09/audio/ch09_collapse_gen8_monotone.wav) | `2.56 s` | Muffled flat cadence after 8 passes ($f_0$ std drops to `0.8 Hz`); energy above `3 kHz` nearly vanishes |

![Figure 156: Acoustic MinHash LSH S-curve thresholds and 8-generation synthetic f0 variance collapse vs. human-anchored floors](../figures_en/fig156_ch09_lsh_scurve_synthetic_collapse.png)

In Figure 156(a), $b=16, r=8$ catches only `64.4%` at its threshold $s^* \approx 0.71$, allowing over a third of borderline duplicates through unless you bias $(b, r)$ for higher recall. Panel `(b)` plots $f_0$ **standard deviation** (solid lines) and expressive $>2\sigma_0$ **tail survival** (dashed/dotted): pure synthetic red drops to **`50.1%`** std by Gen 8 (`25.1%` variance, near-zero tail), while `20%` human-anchored teal holds **`78.2%`** std (`61.2%` variance fixed point). The blue dashed curve tracks `20%` human-anchored $>2\sigma_0$ tail survival rather than a `50%` anchor curve (the `50%` human variance fixed point of `86.3%` is verified in `E11-06`). Always pair generous LSH recall margins with permanent `25%–50%` human anchors in every synthetic pool.

---

<a name="sec-11-5"></a>

## 11.5 Four-Modality Pretraining, Temperature Mixing, and Anti-Forgetting Schedules

Once curated, licensed shards are ready, pretraining hinges on **five-stage freeze/unfreeze scheduling, cross-modal loss balancing, and mixture ratios**. The goal is to co-train text, image, audio, and video streams whose token rates span two orders of magnitude—building speech fluency without eroding native text intelligence.

<a name="sec-11-5-1"></a>

### 11.5.1 Five-Stage Progressive Curriculum and Flagship Omni Blueprints

Industrial omni systems from 2024 to 2026 converged on a five-stage curriculum: align encoders first, unfreeze cautiously, decouple speech output, then apply SFT and RL (Stage 4 SFT and anti-forgetting expand in [Chapter 12](12_multimodal-sft-and-preference.md)):

| Training Stage | Audio/Visual Encoders | Cross-Modal Projector | Text Backbone (Thinker) | Speech Output Head (Talker) | Text Replay & Main LR |
|---|---|---|---|---|---|
| **Stage 1: Alignment** | Frozen or low LR | **Full train** (`2e-4`) | **Frozen** | Detached | Cross-modal only (`0%` text) |
| **Stage 2: Interleaved CPT** | Unfreeze (low LR) | Unfreeze (mid LR) | **Unfreeze** (`3e-5`) | Detached or semantic only | **`45%–55%` pure-text replay** |
| **Stage 3: Speech Output** | Frozen | Frozen | **Frozen** (no back-bleed) | **Full train** (RVQ / flow) | Zero Thinker regression |
| **Stage 4: Multimodal SFT** | Frozen or LoRA | Fine-tune | **LoRA / light unfreeze** | Joint instruction & timing | `20%–50%` text instructions |
| **Stage 5: Preference & RL** | Frozen | Frozen | **DPO / GRPO / GSPO** | **DiffRO / Flow-GRPO** | KL anchor + prosody guards |

Six flagship omni systems illustrate how teams instantiate Stages 1–3 (full specs in [Chapter 6](06_multistream-omni-architectures.md) and the [Ecosystem Dashboard](../site_en/ecosystem.html#tab-sota)):

| Flagship System | Stages 1–3 Pretraining Recipe | Interleaving & Anti-Forgetting Design |
|---|---|---|
| **Moshi / GLM-4-Voice** (`2410.00037` / `2412.02612`) | Moshi `7M h` + `50%` text; GLM-4-Voice `1T` tokens | Inner Monologue text prefix; direct speech-token synthesis |
| **Phi-4-Multimodal** (`2503.01743`) | Frozen 3.8B text base; `2M h` ASR for encoder + projector | **MoLoRA** modality routing guarantees zero text drift |
| **Kimi / MiMo-Audio** (`2504.18425` / `2512.23808`) | Kimi `13M h`; MiMo `100M+ h` (`2.6T` text / `2.4T` audio) | Low frame rates (`5–12.5 Hz`) unlock emergent audio ICL |
| **Qwen2.5/3/3.5-Omni** (`2503.20215` / `2509.17765` / `2604.15804`) | `1.2T+` multimodal tokens; `30B-A3B` MoE; `3:1 DeltaNet` | Thinker–Talker isolation plus **ARIA** adaptive interleaving |
| **Gemini 1.5/2.5** (`2403.05530` / `2507.06261`) | Native four-modality sparse MoE with **1M–2M** context | Native audio in/out; `>99%` long-context audio retrieval |
| **MiniCPM-o 4.5** (`2604.27393`) | 9B edge audiovisual full-duplex joint pretraining | `1 Hz` audiovisual TDM slicing on a unified clock |

![Figure 122: End-to-end conceptual map from Emilia-Pipe curation through the five-stage freeze/unfreeze matrix and text-audio data ratios](../figures_en/fig122_concept_five_stage_training.png)

In Figure 122, top strip `(a)` traces raw audio through `S1 → S6`, while main grid `(b)` moves left to right across the five stages. Stage 1 locks the backbone so early projector gradients cannot shatter language weights, Stage 2 unfreezes with `45%–55%` text replay, Stage 3 freezes Thinker while training Talker, and Stages 4–5 hand off to Chapters 12–13 alongside the bottom text-versus-audio mixing bar.

<a name="sec-11-5-2"></a>

### 11.5.2 Four-Modality Token Budgets, Loss Reweighting, and ARIA Interleaving

In a 10-second dialogue video, text takes ~`35` tokens, `12.5 Hz` audio takes `125` tokens, and `2 fps` video (256 tokens/frame) claims `5,120` tokens—**`97%`** of the sequence. Plain token-averaged cross-entropy lets static background patches drown out text and speech.

Fix this by restricting to active non-empty modalities $\mathcal{M}_{\mathrm{act}}$ (avoiding `N_m = 0` division) and dividing each token's loss in modality $m$ by $N_m^\gamma$. Across its $N_m$ tokens, modality $m$ receives total weight $N_m \cdot N_m^{-\gamma} = N_m^{1-\gamma}$: $\gamma = 0$ weights by raw token count, $\gamma = 0.5$ balances by $\sqrt{N_m}$, and $\gamma = 1$ forces strict modal parity:

$$
\begin{aligned}
\mathcal{L}_{\mathrm{omni}}(\theta) &= \sum_{m \in \mathcal{M}_{\mathrm{act}}} \frac{\omega_m}{Z_{\mathrm{omni}}\, N_m^{\gamma}} \sum_{t \in \mathcal{I}_m}\bigl(-\ln \pi_\theta(x_t \mid x_{<t})\bigr), \\
\mathcal{M}_{\mathrm{act}} &= \{m \in \{\mathrm{txt}, \mathrm{img}, \mathrm{aud}, \mathrm{vid}\} : N_m > 0\}, \quad
Z_{\mathrm{omni}} = \sum_{m \in \mathcal{M}_{\mathrm{act}}} \omega_m\, N_m^{1 - \gamma}
\end{aligned}
\tag{11-8}
$$

Here $\mathcal{I}_m$ and $N_m = \lvert \mathcal{I}_m \rvert$ are the token indices and count for active modality $m$, $\omega_m > 0$ is a task prior weight (default `1`), $\gamma \in [0, 1]$ is the length-damping exponent, and $Z_{\mathrm{omni}}$ normalizes modal weights to sum to `1`.

On a batch with `txt=35 / aud=125 / vid=5120`, $\gamma = 0$ hands video `97%` and leaves text+audio just **`3%`**. Switching to the production default **$\gamma = 0.5$** weights them by $\sqrt{N_m} \approx 6 / 11 / 72$, lifting text+audio influence **`6.4×`** to **`19.3%`**. Avoid forcing $\gamma = 1.0$: if one batch contains just `2` noisy text tokens, each text token's gradient gets amplified **2,560×** and destabilizes optimization.

For streaming speech-text interleaving, **Qwen3.5-Omni** (`arXiv:2604.15804`) introduces **Adaptive Rate Interleaving Alignment (ARIA)**. It scales each chunk's audio-token span to the speaker's local rate $r_{\mathrm{spk}}(k)$ inside bounds $[\rho_{\min}, \rho_{\max}]$ (typically `[2.0, 6.0]`):

$$
\begin{aligned}
\rho_{\mathrm{interleave}}(k) &= \operatorname{clip}\!\left(\frac{f_r}{r_{\mathrm{spk}}(k)},\, \rho_{\min},\, \rho_{\max}\right), \\
n_{\mathrm{aud}}(k) &= \left\lceil \rho_{\mathrm{interleave}}(k)\, n_{\mathrm{txt}}(k) \right\rceil, \qquad n_{\mathrm{txt}}(k) \triangleq \Delta w_k
\end{aligned}
\tag{11-9}
$$

Here $f_r$ is the audio frame rate (e.g., `12.5 Hz`, `80 ms` per token), $r_{\mathrm{spk}}(k)$ is local speaking speed in text tokens per second, and $n_{\mathrm{txt}}(k)$ is the subword count of chunk $k$ (e.g., `4`). Under rapid speech (`8 tok/s`), the raw ratio `1.56` floors at `2.0`, guaranteeing `8` audio tokens so consonants are not clipped. Under slow pauses (`1.5 tok/s`), `8.33` caps at `6.0` (`24` audio tokens, `1.92 s`), avoiding a `2.72 s` stall; multi-second silent pauses still require explicit silence tokens to keep later chunks aligned.

<a name="sec-11-5-3"></a>

### 11.5.3 Temperature-Scaled Mixing, Harmonic Mean, and Text Replay Against Forgetting

Entering Stage 2 full-parameter continual pretraining, teams must lock in three decisions: **why speech gradients pull text weights off-basin**, **domain-mixing temperature $T_{\mathrm{mix}}$**, and **the optimal text-replay ratio $\rho_{\mathrm{txt}}$**.

**1. Why unfreezing for audio erodes text intelligence (gradient pull vs. 50% replay anchor)**: The mechanism is straightforward. A pretrained text LLM sits inside a sharp low-loss basin for text logic. Once Stage 2 unfreezes shared attention and FFN weights and feeds high-rate acoustic tokens, speech gradients continuously pull those shared parameters toward acoustic patterns, drifting out of the text reasoning subspace (the "voice tax"). Two clean engineering routes solve this:

- **Full-parameter continual pretraining**: Mix roughly **`50%` pure-text replay** into every batch so an equal-strength text gradient pulls weights back toward the language basin, optionally paired with **DiVA** (`2410.02678`) or **DeSTA2.5-Audio** (`2507.02768`) self-distillation to suppress KL drift.
- **Strict zero-regression route**: If product rules forbid any text drop, skip the parameter tug-of-war altogether—lock the text backbone with **MoLoRA** (Phi-4-Multimodal) or isolate speech output in a **Thinker–Talker** architecture (Qwen3-Omni).

**2. Temperature-scaled multi-domain mixing**: Sampling five unevenly sized pools (say `50%` English down to `2%` rare dialect) by raw volume starves minority domains, while uniform sampling overfits tiny pools. Temperature scaling $p_i \propto D_i^{1/T_{\mathrm{mix}}}$ interpolates smoothly between natural and uniform mixing, using a log-shift to prevent overflow at trillion-token scale:

$$
p_i(T_{\mathrm{mix}}) = \frac{D_i^{1/T_{\mathrm{mix}}}}{\sum_{j=1}^{M} D_j^{1/T_{\mathrm{mix}}}} = \frac{\exp\!\left(\frac{1}{T_{\mathrm{mix}}}(\ln D_i - \ln D_{\max})\right)}{\sum_{j=1}^{M}\exp\!\left(\frac{1}{T_{\mathrm{mix}}}(\ln D_j - \ln D_{\max})\right)}, \qquad
\kappa_i(T_{\mathrm{mix}}) = \frac{p_i(T_{\mathrm{mix}})}{D_i / \sum_{j=1}^{M} D_j}
\tag{11-11}
$$

Here $D_i$ is the raw volume of domain $i$ ($D_{\max} = \max_j D_j$), $T_{\mathrm{mix}} > 0$ is the mixing temperature (`1` gives raw proportions; production uses `1.5–3.0`), and $\kappa_i$ is the relative oversampling factor.

On the five-domain mix `[50%, 25%, 15%, 8%, 2%]` (`E11-07`, CLI extension `E11-10`), $T_{\mathrm{mix}} = 2.0$ lifts the rare dialect from `2.0%` to **`7.0%`** (`3.5×` boost). At $T_{\mathrm{mix}} = 3.0$, it reaches **`10.2%`** (`5.1×`, ~`3.8` epochs—still under the **4-epoch overfitting line**). Pushing to $T_{\mathrm{mix}} = 5.0$ drives oversampling to `6.8×` and `5.1` epochs, tipping the model into verbatim memorization.

![Figure 55: Temperature-scaled multi-domain mixing shares, rare-dialect oversampling multipliers, and text-replay anti-forgetting Pareto knee](../figures_en/fig55_ch11_multistage_curriculum_mix.png)

Figure 55(a) tracks all five domains across $T_{\mathrm{mix}}$, with the dashed red curve tracing the rare-dialect boost from `1.0×` through `3.5×` (`T_mix = 2`), `5.1×` (`T_mix = 3`), and `6.8×` (`T_mix = 5`). Panel `(b)` plots the replay trade-off: the dark-green bimodal harmonic mean arches across **`0.45–0.60`** and peaks at **`70.9%` (`rho_txt = 0.55`)**, while the purple dotted ceiling marks the frozen-backbone (`MoLoRA 78.0%`) zero-drift reference.

**3. Bimodal harmonic mean and the text-replay Pareto knee**: Evaluating replay fraction $\rho_{\mathrm{txt}} \in [0, 1]$ with an arithmetic mean hides single-modality collapse (`100%` text + `0%` audio still scores `50%`). Use the **harmonic mean**, which penalizes whichever modality lags:

$$
H_{\mathrm{bi}}(\rho_{\mathrm{txt}}) = \frac{2\,\mathrm{Acc}_{\mathrm{txt}}(\rho_{\mathrm{txt}})\,\mathrm{Acc}_{\mathrm{aud}}(\rho_{\mathrm{txt}})}{\mathrm{Acc}_{\mathrm{txt}}(\rho_{\mathrm{txt}}) + \mathrm{Acc}_{\mathrm{aud}}(\rho_{\mathrm{txt}})}, \qquad
\rho_{\mathrm{txt}}^{*} = \arg\max_{\rho_{\mathrm{txt}} \in [0, 1]} H_{\mathrm{bi}}(\rho_{\mathrm{txt}})
\tag{11-12}
$$

Here $\mathrm{Acc}_{\mathrm{txt}}$ and $\mathrm{Acc}_{\mathrm{aud}}$ are post-CPT text and audio accuracies, and $\rho_{\mathrm{txt}}^*$ maximizes their harmonic balance. Across the 1,000-step trajectory in `E11-07` (`78.0%` text baseline), zero replay ($\rho_{\mathrm{txt}} = 0$) drops text by `43.7 pp` to `34.4%` ($H_{\mathrm{bi}} = 49.0\%$). Holding **`50%–55%`** replay stabilizes text at `64.5%–66.3%` and audio at `76.1%–78.2%`, producing a broad **`70.7%–70.9%`** plateau that aligns closely with Moshi (`50%`) and MiMo-Audio (`52%`). When two benchmarks have unequal random-chance floors, normalize scores first and add a hard cap on text drop.

<div class="sim-embed-card" data-sim-src="../assets/readme/lab/sim09_data_mix_replay.html?lang=en&embed=1" data-sim-title="Sim-09 Interactive Micro-Simulator: Temperature-Scaled Multi-Domain Mixing and Text-Replay Anti-Forgetting Scheduler">
  <div class="sim-embed-bar">
    <div class="sim-embed-info">
      Micro-Simulator: Sim-09 Multi-Domain Temperature Mixing and Text-Replay Anti-Forgetting Lab
      <span class="sim-embed-sub">Drag mixing temperature T_mix, rare-domain volume, and text-replay ratio rho_txt to watch oversampling multipliers, the harmonic-mean plateau, and the frozen-backbone zero-drift baseline</span>
    </div>
    <div class="sim-embed-actions">
      <button type="button" class="sim-activate-btn" aria-expanded="false">Expand Interactive Micro-Simulator</button>
      <a class="btn-link" href="../assets/readme/lab/sim09_data_mix_replay.html?lang=en">Open Fullscreen</a>
    </div>
  </div>
  <div class="sim-embed-stage"></div>
</div>

> **Sim-09 Counterexample Playbook**: Push $T_{\mathrm{mix}}$ to `5.0` to watch the rare domain cross the 4-epoch memorization red line. Drag text replay to `0.00` to see text accuracy plunge `43.7 pp`, then pull it back to `0.50–0.55` to verify the `70.9%` harmonic-mean plateau against the frozen-backbone ceiling.

---

<a name="sec-11-6"></a>

## 11.6 Failure-Boundary Ledger and Hands-On Verification

<a name="sec-11-6-1"></a>

### 11.6.1 Data Engineering and Pretraining Failure-Boundary Ledger

| Failure Mode | Trigger Condition | Core Consequence & Standard Defense |
|---|---|---|
| **Textless cold-start tax** | Pretraining from scratch on `> 25 Hz` multi-codebook audio | `133×` dilution, `9×` smaller $N^*$ → text init + low-rate semantic stream + forward-KL distillation |
| **Mixed-repo NC / SA taint** | Loading unfiltered multi-license repositories | Commercial weights tainted → 4-layer CI gate; pin clean splits like `Emilia-YODAS/` |
| **Over-strict DNSMOS pruning** | Setting $\tau_{\mathrm{dns}} \ge 3.5\text{–}4.0$ | Survival collapses to `4%–22%`, paralinguistics gutted → hold `3.0` (main) / `2.6` (expressive) |
| **Acoustic duplicates & speaker leaks** | Deduplicating only filenames or transcripts | Inflated eval scores → `b=16, r=8` MinHash + speaker-disjoint splits at cosine $\ge 0.75$ |
| **AV desync & off-screen narration** | Skipping shot splits and ITU sync gating | Lip-motion drift → `PySceneDetect` + `Synchformer` (`SyncMargin >= 0.20`) |
| **Recursive synthetic collapse** | Closed-loop pure synthetic iteration | Halves variance in 3 gens at 20% shrink → hold `25%–50%` human anchors + tail audits |
| **Overheated $T_{\mathrm{mix}}$ & forgetting** | $T_{\mathrm{mix}} \ge 5$ or low text replay | Rare-pool memorization, `>39 pp` text drop → keep `1.5–3.0` and `45%–55%` text replay |

### Hands-On Micro-Toy and Standalone Workbook (E11-01–E11-08, 8 Exercises, including CAP-11)

> To keep the core chapter focused on principles without spoiling solutions inline, all **8 zero-GPU exercises (`E11-01`–`E11-08`)** and the standalone system design capstone **`CAP-11`** live in Volume III.
>
> - **10-Second Audible Collapse Micro-Toy (`toy 08`)**: Run `.venv/bin/python scripts/omni_lab.py toy 08` to hear 8-generation synthetic collapse versus `50%` human anchoring (supports `--in your_voice.wav` and `--student`).
> - **Open full workbook & step-by-step solutions**: [Chapter 11: Audio Data Engineering, Dataset Curation & Multimodal Pretraining Workbook (8 exercises, including CAP-11)](../exercises_en/ex11_data-engineering-and-multimodal-pretraining.md) · [CAP-11 System Design Capstone](../exercises_en/ex11_data-engineering-and-multimodal-pretraining.md#cap-11)
> - **Verify student code**: `.venv/bin/python scripts/omni_lab.py check E11-01` or `check ch11`

> **Three-Sentence Handoff to Chapter 12**
>
> 1. **What this chapter delivered**: A commercially clean, deduplicated, pad-free pretraining pipeline balanced with `50%` pure-text replay.
> 2. **What carries forward**: A Stages 1–3 pretrained omni foundation model that hears reliably, avoids cross-clip bleed, and retains its core language basin.
> 3. **What Chapter 12 unlocks**: Why does an omni model score `75%` on a typed math question yet plunge to `6%` when the same competition-math task family is spoken aloud? Next, we use multi-stream SFT masks, five anti-forgetting defenses, and length-normalized SimPO to turn that base into a compliant voice assistant.

## Primary References and Further Reading

1. **Scaling Laws and Alignment**: Cuervo, S. & Marxer, R. (2024), *Scaling Speech LMs* ([2404.00685](https://arxiv.org/abs/2404.00685)); Hassid, M. et al. (2023), *TWIST* ([2305.13009](https://arxiv.org/abs/2305.13009)); Rubenstein, P. K. et al. (2023), *AudioPaLM* ([2306.12925](https://arxiv.org/abs/2306.12925)); Nguyen, T. A. et al. (2024), *Spirit LM* ([2402.05755](https://arxiv.org/abs/2402.05755)); Udandarao, V. et al. (2025), *SpeLangy* ([2510.20860](https://arxiv.org/abs/2510.20860)); Cuervo, S. et al. (2025), *SALAD* ([2510.13632](https://arxiv.org/abs/2510.13632)).
2. **Open Corpus Pillars**: Ardila, R. et al. (2019), *Common Voice* ([1912.06670](https://arxiv.org/abs/1912.06670)); Galvez, D. et al. (2021), *The People's Speech* ([2111.09344](https://arxiv.org/abs/2111.09344)); Mei, X. et al. (2023), *WavCaps* ([2303.17395](https://arxiv.org/abs/2303.17395)); Kang, W. et al. (2023), *Libriheavy* ([2309.08105](https://arxiv.org/abs/2309.08105)); He, H. et al. (2024/2025), *Emilia & Emilia-YODAS* ([2407.05361](https://arxiv.org/abs/2407.05361), [2501.15907](https://arxiv.org/abs/2501.15907)); Koluguri, N. R. et al. (2025), *Granary* ([2505.13404](https://arxiv.org/abs/2505.13404)); Goel, A. et al. (2025), *Audio Flamingo 3* ([2507.08128](https://arxiv.org/abs/2507.08128)); Chen, W. et al. (2026), *YODAS v3* ([2609.29448](https://arxiv.org/abs/2609.29448)); Ni, Q. et al. (2026), *Emilia2* ([2611.13614](https://arxiv.org/abs/2611.13614)); all 88 corpora cataloged in the [Ecosystem Dashboard](../site_en/ecosystem.html#tab-license) and [HB-06 §1](../codes/chapters/ch00/research_en/06_benchmarks_errata_and_licenses.md#sec-1).
3. **Curation, Sync, and Model Collapse**: Bredin, H. et al. (2019), *pyannote.audio* ([1911.01255](https://arxiv.org/abs/1911.01255)); Reddy, C. K. A. et al. (2020/2021), *DNSMOS* ([2010.15258](https://arxiv.org/abs/2010.15258), [2110.01763](https://arxiv.org/abs/2110.01763)); Żelasko, P. et al. (2021), *Lhotse* ([2110.12561](https://arxiv.org/abs/2110.12561)); Saeki, T. et al. (2022), *UTMOS* ([2204.02152](https://arxiv.org/abs/2204.02152)); Bain, M. et al. (2023), *WhisperX* ([2303.00747](https://arxiv.org/abs/2303.00747)); Lu, W.-T. et al. (2023), *BS-RoFormer* ([2309.02612](https://arxiv.org/abs/2309.02612)); Iashin, V. et al. (2024), *Synchformer* ([2401.16423](https://arxiv.org/abs/2401.16423)); Shumailov, I. et al. (2024), *Model Collapse*, *Nature* ([DOI:10.1038/s41586-024-07566-y](https://doi.org/10.1038/s41586-024-07566-y)); Medennikov, I. et al. (2025), *Streaming Sortformer* ([2507.18446](https://arxiv.org/abs/2507.18446)); *Qwen-Audio-3.1-Captioner* ([2612.14740](https://arxiv.org/abs/2612.14740)).
4. **Joint Pretraining Systems**: Gemini Team (2024/2025), *Gemini 1.5/2.5* ([2403.05530](https://arxiv.org/abs/2403.05530), [2507.06261](https://arxiv.org/abs/2507.06261)); Défossez, A. et al. (2024), *Moshi* ([2410.00037](https://arxiv.org/abs/2410.00037)); Held, W. et al. (2024), *DiVA* ([2410.02678](https://arxiv.org/abs/2410.02678)); Zeng, A. et al. (2024), *GLM-4-Voice* ([2412.02612](https://arxiv.org/abs/2412.02612)); Abouelenin, A. et al. (2025), *Phi-4-Multimodal* ([2503.01743](https://arxiv.org/abs/2503.01743)); Xu, J. et al. (2025/2026), *Qwen2.5/3/3.5-Omni* ([2503.20215](https://arxiv.org/abs/2503.20215), [2509.17765](https://arxiv.org/abs/2509.17765), [2604.15804](https://arxiv.org/abs/2604.15804)); KimiTeam (2025), *Kimi-Audio* ([2504.18425](https://arxiv.org/abs/2504.18425)); Lu, K.-H. et al. (2025), *DeSTA2.5-Audio* ([2507.02768](https://arxiv.org/abs/2507.02768)); MiMo-Audio Team (2025), *MiMo-Audio* ([2512.23808](https://arxiv.org/abs/2512.23808)); Cui, J. et al. (2026), *MiniCPM-o 4.5* ([2604.27393](https://arxiv.org/abs/2604.27393)).
