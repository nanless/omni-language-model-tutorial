# Chapter 11: Audio Data Engineering, Dataset Curation & Multimodal Pretraining

🌐 [简体中文](../chapters/11_data-engineering-and-multimodal-pretraining.md) ｜ **English**

> **Prerequisites & Reading Guide**: This chapter sits at **Gate 2b** and assumes Chapter 0 foundations (log-likelihood, KL divergence, cross-entropy) alongside acoustic front-ends, discrete codecs, omni backbones, and full-duplex voice agent objectives from Chapters 2–3, 6, and 9–10. It is the book's sole authoritative home for **speech/omni scaling laws, open corpora and four-layer data licensing, wild-audio curation, deduplication, A/V synchronization, and four-modality pretraining**—connecting real-time interaction requirements from [Chapter 9](09_full-duplex-dialogue.md) and [Chapter 10](10_voice-agent-engineering.md) directly into multimodal SFT and preference optimization in [Chapter 12](12_multimodal-sft-and-preference.md) and online audio RL in [Chapter 13](13_audio-reinforcement-learning.md) (`Ch09–10 → Ch11 → Ch12–13`). The exhaustive 88-corpus catalog lives in Layer-2 Handbook [HB-06 (Datasets, Benchmarks & Licenses)](../codes/chapters/ch00/research_en/06_benchmarks_errata_and_licenses.md); runnable curation and LoRA scripts live in [HB-03](../codes/chapters/ch00/research_en/03_training_sft_and_rl_recipes.md) and [HB-07 Workshop 2](../codes/chapters/ch00/research_en/07_capstone_voice_agent_and_omni_sft.md). This chapter includes **8 textbook zero-GPU exercises** (`E11-01`–`E11-08`) alongside 4 CLI extension labs (`E11-09`–`E11-12`, 12 total) in [`chapter09_experiments.py`](../codes/chapters/ch09/chapter09_experiments.py) and **4 deterministic comparison audio clips** ([`MANIFEST.json`](../codes/chapters/ch09/audio/MANIFEST.json)).

> **Companion Handbooks & Browser Labs**: Pair this chapter with [HB-03](../codes/chapters/ch00/research_en/03_training_sft_and_rl_recipes.md) for distributed training, SFT, and data recipes and [HB-06](../codes/chapters/ch00/research_en/06_benchmarks_errata_and_licenses.md) for corpus and benchmark license checks; quantify frame-rate and codebook bitrate scaling on token budgets in [Lab 1](../assets/readme/lab/lab01_mel_rvq_codec.html?lang=en), and inspect the 10-minute multi-codebook flattening context explosion in [Lab 2](../assets/readme/lab/lab02_delay_pattern_tmrope.html?lang=en).

| Reading Track | Recommended Coverage | Companion Labs, Audio & Handbooks |
|---|---|---|
| **Core Engineering Track (Track A/B)** | §11.1 Scaling laws → §11.2 Corpora & 4-layer licensing → §11.3 Curation funnel & packing → §11.4 Dedup, sync & collapse → §11.5 Four-modality pretraining | `E11-01`–`E11-08`, 4 comparison WAVs & `HB-07` Workshop 2 |
| **Data Infrastructure Deep Dive (Track C)** | Full chapter including §11.3.3 sharded packing, §11.4 acoustic LSH/sync math & §11.6 worked examples and full exercise suite | Pair with `HB-03 §4` (`Emilia-Pipe`/`Lhotse` CLI) & `HB-06 §1A` |

Chapters 1–8 unpacked representations, omni backbones, and core speech, understanding, and audio-visual generation tasks (while Chapters 9–10 built full-duplex dialogue and real-time voice agent systems). Industrial deployments repeatedly demonstrate, however, that the decisive ceiling on omni foundation model quality and commercial legality lies less in attention micro-variants than in **data engineering and multimodal pretraining governance**.

> **Beginner End-to-End Anchor: One 30-Second Podcast Track Facing Five Ingestion Gates**
>
> Suppose you want to train a commercial bilingual speech model and download a 30-second podcast clip from the web. Its opening 5 seconds play upbeat background music, two hosts talk over each other in the middle, the ending leaves 3 seconds of silence, and the repo advertises `MIT` code while its audio mixes in `CC-BY-NC-4.0`. What happens if you feed it straight to your GPUs?
>
> 1. **Compute tax (§11.1)**: Unrolled through a `50 Hz` 8-codebook codec, it emits `400` tokens per second, about 114 times the text sequence length in this example.
> 2. **License taint (§11.2)**: Mixing even one hour of non-commercial audio taints the commercial legality of the entire trained checkpoint.
> 3. **Curation & packing waste (§11.3)**: Without vocal separation, diarization, quality gating, and unpadded packing, half your GPU FLOPs burn on `<PAD>` tokens and noise.
> 4. **Duplicates & collapse (§11.4)**: Cross-platform reposts, shared speakers leaking into test splits, or eight generations of low-temperature TTS self-training flatten speech into monotone cadence.
> 5. **Cross-modal forgetting (§11.5)**: Joint training with high-rate video without loss balancing and `~50%` text replay erases math and coding reasoning.
>
> This chapter follows that exact progression—from one clip to million-hour pipelines to four-modality pretraining—and concludes in **§11.6** with three hand-worked examples and eight zero-GPU exercises.

Feeding millions to hundreds of millions of hours of wild audio and video into a text LLM exposes four structural bottlenecks: the **compute scaling tax** of pure-audio autoregression, hidden **non-commercial and copyleft taint**, wild-audio **noise, duplicates, and synthetic prosody collapse**, and **video gradient domination with text forgetting**. We start with the first bottleneck: information density and scaling laws.

### Chapter Highlights Quick Index (Highlights → Equations / Figures / Experiments)

| Chapter Highlight | Equations | Figures | Experiments / Exercises |
|---|---|---|---|
| Speech & Multimodal Scaling Laws and Token Allocation ([§11.1](#sec-11-1)) | Eq. (11-1)–Eq. (11-2) | Fig. 155 | [`E11-01`](#e11-01) |
| 4-Layer License Gate, Wild-Audio Funnel & Varlen Packing ([§11.2–§11.3](#sec-11-2)) | Eq. (11-3)–Eq. (11-4) | Fig. 54, Fig. 148 | [`E11-02`](#e11-02), [`E11-04`](#e11-04), [`E11-08`](#e11-08) |
| Acoustic MinHash+LSH Dedup, Decontamination & AV Sync ([§11.4](#sec-11-4)) | Eq. (11-5)–Eq. (11-7) | Fig. 156 | [`E11-03`](#e11-03)–[`E11-06`](#e11-06) |
| 4-Modality Pretraining, Temperature Mixing & Anti-Forgetting ([§11.5](#sec-11-5)) | Eq. (11-8)–Eq. (11-10) | Fig. 122, Fig. 55 | [`E11-07`](#e11-07), [`E11-08`](#e11-08) |

---

<a name="sec-11-1"></a>

## 11.1 Speech & Omni LM Scaling Laws and the Data Bottleneck

In text language modeling, scaling parameters and tokens reliably unlocks emergent reasoning along smooth power laws. When researchers bypass text and train pure **textless speech language models** from scratch over discrete acoustic tokens, compute efficiency hits a dramatic cliff.

<a name="sec-11-1-1"></a>

### 11.1.1 How Much More Compute Do Textless Speech Models Need?

Consider a concrete everyday clip to feel the sequence-length gap between text and speech. A 10-second spoken English sentence contains roughly `35` text subwords. Passing that exact same 10-second waveform through a `50 Hz` 8-codebook RVQ codec explodes it into `50 × 8 × 10 = 4,000` acoustic tokens—a **`114×`** expansion over text.

Cuervo and Marxer (`arXiv:2404.00685`) measured syntax with BLiMP and semantics with Topic Cloze and Story Cloze. [Figure 2 and the discussion](https://arxiv.org/html/2404.00685v1) extrapolate from these curves. To match text models on these tasks, textless speech models may require up to roughly 1,000 times as much training compute. The estimate depends on the task, tokenization and target score.

Acoustic codes also preserve timbre, reverberation, pauses and pitch. How much capacity remains for words? Our toy model assumes 3.5 text subwords per second of English speech and a semantic entropy rate of `30 bit/s`. Dividing this rate by the codec bitrate compares representation costs. Estimating compute takes another assumption.

We formalize the Chinchilla power-law speech loss and effective semantic bit efficiency as:

$$
L_{\mathrm{speech}}(N, D) = E + A N^{-\alpha} + B D^{-\beta}, \qquad
\eta_{\mathrm{sem}} = \frac{H_{\mathrm{text}}}{f_r \cdot Q_{\mathrm{eff}} \cdot \log_2 V}
\tag{11-1}
$$

For readers encountering scaling laws for the first time, the three terms on the left of Eq. `(11-1)` carry direct physical intuition. First, $E$ is the irreducible entropy floor of the data itself; second, $A N^{-\alpha}$ captures the capacity bottleneck of finite parameter count $N$; third, $B D^{-\beta}$ captures the experience bottleneck of finite training tokens $D$.

On the right of Eq. `(11-1)`, $H_{\mathrm{text}}$ is the linguistic entropy rate (bit/s), $f_r$ is codec frame rate (Hz), $Q_{\mathrm{eff}}$ is the effective number of predicted codebook streams, and $V$ is per-codebook vocabulary size (carrying $\log_2 V$ bits per token). Substituting three standard codecs with $H_{\mathrm{text}} = 30\ \mathrm{bit/s}$ against `12.60M` text subwords for 1,000 hours of speech (matching `E11-01`) reveals the compute tax immediately:

| Speech Representation (`1,000 h` Baseline) | Bitrate $f_r Q_{\mathrm{eff}} \log_2 V$ | `1,000 h` Token Total | Semantic Efficiency $\eta_{\mathrm{sem}}$ | Estimated Equal-Loss Compute Multiplier $1/\eta_{\mathrm{sem}}$ |
|---|---:|---:|---:|---:|
| **Pure Text Transcript** (`3.5 tok/s`) | `30.0 bit/s` | `12.60M` tokens | `100.00%` | `1.00×` |
| **12.5 Hz 1-Codebook Semantic** ($V=2048$) | `137.5 bit/s` | `45.00M` tokens | **`21.82%`** | **`4.58×`** |
| **12.5 Hz 8-Codebook Mimi** ($V=2048$) | `1,100.0 bit/s` | `360.00M` tokens | **`2.73%`** | **`36.67×`** |
| **50.0 Hz 8-Codebook RVQ** ($V=1024$) | `4,000.0 bit/s` | `1,440.00M` tokens | **`0.75%`** | **`133.33×`** |

Check the Mimi row by hand: $\log_2(2048) = 11\ \mathrm{bit/token}$ at $12.5 \times 8 = 100\ \mathrm{tok/s}$ produces a bitrate of $1{,}100\ \mathrm{bit/s}$, yielding $\eta_{\mathrm{sem}} = 30 / 1100 \approx 0.0273$ (`2.73%`). Earlier `75 Hz` 8-codebook EnCodec ($V=1024$) hits `6,000 bit/s`, collapsing $\eta_{\mathrm{sem}}$ down to **`0.50%`**.

In this example let $\kappa = 1/\eta_{\mathrm{sem}}$ represent acoustic tokens per effective semantic unit. Under Chinchilla budget $C \approx 6 N D_{\mathrm{raw}}$, assume $D_{\mathrm{sem}} = D_{\mathrm{raw}} / \kappa$; bitrate alone cannot determine equal-loss compute. Holding $N^*$, $D_{\mathrm{sem}}^*$, and the loss curve fixed yields $D_{\mathrm{raw}}^* = \kappa D_{\mathrm{sem}}^*$, so equal-loss compute scales by $\kappa$.

Under fixed total compute $C = 6 N D_{\mathrm{raw}}$, substituting $D_{\mathrm{sem}} = D_{\mathrm{raw}}/\kappa$ into Eq. `(11-1)` gives effective data coefficient $B_{\mathrm{eff}} = B\kappa^\beta$. Setting $D_{\mathrm{raw}} = C/(6N)$ and $dL/dN = 0$ yields the KKT balance $\alpha A(N^*)^{-\alpha} = \beta B_{\mathrm{eff}}(D_{\mathrm{raw}}^*)^{-\beta}$, which solves to $N^* \propto \kappa^{-\beta/(\alpha+\beta)}$ and $D_{\mathrm{raw}}^* \propto \kappa^{+\beta/(\alpha+\beta)}$.

With Hoffmann exponents $\alpha = 0.34, \beta = 0.28$ ($\beta/(\alpha+\beta) = 28/62 \approx 0.4516$), dilution $\kappa = 133.33$ yields $133.33^{-0.4516} = 0.1097$ (`9.113×` parameter shrinkage) and inflates tokens-per-parameter $D^*/N^*$ by **`83.0×`** (`50.08 → 4,159.1`). At $C = 10^{21}\ \mathrm{FLOPs}$ (`E11-01`), pure text hits $N^* = 1.824\ \mathrm{B}$, $D^* = 91.363\ \mathrm{B}$, $L^* = 2.3289$, whereas `50 Hz` 8-codebook cold-start speech shifts to $0.200\ \mathrm{B}$ params, $832.57\ \mathrm{B}$ acoustic tokens (`6.244 B` semantic), and loss **`3.0443`**.

Degenerate-limit check: $\kappa = 1$ recovers pure text, while $\kappa \to \infty$ drives $N^* \to 0$. **Failure boundary**: parallel codebook prediction (such as Mimi's Depth Transformer) breaks the flattened $6 N D_{\mathrm{raw}}$ FLOP assumption and alters this dilution exponent.

<a name="sec-11-1-2"></a>

### 11.1.2 Text-LLM Warm-Starting, Interleaving & Active Alignment

One way to reduce cold-start costs is to start with a **pretrained text model** and combine low-rate semantic compression with speech-text interleaving. The studies below use different training data and compute budgets. Compare the controls within each study first.

- **TWIST (Hassid et al., `arXiv:2305.13009`)**: Proved that initializing speech LMs directly from pretrained text LLM checkpoints consistently beats cold-start speech training at every compute budget, with widening gains at larger scale.
- **AudioPaLM (Rubenstein et al., `arXiv:2306.12925`)**: Unified text subwords and discrete speech tokens inside one autoregressive backbone, transferring multilingual text priors straight into zero-shot speech translation and voice preservation.
- **Spirit LM (Nguyen et al., `arXiv:2402.05755`)**: Built forced word-aligned speech-text interleaved streams. Picture randomly swapping selected words inside a sentence with their spoken audio tokens:

```text
[TXT: The] [AUD: u_41, u_19, u_88] [TXT: weather] [AUD: u_12, u_05] [TXT: is] [AUD: u_73, u_61]
```

Seeing `[TXT: weather]` alternate with its spoken span `[AUD: u_12, u_05]` inside the same attention stream forces reading and listening to share one reasoning circuit.

- **SpeLangy (Udandarao et al., `arXiv:2510.20860`)**: The authors varied web-audio filtering, synthetic augmentation and interleaving. Across three spoken QA benchmarks, SpeLangy (`3.8B`) averaged 51.8% accuracy and Kimi-Audio (`10.5B`) averaged 41.6%, a gap of **`10.2` percentage points**.
- **SALAD (Cuervo et al., `arXiv:2510.13632`)**: The method combines active sample selection with cross-modal teacher distillation. It uses **less than one tenth** as much public speech data as the comparator and aims to reduce forgetting of text capabilities. The 3B and 7B models were competitive on a range of understanding and reasoning benchmarks.

Why does cross-modal KL distillation save an order of magnitude over standard cross-entropy? Consider `"The capital of France is ___"` over candidate tokens `[Paris, Lyon, located, other]`. A one-hot label gives only sparse hard supervision `[1.0, 0, 0, 0]`, whereas a frozen text LLM teacher outputs a rich soft distribution ("dark knowledge") $\mathbf{p}_{\mathrm{LLM}} = [0.92, 0.04, 0.02, 0.02]$.

Suppose the audio student currently predicts $\mathbf{p}_\theta = [0.60, 0.25, 0.10, 0.05]$. Standard cross-entropy inspects only the first entry ($-\ln 0.60 \approx 0.511$) and treats all wrong tokens identically. Forward KL $\sum_v p_{\mathrm{LLM}}(v)\ln\frac{p_{\mathrm{LLM}}(v)}{p_\theta(v)} \approx 0.269$ simultaneously boosts `Paris`, trims over-confident `Lyon` (`0.25 → 0.04`), and preserves the semantic ordering `Lyon > located`, packing far denser geometric supervision into every utterance.

Let $\mathcal{B}_{\mathrm{active}}$ be an actively selected batch of high-uncertainty audio-text pairs, $p_{\mathrm{LLM}}(\cdot \mid x_t)$ the frozen text teacher over transcript $x_t$, and $p_\theta(\cdot \mid x_a)$ the audio-conditioned student. The SALAD alignment objective reads:

$$
\mathcal{L}_{\mathrm{SALAD}}(\theta)
= \mathbb{E}_{(x_a, x_t, y) \sim \mathcal{B}_{\mathrm{active}}}\!\left[
D_{\mathrm{KL}}\!\left(p_{\mathrm{LLM}}(\cdot \mid x_t)\,\Big\|\,p_\theta(\cdot \mid x_a)\right)
+ \lambda_{\mathrm{ce}}\,\mathcal{L}_{\mathrm{CE}}(\theta; x_a, y)
\right]
\tag{11-2}
$$

Expanding forward KL gives $D_{\mathrm{KL}}(p_{\mathrm{LLM}}\|p_\theta) = \sum_v p_{\mathrm{LLM}}(v)\ln p_{\mathrm{LLM}}(v) - \sum_v p_{\mathrm{LLM}}(v)\ln p_\theta(v)$. Its first term is constant w.r.t. student logits $\mathbf{z}_s$, so differentiating yields $\nabla_{\mathbf{z}_s} D_{\mathrm{KL}} = \mathbf{p}_\theta - \mathbf{p}_{\mathrm{LLM}}$—the exact same form as cross-entropy $\mathbf{p}_\theta - \mathbf{e}_y$, replacing sparse one-hot $\mathbf{e}_y$ with dense teacher distribution $\mathbf{p}_{\mathrm{LLM}}$.

On the 4-token toy above, the CE gradient `[-0.40, +0.25, +0.10, +0.05]` pushes all non-targets blindly to zero, whereas the forward-KL gradient `[-0.32, +0.21, +0.08, +0.03]` stops pushing `Lyon` once $p_\theta(\text{Lyon}) = 0.04$. Forward KL is chosen over reverse KL $D_{\mathrm{KL}}(p_\theta\|p_{\mathrm{LLM}})$ because it is mode-covering and preserves teacher support across valid continuations, whereas reverse KL is mode-seeking and can collapse valid modes.

In the deterministic 6-vocab micro-batch verification of `E11-01` (batch size $B = 4$, $\lambda_{\mathrm{ce}} = 0.25$, one-hot target $\mathbf{e}_y$), the teacher carries `2.1541 bit` entropy, student forward KL is `0.17932`, supervised cross-entropy is `1.17729`, and combined loss equals `0.47364`. The analytic logit gradient $(\mathbf{p}_\theta - \mathbf{p}_{\mathrm{LLM}})/B + \lambda_{\mathrm{ce}}(\mathbf{p}_\theta - \mathbf{e}_y)/B$ matches central finite differences within `1.556e-12`.

Instead of re-learning world knowledge from speech alone, the audio projector maps acoustic embeddings onto the text backbone's probability manifold. **Failure boundary**: if $\lambda_{\mathrm{ce}} = 0$ and transcript $x_t$ drops sarcasm, prosody, or noise cues, forward KL faithfully copies the audio-blind text teacher and erases acoustic nuance. Equations `(11-1)` and `(11-2)` establish the twin engine of modern speech pretraining: **compress front-end audio to `6.25–12.5 Hz` while anchoring semantics to a pretrained text backbone via interleaving and distillation**.

![Figure 155: Speech vs. text pretraining compute-dilution scaling tax (kappa=1x to 133.33x), optimal parameter shrinkage, and text-initialized interleaving gains](../figures_en/fig155_ch09_scaling_laws_bit_penalty.png)

In Figure 155(a), raising representation dilution $\kappa$ from pure text (`1.00×`) to 50 Hz 8-codebook RVQ (`133.33×`) at $C = 10^{21}\ \mathrm{FLOPs}$ shrinks optimal model size $N^*$ to **`0.11×`** (`1.824 B → 0.200 B`) and stalls loss at `3.0443` versus `2.3289`. Panel `(b)` shows how low-rate semantic codebooks, pretrained text initialization, and interleaved distillation bypass this cold-start tax to restore text-scale sample efficiency.

---

<a name="sec-11-2"></a>

## 11.2 Flagship Open Corpora Landscape & Four-Layer Data Licensing

As backbone architectures converge, two data factors dominate real-world deployment: corpus breadth/cleanliness and commercial legal clarity. This section synthesizes flagship corpora by engineering role; the exhaustive 88-corpus single-entity catalog resides in Layer-2 Handbook [HB-06 §1A](../codes/chapters/ch00/research_en/06_benchmarks_errata_and_licenses.md).

<a name="sec-11-2-1"></a>

### 11.2.1 Speech Pretraining, Translation & Full-Duplex Dialogue Corpora

Open speech corpora span weakly supervised million-hour web harvests through dual-channel natural conversations. To simplify task selection and commercial compliance screening, we split thirteen verified flagship corpora into **General Multilingual Pretraining, Podcasts & Read Speech (7 corpora)** and **Full-Duplex Dialogue, Long-Form Style Interaction & Speech Translation (6 corpora)**:

**Table 1: General Multilingual Pretraining, Podcast & Read-Speech Flagship Corpora (7)**

| Corpus & Verified Source | Scale, Languages & Sample Rate | Acoustic Profile & Engineering Role | Exact License & Commercial Boundary |
|---|---|---|---|
| **YODAS v3** (`2609.29448`) | **`1.1M+` h**; `147` langs; **`48 kHz` stereo** | CC web multilingual audio for full-band SSL & codecs | **CC-BY-3.0** (commercial OK w/ attribution; verify takedowns) |
| **Granary** (`2505.13404`) | **`~1.0M` h** (`650k+` refined); `25` EU langs; `16 kHz` | Pseudo-labeled multilingual ASR/AST powering Canary-v2/Parakeet-v3 | **CC-BY-4.0** (inherits YODAS/MOSEL terms; commercial OK) |
| **The People's Speech** (`2111.09344`) | **`30k+` h**; EN multi-domain; `16 kHz` | Aligned public hearings, podcasts, and archive.org ASR | **CC-BY-4.0 & CC-BY-SA-4.0** (NOT CC0; strip SA subset) |
| **LibriHeavy** (`2309.08105`) | **`50k` h**; EN audiobooks; `16 kHz` | Preserves **casing, punctuation, and preceding context** | **CC-BY-4.0** (commercial clean; read-speech register) |
| **Mozilla Common Voice** (`1912.06670`) | **`41.8k` total h** (v25.0); **`290→300+` langs**; `48 kHz` | Crowdsourced read ASR, LID, and accent fairness | **CC0-1.0 Public Domain** (fully permissive commercial) |
| **Emilia (Original 101k)** (`2407.05361`) | **`101.7k` h**; `6` langs; `24 kHz` | `Emilia-Pipe`-cleaned spontaneous podcasts for zero-shot TTS | **CC-BY-NC-4.0** (top-frequency commercial NC taint source) |
| **Emilia-YODAS** (`2501.15907`) | **`114k+` h** (Emilia-Large split); `6` langs; `24 kHz` | `Emilia-Pipe`-cleaned YODAS2 CC conversational speech | **CC-BY-4.0** (**commercial OK only if isolated from Emilia**) |

**Table 2: Full-Duplex Dialogue, Long-Form Style Control & Speech Translation Corpora (6)**

| Corpus & Verified Source | Scale, Languages & Sample Rate | Acoustic Profile & Engineering Role | Exact License & Commercial Boundary |
|---|---|---|---|
| **CoVoST 2** (`2007.10310`) | **`~2,880` h**; `22` langs (`21→EN` / `EN→15`); `48 kHz` | Massively multilingual speech-to-text translation (AST) | Translations **CC-BY-4.0** + audio **CC0** (commercial OK) |
| **Emilia2** (`2611.13614`) | **`229k` h**; clips over 5 min account for 50.0% of single-speaker long-form hours and 66.8% of dialogue hours; **`44.1 kHz`** | `4.77M` examples with instructions and `933k` with nonverbal tags | Code **Apache-2.0**; **dataset CC-BY-NC-4.0** |
| **WenetSpeech / 4TTS** (`2110.03370` / `2406.05763`) | `22.4k` h (ASR) / `12.8k` h (tiered TTS); ZH | 10-domain Mandarin ASR & quality-tiered TTS | **CC-BY-NC-4.0** (strictly non-commercial) |
| **DuplexChat** (`2607.04941`) | **`415k` h** (`282k` EN + `132k` JA) | Speaker-separated dual-track podcast timestamp manifests | **Manifest MIT** (**no audio redistributed**; verify per-podcast rights) |
| **Seamless Interaction** (`2506.22554`) | **`4,000+` h** (`4,000+` participants); EN | Studio face-to-face HD AV dyadic dialogue w/ gaze & turn tags | **Meta Research License** (non-commercial, gated) |
| **UltraVoice / VoiceAssistant-400K** (`2510.22588` / `2408.16725`) | `830+` h style chat (EN/ZH) / `400k` synth QA (EN) | Style-controlled spoken dialogue & voice-assistant SFT | **MIT** (UltraVoice) / **Apache-2.0** (VoiceAssistant) |

Two operational traps deserve explicit safeguards. First, **`Emilia-YODAS` shares the same Hugging Face repository as original `Emilia`** (`amphion/Emilia-Dataset`). Commercial pipelines must restrict loading strictly to the `Emilia-YODAS/` path filter as shown in `HB-03 §4.1`, because pulling the whole repository silently triggers non-commercial taint.

Second, **`The People's Speech` is not CC0 public domain**. It mixes `CC-BY-4.0` and `CC-BY-SA-4.0` ShareAlike partitions; proprietary training manifests must strip ShareAlike shards to avoid reciprocal open-weight obligations.

<a name="sec-11-2-2"></a>

### 11.2.2 General Audio, Paralinguistics, Clinical & Bioacoustic Corpora

True omni models must go beyond read speech and conversation to understand environmental acoustics, non-verbal vocalizations, atypical clinical speech, and bioacoustic soundscapes. These four domains carry distinct annotation structures and legal pitfalls:

| Domain & Corpus | Verified Source & Scale | Core Task & Technical Role | License & Degradation Traps |
|---|---|---|---|
| **AudioSet** (Gemmeke et al., 2017) | ICASSP 2017; `~2.08M` 10 s clips (`632` classes) | Weakly labeled general audio events & SSL base | Metadata CC-BY-4.0; **`15%–25%+` YouTube link rot** |
| **WavCaps** (`2303.17395`) | `~403k` audio-caption pairs (`~7,568` h) | LLM-rewritten fluent audio captions from noisy tags | **Contains NC BBC SFX**; strip BBC/NC splits commercially |
| **AudioSetCaps** (`2411.18953`) | `1.9M` AudioSet (`~6.0M` w/ VGGSound & YT-8M) | CLAP-filtered fine-grained captions cutting hallucination | Distinguish `1.9M` vs. `6.0M` scope; YouTube link decay |
| **AudioSkills-XL** (`2507.08128`) | `~10M` skill-targeted QA pairs (Audio Flamingo 3) | Temporal, counting, attribution, and music-theory QA | **NVIDIA OneWay Noncommercial** (text QA only) |
| **NonSpeech7k** (DOI `10.1049/sil2.12233`) | Rashid et al. 2023; `7,014` clips (`~6.7` h, `32 kHz`) | `7` real human non-speech classes (cough, laugh, cry, etc.) | **CC-BY-4.0** (Zenodo self-hosted; no arXiv ID) |
| **SynParaSpeech** (`2509.14946`) | ICASSP 2026; `118.75` h (Chinese, timestamped) | Automated synthesis of sighs, laughter, pauses, gasps | Open research terms; keep strictly separate from `NonSpeech7k` |
| **SAP** (`2507.22047`) | UIUC 2025; `415` h, `524` speakers, **`5` etiologies** | Dysarthric ASR (Parkinson's, ALS, CP, Stroke, Down) | **Strict ethics DUA**; no redistribution or biometric misuse |
| **BirdSet** (`2403.10380`) | `6,800+` h train + `400+` h eval (`~10k` taxa) | Focal-to-soundscape covariate shift in bioacoustics | Data **CC-BY-NC-4.0** (CC-ND removed); code BSD-3 |

Notice the strict separation between **`NonSpeech7k`** and **`SynParaSpeech`**. `NonSpeech7k` is a 2023 *IET Signal Processing* corpus of real human non-speech vocalizations (DOI `10.1049/sil2.12233`), whereas `SynParaSpeech` (`arXiv:2509.14946`) is a millisecond-aligned synthetic paralinguistic dialogue corpus. Tracking them separately prevents citation and licensing confusion.

For engineers assembling general-audio pipelines for the first time, the table below lists standard pre-ingestion checks across all four specialized domains:

| Specialized Corpus Category | High-Frequency Engineering Trap | Standardized Pre-Ingestion Action |
|---|---|---|
| **YouTube-Linked Events** (AudioSet / AudioSetCaps) | `15%–25%+` link rot shifts effective downloaded counts across years | Pin snapshot manifest SHA-256 and report exact downloaded counts in evaluations |
| **Mixed-Source Caption Sets** (WavCaps / FSD50K) | Unified directory hides embedded BBC SFX or `CC-BY-NC` individual files | Parse per-clip `source_license` metadata and strip every non-commercial record before sharding |
| **Paralinguistic / Non-Speech** (NonSpeech7k / SynParaSpeech) | Mixing real vocalizations with synthetic timestamped dialogues blurs benchmarks | Enforce both `is_synthetic` and `event_timestamps_ms` schema fields in manifests |
| **Clinical & Bioacoustic** (SAP / BirdSet) | Medical voiceprints trigger strict privacy rules; focal vs. soundscape shifts | Keep clinical audio under isolated de-identified DUA storage; split bioacoustics by recording site |

<a name="sec-11-2-3"></a>

### 11.2.3 Four-Layer Data Licensing & Voice-Consent Provenance Gates

A commercial compliance risk can be easy to miss when a repository ships under Apache-2.0 or MIT code while inheriting non-commercial or copyleft restrictions from upstream audio or teacher weights. Following the **Four-Layer Licensing Framework** in Chapter 15 §15.5 and `HB-06 §3`, every shard must compile four provenance fields into a hard CI gate before tokenization:

1. **Layer 1 (Curation & Training Code License)**: Tools such as `Emilia-Pipe` (MIT), `ms-swift` (Apache-2.0), and `Lhotse` (Apache-2.0). Permissive tooling never grants commercial rights over output data.
2. **Layer 2 (Teacher Pseudo-Labeler & Preprocessor Weights)**: Verify whether diarization, separation, or ASR teachers restrict commercial training on synthetic outputs. **`Streaming Sortformer v2`** (`arXiv:2507.18446`) is **CC-BY-4.0** (`v2.1` uses the NVIDIA Open Model License) and `pyannote/speaker-diarization-3.1` is **MIT** (`community-1` is CC-BY-4.0)—both commercially clean, unlike non-commercial offline `Sortformer v1`.
3. **Layer 3 (Raw Audio & Annotation Splits)**: The dominant taint vector. Original `Emilia` (CC-BY-NC-4.0) taints `F5-TTS` and `X-Codec 2.0` (`L05`); Meta `EARS` (`arXiv:2406.06185`, CC-BY-NC-4.0) triggered NC restrictions on `Voxtral-4B-TTS-2603`; BBC Sound Effects inside `WavCaps` and WHAM! noise inside `LibriMix` introduce transitive NC taint (`L17`).
4. **Layer 4 (Speaker consent and withdrawal)**. Match each recording and intended training or synthesis use to a documented permission record and a withdrawal index. An audio license tag alone cannot demonstrate consent to voice cloning. Repository review separately checks dependencies in `embedded_deps`. That field cannot establish speaker consent.

> **Ingestion precheck**. Before packaging, this exercise checks `code`, `teacher_weights`, `raw_audio_split` and `consent_proof` under `license_layers`. Missing, unrecognized or conflicting entries halt ingestion. This conservative example excludes `NC`, `ND`, `GPL-3.0`, `AGPL-3.0` and `LDC-Academic`. See [HB-07 Workshop 2 §3.1](../codes/chapters/ch00/research_en/07_capstone_voice_agent_and_omni_sft.md). For license-trap codes `L05` (Emilia NC taint) and `L17` (WavCaps/LibriMix NC subsets) referenced above, see [Chapter 1 §1.4.5](01_problem-definition.md#sec-1-4-5).

The following four fields match the handbook fixture. Its permission ID is fictitious. Before real ingestion, match the split, revision, purpose and current permission status against an independent register and review dependencies separately.

```json
{"license_layers": {
    "code": "Apache-2.0",
    "teacher_weights": "Apache-2.0",
    "raw_audio_split": "CC-BY-4.0",
    "consent_proof": "demo-consent-001"
  }
}
```

The six-source example and `E11-04` use hypothetical screening decisions. The table assumes the first two layers have passed review and calculates usable hours from the remaining conditions. These calculations cannot verify permission documents.

| Corpus Source | Raw Hours | L3 Raw Audio License | L4 Consent | Gate Verdict | Clean Hours | Remediation Action |
|---|---:|---|---|---|---:|---|
| **LibriSpeech (`train-clean-360`)** | `360.0` | `CC-BY-4.0` | Pass | **`PASS`** | **`360.00`** | Keep `train-clean-360`; exclude `test-clean/other` |
| **Emilia (Original)** | `101,654.0` | `CC-BY-NC-4.0` | Fail | **`BLOCK`** | `0.00` | Ban full repo; swap to isolated `Emilia-YODAS/` |
| **WenetSpeech** | `10,000.0` | `CC-BY-NC-4.0` | Fail | **`BLOCK`** | `0.00` | Ban commercially; replace w/ licensed ZH corpus |
| **AudioSet** | `5,800.0` | `CC-BY-4.0` meta + YT ToS | Fail | **`BLOCK`** | `0.00` | Ban scraped YT audio; use CC0/CC-BY Freesound |
| **GigaSpeech** | `10,000.0` | `Academic-NonCommercial` | Fail | **`BLOCK`** | `0.00` | Ban commercially; replace w/ Granary / LibriHeavy / YODAS v3 |
| **FSD50K** | `108.3` | Mixed `CC0/CC-BY/CC-BY-NC` | Pass | **`CONDITIONAL`** | **`84.47`** | Strip `~22%` `CC-BY-NC` clips per file metadata |

**Worked calculation**. The exercise requires all six sources to pass before mixing them directly. The assumed filters retain `360 + 108.3 × 0.78 = 444.474 h` of `127,922.3 h`, or `0.35%`, leaving `127,477.826 h` isolated. With `960 h` of LibriSpeech in `E11-04`, the corresponding figures are `1,044.474 h` of `128,522.3 h`, or `0.81%`.

> Check authorization for each candidate split before ingestion. Three starting points follow. (1) **English & long context**: `LibriHeavy` (CC-BY-4.0) or `LibriSpeech train-960` (CC-BY-4.0); (2) **Multilingual spontaneous speech**: path-filtered `Emilia-YODAS/` (CC-BY-4.0) + `Mozilla Common Voice` (CC0-1.0) + `Granary` (CC-BY-4.0); (3) **Spoken SFT & style**: `UltraVoice` (MIT) + `VoiceAssistant-400K` (Apache-2.0). Note that `DuplexChat` distributes MIT metadata timestamps only without redistributing podcast audio (requiring per-feed copyright clearance like `AudioSet`); reserve `Emilia2`, `WenetSpeech`, `AudioSkills-XL`, and `Seamless Interaction` strictly for non-commercial academic experiments.

<a name="sec-11-3"></a>

## 11.3 End-to-End Wild Audio Curation Funnel & Streaming Packing

> - **Clipping rate**. Divide the number of samples at either amplitude limit by the sample count. Lower is better. Hold evaluation settings fixed as in [Chapter 15 §15.2](15_evaluation-benchmarks-selection.md#sec-15-2).
> - **Overlap rate**. Divide simultaneous speech duration by clip duration. Prefer lower values when collecting single-speaker speech.
> - **Signal-to-noise ratio (SNR)**. Divide signal power by noise power and multiply its base-10 logarithm by 10. Higher is better in the same measurement window, in dB.
> - **DNSMOS and UTMOS**. Higher scores predict better quality within the same model and version. DNSMOS OVRL predicts overall quality. Verify these proxies with human blind listening.
> - **Word error rate (WER)**. Normalize both transcripts consistently, then divide substitutions plus deletions plus insertions by the reference word count. Lower is better. Disagreement between recognizers alone cannot establish WER.

<a name="sec-11-3-1"></a>

### 11.3.1 Six-Stage Wild-Audio Curation Architecture

Raw web podcasts, interviews, and videos mix background music, multi-speaker crosstalk, street noise, corrupted containers, and transcription hallucination loops. Open-sourced in Amphion, **Emilia-Pipe** (`arXiv:2407.05361`) and its long-form successor **Emilia2** (`arXiv:2611.13614`) established the canonical six-stage industrial funnel:

1. **Format & Loudness Standardization (`S1`)**: Decode heterogeneous containers to clean waveforms—**`24 kHz` mono WAV** in `Emilia-Pipe`, **`44.1 kHz` mono float32** (dropping `<24 kHz` sources) in `Emilia2`, or **`48 kHz` stereo** for spatial corpora like `YODAS v3`—normalize integrated loudness to **`-23 LUFS`**, and drop corrupted, truncated, or clipped (`>= 0.1%` hard-clipped samples) files.
2. **Vocal–Music Source Separation (`S2`)**: Strip background music (BGM) and intro jingles via strong vocal separators such as **BS-RoFormer** (Lu et al., `arXiv:2309.02612`) or UVR models. This stage rescues high-value expressive podcasts with minimal duration loss.
3. **Speaker Diarization & Crosstalk Filtering (`S3`)**: Segment multi-speaker audio into clean single-speaker turns using commercially permissive **`Streaming Sortformer v2`** (Medennikov et al., `arXiv:2507.18446`, CC-BY-4.0) or **`pyannote.audio`** (Bredin et al., `arXiv:1911.01255`, v3.1 MIT), discarding heavy overlaps; full-duplex pipelines (`DuplexChat`) separate dual channels and verify low crosstalk.
4. **Fine-Grained VAD Segmentation (`S4`)**: Slice long streams along natural pauses into **`3–30 s`** training segments (or `1–5 min` chunks for long-form podcasts), stripping trailing dead air and ultra-short fragments to stabilize batch lengths.
5. **Reference-Free Acoustic Quality Gates (`S5`)**: Score perceptual clarity using **DNSMOS** (Reddy et al., `arXiv:2010.15258`; P.835 `arXiv:2110.01763`) and **UTMOS** (Saeki et al., `arXiv:2204.02152`) paired with SNR thresholds, typically cutting pretraining at **`DNSMOS OVRL >= 3.0`** and **`SNR >= 10–15 dB`**.
6. **Multi-ASR Verification & Hallucination Rejection (`S6`)**: Run batched multilingual transcription and word alignment with **WhisperX** (Bain et al., `arXiv:2303.00747`); high-value commercial pipelines cross-check Whisper against a second CTC/TDT engine to reject silence repetition loops and abnormal character-rate outliers.

The ten simulated clip records in `E11-02` span `180.0 s` (`0.0500 h`). Their scores are given inputs. Follow `C02` through the stages to see how separation at `S2` affects retention.

| Clip & Acoustic Archetype (Duration) | Clipping / BGM | Pre→Post `S2` SNR (dB) | Pre→Post `S2` DNSMOS | Overlap / WER | Final Funnel Fate ($\tau=3.0$) |
|---|---|---|---|---|---|
| `C01` Clipped broken MP3 (`15.0 s`) | `0.45%` / No | `18.0 → 18.0` | `3.40 → 3.40` | `0.04` / `8%` | **`S1` Drop** (clipping `>=0.10%`) |
| `C02` **Podcast w/ BGM** (`20.0 s`) | `0.02%` / Yes | **`6.5 → 18.0`** | **`2.45 → 3.45`** | `0.05` / `9%` | **`S2` Rescued → KEPT!** |
| `C03` Loud concert singalong (`16.0 s`) | `0.05%` / Yes | `-4.0 → 1.2` | `1.50 → 1.95` | `0.10` / `62%` | **`S2` Drop** (post-sep `<2 dB`) |
| `C04` Dual-host crosstalk (`22.0 s`) | `0.01%` / No | `16.5 → 16.5` | `2.90 → 2.90` | **`0.42`** / `34%` | **`S3` Drop** (overlap `>20%`) |
| `C05` 2 s cough fragment (`2.0 s`) | `0.00%` / No | `19.0 → 19.0` | `3.30 → 3.30` | `0.02` / `12%` | **`S4` Drop** (shorter than `3 s`) |
| `C06` Noisy subway interview (`20.0 s`) | `0.03%` / No | `10.5 → 10.5` | **`2.25 → 2.25`** | `0.06` / `21%` | **`S5` Drop** (DNSMOS `<3.0`) |
| `C07` Reverberant meeting (`20.0 s`) | `0.02%` / No | `11.5 → 11.5` | **`2.78 → 2.78`** | `0.04` / `18%` | **`S5` Drop** (DNSMOS `<3.0`) |
| `C08` Whisper hallucination (`20.0 s`) | `0.01%` / No | `17.0 → 17.0` | `3.35 → 3.35` | `0.03` / **`55%`** | **`S6` Drop** (WER `>25%`) |
| `C09` **Expressive warm voice** (`21.0 s`) | `0.01%` / No | `18.5 → 18.5` | **`3.20 → 3.20`** | `0.03` / `6%` | **KEPT** (dropped at $\tau=3.5$!) |
| `C10` Studio clear lecture (`24.0 s`) | `0.00%` / No | `24.0 → 24.0` | `3.85 → 3.85` | `0.01` / `4%` | **KEPT** (clean studio anchor) |

Focus on `C02` and `C09`. Background music drags raw `C02` down to `SNR 6.5 dB` and `DNSMOS 2.45`, which would fail `S5` immediately; `S2` vocal separation lifts it to `18.0 dB` and `3.45`, rescuing the clip. After all six stages, exactly `C02`, `C09`, and `C10` survive (`65.0 s / 180.0 s = 36.11%`), raising precision from `30.0%` to `100.0%`.

To visualize the physical disk artifacts produced by a single `45-minute` raw podcast passing through `S1–S6`, consult the table below:

| Pipeline Stage | Input Artifact | Output Physical Artifact & Metadata | Typical Compute Share |
|---|---|---|---|
| `S1` Format & Loudness | `44.1 kHz` stereo MP3 (`40 MiB`) | `24 kHz` mono WAV (`-23 LUFS`) + clipping QC flag | Very low (CPU decode) |
| `S2` Source Separation | `24 kHz` mixed track | Dry vocal stem (`vocals.wav`), BGM & jingles stripped | High (GPU inference) |
| `S3` Diarization | `45 min` dry vocals | Timestamp table `[start, end, spk_id]`, overlaps cut | Medium (GPU clustering) |
| `S4` VAD Slicing | Single-speaker spans | `~120` short `3–30 s` WAV cuts, long silences trimmed | Very low (CPU / light net) |
| `S5` Quality Gate | `120` short cuts | `~55` passing cuts tagged w/ `dnsmos_ovrl` & `snr_db` | Low (lightweight scorer) |
| `S6` Multi-ASR Check | `55` clean cuts | Word-aligned `manifest.jsonl`, hallucinations rejected | Med-high (GPU batch ASR) |

To budget clean hours across a million-hour crawl $H_0$, let $\mathcal{S}_k \subseteq \mathcal{S}_{k-1}$ denote clips surviving stage $k \in \{1,\dots,6\}$ with conditional duration pass ratio $r_k$, and let $c_i \in \{0, 1\}$ mark truly usable clean clips. Final clean hours $H_{\mathrm{clean}}$ and residual contamination $\mathrm{Contam}_6$ follow:

$$
H_{\mathrm{clean}} = H_0 \prod_{k=1}^{6} r_k, \qquad
\mathrm{Contam}_6 = 1 - \frac{1}{|\mathcal{S}_6|}\sum_{i \in \mathcal{S}_6} c_i
\tag{11-3}
$$

Equation `(11-3)` highlights multiplicative attrition: retaining `85%` per stage yields $0.85^6 \approx 37.7\%$ overall. In the 10-clip example above, the conditional pass ratios are $r_1 = 165/180 = 0.9167$, $r_2 = 149/165 = 0.9030$, $r_3 = 127/149 = 0.8523$, $r_4 = 125/127 = 0.9843$, $r_5 = 85/125 = 0.6800$, and $r_6 = 65/85 = 0.7647$, whose product equals `0.361111` (`65.0 / 180.0`) exactly.

A production pipeline can apply DNSMOS and SNR before expensive ASR. Figure 54 and `E12-04` and `E12-05` run ASR first and then vary the acoustic gate. Only fixed inputs and predicates yield the same intersection in either order. Intermediate counts and costs still differ.

#### 🎧 Comparison Audio Group 1 · Synthetic noisy clip and clean reference

**Lower the volume before playback.** The noisy clip contains hard clipping. The [generator](../codes/chapters/ch09/examples/generate_ch09_audio.py) first synthesizes speech. It adds faint noise to the reference and mixes music, hum and room noise into the other copy before clipping. Both 16 kHz mono clips use export gain `1.465517`. The script never runs Emilia `S1–S6`, so the SNR difference cannot measure its effectiveness. See [`MANIFEST.json`](../codes/chapters/ch09/audio/MANIFEST.json).

| Audio Clip (`16 kHz` Mono, Shared Gain `1.465517`) | Duration | RMS / Peak (dBFS) | Timestamped Listening Cues & Acoustic Measurements |
|---|---:|---|---|
| [ch09_wild_noisy_bgm_clipped.wav](../codes/chapters/ch09/audio/ch09_wild_noisy_bgm_clipped.wav) | `3.20 s` | `-9.796` / `-1.412` | **`0.00–2.08 s`** Listen for speech masked by music and 60 Hz hum. Active speech relative to all interference measures `2.88 dB` before clipping. Across the clip, `2.71%` of samples reach the clipping threshold. **`2.08–3.20 s`** Background sound continues after speech ends. |
| [ch09_emilia_cleaned_speech.wav](../codes/chapters/ch09/audio/ch09_emilia_cleaned_speech.wav) | `1.92 s` | `-12.214` / `-1.415` | **`0.00–1.92 s`** The reference adds only faint noise to synthetic speech, giving `46.9 dB` SNR. The clips differ in duration by `1.28 s`. Compare consonant onsets and vowel formants. |

<a name="sec-11-3-2"></a>

### 11.3.2 Noisy Perceptual Proxies & the Yield–Purity Pareto Elbow

By Evaluation Red Line #2, **DNSMOS and UTMOS are noisy perceptual proxies** rather than exact human oracles. Beginners often ask why raising a cutoff to `3.5` drops genuinely warm expressive voices scoring `3.20` or even `3.60`.

The culprit is **proxy scoring jitter**. Let clip $i$ have latent true perceptual quality $q_i$ and observed proxy reading $\hat{q}_i = q_i + \epsilon_i$, where $\epsilon_i \sim \mathcal{N}(0, \sigma_q^2)$ with typical empirical jitter $\sigma_q \approx 0.18$. Even an expressive voice with true quality $q_i = 3.20$ (`C09` above) fluctuates across `3.20 ± 0.18` on any single DNSMOS pass.

Under gate threshold $\tau$, pass probability obeys the standard normal CDF $\Phi(\cdot)$. Given clean prior fraction $\pi_c$ entering `S5`, posterior precision $\mathrm{Prec}(\tau)$ obeys Bayes' rule:

$$
\begin{aligned}
P(\hat{q}_i \ge \tau \mid q_i) &= \Phi\!\left(\frac{q_i - \tau}{\sigma_q}\right), \quad
\mu_y(\tau) \triangleq \mathbb{E}\!\left[\Phi\!\left((q - \tau)/\sigma_q\right) \mid c = y\right],\ y \in \{0, 1\}, \\
\mathrm{Prec}(\tau) &= \frac{\pi_c\,\mu_1(\tau)}{\pi_c\,\mu_1(\tau) + (1 - \pi_c)\,\mu_0(\tau)}
\end{aligned}
\tag{11-4}
$$

Plug `C09` ($q_i = 3.20, \sigma_q = 0.18$) directly into the top line of Eq. `(11-4)`:

- At the industrial knee $\tau = 3.0$, standardized margin $z = (3.20 - 3.0) / 0.18 = +1.111$ gives pass probability $\Phi(+1.111) = 86.67\%$ (only **`13.33%`** false rejection).
- Raising the gate to $\tau = 3.5$ flips the margin negative to $z = (3.20 - 3.5) / 0.18 = -1.667$, crashing pass probability to $\Phi(-1.667) = 4.78\%$—falsely discarding **`95.22%`** of valid expressive speech. Consistently, in `E11-02`'s 10-clip sweep, moving $\tau$ from `3.0` to `3.5` drops recall from `100.0%` to `33.3%`.

Marginalizing over the population when $q \mid (c=y) \sim \mathcal{N}(m_y, s_y^2)$ and $\epsilon \sim \mathcal{N}(0, \sigma_q^2)$ are independent gives $\hat{q} \mid (c=y) \sim \mathcal{N}(m_y, s_y^2 + \sigma_q^2)$, collapsing Eq. `(11-4)` analytically to $\mu_y(\tau) = \Phi\bigl((m_y - \tau)/\sqrt{s_y^2 + \sigma_q^2}\bigr)$. Proxy jitter $\sigma_q$ inflates the effective spread and increases clean/noisy overlap.

Plugging in `E11-02`'s exact kernel parameters ($\pi_c = 0.65, m_1 = 3.55, s_1 = 0.28, m_0 = 2.45, s_0 = 0.32, \sigma_q = 0.18$): at $\tau = 3.0$, clean recall $\mu_1 = 95.08\%$ and noisy leakage $\mu_0 = 6.71\%$ yield $\mathrm{Prec}(3.0) = \mathbf{96.34\%}$; raising $\tau$ to `3.5` slashes clean recall to **`55.97%`** for just `+3.46 pp` precision (`99.80%`). Limit checks: $\sigma_q \to 0^+$ recovers an exact step oracle, whereas $\sigma_q \to \infty$ gives $\mu_1 = \mu_0 = 0.5$ and $\mathrm{Prec}(\tau) \equiv \pi_c$ (zero purification).

Eq. `(11-4)` suggests tracking retention and purity separately. **Failure boundary**: systematic negative proxy bias $\mathbb{E}[\epsilon_i] < 0$ on whispered, low-pitched, or heavily accented speech hides cohort-level erasure inside aggregate metrics, requiring stratified rejection audits.

Figure 54 shares 4,000 simulated clips with Chapters 12–13 `E12-04` and `E12-05` (seed 2026, about 15.22 h). Retention uses initial hours as its denominator. Purity uses the number of surviving clips at each stage.

![Figure 54 Six-stage Emilia-Pipe wild-audio curation survival, residual noise decay, and DNSMOS threshold sweep curves](../figures_en/fig54_ch11_emilia_data_funnel.png)

> **Three-Step Figure Reading Guide (Figure 54)**:
>
> 1. **Left**. From S1 to S2 duration retention falls from 95.42% to 92.47%, leaving 3,702 clips. Contamination by clip falls from 47.00% to 45.11% and mean SNR rises from 13.1 to 16.3 dB.
> 2. **Right**. Raising the threshold from 2.5 to 3.0 reduces retention from 39.76% to 36.24% and increases purity from 93.89% to 98.57%. The curves use different axes. Crossing has no optimality interpretation.
> 3. **Right tail**. Purity reaches 100% at 3.5 in this sample. Thresholds 3.9 and 4.0 retain 311 and 188 clips, or 6.95% and 4.15% of the original duration.

<a name="sec-11-3-3"></a>

### 11.3.3 Sharded Streaming I/O, Dynamic Bucketing & Leak-Free Packing

Curated million-hour corpora span tens to hundreds of tebibytes (TiB). Feeding millions of loose `.wav` files straight into a PyTorch `DataLoader` immediately triggers two throughput bottlenecks: **filesystem metadata IOPS starvation** from random opens, and **quadratic attention padding waste** from mixing 4-second and 40-second clips inside fixed batches.

For the I/O budget in `E11-08`, 100,000 clips averaging 256 KiB each occupy 25,000 MiB, about 24.41 GiB. Three random metadata operations per file give 300,000 operations. A volume sustaining 3,000 operations per second needs 100 s for metadata alone. Even ignoring payload transfer time, the effective rate cannot exceed 25,000 / 100 = 250 MiB/s.

Sequential sharding with WebDataset or Lhotse Shar (Żelasko et al., `arXiv:2110.12561`) groups 1,000 clips and their metadata per shard. Opening 100 shards at 0.5 ms each takes 0.05 s. At 1,200 MiB/s the total is about 25,000 / 1,200 + 0.05 = 20.8833 s, giving an effective rate of 1,197.13 MiB/s—about 4.79 times the loose-file estimate.

Both regimes follow a clean roofline: $t_{\mathrm{POSIX}} = \max(N_{\mathrm{clip}}\cdot\mathrm{IOPS}_{\mathrm{file}}/\mathrm{IOPS}_{\max},\, V_{\mathrm{tot}}/B_{\mathrm{seq}})$ versus $t_{\mathrm{WDS}} = V_{\mathrm{tot}}/B_{\mathrm{seq}} + (N_{\mathrm{clip}}/S_{\mathrm{shard}})t_{\mathrm{open}}$. **Shard-size failure boundary**: setting $S_{\mathrm{shard}} < 10$ regresses to metadata starvation, whereas multi-GiB shards collapse shard-level shuffle randomness across distributed ranks.

On disk, a `~256 MiB` `WebDataset` shard lays paired audio payloads and JSON metadata back to back so each worker opens one handle and streams sequentially:

```text
shard_00000.tar  (~256 MiB contiguous sequential archive, 1,000 cuts, 1 open)
├── 000001.flac   # 12.4 s clean speech (or pre-extracted codec token .npy)
├── 000001.json   # {"text": "...", "dnsmos": 3.52, "spk": "h8a1", "lic": "CC-BY-4.0"}
├── 000002.flac
├── 000002.json
└── ...           # Shard-level shuffle across ranks + small in-RAM shuffle buffer
```

Next compute the **padding and quadratic attention ledger** on a four-clip hand example matching `E11-08`: suppose a batch draws durations **`[4 s, 6 s, 5 s, 40 s]`**, occupying **`[50, 75, 63, 500]`** tokens at `12.5 Hz` (`688` real tokens total):

- **Naive fixed-length padding**: All four clips pad to `500`, inflating the tensor to $4 \times 500 = 2{,}000$ tokens with `1,312` blank `<PAD>` slots (**`65.60%` waste**). Worse, quadratic self-attention burns $4 \times 500^2 = 1{,}000{,}000$ FLOP units instead of the true $50^2 + 75^2 + 63^2 + 500^2 = 262{,}094$ units—wasting **`3.82×`** attention compute.
- **Duration-aware dynamic bucketing (`DynamicCutSampler`)**: Groups cuts by duration quantiles up to a fixed `max_duration` budget (`120–300 s/GPU`) with resumable state for preemptible clusters. Across `E11-08`'s 512 heavy-tailed clips, 8-bucket sampling cuts padding waste from **`69.35%`** to **`17.13%`** (**`4.40×`** attention speedup).
- **Unpadded sequence packing + `cu_seqlens` block-diagonal masking (`FlashAttention varlen`)**: Packs descending clips end to end with cumulative boundaries **`cu_seqlens = [0, 500, 575, 638, 688]`**. On the 512-clip corpus (`2048`-token bins), padding drops to **`2.15%`** (a `67.21 pp` drop; Chapter 12 `E12-07` reaches `0.90%`), delivering **`6.57×`** attention speedup with exact **`0.0`** cross-sample leakage.

How do we pack unrelated recordings into one flat 1D tensor without later clips attending to earlier timbre or content? Using the **`cu_seqlens`-driven block-diagonal causal mask**: for positions $(u, v)$, set $M_{u,v} = 0$ if $\mathrm{doc}(u) = \mathrm{doc}(v) \land u \ge v$ else $-\infty$, and reset RoPE indices per segment (`[0,1,2,3 | 0,1,2 | 0,1,2]`).

Quantifying the unmasked failure on Figure 148's `[A(4), B(3), C(3)]` under uniform logits: omitting `cu_seqlens` leaks **`4/5 = 80.0%`** of `B0`'s attention to `A` and **`7/8 = 87.5%`** of `C0`'s attention to `A+B`, while shifting `C`'s RoPE positions to `[7,8,9]`. Figure 148 illustrates this mechanism:

![Figure 148 Unpadded sequence packing and cu_seqlens block-diagonal causal attention mask preventing cross-sample leakage](../figures_en/fig148_concept_packing_block_diag_mask.png)

> **Three-Step Figure Reading Guide (Figure 148)**:
>
> 1. **Start at top-left `(a)` naive padding waste**: Three variable-length clips `A(4)`, `B(3)`, and `C(3)` pad up to length `4`; gray `PAD` slots routinely consume `30%–50%`—and up to `~70%` in heavy-tailed audio—of GPU memory and FLOPs.
> 2. **Check bottom-left `(b)` compact packing**: Concatenating all three into one length-`10` 1D stream `[A0..A3 | B0..B2 | C0..C2]` paired with one tiny offset vector **`cu_seqlens = [0, 4, 7, 10]`** unlocks `100%` active token throughput and resets rotary position embeddings (RoPE) cleanly at every boundary.
> 3. **Inspect the `10×10` block-diagonal mask in right panel `(c)`**: Green lower triangles hold `0` (in-segment causal visibility, e.g., `B2` sees only `B0, B1, B2`), red cross-segment blocks hold **$-\infty$** (blocking `B/C` from peeking at `A`), and gray upper triangles mask future tokens. Heed the bottom-right warning: omitting `cu_seqlens` turns every red block green, leaking one speaker's timbre and background noise into the next clip.

---

<a name="sec-11-4"></a>

## 11.4 Acoustic Deduplication, Contamination Defense, A/V Sync & Synthetic Collapse

Text LLM pretraining treats MinHash deduplication and decontamination as non-negotiable hygiene. Audio pipelines long overlooked four destructive data pathologies: **re-encoded acoustic near-duplicates**, **speaker-level train/test leakage**, **desynchronized web video**, and **prosodic model collapse under recursive TTS synthesis**.

<a name="sec-11-4-1"></a>

### 11.4.1 Large-Scale Acoustic MinHash LSH & Speaker-Disjoint Decontamination

Cross-posted podcasts, audiobook mirrors, and short-video dubs undergo MP3/AAC/Opus transcoding, slight tempo shifts, or edge trimming, defeating waveform MD5 hashes and exact transcript matching. Reliable deduplication must operate on a **codec-invariant acoustic representation**.

Production pipelines run two complementary fingerprinting tracks. First, low-dimensional spectral peak hashes (Chromaprint / time-frequency peak constellations) catch exact and mildly transcoded reposts. Second, discrete SSL or codec Layer-1 semantic tokens (`12.5–25 Hz`) are shingled into overlapping $n$-grams (typically $n = 4$) and indexed via **MinHash Locality-Sensitive Hashing (LSH)**.

To demystify the LSH S-curve formula from first principles, trace three tiny 10-token streams matching `E11-03` in four steps:

1. **Step 1: Shingle tokens into 4-grams and compute exact Jaccard similarity**. Let original clip $A = (12, 45, 7, 99, 3, 18, 42, 7, 55, 11)$, transcoded drift clip $B = (12, 45, 7, 99, 3, 18, 42, 7, 55, 88)$, and unrelated speech $C = (91, 4, 62, 18, 42, 7, 55, 33, 8, 19)$ (sharing only `(18, 42, 7, 55)` with $A$, so $|A \cap C| = 1$ and $|A \cup C| = 7 + 7 - 1 = 13$). Sliding a 4-token window displays the overlap of $A$ and $B$ directly:

    ```text
    7 four-grams of A: (12,45,7,99) (45,7,99,3) (7,99,3,18) (99,3,18,42) (3,18,42,7) (18,42,7,55) [42,7,55,11]
    7 four-grams of B: (12,45,7,99) (45,7,99,3) (7,99,3,18) (99,3,18,42) (3,18,42,7) (18,42,7,55) [42,7,55,88]
                       ^^^^^^^^^^^^^^^^^^^^^ First 6 identical (intersection=6), last 1 differs (union=8) ^^^^^^
    ```

    This yields exact Jaccard similarities:

    $$
    s(A, B) = \frac{|A \cap B|}{|A \cup B|} = \frac{6}{8} = 0.7500, \qquad s(A, C) = \frac{1}{13} \approx 0.0769
    $$

2. **Step 2: Why does one MinHash row collide with probability exactly $s$?** Applying a random permutation across $A \cup B$ and taking each set's minimum element makes every item in $A \cup B$ equally likely to land first. Both sets pick the same minimum precisely when the first item falls inside $A \cap B$, which happens with probability $|A \cap B| / |A \cup B| = s$.
3. **Step 3: Intra-band `AND` over $r$ rows sharpens the cutoff**. Splitting $K = b \cdot r$ independent MinHash rows into $b$ bands of $r$ rows requires all $r$ hashes within a band to match simultaneously, yielding single-band probability $s^r$ (crushing low-similarity matches toward zero).
4. **Step 4: Inter-band `OR` across $b$ bands lifts recall**. Flagging a candidate pair whenever **at least one** of the $b$ bands collides gives miss probability $(1 - s^r)^b$ and exact collision probability plus inflection threshold $s^*$:

$$
P_{\mathrm{hit}}(s; b, r) = 1 - \left(1 - s^r\right)^b, \qquad
s^* \approx \left(\frac{1}{b}\right)^{1/r}
\tag{11-5}
$$

Equation `(11-5)` lets engineers sculpt deduplication selectivity precisely. In [HB-07 Workshop 2 §3.1](../codes/chapters/ch00/research_en/07_capstone_voice_agent_and_omni_sft.md) and `E11-03`, production Setup A uses `128` hashes split into $b = 16$ bands of $r = 8$ rows, placing the S-curve knee at $s^* \approx 16^{-1/8} = 2^{-1/2} \approx 0.7071$.

Evaluating Eq. `(11-5)` together with exact false-negative rate $\mathrm{FNR}(s; b, r) = 1 - P_{\mathrm{hit}}(s; b, r) = (1 - s^r)^b$ exposes Setup A's ($b = 16, r = 8$) operating curve: near-duplicates at $s = 0.85$ hit **`99.38%`**, $s = 0.80$ misses **`5.30%`**, and our transcoded pair ($s = 0.75$) hits **`81.51%`** theoretically (`128`-hash estimate `0.7578`, `1/16` bands) yet suffers $\mathrm{FNR} = (1 - 0.75^8)^{16} = \mathbf{18.49\%}$—nearly one in five duplicates missed.

Note that $P_{\mathrm{hit}}(s^*)$ is not `50%`: at $s^* = (1/16)^{1/8} = 0.7071$, $P_{\mathrm{hit}}(s^*) = 1 - (15/16)^{16} = \mathbf{64.39\%}$ ($\mathrm{FNR} = 35.61\% \approx 1/e$), versus true 50%-hit point $s_{0.5} = (1 - 0.5^{1/16})^{1/8} = 0.6736$ and exact inflection $s_{\mathrm{inf}} = (7/127)^{1/8} = 0.6961$. While Setup A keeps unrelated speech ($s = 0.30$) false hits to **`0.105%`**, Setup B ($b = 32, r = 4$) cuts $\mathrm{FNR}(0.75)$ to **`0.00052%`** at the cost of **`22.91%`** false hits—explaining why decontamination uses lower-$r$ candidate retrieval followed by exact Jaccard verification.

Shingle length $n = 4$ balances specificity against bit-flip sensitivity: $n = 1, 2$ collide across common phonemes, whereas $n \ge 8$ lets one interior codec flip corrupt $n$ shingles. **Failure boundary**: tempo stretches above `5%` defeat fixed-stride token shingles unless CTC repeat-deduplication is applied first.

Benchmark contamination defense requires two coupled barriers:

1. **Clip-Level Evaluation Fingerprint Blocking**: Pre-index `LibriSpeech`, `VoxPopuli`, `GigaSpeech test`, `Seed-TTS-Eval`, `MMAU`, `VoiceBench`, and `AudioSet` test splits into a read-only `eval_bands` LSH index and drop any colliding crawled clip.
2. **Speaker-Disjoint Train/Test Splitting**: In `E11-04`'s 6-clip audit (`33.33%` raw leakage), one leak is an exact copy while the second is a **different sentence spoken by the same test speaker** (voiceprint cosine `0.999`, disjoint 4-grams). Clip-level LSH catches only the copy, leaving **`20.00%`** residual speaker leakage (`1/5`); adding WavLM / ECAPA-TDNN speaker clustering (blocking cosine $\ge 0.75$) drives residual leakage to exact **`0.00%`**.

<a name="sec-11-4-2"></a>

### 11.4.2 Audio-Visual Spatio-Temporal Sync Filtering & Re-Captioning

Raw web videos entering four-modality pretraining routinely suffer half-second lip-sync drift, unrelated off-screen narration or music overlays, and hard editorial cuts that break temporal causality.

Industrial A/V pipelines first segment continuous videos at shot boundaries (e.g., `PySceneDetect`) so single training windows never span unrelated scenes. Dedicated synchronization scorers—classical **SyncNet** for talking faces and **Synchformer** (Iashin et al., `arXiv:2401.16423`) for sparse general A/V cues—then sweep candidate lag $\Delta\tau \in [-\tau_{\max}, \tau_{\max}]$ to find peak offset $\Delta\hat{\tau}$ and confidence margin:

$$
\begin{aligned}
S(\Delta\tau) &= \frac{1}{T}\sum_{t=1}^{T} \frac{\langle \mathbf{v}_t, \mathbf{a}_{t+\Delta\tau}\rangle}{\|\mathbf{v}_t\|_2\,\|\mathbf{a}_{t+\Delta\tau}\|_2}, \\
\Delta\hat{\tau} &= \arg\max_{\Delta\tau \in [-\tau_{\max}, \tau_{\max}]} S(\Delta\tau), \qquad
\mathrm{SyncMargin} = S(\Delta\hat{\tau}) - \operatorname{median}_{\tau} S(\tau)
\end{aligned}
\tag{11-6}
$$

In Eq. `(11-6)`, cross-correlation lag $\Delta\tau \equiv \tau_{\mathrm{lag}} = t_{\mathrm{audio}} - t_{\mathrm{video}} = -\Delta_{\mathrm{AV}}$ (positive = audio lags video, negative = audio leads video) is the exact sign opposite of the book's unified **ITU-R BT.1359-1** audio-lead offset $\Delta_{\mathrm{AV}} = t_{\mathrm{video}} - t_{\mathrm{audio}} \in [-125, +45]\ \mathrm{ms}$ ([Chapter 8 §8.3.1](08_music-sfx-av-generation.md#sec-8-3-1), positive = audio leads, negative = audio lags), and is distinct from Chapter 6 continuous flow time $\tau \in [0, 1]$. At `25 fps` (`40 ms`/frame), discrete frame lag $\Delta k = \operatorname{round}(\Delta\tau \cdot f_{\mathrm{fps}})$ maps $\Delta_{\mathrm{AV}} \in [-125, +45]\ \mathrm{ms}$ (equivalently $\tau_{\mathrm{lag}} \in [-45, +125]\ \mathrm{ms}$) onto $\Delta k \in \{-1, 0, +1, +2, +3\}$ (`{-40, 0, +40, +80, +120} ms`), averaged over the $T - |\Delta k|$ overlapping frames.

The intuition is direct: an on-screen speaker yields a sharp cosine spike at the true lag, and using `median` instead of `mean` resists periodic speech or music sidelobes. For unrelated off-screen voiceover, the uncorrelated noise floor scales as $\mathrm{std}(S) \approx 1/\sqrt{T d}$—giving $1/\sqrt{80 \times 16} = 0.028$ on `E11-05`, matching its spurious peak `0.026`.

Why is the **ITU-R BT.1359-1 (1998)** broadcast detectability window $\Delta_{\mathrm{AV}} = t_{\mathrm{video}} - t_{\mathrm{audio}} \in [-125, +45]\ \mathrm{ms}$ (equivalently script lag $\tau_{\mathrm{lag}} \in [-45, +125]\ \mathrm{ms}$; see Chapters 6 §6.3.2, 8 §8.3.1, and Appendix B Eq. `(22-3)`) **asymmetric**? Light reaches our eyes virtually instantaneously while sound travels at `340 m/s`, so human perception tolerates audio arriving up to `125 ms` late ($\Delta_{\mathrm{AV}} = -125\ \mathrm{ms}$, $\tau_{\mathrm{lag}} = +125\ \mathrm{ms}$) yet flags audio arriving more than `45 ms` early ($\Delta_{\mathrm{AV}} > +45\ \mathrm{ms}$, $\tau_{\mathrm{lag}} < -45\ \mathrm{ms}$). The table below traces `E11-05`'s five speaker lags plus one off-screen voiceover (`margin >= 0.20`):

| Video Archetype (`E11-05`, `25 fps`) | Lag $\tau_{\mathrm{lag}}$ ($\Delta_{\mathrm{AV}}$) | Peak Lag $\Delta\hat{\tau}$ | Peak $S(\Delta\hat{\tau})$ | $\mathrm{SyncMargin}$ | ITU $\Delta_{\mathrm{AV}}\in[-125,+45]$ | Pipeline Routing Verdict |
|---|---:|---:|---:|---:|---|---|
| Severe early audio | `-240 ms` (`+240 ms`) | `-240 ms` | `0.943` | `0.899` | Fail | **`REJECT_OR_RESYNC`** (shift required) |
| Mild early audio | `-120 ms` (`+120 ms`) | `-120 ms` | `0.939` | `0.944` | Fail | **`REJECT_OR_RESYNC`** (`>+45 ms` lead limit) |
| Exact synced speech | **`0 ms` (`0 ms`)** | **`0 ms`** | **`0.938`** | `0.924` | **Pass** | **`KEEP_AV_SYNC`** (tight AV corpus) |
| Mild late audio | **`+80 ms` (`-80 ms`)** | **`+80 ms`** | **`0.942`** | `0.949` | **Pass** | **`KEEP_AV_SYNC`** (within `-125 ms` lag) |
| Severe late audio | `+200 ms` (`-200 ms`) | `+200 ms` | `0.941` | `0.937` | Fail | **`REJECT_OR_RESYNC`** (audio trails lips) |
| Off-screen voiceover | None | `+80 ms` (spurious) | `0.026` | **`0.021`** | Low margin | **`ROUTE_AUDIO_ONLY`** (audio-only shard) |

Notice the bottom row carefully: random noise in the off-screen voiceover happens to peak inside `+80 ms`. Without gating on $\mathrm{SyncMargin}$ (`0.0205 < 0.20`), it would corrupt the tightly synced AV set; with margin gating, it routes cleanly to audio-only shards. **Failure boundary**: camera-on-listener shots (valid audio routed out of AV sync) and periodic percussion or fixed-BPM music (multiple equal peaks collapsing `SyncMargin`) both fool correlation gating without active-speaker detection.

Clip descriptions from `AudioSetCaps` (`arXiv:2411.18953`) and `Qwen3-Omni-Captioner` help relabel environmental sounds. For long recordings, [Qwen-Audio-3.1-Captioner](https://arxiv.org/html/2612.14740v1) segments speech, sound events and backgrounds independently on a shared 160 ms grid. An event crossing windows appears only where it ends. If the second window starts at 60 s, local times `[−0.32, 0.48] s` become `[59.68, 60.48] s`. Clipping the negative start to zero loses 0.32 s. Timestamp resolution gives no guarantee of localization accuracy.

<a name="sec-11-4-3"></a>

### 11.4.3 Synthetic Speech Model Collapse & Prosody Homogenization

Because organic archives lack massive multi-turn voice-assistant dialogues and interruption recoveries, modern recipes rely heavily on TTS-generated speech (`VoiceAssistant-400K`, Moshi's `20k+ h` synthetic chats, `GLM-4-Voice` token streams). Yet **recursive synthetic model collapse** (Shumailov et al., *Nature* 2024, DOI `10.1038/s41586-024-07566-y`) strikes audio with particular severity.

Model shrinking variation in tempo and breath pauses with $\gamma_{\mathrm{dec}}\in(0,1)$. For $n>1$ iid draws, the expected sum of squared deviations is $n\sigma^2-n\operatorname{Var}(\bar X)=(n-1)\sigma^2$. Dividing by $n$ gives shrinkage $1-1/n$. Dividing by $n-1$ is unbiased. Substitution of $n_{\mathrm{eff}}$ is a modeling assumption.

Write $\rho=\rho_{\mathrm{real}}$. For means $m_1,m_2$ and variances $V_1,V_2$, total variance is $V=\rho V_1+(1-\rho)V_2+\rho(1-\rho)(m_1-m_2)^2$. Equal weights, means 0 and 2, and unit variances give total variance 2. The next equation assumes equal means, so the last term vanishes. Define per-generation contraction $\alpha \triangleq \gamma_{\mathrm{dec}}(1 - 1/n_{\mathrm{eff}}) < 1$ and original human prosodic variance $\sigma_0^2$. Mixing a fraction $\rho_{\mathrm{real}} \in [0, 1]$ of **real human anchor speech** (variance $\sigma_0^2$) with $1 - \rho_{\mathrm{real}}$ recursive synthetic speech (variance $\alpha\,\mathbb{E}[\sigma_{g-1}^2]$) forms a convex combination at generation $g$. Setting $\mathbb{E}[\sigma_g^2] = \mathbb{E}[\sigma_{g-1}^2] = \sigma_\infty^2$ and solving $[1 - (1 - \rho_{\mathrm{real}})\alpha]\sigma_\infty^2 = \rho_{\mathrm{real}}\sigma_0^2$ yields the steady-state fixed point:

$$
\begin{aligned}
\mathbb{E}\!\left[\sigma_g^2\right] &= \rho_{\mathrm{real}}\,\sigma_0^2 + (1 - \rho_{\mathrm{real}})\,\gamma_{\mathrm{dec}}\!\left(1 - \frac{1}{n_{\mathrm{eff}}}\right)\mathbb{E}\!\left[\sigma_{g-1}^2\right], \\
\sigma_\infty^2 &= \frac{\rho_{\mathrm{real}}}{1 - (1 - \rho_{\mathrm{real}})\,\gamma_{\mathrm{dec}}\!\left(1 - 1/n_{\mathrm{eff}}\right)}\,\sigma_0^2
\end{aligned}
\tag{11-7}
$$

Let $q \triangleq (1 - \rho_{\mathrm{real}})\alpha$ and $\Delta_g \triangleq \mathbb{E}[\sigma_g^2] - \sigma_\infty^2$. Subtracting the fixed-point identity $\sigma_\infty^2 = \rho_{\mathrm{real}}\sigma_0^2 + q\sigma_\infty^2$ from the first line of Eq. `(11-7)` cancels the constant term directly, giving $\Delta_g = q\,\Delta_{g-1} = q^g\Delta_0$ and the closed-form solution for any generation $g$:

$$
\mathbb{E}\!\left[\sigma_g^2\right] = \sigma_\infty^2 + \left(\sigma_0^2 - \sigma_\infty^2\right)\!\left[(1 - \rho_{\mathrm{real}})\,\alpha\right]^{g}
$$

The table below tracks `E11-06` across ten generations with $\sigma_0^2 = 1.0$, $\gamma_{\mathrm{dec}} = 0.85$, and $n_{\mathrm{eff}} = 100$ ($\alpha = 0.85 \times 0.99 = 0.8415$):

| Generation $g$ | $\rho_{\mathrm{real}} = 0.00$ (Closed Synthetic Loop) | $\rho_{\mathrm{real}} = 0.25$ (`25%` Human Anchor) | $\rho_{\mathrm{real}} = 0.50$ (`50%` Human Anchor) |
|---|---:|---:|---:|
| **Gen 0** (Original human) | `1.0000` (`100.0%`) | `1.0000` (`100.0%`) | `1.0000` (`100.0%`) |
| **Gen 1** | `0.8415` (`84.2%`) | `0.8811` (`88.1%`) | `0.9208` (`92.1%`) |
| **Gen 2** | `0.7081` (`70.8%`) | `0.8061` (`80.6%`) | `0.8874` (`88.7%`) |
| **Gen 5** | `0.4220` (`42.2%`) | `0.7100` (`71.0%`) | `0.8650` (`86.5%`) |
| **Gen 8** | **`0.2514` (`25.1%`)** | `0.6858` (`68.6%`) | `0.8633` (`86.3%`) |
| **Gen 10** | **`0.1780` (`17.8%`)** | **`0.6810` (`68.1%`)** | **`0.8632` (`86.3%`)** |
| **Fixed Point $\sigma_\infty^2$** | **`0.0000` (Complete collapse)** | **`0.6777` (Holds `67.8%`)** | **`0.8632` (Holds `86.3%`)** |

Equation `(11-7)` and the trajectory above establish two sharp engineering laws:

- **Closed-loop synthetic collapse ($\rho_{\mathrm{real}} = 0$)**: $\mathbb{E}[\sigma_g^2] = \alpha^g \sigma_0^2 \to 0$ with half-life $g_{1/2} = \ln(1/2)/\ln\alpha$. At $\alpha = 0.8415$, $g_{1/2} = \mathbf{4.02}$ generations (Gen 0 `1.00` → Gen 4 `0.50` → Gen 8 `0.251`), leaving just `17.8%` by Gen 10. Even at $n_{\mathrm{eff}} \to \infty$, low-temperature or top-$p$ TTS decoding ($\gamma_{\mathrm{dec}} = 0.85$ vs. `0.99`) accounts for **`~94%`** of per-round shrinkage and still collapses variance to zero.
- **Concave human-anchor leverage and boundary**: With equal means and $0 < \alpha < 1$, any fixed $\rho_{\mathrm{real}} > 0$ yields a positive fixed point with strong concave leverage—the first **`25%`** human speech jumps $\sigma_\infty^2$ from `0%` to **`67.8%`** (`0.6810` at Gen 10, `0.6777` steady state). Positive aggregate variance, however, does not guarantee retention of rare prosodic patterns.

#### 🎧 Comparison Audio Group 2 · Two synthetic pitch contours

**Lower the volume before playback.** Both 16 kHz mono clips share export gain `0.959805`. See [`MANIFEST.json`](../codes/chapters/ch09/audio/MANIFEST.json). The filenames `Gen 0` and `Gen 8` label independently designed synthetic scenarios. Neither uses a human recording or eight training rounds. The generator deliberately flattens pitch and attenuates high frequencies in the second clip. The designed contours retain about $(1.44/33.57)^2 \approx 0.184\%$ of pitch variance. Read the model prediction in Figure 156 separately.

| Audio Clip (`16 kHz` Mono, Shared Gain `0.959805`) | Duration | RMS / Peak (dBFS) | Timestamped Listening Cues & Acoustic Measurements |
|---|---:|---|---|
| [ch09_collapse_gen0_natural_prosody.wav](../codes/chapters/ch09/audio/ch09_collapse_gen0_natural_prosody.wav) | `2.56 s` | `-14.112` / `-1.412` | **`0.00–2.56 s`**: Expressive intonation sweep ($f_0$ std **`33.57 Hz`**), natural mid-clause breath pause at **`1.08–1.34 s`**, and **`6.13%`** energy above `3 kHz` giving crisp consonant articulation |
| [ch09_collapse_gen8_monotone.wav](../codes/chapters/ch09/audio/ch09_collapse_gen8_monotone.wav) | `2.56 s` | `-14.466` / `-4.133` | **`0.00–2.56 s`**: Flattened robotic pitch ($f_0$ std collapses to **`1.44 Hz`**—**`99.82%` variance collapse**!), uniform cadence erasing the breath pause, and **`>3 kHz`** consonant energy plunging to **`0.0%`** (**`99.99%` drop**), sounding dull and muffled |

![Figure 156: Acoustic MinHash LSH S-curve threshold pitfall and 8-generation recursive synthetic f0 variance collapse vs. human-anchor fixed points](../figures_en/fig156_ch09_lsh_scurve_synthetic_collapse.png)

Figure 156 quantifies both data-hygiene defenses side by side. In panel `(a)`, at $b=16, r=8$ the nominal LSH threshold $s^* = 0.7071$ achieves only **`64.39%`** collision recall—leaking over one-third of near-duplicates unless tuned leftward. In panel `(b)`, the closed-loop model in Eq. (11-7) ($g=0\dots 8$) collapses $f_0$ variance to **`25.14%`** (`0.15%` $2\sigma$ tail retention), whereas anchoring `20%` or `50%` human speech holds steady-state variance at **`61.2%`** and **`86.32%`**.

---

<a name="sec-11-5"></a>

## 11.5 Four-Modality Omni Pretraining & Anti-Forgetting Curricula

Once corpora pass curation, deduplication, and licensing gates, the decisive design problem shifts to **curriculum design and cross-modal gradient orchestration**: integrating text, image, audio, and video streams whose token rates differ by two orders of magnitude without erasing core math and coding reasoning.

<a name="sec-11-5-1"></a>

### 11.5.1 Five-Stage Progressive Curriculum & Flagship Omni Blueprints

Modern omni foundation models abandoned single-stage encoder grafting in favor of a disciplined **five-stage progressive curriculum** following three rules: gradual unfreezing, comprehension before generation, and likelihood before alignment. **Figure 122** connects the upstream curation ribbon to the five-stage freeze/train matrix and modality mix bars (the detailed multi-stream SFT loss mask and five anti-forgetting defenses live in [Chapter 12 Figure 166](12_multimodal-sft-and-preference.md#sec-12-2-2)):

![Figure 122: Emilia-Pipe curation ribbon feeding the five-stage omni freeze/unfreeze training matrix and multimodal data-mix bars](../figures_en/fig122_concept_five_stage_training.png)

> **Three-Step Figure Reading Guide (Figure 122)**:
>
> 1. **Read top ribbon `(a)` upstream ingestion**: Wild audio passes through `S1 Loudness → S2 Separation → S3 Diarization → S4 VAD → S5 Quality ≥ 3 → S6 Multi-ASR`, retaining `~36%` clean speech (full funnel in **Figure 54**; unpadded packing and `cu_seqlens` masks in **Figure 148**).
> 2. **Follow main matrix `(b)` freeze/train handoffs left to right**: **Stage 1 (Alignment)** freezes the LLM and trains projectors; **Stage 2 (Interleaved CPT)** unfreezes with `~50%` text replay; **Stage 3 (Talker Pretraining)** freezes Thinker to train Talker (Stages 1–3 live in this chapter), handing off to [Chapter 12](12_multimodal-sft-and-preference.md)'s **Stage 4 (Multimodal SFT)** and **Stage 5 (Preference & RL)**.
> 3. **Check the text/audio mix bars along the bottom**: Schedules shift from pure alignment in Stage 1 to half-text replay in Stage 2 and balanced SFT in Stage 4; the unified forgetting bound appears in §11.5.3 Eq. `(11-10)`, and detailed multi-stream masks plus the five anti-forgetting defenses live in Chapter 12 **Figure 166** and `E12-03`.

Breaking down each stage's freeze/unfreeze boundary clarifies how the curriculum stabilizes cross-modal gradients:

1. **Stage 1 (Encoder–Projector Alignment Warmup)**: Freeze the text LLM backbone completely and train audio encoders, vision encoders, and cross-modal projectors on ASR, audio captions, and image-text pairs. Computing cross-entropy strictly on text tokens aligns acoustic geometry before unfreezing prevents gradient shock.
2. **Stage 2 (Four-Modality Interleaved Continual Pretraining)**: Unfreeze the backbone (or route via sparse MoE / MoLoRA adapters), combining unsupervised audio, synchronized A/V streams, interleaved speech-text, and **`45%–55%` pure text replay** while expanding context from `8k` toward `32k`, `256k`, or `1M+` tokens.
3. **Stage 3 (Talker & Acoustic Codec LM Pretraining)**: For native speech output, freeze the Thinker or decouple it from speech-output training. Train the Talker or Depth Transformer independently to predict discrete acoustic codebooks from semantic hidden states or Inner Monologue prefixes.
4. **Stages 4–5 (Multimodal/Duplex SFT & RL Alignment)**: Covered in Chapters 12–13—establishing spoken chat conventions and turn boundaries before aligning reasoning and prosody via offline preference optimization, verifiable RL, and Rubric generative-RM Audio RLHF.

Beginners often ask which modules stay frozen and what learning rates apply in each stage. The quick-reference matrix below summarizes standard industrial settings:

| Training Stage | Audio / Vision Encoder | Cross-Modal Projector | Text Backbone (Thinker) | Speech Output Head (Talker) | Text Replay & Main LR |
|---|---|---|---|---|---|
| **Stage 1: Alignment** | Frozen or low-LR tune | **Full train** (high LR `2e-4`) | **Fully frozen** | Detached | Cross-modal alignment (`0%` text) |
| **Stage 2: Interleaved CPT** | Low-LR unfreeze | Mid-LR unfreeze | **Unfrozen** (low LR `3e-5`) | Detached or semantic only | **`45%–55%` pure text replay** |
| **Stage 3: Talker Pretrain** | Frozen | Frozen | **Frozen** (blocks gradient shock) | **Full train** (RVQ / flow matching) | Preserves zero Thinker drift |
| **Stage 4: Multimodal SFT** | Frozen or LoRA | Fine-tuned | **LoRA / light unfreeze** | Joint instruction & turn timing | Mix `20%–50%` text instructions |
| **Stage 5: Preference & RL** | Frozen | Frozen | **DPO/GRPO/GSPO/RLHF** | **DiffRO / Flow-GRPO** | KL anchor + prosody guardrails |

The table below compares verified pretraining recipes across eleven flagship open and closed omni models. Architectural dissections live in Chapter 6; `3:1 Gated DeltaNet` pairs three linear gated-recurrence layers per full-attention layer for long windows, and NIAH denotes needle-in-a-haystack retrieval across multi-hour audio:

| Flagship System & Verified Source | Pretraining Scale & Stages 1–3 Curriculum | Interleaving & Anti-Forgetting Mechanism |
|---|---|---|
| **Moshi** (`2410.00037`) | Stage 1: `7M` h raw audio + **`50%` text replay**; Stage 2: diarization-simulated multistream | Time-aligned Inner Monologue prefix + `50%` text replay |
| **GLM-4-Voice** (`2412.02612`) | GLM-4-9B continual pretraining to **`1T` tokens** mixing speech & synthetic interleaved streams | Lightweight text-to-token synthesizer skips neural vocoding |
| **Gemini 1.5 / 2.5** (`2403.05530` / `2507.06261`) | Native four-modality sparse MoE spanning **`1M–2M` tokens** (`~11–19 h` audio) | Unified native audio I/O; `>99%` multi-hour audio NIAH |
| **VITA-1.5 / Ola** (`2501.01957` / `2502.04328`) | Progressive modality onboarding (text+image → video → speech) | Staged alignment suppresses early cross-modal gradient clash |
| **Phi-4-Multimodal** (`2503.01743`) | Freeze the `3.8B` text backbone and pretrain the audio encoder and projector on **`~2M` h** of ASR data in eight languages | **MoLoRA** routes by modality. Speech post-training freezes the encoder and updates the projector and $\mathrm{LoRA}_A$ |
| **Qwen2.5-Omni** (`2503.20215`) | Over **`1.2T` multimodal tokens** (`~300B` audio, `~100B` AV); align → interleave → `32k` | Thinker–Talker decoupling blocks acoustic residual interference |
| **Kimi-Audio** (`2504.18425`) | Over **`13M` h** speech, music, SFX; unimodal → audio-text map → interleaved streams | `12.5 Hz` discrete semantic tokens + continuous Whisper features |
| **Qwen3-Omni** (`2509.17765`) | Text-first + mixed four-modality pretraining; 16-codebook streaming Talker + MTP | `30B-A3B` sparse MoE partitions capacity (token counts undisclosed) |
| **Qwen3.5-Omni** (`2604.15804`) | `3:1` Gated DeltaNet hybrid attention MoE supporting **`256K`** long AV context | **ARIA** adaptive rate interleaving curbs skipped words & stalls |
| **Fun-Audio-Chat / MiMo-Audio** (`2512.20156` / `2512.23808`) | MiMo-Audio **`>100M` h** (Stage 2 **`~5T` tokens**, `2.6T` txt : `2.4T` aud); Fun-Audio-Chat `5 Hz` | Crossing `100M` h at `5–6.25 Hz` unlocks emergent audio few-shot ICL |
| **MiniCPM-o 4.5** (`2604.27393`) | `9B` edge full-duplex AV training (`SigLIP2` + `Whisper-medium` + `Qwen3-8B` + `CosyVoice2`) | `1 Hz` audiovisual time-division multiplexing (TDM) duplex clock |

<a name="sec-11-5-2"></a>

### 11.5.2 Four-Modality Token Budgeting, Loss Reweighting & ARIA Interleaving

Joint four-modality batches harbor a silent optimization hazard: **dense-video gradient domination**. Consider a 10-second conversational video clip (with no static image): the transcript uses `35` tokens, `12.5 Hz` audio uses `125` tokens, and `2 fps` video at `256` tokens/frame emits `5,120` visual tokens—**`96.97%`** of the `5,280`-token sequence.

Under uniform token-averaged cross-entropy, nearly every gradient step chases static background visual patches while starving text logic and sparse acoustic cues. Modern omni pretraining applies **modality-balanced loss reweighting**: summing only over active batch modalities $\mathcal{M}_{\mathrm{act}}$ ($N_m = |\mathcal{I}_m| > 0$, guarding against $0^{-\gamma}$ when `img = 0`), with priority weights $\omega_m$ and balancing exponent $\gamma \in [0, 1]$:

$$
\begin{aligned}
\mathcal{L}_{\mathrm{omni}}(\theta) &= \sum_{m \in \mathcal{M}_{\mathrm{act}}} \frac{\omega_m}{Z_{\mathrm{omni}}\, N_m^{\gamma}} \sum_{t \in \mathcal{I}_m}\bigl(-\ln \pi_\theta(x_t \mid x_{<t})\bigr), \\
\mathcal{M}_{\mathrm{act}} &= \{m \in \{\mathrm{txt}, \mathrm{img}, \mathrm{aud}, \mathrm{vid}\} : N_m > 0\}, \quad
Z_{\mathrm{omni}} = \sum_{m \in \mathcal{M}_{\mathrm{act}}} \omega_m\, N_m^{1 - \gamma}
\end{aligned}
\tag{11-8}
$$

Rewriting Eq. `(11-8)` via per-modality means $\bar{\ell}_m = \frac{1}{N_m}\sum_{t \in \mathcal{I}_m}\ell_t$ exposes a convex combination $\mathcal{L}_{\mathrm{omni}} = \sum_{m \in \mathcal{M}_{\mathrm{act}}} s_m(\gamma)\,\bar{\ell}_m$ with shares $s_m(\gamma) = \omega_m N_m^{1-\gamma}/Z_{\mathrm{omni}}$ ($\sum_m s_m = 1$), while per-token gradient weight scales as $N_m^{-\gamma}$.

Plugging the 10-second clip (`txt = 35, img = 0, aud = 125, vid = 5,120`, $\omega_m = 1$, matching `E11-07`) into Eq. `(11-8)` yields per-token text-to-video weight ratio $(5120/35)^\gamma$:

- **$\gamma = 0$ (global token average, `1.0×` per-token ratio)**: Shares scale as $N_m$; video takes `5120 / 5280 = 96.97%`, leaving text plus audio just **`3.03%`**.
- **$\gamma = 0.5$ (square-root balance, `12.1×` per-token ratio)**: Shares scale as $\sqrt{N_m}$ (`5.92 / 11.18 / 71.55`, sum `88.65`); text plus audio jump **`6.4×`** to **`19.29%`** while video drops to `80.71%`.
- **$\gamma = 1.0$ (per-modality equality, `146.3×` per-token ratio)**: Every active modality gets **`33.33%`**. **Failure boundary**: at $\gamma = 1.0$, a batch containing just `2` noisy text tokens alongside `5,120` video tokens amplifies each text token **`2,560×`**, destabilizing training—explaining why $\gamma = 0.5$ paired with cross-batch accumulation and spatial pooling is preferred.

For streaming speech-text interleaving, **Qwen3.5-Omni** (`arXiv:2604.15804`) introduced **Adaptive Rate Interleaving Alignment (ARIA)**. Fixed ratios (such as rigid 1-text-to-4-audio schedules) cause skipped words during fast speech and decoding stalls during slow pauses.

Given codec frame rate $f_r$ (Hz, as in Eq. `(11-1)`), local chunk subword count $n_{\mathrm{txt}}(k) \triangleq \Delta w_k \ge 1$, and instantaneous speaking rate $r_{\mathrm{spk}}(k)$ (tokens/s), ARIA clamps the ratio into $[\rho_{\min}, \rho_{\max}]$ before allocating acoustic length $n_{\mathrm{aud}}(k)$:

$$
\begin{aligned}
\rho_{\mathrm{interleave}}(k) &= \operatorname{clip}\!\left(\frac{f_r}{r_{\mathrm{spk}}(k)},\, \rho_{\min},\, \rho_{\max}\right), \\
n_{\mathrm{aud}}(k) &= \left\lceil \rho_{\mathrm{interleave}}(k)\, n_{\mathrm{txt}}(k) \right\rceil, \qquad n_{\mathrm{txt}}(k) \triangleq \Delta w_k
\end{aligned}
\tag{11-9}
$$

Trace Eq. `(11-9)` across four chunks of varying speaking rate matching `E11-08`, with $f_r = 12.5\ \mathrm{Hz}$, $n_{\mathrm{txt}} = 4$ subwords per chunk, and safety clamp $[\rho_{\min}, \rho_{\max}] = [2.0, 6.0]$:

| Rate Chunk $k$ | Speaking Rate $r_{\mathrm{spk}}$ | Raw Ratio $f_r / r_{\mathrm{spk}}$ | Clamped Ratio $\rho_{\mathrm{interleave}}$ | Allocated Audio $n_{\mathrm{aud}}$ | Chunk Audio Wait (ms) |
|---|---:|---:|---:|---:|---:|
| Chunk 1 (Brisk speech) | `5.0 tok/s` | `2.50` | `2.50` (native) | **`10`** | `800 ms` |
| Chunk 2 (Normal rate) | `3.5 tok/s` | `3.57` | `3.57` (native) | **`15`** | `1,200 ms` |
| Chunk 3 (Slow pause) | `1.5 tok/s` | `8.33` (too slow) | **`6.00` (upper clamp)** | **`24`** (avoids `34`) | **`1,920 ms`** (was `2,720 ms`) |
| Chunk 4 (Fast elision) | `8.0 tok/s` | `1.56` (too fast) | **`2.00` (lower clamp)** | **`8`** (prevents drops) | `640 ms` |

Without the upper clamp, slow Chunk 3 would emit `34` audio tokens (`2,720 ms`) before returning to text, stalling streaming latency. ARIA's `6.00` ceiling caps wait time at `1,920 ms` while the `2.00` floor preserves acoustic resolution in fast Chunk 4, interleaving `16` text and `57` audio tokens into **`73`** smooth tokens total.

<a name="sec-11-5-3"></a>

### 11.5.3 Text-Replay Pareto Knee, Mixing Temperature & Anti-Forgetting Bounds

During Stage 2 full-parameter continual pretraining, teams continuously tune two scheduling knobs: **domain mixing temperature $T_{\mathrm{mix}}$** and **pure text replay ratio $\rho_{\mathrm{txt}}$**.

Picture anti-forgetting as a tug-of-war. Audio updates (share $1 - \rho_{\mathrm{txt}}$) exert cross-modal interference pull $\bar{g}_{a\to t}$ away from the text minimum, while pure text replay (restoring stiffness $\kappa_{\mathrm{rep}}$) pulls weights back and structural isolation $\mu_{\mathrm{iso}}$ (MoLoRA freezing or sparse expert routing) acts as a rigid guardrail. At equilibrium, text-loss drift satisfies:

$$
\Delta \mathcal{L}_{\mathrm{txt}}
\le \frac{1 - \rho_{\mathrm{txt}}}{\rho_{\mathrm{txt}}\,\kappa_{\mathrm{rep}} + \mu_{\mathrm{iso}}}\,\bar{g}_{a\to t}^{2}
+ \beta_{\mathrm{anchor}}\, D_{\mathrm{KL}}\!\left(\pi_\theta(\cdot \mid \mathbf{X}_t)\,\|\,\pi_0(\cdot \mid \mathbf{X}_t)\right)
\tag{11-10}
$$

Here $\pi_\theta$ and $\pi_0$ denote the updated and frozen text policies, $\mathbf{X}_t$ is a pure-text anchor batch, and $\beta_{\mathrm{anchor}} \ge 0$ weights KL anchoring. In `E11-07`'s sweep, full-parameter tuning ($\mu_{\mathrm{iso}} = 0$) diverges at zero replay, holds bound **`1.4445`** at `10%` replay, and drops nearly ninefold to **`0.1625`** at `50%` replay—whereas frozen-backbone MoLoRA ($\mu_{\mathrm{iso}} \to \infty$) drives the first term to exact **`0.0`**.

Equation `(11-10)` unifies all five anti-forgetting defenses algebraically: strict parameter isolation ($\mu_{\mathrm{iso}} \to \infty$, MoLoRA) pins text drift to zero, whereas full-parameter unfreezing ($\mu_{\mathrm{iso}} = 0$) requires strong text replay $\rho_{\mathrm{txt}}$ or self-generated context distillation (**DiVA** `arXiv:2410.02678`, **DeSTA2.5-Audio** `arXiv:2507.02768`) to suppress the KL term.

**Figure 55** plots five-domain temperature mixing on the left (matching `E11-07`; four-domain toy in Chapters 12–13 `E12-01`) alongside the text-replay forgetting ODE on the right (matching `E11-07` and Chapters 12–13 `E12-02`), locating both scheduling knees:

![Figure 55 Temperature-scaled multi-domain mixing shares, rare-dialect oversampling boosts, and text-replay voice-tax Pareto knee curves](../figures_en/fig55_ch11_multistage_curriculum_mix.png)

> **Three-Step Figure Reading Guide (Figure 55)**:
>
> 1. **Read left panel `(a)` dual bands for rare-domain uplift**: Stacked bars show raw domain shares `[50%, 25%, 15%, 8%, 2%]` flattening across $T_{\mathrm{mix}} \in \{1, 1.5, 2, 3, 5\}$, while the upper red dashed curve tracks rare-dialect oversampling—climbing from `2.0% (1.0×)` at $T_{\mathrm{mix}}=1$ to `7.0% (3.5×)` at $T_{\mathrm{mix}}=2$, `10.2% (5.1×)` at $T_{\mathrm{mix}}=3$, and **`13.6% (6.8×)`** at $T_{\mathrm{mix}}=5$ (compressing English from `50.0%` to `25.8%`, where higher $T_{\mathrm{mix}}$ risks memorizing small pools).
> 2. **Check the red and blue extremes in right panel `(b)`**: The x-axis sweeps pure text replay $\rho_{\mathrm{txt}} \in [0, 1]$. At $\rho = 0$ (audio only), text accuracy plunges **`43.7 pp` to `34.4%`** (severe voice tax); at $\rho = 1$ (text only), text holds `78.0%` while audio accuracy drops to **`0.0%`**.
> 3. **Lock onto the green Pareto knee band and purple reference line**: The dark-green harmonic mean forms a smooth arch across **`0.45–0.60`** and peaks at **`70.86%`** ($\rho_{\mathrm{txt}} = 0.55$)—matching Moshi (`50%`) and MiMo-Audio (`52%`) closely. The top purple dotted line (`MoLoRA frozen text 78.0%`) confirms that zero-degradation text requirements favor parameter isolation over full unfreezing. Closed-form ODE derivations and SFT schedules continue in [Chapter 12 §12.1](12_multimodal-sft-and-preference.md).

---

<a name="sec-11-6"></a>

## 11.6 Worked Numerical Examples, Failure-Boundary Ledger & Hands-On Exercises

<a name="sec-11-6-1"></a>

### 11.6.1 Three Zero-GPU Hand-Worked Numerical Examples

The three walkthroughs below verify acoustic deduplication, million-hour curation attrition, and four-modality/synthetic collapse budgets with a pocket calculator; every number is cross-checked automatically in `E11-02`, `E11-03`, `E11-06`, and `E11-07`:

**Worked Example 1 (Acoustic MinHash LSH Tuning, Eq. `(11-5)`)**: A team runs $K = 128$-hash MinHash over 4-gram semantic tokens for deduplication and `MMAU`/`VoiceBench` contamination blocking, comparing Setup A ($b = 16, r = 8$) vs. Setup B ($b = 32, r = 4$) at near-duplicate similarity $s = 0.80$ and unrelated speech $s = 0.30$.

- **Step-by-step calculation**: Substitute into Eq. `(11-5)` $P_{\mathrm{hit}}(s; b, r) = 1 - (1 - s^r)^b$—first compute single-band hit $s^r$, then all-$b$-band miss $(1 - s^r)^b$, then subtract from $1$.
- **Setup A ($s^* \approx 16^{-1/8} = 0.7071$)**: At $s = 0.80$, $0.80^8 = 0.16777$, $(1 - 0.16777)^{16} = 0.05295$, so $P_{\mathrm{hit}} = \mathbf{94.70\%}$. At $s = 0.30$, $0.30^8 = 6.561 \times 10^{-5}$, giving $P_{\mathrm{hit}} \approx 16 \times 6.561 \times 10^{-5} = \mathbf{0.105\%}$.
- **Setup B ($s^* \approx 32^{-1/4} = 0.4204$)**: At $s = 0.80$, $0.80^4 = 0.4096$, giving $P_{\mathrm{hit}} = 1 - (0.5904)^{32} > 99.99\%$; yet at $s = 0.30$, $0.30^4 = 0.0081$ produces $P_{\mathrm{hit}} = 1 - (0.9919)^{32} = \mathbf{22.91\%}$ false drops. Use Setup A for corpus deduplication and pair with exact verification on small eval-leak tables.

**Worked Example 2 (Million-Hour Funnel Attrition & DNSMOS Proxy Noise, Eqs. `(11-3)`–`(11-4)`)**: A commercial crawl harvests $H_0 = 500{,}000\ \mathrm{h}$ with conditional stage pass rates $r_1 = 0.95,\ r_2 = 0.97,\ r_3 = 0.76,\ r_4 = 0.75,\ r_5 = 0.78,\ r_6 = 0.88$. Compute clean output hours and the false-rejection rate of an expressive clip ($q = 3.20, \sigma_q = 0.18$) at $\tau = 3.0$ vs. $\tau = 3.5$.

- **Step-by-step calculation**: Multiply all six survival ratios in Eq. `(11-3)`: $0.95 \times 0.97 = 0.9215$, $\times 0.76 = 0.70034$, $\times 0.75 = 0.525255$, $\times 0.78 = 0.409699$, $\times 0.88 = 0.360535$, yielding $H_{\mathrm{clean}} = 500{,}000 \times 0.360535 = \mathbf{180{,}267.52\ \mathrm{h}}$.
- **Proxy false-rejection calculation**: By Eq. `(11-4)`, at $\tau = 3.0$, $z = (3.20 - 3.0)/0.18 = +1.111$, so pass probability is $\Phi(1.111) = 86.67\%$ (`13.33%` false rejection). Raising the gate to $\tau = 3.5$ flips $z = -1.667$, crashing pass probability to $\Phi(-1.667) = \mathbf{4.78\%}$ (**`95.22%`** of valid expressive clips lost).

**Worked Example 3 (Four-Modality Gradient Rebalancing & Synthetic Prosody Floor, Eqs. `(11-7)`–`(11-8)`)**:

- **Problem**: (a) A 10 s AV clip has $N_{\mathrm{txt}} = 40$, $N_{\mathrm{aud}} = 125$, and $N_{\mathrm{vid}} = 2{,}560$ tokens ($\omega_m = 1$); compare combined text+audio gradient share at $\gamma = 0$ vs. $\gamma = 0.5$. (b) Under recursive synthetic TTS with $\gamma_{\mathrm{dec}}(1 - 1/n_{\mathrm{eff}}) = 0.82$, compare retained prosody variance at generation `8` ($\rho_{\mathrm{real}} = 0$) vs. the asymptotic steady state at $\rho_{\mathrm{real}} = 0.30$.
- **Step-by-step calculation**: (a) At $\gamma = 0$, total tokens are `2,725`, leaving text+audio with just $(40 + 125)/2725 = \mathbf{6.06\%}$ (`93.94%` video). At $\gamma = 0.5$, Eq. `(11-8)` weights modalities by $N_m^{1-\gamma} = \sqrt{N_m}$: $\sqrt{40} = 6.325$, $\sqrt{125} = 11.180$, $\sqrt{2560} = 50.596$ (sum `68.101`), lifting text+audio gradient share **`4.25×`** to $(6.325 + 11.180)/68.101 = \mathbf{25.70\%}$.
- (b) By Eq. `(11-7)`: with $\rho_{\mathrm{real}} = 0$, generation `8` retains only $0.82^8 = \mathbf{20.44\%}$ variance. Anchoring $\rho_{\mathrm{real}} = 0.30$ real human speech locks the steady-state floor at $\sigma_\infty^2 / \sigma_0^2 = 0.30 / (1 - 0.70 \times 0.82) = 0.30 / 0.426 = \mathbf{70.42\%}$.

<a name="sec-11-6-2"></a>

### 11.6.2 Falsifiable Failure-Boundary Ledger

| Failure Mode | Falsifiable Trigger Boundary | Production Consequence | Standard Engineering Mitigation |
|---|---|---|---|
| **Textless cold-start cost** | Use training from scratch above $25\ \mathrm{Hz}$ as a high-rate control | In the bitrate example, eight codebooks at $50\ \mathrm{Hz}$ cost about 133 times the text budget | Hold task and target score fixed when comparing text initialization, rate reduction and interleaving |
| **Silent Mixed-Repo NC / SA Taint** | Loading full `Emilia-Dataset`, `People's Speech`, or `WavCaps` unfiltered | Commercial weights tainted by NC / SA / BBC SFX | Enforce 4-layer CI gate; isolate `Emilia-YODAS` & CC-BY splits |
| **Over-Aggressive DNSMOS Pruning** | Setting pretraining gate to $\mathrm{DNSMOS} \ge 3.5\text{–}4.0$ | Duration yield collapses to `4%–22%`; expressive voices lost | Hold pretraining at `3.0` elbow; raise to `3.5+` only in late SFT |
| **Acoustic Duplicates & Speaker Leaks** | Deduplicating only filenames/text without LSH or speaker clustering | Inflated eval scores; poor generalization to unseen voices | Deploy $b=16, r=8$ acoustic MinHash + speaker-disjoint splits |
| **Desynced A/V & Off-Screen Voiceovers** | Skipping shot cuts or ITU-R BT.1359-1 $\Delta_{\mathrm{AV}} \in [-125, +45]\ \mathrm{ms}$ ($\tau_{\mathrm{lag}} \in [-45, +125]\ \mathrm{ms}$) gate | Models ignore A/V alignment or generate lip-sync drift | `PySceneDetect` + `Synchformer` sync-margin routing |
| **Recursive prosody collapse** | Equal means and $0<\alpha<1$ | Variance tends to zero at $\rho_{\mathrm{real}}=0$ and to a positive value at a fixed positive share | Use Eq. (11-7) for the limit and check speaker and prosody diversity separately |
| **Text forgetting and replay** | Hold text replay at 5% in the `E11-07` model | Text accuracy drops by 9.646 percentage points after 100 steps and 39.204 after 1,000 | Compare replay ratios at a fixed training budget and check both text and audio |

> **Before training**, check each split against its reviewed permission record, pass `cu_seqlens` with packed batches and reset RoPE within each segment. Test both exact copies and new utterances from held-out speakers. Measure the actual text replay and human speech shares. Tune them to the training budget and validation results.

<a name="sec-11-6-3"></a>

### 11.6.3 Eight Zero-GPU Hands-On Exercises (`E11-01`–`E11-08`) & Next-Chapter Navigation

This chapter ships with a standalone pure-NumPy zero-GPU lab suite whose core algorithms live in [`data_pretraining.py`](../codes/chapters/ch09/core/data_pretraining.py) and CLI entry point in [`chapter09_experiments.py`](../codes/chapters/ch09/chapter09_experiments.py). The textbook works through 8 core exercises (`E11-01`–`E11-08`), while the CLI ships 4 extra extension labs (`E11-09`–`E11-12`, 12 total; run `--list` to inspect) reproducible on any laptop CPU in under a second:

```bash
# Run all 12 CLI labs (8 textbook + 4 extension; --list to inspect)
.venv/bin/python -m codes.chapters.ch09.chapter09_experiments --lang en
# Run one exercise with step-by-step intermediate variable trace (e.g. E09-01)
.venv/bin/python -m codes.chapters.ch09.chapter09_experiments --exercise E11-01 --trace --lang en
# Filter by difficulty tier or export deterministic JSON
.venv/bin/python -m codes.chapters.ch09.chapter09_experiments --tier 2 --trace --lang en
.venv/bin/python -m codes.chapters.ch09.chapter09_experiments --json --lang en
```

The eight textbook exercises follow a **T1–T4 four-tier roadmap** aligned tightly with sections §11.1–§11.5 and the four comparison audio clips ([`MANIFEST.json`](../codes/chapters/ch09/audio/MANIFEST.json)):

| Exercise Tier | IDs | Target Section & Equations | Learning Objective & Skill Focus |
|---|---|---|---|
| **T1 Warmup** | `E11-01` | §11.1, Eqs. `(11-1)`–`(11-2)` | Quantify speech bit efficiency, Chinchilla compute tax & SALAD KL gradient |
| **T2 Derivation** | `E11-02`–`E11-04` | §11.2.3, §11.3, §11.4.1, Eqs. `(11-3)`–`(11-5)` | Hand-derive 10-clip Emilia funnel, 4-gram MinHash LSH & 4-layer license audit |
| **T3 Code Lab** | `E11-05`–`E11-07` | §11.4.2–§11.5, Eqs. `(11-6)`–`(11-8)`, `(11-10)` | Verify Synchformer asymmetric sync, 10-gen collapse & text-replay Pareto knee |
| **T4 System** | `E11-08` | §11.3.3, §11.5.2, Eq. `(11-9)` | Budget ARIA adaptive interleaving, WebDataset shard IOPS & `varlen` packing |

> **Study Tip**: Estimate answers on paper before expanding anything, open `💡 Hint`, `🔑 Key Step`, and `✅ Final Answer` in order to check formula traps, then run `--trace --lang en` to verify every intermediate number.

<a id="e11-01"></a>

#### E11-01: `[T1 Warmup]` Speech vs. Text Information Density, Scaling-Law Budget & SALAD Forward KL

Using a 1,000-hour English speech baseline (`3.5 tok/s` text rate, semantic entropy rate $H_{\mathrm{text}} = 30.0\ \mathrm{bit/s}$), complete three calculations via Eqs. `(11-1)` and `(11-2)`:

1. Compare semantic bit efficiency $\eta_{\mathrm{sem}}$, 1,000-hour total tokens, and equal-loss compute multiplier across three discrete streams: **12.5 Hz 1-codebook semantic** ($V = 2048$), **12.5 Hz 8-codebook Mimi** ($V = 2048$), and **50.0 Hz 8-codebook RVQ** ($V = 1024$).
2. Under fixed compute $C = 6 N D = 10^{21}\ \mathrm{FLOPs}$ with Chinchilla parameters $E = 1.69, A = 406.4, B = 410.7, \alpha = 0.34, \beta = 0.28$, compare optimal text scale $(N^*, D^*, L^*)$ against 50 Hz 8-codebook pure-speech optimal loss $L^*$.
3. On the deterministic `(B=4, V=6)` batch ($\lambda_{\mathrm{ce}} = 0.25$), verify SALAD combined loss and analytic logit-gradient accuracy.

Reproduce: `.venv/bin/python -m codes.chapters.ch09.chapter09_experiments --exercise E11-01 --trace --lang en`.
**Try it (predict before running)**: Compressing from 50 Hz 8-codebook RVQ down to 12.5 Hz 1-codebook semantic tokens cuts equal-loss compute by what factor? Predict first, then verify in `semantic_bit_efficiency()`.

<details>
<summary>💡 Hint</summary>

1. **Remember the `3,600` seconds/hour factor**: `1,000` hours equals $3.6 \times 10^6\ \mathrm{s}$, so text tokens total $3.6 \times 10^6 \times 3.5 = 12.60\ \mathrm{M}$.
2. **Bits per token use $\log_2 V$**: $V = 2048$ carries `11 bit/token` and $V = 1024$ carries `10 bit/token`; forgetting codebook depth $Q_{\mathrm{eff}}$ leaves Mimi off by `8×`.
3. **Equal-loss compute multiplier**: When $\kappa = 1/\eta_{\mathrm{sem}}$ acoustic tokens carry one semantic unit, matching text loss $L^*$ inflates total FLOPs linearly by $\kappa$.

</details>

<details>
<summary>🔑 Key Step</summary>

1. **Information density and 1,000-hour token ledger (text baseline `12.60M` tokens)**:

    | Discrete Speech Stream | Bitrate (bit/s) | `1,000 h` Tokens | Semantic Efficiency $\eta_{\mathrm{sem}}$ | Equal-Loss Compute Multiplier |
    |---|---:|---:|---:|---:|
    | **12.5 Hz 1-Codebook Semantic** ($V=2048$) | `137.5` | `45.00M` | `0.218182` (`21.82%`) | **`4.5833×`** |
    | **12.5 Hz 8-Codebook Mimi** ($V=2048$) | `1,100.0` | `360.00M` | `0.027273` (`2.73%`) | **`36.6667×`** |
    | **50.0 Hz 8-Codebook RVQ** ($V=1024$) | `4,000.0` | `1,440.00M` | `0.007500` (`0.75%`) | **`133.3333×`** |

</details>

<details>
<summary>✅ Final Answer</summary>

Compressing from 50 Hz 8-codebook to 12.5 Hz 1-codebook cuts equal-loss compute from `133.33×` to `4.58×` (**`29.09×`** reduction).

1. **Chinchilla fixed compute $C = 10^{21}\ \mathrm{FLOPs}$**: Pure text hits $N^* = \mathbf{1.8242\ \mathrm{B}}$, $D^* = \mathbf{91.3634\ \mathrm{B}}$, and $L^* = \mathbf{2.32888}$. Under `133.33×` dilution, 50 Hz 8-codebook speech stalls at **`3.04426`** (`6.244 B` effective semantic tokens).
2. **SALAD Eq. `(11-2)` gradient check**: Teacher entropy is **`2.1541 bit`**, forward KL is **`0.17932`**, supervised CE is **`1.17729`**, total loss is **`0.47364`**, and analytic-vs-finite-difference error is **`1.556e-12`**.

</details>

<a id="e11-02"></a>

#### E11-02: `[T2 Derivation]` 10-Clip Emilia `S1–S6` Wild-Audio Funnel & DNSMOS Proxy Error

Apply the six Emilia gates to the 10 simulated clips `C01`–`C10` in §11.3.1 (`180.0 s` = `0.0500 h` raw, containing 3 truly clean voices `C02/C09/C10`, with `C02` rescued by `S2`): clipping `< 0.10%`, post-separation `SNR >= 2 dB`, overlap `<= 0.20`, duration `3–30 s`, acoustic quality `DNSMOS >= tau` and `SNR >= 10 dB`, and transcript `WER <= 0.25`. Complete three checks:

1. At $\tau = 3.0$, trace `S1–S6` surviving duration, conditional pass ratios $r_k$, multiplicative identity Eq. `(11-3)`, and final precision, recall, and F1.
2. Sweep $\tau \in \{2.0, 2.5, 3.0, 3.5, 4.0\}$ across the 10 clips and compute Eq. `(11-4)` false-rejection rate for expressive voice `C09` ($q = 3.20, \sigma_q = 0.18$) at $\tau = 3.0$ vs. $\tau = 3.5$.
3. Verify Worked Example 2's clean hours from `500,000 h` raw with stage pass ratios `(0.95, 0.97, 0.76, 0.75, 0.78, 0.88)`.

Reproduce: `.venv/bin/python -m codes.chapters.ch09.chapter09_experiments --exercise E11-02 --trace --lang en`.
**Try it (predict before running)**: Raising the `S5` DNSMOS cutoff from `3.0` to `3.5` drops which two surviving clips, and what does recall fall to?

<details>
<summary>💡 Hint</summary>

1. **Score after separation, not before**: Raw `C02` has DNSMOS `2.45` and SNR `6.5 dB`, but `S2` vocal separation lifts it to `3.45` and `18.0 dB` before entering `S5`.
2. **Normal CDF false-rejection formula**: Pass probability is $\Phi((q - \tau)/\sigma_q)$, so false rejection equals $1 - \Phi((q - \tau)/\sigma_q) = \Phi((\tau - q)/\sigma_q)$. When $q = 3.20 < \tau = 3.50$, negative $z$ sends false rejection above `90%`.

</details>

<details>
<summary>🔑 Key Step</summary>

1. **Stage-by-stage trace at $\tau = 3.0$**: `S0` `180.0 s` → `S1` drops `C01` leaving `165.0 s` ($r_1=0.9167$) → `S2` rescues `C02` & drops `C03` leaving `149.0 s` ($r_2=0.9030$) → `S3` drops `C04` leaving `127.0 s` ($r_3=0.8523$) → `S4` drops `C05` leaving `125.0 s` ($r_4=0.9843$) → `S5` drops `C06/C07` leaving `85.0 s` ($r_5=0.6800$) → `S6` drops `C08` leaving **`65.0 s` (`0.018056 h`, clips `C02/C09/C10`)** ($r_6=0.7647$). Total duration survival is **`36.1111%`** (product identity error `3.469e-18`) with precision **`1.0000`**, recall **`1.0000`**, and F1 **`1.0000`**.
2. **DNSMOS sweep and `C09` false-rejection cliff**:

</details>

<details>
<summary>✅ Final Answer</summary>

| Threshold $\tau$ | 10-Clip Precision | 10-Clip Recall | `q=3.20` False-Reject Rate (Eq. `11-4`) |
|---:|---:|---:|---:|
| `2.0` | `60.0%` | `100.0%` | `<0.01%` |
| `2.5` | `75.0%` | `100.0%` | `0.01%` |
| **`3.0`** | **`100.0%`** | **`100.0%`** | **`13.33%`** |
| `3.5` | `100.0%` | **`33.33%`** (`C02` & `C09` dropped) | **`95.22%`** |
| `4.0` | `0.0%` | `0.0%` (all dropped) | `>99.99%` |

1. **Worked Example 2 scale check**: Matches §11.6.1 Worked Example 2 identically (**`180,267.52 h`** clean, verifiable stage-by-stage via `--trace`).

</details>

<a id="e11-03"></a>

#### E11-03: `[T2 Derivation]` Audio-Token 4-Gram Shingle Jaccard & MinHash LSH Band S-Curve

Given three 10-token semantic sequences—$A = (12, 45, 7, 99, 3, 18, 42, 7, 55, 11)$, transcoded drift $B = (12, 45, 7, 99, 3, 18, 42, 7, 55, 88)$, and unrelated speech $C = (91, 4, 62, 18, 42, 7, 55, 33, 8, 19)$—use §11.4.1 and Eq. `(11-5)` to:

1. Construct all three 4-gram shingle sets, compute exact $s(A, B)$ and $s(A, C)$, and compare against the `128`-hash MinHash LSH ($b = 16, r = 8$) empirical estimate and matched band count.
2. Compare production Setup A ($b = 16, r = 8$) vs. aggressive Setup B ($b = 32, r = 4$) on inflection threshold $s^*$ and collision probabilities at $s \in \{0.85, 0.80, 0.75, 0.30\}$.

Reproduce: `.venv/bin/python -m codes.chapters.ch09.chapter09_experiments --exercise E11-03 --trace --lang en`.
**Try it (predict before running)**: Keeping `128` hashes fixed but switching to $(b = 8, r = 16)$, does $s^*$ shift left or right, and how does recall change for transcoded pair $s = 0.75$?

<details>
<summary>💡 Hint</summary>

1. **Shingle count formula**: A duplicate-free length-$L$ stream yields $L - n + 1$ shingles; for $L = 10, n = 4$, both $A$ and $B$ have `7` four-grams. Changing only the final token (`11 → 88`) alters just the last shingle, giving intersection `6` and union `7 + 7 - 6 = 8`.
2. **Keep $b$ and $r$ distinct**: In Eq. `(11-5)`, $r$ is the intra-band `AND` row count (inner exponent $s^r$) and $b$ is the inter-band `OR` band count (outer exponent $(1 - s^r)^b$).

</details>

<details>
<summary>🔑 Key Step</summary>

1. **Exact 4-gram Jaccard and `128`-hash MinHash check**:
   - $A$ and $B$ each contain `7` unique 4-grams with `6` shared and `8` in union, so $s(A, B) = 6/8 = \mathbf{0.750000}$. $A$ and $C$ share only `(18, 42, 7, 55)`, giving $s(A, C) = 1/13 = \mathbf{0.076923}$.
   - Deterministic `128`-hash MinHash LSH ($b=16, r=8$) estimates $\hat{J}(A, B) = \mathbf{0.7578}$ (matching **`1/16`** bands, duplicate caught) and $\hat{J}(A, C) = 0.0625$ (matching **`0/16`** bands, zero false hit).

</details>

<details>
<summary>✅ Final Answer</summary>

1. **Eq. `(11-5)` S-curve comparison**:
   - **Setup A ($b=16, r=8$)**: Knee $s^* = \mathbf{0.707107}$; $P_{\mathrm{hit}}(0.85) = \mathbf{99.3842\%}$, $P_{\mathrm{hit}}(0.80) = \mathbf{94.7049\%}$, $P_{\mathrm{hit}}(0.75) = \mathbf{81.5070\%}$, while unrelated speech ($s = 0.30$) collides at only **`0.1049%`**.
   - **Setup B ($b=32, r=4$)**. The approximate threshold is $s^*=0.420448$. Substituting $s=0.85,0.80,0.75,0.30$ into $1-(1-s^4)^{32}$ gives collision probabilities of approximately `0.999999999945`, `0.9999999525`, `0.9999948294` and `0.22914536`, respectively. With `22.9145%` false hits at low similarity, verify each candidate pair before removal.

</details>

<a id="e11-04"></a>

#### E11-04: `[T2 Derivation]` 6-Source Multimodal 4-Layer Licensing & Contamination Audit

Apply §11.2.3 rules to these six exercise shards, changing LibriSpeech from 360 h to 960 h, totaling `128,522.3 h`: `LibriSpeech 960 h`, `Emilia 101,654 h`, `WenetSpeech 10,000 h`, `AudioSet 5,800 h`, `GigaSpeech 10,000 h`, and `FSD50K 108.3 h` (`78%` commercially clean). Also audit six candidate training clips containing one exact test copy and one different utterance from the same test speaker (voiceprint cosine `0.999`, cutoff `0.75`). Compute:

1. Whether naive mixing is commercially safe under the four-layer gate, plus strictly clean hours, filtered commercial clean hours, and clean fraction.
2. Raw contamination rate, residual leakage after clip-level LSH alone, and residual leakage after adding speaker-disjoint clustering.

Reproduce: `.venv/bin/python -m codes.chapters.ch09.chapter09_experiments --exercise E11-04 --trace --lang en`.
**Try it (predict before running)**: Replacing original `Emilia` with isolated `Emilia-YODAS/` (`114,000 h`, CC-BY-4.0) lifts the commercial clean hour fraction from `0.81%` to what percentage?

<details>
<summary>💡 Hint</summary>

1. **Licensing taint is logical `AND`, not a weighted average**: Any single `BLOCK` source or unfiltered `CONDITIONAL_FILTER` source forces naive mixing safety to `False`.
2. **Watch the denominator shrink**: Starting from `2/6 = 33.33%` leaks, removing the exact copy via LSH shrinks the remaining pool to `5` clips with `1` speaker leak—giving `1/5 = 20.00%`, not `1/6`.

</details>

<details>
<summary>🔑 Key Step</summary>

1. **Four-layer license taint ledger**: Naive mixing is **not commercially safe** (`naive_mix_commercial_safe = False`). The six sources break down into `1` `PASS` (`LibriSpeech`), `1` `CONDITIONAL_FILTER` (`FSD50K`), and `4` `BLOCK` (`Emilia`, `WenetSpeech`, `AudioSet`, `GigaSpeech`). Unfiltered clean hours total **`960.0 h`**; adding `FSD50K`'s clean `78%` (`108.3 × 0.78 = 84.474 h`) yields **`1,044.474 h`** (**`0.8127%`** of `128,522.3 h`), blocking **`127,477.826 h`**. The CLI returns this as `exercise_six_sources`. The separate `extension_five_sources` and legacy top-level hour fields use 741,000 h and retain 49,400 + 44,144 + 2,490 = 96,034 h. The `separate_six_clips` group counts clips independently.

</details>

<details>
<summary>✅ Final Answer</summary>

1. **Two-stage contamination check**. Two of six clips are known leaks. LSH removes the exact copy, leaving one in five (20%). At cosine threshold 0.75, the speaker filter removes that second leak, leaving zero in four. Raising the threshold to 1 misses it. Leakage then stays at 20%. Keep the labels fixed when changing the threshold. With no survivors the fraction is undefined.

</details>

<a id="e11-05"></a>

#### E11-05: `[T3 Code Lab]` Synchformer 5-Lag Audiovisual Alignment Filter & ITU-R BT.1359 Gate

Construct `25 fps` (`40 ms`/frame), 80-frame 16-D audiovisual alignment streams per §11.4.2 Eq. `(11-6)`: five talking-head clips at true cross-correlation lags $\tau_{\mathrm{lag}} = t_{\mathrm{audio}} - t_{\mathrm{video}} \in \{-240, -120, 0, +80, +200\}\ \mathrm{ms}$ (corresponding to ITU-R BT.1359-1 audio-lead offsets $\Delta_{\mathrm{AV}} = -\tau_{\mathrm{lag}} \in \{+240, +120, 0, -80, -200\}\ \mathrm{ms}$, noise std `0.35`) plus one off-screen voiceover clip. Applying the ITU-R BT.1359-1 detectability window $\Delta_{\mathrm{AV}} \in [-125, +45]\ \mathrm{ms}$ (equivalently $\tau_{\mathrm{lag}} \in [-45, +125]\ \mathrm{ms}$) paired with sync-margin threshold `0.20`, verify:

1. Whether Synchformer cross-lag cosine correlation recovers all five true lags exactly and which lags pass the asymmetric ITU window.
2. What $\mathrm{SyncMargin}$ the off-screen voiceover yields, and why it still routes to audio-only shards even when its spurious noise peak lands at `+80 ms`.

Reproduce: `.venv/bin/python -m codes.chapters.ch09.chapter09_experiments --exercise E11-05 --trace --lang en`.
**Try it (predict before running)**: Raising `noise_std` from `0.35` to `1.5` drops `SyncMargin` by how much, and does heavy noise misroute synced speech into audio-only shards?

<details>
<summary>💡 Hint</summary>

1. **Unified book sign conversion**: The book's ITU-R BT.1359-1 audio-lead offset is $\Delta_{\mathrm{AV}} = t_{\mathrm{video}} - t_{\mathrm{audio}} \in [-125, +45]\ \mathrm{ms}$, while Eq. `(11-6)` indexes cross-correlation lag $\tau_{\mathrm{lag}} = t_{\mathrm{audio}} - t_{\mathrm{video}} = -\Delta_{\mathrm{AV}} \in [-45, +125]\ \mathrm{ms}$. Thus lag `+80 ms` ($\Delta_{\mathrm{AV}} = -80\ \mathrm{ms}$) means audio arrives `80 ms` late (inside tolerance), whereas lag `-120 ms` ($\Delta_{\mathrm{AV}} = +120\ \mathrm{ms} > +45\ \mathrm{ms}$) exceeds the `+45 ms` audio-lead limit.
2. **Spurious-peak trap**: Every random curve has an $\arg\max$; checking lag location without enforcing `SyncMargin >= 0.20` falsely accepts voiceovers.

</details>

<details>
<summary>🔑 Key Step</summary>

1. **5-lag recovery and asymmetric ITU gating**: Estimated lags match ground truth identically at `[-240, -120, 0, +80, +200] ms` ($\Delta_{\mathrm{AV}} = [+240, +120, 0, -80, -200]\ \mathrm{ms}$, `exact_lag_recovery = True`), with minimum talking-head margin **`0.8986`** (`0 ms` peak **`0.9383`**, `+80 ms` lag peak **`0.9416`**). The ITU-R BT.1359-1 mask is **`[False, False, True, True, False]`**, keeping only **`0 ms`** and **`+80 ms` lag ($\Delta_{\mathrm{AV}} = -80\ \mathrm{ms}$)** (`n_passed_five_lags = 2`) for tightly synced AV training.

</details>

<details>
<summary>✅ Final Answer</summary>

1. **Off-screen voiceover routing**: Although its spurious noise peak falls at `+80 ms`, peak correlation is just `0.026` over median `0.005`, giving **`SyncMargin = 0.0205 < 0.20`**. The gate rejects tight AV sync (`offscreen_av_sync_pass = False`) and routes it cleanly to **`ROUTE_AUDIO_ONLY`**.

</details>

<a id="e11-06"></a>

#### E11-06: `[T3 Code Lab]` Recursive Synthetic Model Collapse Gen 0→Gen 10 & Fixed Point

Under §11.4.3 Eq. `(11-7)`, set initial human prosody variance $\sigma_0^2 = 1.0$, decoding contraction $\gamma_{\mathrm{dec}} = 0.85$, and effective sample size $n_{\mathrm{eff}} = 100$; also verify Worked Example 3(b) ($\alpha = 0.82$):

1. Compute combined per-generation contraction $\alpha_{\mathrm{eff}}$ and trace variance from Gen 0 to Gen 10 plus fixed point $\sigma_\infty^2$ across $\rho_{\mathrm{real}} \in \{0.00, 0.25, 0.50\}$.
2. Verify maximum error between the closed-form solution and recursive iteration, plus Worked Example 3(b) at Gen 8 ($\rho = 0$) and steady state ($\rho = 0.30$).

Reproduce: `.venv/bin/python -m codes.chapters.ch09.chapter09_experiments --exercise E11-06 --trace --lang en`.
**Try it (predict before running)**: Lowering sampling temperature so $\gamma_{\mathrm{dec}}$ falls from `0.85` to `0.70` pulls the $\rho_{\mathrm{real}} = 0.25$ steady-state floor down from `67.77%` to what value?

<details>
<summary>💡 Hint</summary>

1. **Include finite-sample shrinkage $(1 - 1/n_{\mathrm{eff}})$**: $\alpha_{\mathrm{eff}} = 0.85 \times (1 - 1/100) = 0.85 \times 0.99 = 0.8415$.
2. **Fixed-point shortcut**: Rearranging $\sigma^2 = \rho + (1-\rho)\alpha \sigma^2$ yields $\sigma_\infty^2 = \rho / [1 - (1-\rho)\alpha]$ directly.

</details>

<details>
<summary>🔑 Key Step</summary>

1. **Per-generation contraction and 10-generation trajectories** ($\alpha_{\mathrm{eff}} = \mathbf{0.8415}$):

| Human Anchor Ratio $\rho_{\mathrm{real}}$ | Gen 10 Residual Variance | Fixed Point $\sigma_\infty^2$ | Gen 10 Gap to Fixed Point |
|---:|---:|---:|---:|
| **`0.00` (Closed synthetic loop)** | **`0.178050`** (`17.80%`) | **`0.000000`** | — (exponential collapse) |
| **`0.25` (Engineering floor)** | **`0.680968`** (`68.10%`) | **`0.677736`** (`67.77%`) | `0.003231` |
| **`0.50` (Strong human anchor)** | **`0.863209`** (`86.32%`) | **`0.863185`** (`86.32%`) | `2.40e-05` |

</details>

<details>
<summary>✅ Final Answer</summary>

1. **Closed-form accuracy and Example 3(b)**: Maximum discrepancy between closed form and recursion is **`1.11e-16`** (machine precision). Worked Example 3(b) matches §11.6.1 identically (**`20.4414%`** at Gen 8 for $\rho = 0$ and **`70.4225%`** steady state for $\rho = 0.30$, verifiable via `--trace`). Audio Group 2 in §11.4.3 uses a separate synthetic example with a `99.82%` drop in pitch variance to illustrate monotone speech.

</details>

<a id="e11-07"></a>

#### E11-07: `[T3 Code Lab]` 4-Modality Loss Reweighting, 5-Stage Curriculum & Text-Replay Pareto Knee

Verify all three core scheduling equations from §11.5—Eqs. `(11-8)`, `(11-10)`, and Figure 55's temperature/replay curves:

1. On §11.5.2's 10 s batch (`txt=35, img=0, aud=125, vid=5120`, $\omega_m=1$) and Worked Example 3(a) (`txt=40, aud=125, vid=2560`), compare combined text+audio gradient share and uplift between $\gamma = 0$ and $\gamma = 0.5$.
2. Sweep Stage 2 text replay $\rho_{\mathrm{txt}} \in \{0.00, 0.10, 0.25, 0.50, 0.75, 1.00\}$ to inspect text accuracy, voice-tax drop, bimodal harmonic mean, and Eq. `(11-10)` drift bound vs. MoLoRA ($\mu_{\mathrm{iso}} \to \infty$).
3. Verify Figure 55(a)'s rare-dialect uplift on `[50%, 25%, 15%, 8%, 2%]` at $T_{\mathrm{mix}} = 2$ and $3$.

Reproduce: `.venv/bin/python -m codes.chapters.ch09.chapter09_experiments --exercise E11-07 --trace --lang en`.
**Try it (predict before running)**: Setting `gamma = 1.0` inside `omni_modality_balanced_loss()` gives video and text equal gradient shares of what exact fraction?

<details>
<summary>💡 Hint</summary>

1. **Filter absent modalities first**: Because `img = 0` here, sum strictly over active modalities $\mathcal{M}_{\mathrm{act}} = \{\mathrm{txt}, \mathrm{aud}, \mathrm{vid}\}$ so $0^{-\gamma}$ never triggers division-by-zero `NaN`.
2. **Gradient-share scaling**: For uniform $\omega_m = 1$ and comparable per-token loss scale, modality $m$'s total gradient weight scales as $N_m^{1-\gamma}$.

</details>

<details>
<summary>🔑 Key Step</summary>

1. **Breaking video gradient dominance via Eq. `(11-8)`**:
   - §11.5.2 batch (`35 / 0 / 125 / 5120`): At $\gamma = 0$, video claims **`96.97%`** leaving text+audio at **`3.03%`**; switching to $\gamma = 0.5$ lifts text+audio to **`19.29%`** ($\gamma = 1.0$ grants each active modality **`33.33%`**).
   - Example 3(a) batch (`40 / 125 / 2560`): Combined text+audio share climbs from **`6.06%`** ($\gamma = 0$) to **`25.70%`** ($\gamma = 0.5$), a **`4.2451×`** boost.

</details>

<details>
<summary>✅ Final Answer</summary>

1. **Stage 2 text-replay knee and Eq. `(11-10)` drift bound**:
   - $\rho_{\mathrm{txt}} = 0.00$: Text accuracy drops to **`34.35%`** (**`-43.65 pp`** voice tax); drift bound diverges.
   - $\rho_{\mathrm{txt}} = 0.10$: Drift bound **`1.4445`**.
   - $\rho_{\mathrm{txt}} = 0.50$: Text **`64.49%`**, audio **`78.20%`**, harmonic mean **`70.69%`**, drift bound **`0.1625`**.
   - Fine-grid Pareto knee peaks at **$\rho^* = 0.55$** (harmonic mean **`70.86%`**, matching Figure 55(b) and Chapter 12 `E12-02`); switching to **MoLoRA** sets the drift bound to exact **`0.0`**.
2. **Figure 55(a) five-domain boost**: The `2%` rare dialect lifts **`3.50×`** (`7.01%`) at $T_{\mathrm{mix}} = 2$ and **`5.11×`** (`10.21%`) at $T_{\mathrm{mix}} = 3$.

</details>

<a id="e11-08"></a>

#### E11-08: `[T4 System]` ARIA Adaptive Packing & WebDataset Shard Throughput Calculator

Budget three production systems metrics across the data loader (§11.3.3) and streaming interleaver (§11.5.2 Eq. `(11-9)`):

1. **ARIA interleaving schedule**: With $f_r = 12.5\ \mathrm{Hz}$, four chunks of $n_{\mathrm{txt}} = 4$ subwords, safety clamp $[\rho_{\min}, \rho_{\max}] = [2.0, 6.0]$, and rates `(5.0, 3.5, 1.5, 8.0) tok/s`, compute per-chunk audio tokens, total interleaved length, and clamped vs. unclamped worst-case wait.
2. **WebDataset vs. POSIX throughput**: For `100,000` clips averaging `256 KiB` (`25,000 MiB ≈ 24.41 GiB`), compare POSIX (`3` metadata IOPS/file, `3,000 IOPS` cap) against WebDataset (`1,000` clips/shard, `1,200 MiB/s` stream, `0.5 ms` shard open) on metadata IOPS reduction and effective throughput.
3. **Unpadded `varlen` packing**: Compute padding waste, `cu_seqlens`, and attention speedup on the 4-clip toy `[4 s, 6 s, 5 s, 40 s]` (`12.5 Hz`), plus padding waste, speedup, and cross-sample leakage on `512` heavy-tailed clips (`2048`-token bins) across naive batching, 8-bucket sampling, and `varlen` packing.

Reproduce: `.venv/bin/python -m codes.chapters.ch09.chapter09_experiments --exercise E11-08 --trace --lang en`.
**Try it (predict before running)**: Shrinking WebDataset shard size from `1,000` to `100` clips/shard changes metadata IOPS reduction and effective throughput by how much?

<details>
<summary>💡 Hint</summary>

1. **ARIA ceiling rounding**: In Chunk 2, $12.5 / 3.5 \times 4 = 14.286$ rounds up via $\lceil \cdot \rceil$ in Eq. `(11-9)` to `15` audio tokens. Unclamped Chunk 3 emits $\lceil 8.333 \times 4 \rceil = 34$ tokens (`2,720 ms`), which clamping at `6.0` caps at `24` tokens (`1,920 ms`).
2. **Descending `cu_seqlens` packing**: First-fit decreasing places `[500, 75, 63, 50]` into one bin, yielding prefix offsets `[0, 500, 575, 638, 688]`.

</details>

<details>
<summary>🔑 Key Step</summary>

1. **ARIA Eq. `(11-9)` schedule**: Per-chunk audio tokens equal **`[10, 15, 24, 8]`** (total interleaved length $16 + 57 = \mathbf{73}$ tokens); upper clamping cuts Chunk 3's worst streaming wait from **`2,720.0 ms`** down to **`1,920.0 ms`**.

</details>

<details>
<summary>✅ Final Answer</summary>

1. **WebDataset sequential shard throughput**: Metadata operations fall from `300,000` to `100` (**`3,000×`** reduction), boosting effective read throughput from POSIX **`250.00 MiB/s`** to WebDataset **`1,197.13 MiB/s`** (**`4.7885×`** speedup).
2. **Unpadded sequence packing and zero-leakage check**:
   - 4-clip toy `[4 s, 6 s, 5 s, 40 s]`: Naive padding wastes **`65.60%`**; descending `varlen` packing yields `cu_seqlens = [0, 500, 575, 638, 688]` and **`3.8154×`** self-attention speedup.
   - 512 heavy-tailed clips (`pack=2048`): Padding waste drops from naive **`69.35%`** → 8-bucket **`17.13%`** (**`4.40×`** speedup) → `varlen` packing **`2.15%`** (**`67.21 pp`** net drop, **`6.57×`** speedup) with exact **`0.0`** cross-sample leakage (block-diagonal mechanism shown in §11.3.3 **Figure 148**).

</details>

---

**Handbook Bridges & Handoff to Chapters 12–13**:

- **End-to-End Bilingual Curation, MinHash & LoRA Capstone**: Proceed to Layer-2 Handbook **[HB-07 Workshop 2 (500-Clip Bilingual Curation, Acoustic MinHash, 4-Layer License Gate & `ms-swift` LoRA)](../codes/chapters/ch00/research_en/07_capstone_voice_agent_and_omni_sft.md)**; consult **[HB-06 §1A](../codes/chapters/ch00/research_en/06_benchmarks_errata_and_licenses.md)** for all 88 single-row corpora and **[HB-03 §4](../codes/chapters/ch00/research_en/03_training_sft_and_rl_recipes.md)** for multi-GPU `Emilia-Pipe` and `Lhotse` scripts.
- **Next Chapter Navigation**: With million-hour audio curation, four-layer licensing gates, and Stages 1–3 multimodal pretraining in place, continue straight to **[Chapter 12: Multimodal SFT, Anti-Forgetting Defenses & Offline Preference Alignment](12_multimodal-sft-and-preference.md)** for anti-forgetting SFT, leak-free `varlen` packing, and offline DPO/SimPO/KTO, followed by **[Chapter 13](13_audio-reinforcement-learning.md)** on online audio RL and full-duplex `DuplexPO`.

---

## Primary References and Further Reading

1. **Speech/Omni Scaling Laws & Sample-Efficient Alignment**: Cuervo, S. & Marxer, R. (2024), *Scaling Properties of Speech Language Models* ([arXiv:2404.00685](https://arxiv.org/abs/2404.00685)); Hassid, M. et al. (2023), *Textually Pretrained Speech Language Models (TWIST)* ([arXiv:2305.13009](https://arxiv.org/abs/2305.13009)); Rubenstein, P. K. et al. (2023), *AudioPaLM* ([arXiv:2306.12925](https://arxiv.org/abs/2306.12925)); Nguyen, T. A. et al. (2024), *Spirit LM* ([arXiv:2402.05755](https://arxiv.org/abs/2402.05755)); Udandarao, V. et al. (2025), *SpeLangy: Data-Centric Lessons To Improve Speech-Language Pretraining* ([arXiv:2510.20860](https://arxiv.org/abs/2510.20860)); Cuervo, S. et al. (2025), *SALAD: Closing the Gap Between Text and Speech Understanding in LLMs* ([arXiv:2510.13632](https://arxiv.org/abs/2510.13632)).
2. **Flagship Open Speech, Dialogue, General Audio & Specialized Corpora**: Gemmeke, J. F. et al. (2017), *Audio Set* (ICASSP 2017); Ardila, R. et al. (2019), *Common Voice* ([arXiv:1912.06670](https://arxiv.org/abs/1912.06670)); Wang, C., Wu, A. & Pino, J. (2020), *CoVoST 2* ([arXiv:2007.10310](https://arxiv.org/abs/2007.10310)); Zhang, B. et al. (2021), *WenetSpeech* ([arXiv:2110.03370](https://arxiv.org/abs/2110.03370)); Galvez, D. et al. (2021), *The People's Speech* ([arXiv:2111.09344](https://arxiv.org/abs/2111.09344)); Mei, X. et al. (2023), *WavCaps* ([arXiv:2303.17395](https://arxiv.org/abs/2303.17395)); Kang, W. et al. (2023), *Libriheavy* ([arXiv:2309.08105](https://arxiv.org/abs/2309.08105)); Rashid, M. M., Li, G. & Du, C. (2023), *NonSpeech7k*, *IET Signal Processing* 17(6):e12233 ([DOI:10.1049/sil2.12233](https://doi.org/10.1049/sil2.12233)); Rauch, L. et al. (2024), *BirdSet* ([arXiv:2403.10380](https://arxiv.org/abs/2403.10380)); Ma, L. et al. (2024), *WenetSpeech4TTS* ([arXiv:2406.05763](https://arxiv.org/abs/2406.05763)); Richter, J. et al. (2024), *EARS* ([arXiv:2406.06185](https://arxiv.org/abs/2406.06185)); He, H. et al. (2024/2025), *Emilia & Emilia-YODAS* ([arXiv:2407.05361](https://arxiv.org/abs/2407.05361), [arXiv:2501.15907](https://arxiv.org/abs/2501.15907)); Xie, Z. & Wu, C. (2024), *Mini-Omni & VoiceAssistant-400K* ([arXiv:2408.16725](https://arxiv.org/abs/2408.16725)); Bai, J. et al. (2024), *AudioSetCaps* ([arXiv:2411.18953](https://arxiv.org/abs/2411.18953)); Koluguri, N. R. et al. (2025), *Granary* ([arXiv:2505.13404](https://arxiv.org/abs/2505.13404)); Agrawal, V. et al. (2025), *Seamless Interaction* ([arXiv:2506.22554](https://arxiv.org/abs/2506.22554)); Zheng, X. et al. (2025), *Speech Accessibility Project (SAP)* ([arXiv:2507.22047](https://arxiv.org/abs/2507.22047)); Bai, B. et al. (2025), *SynParaSpeech* ([arXiv:2509.14946](https://arxiv.org/abs/2509.14946)); Tu, W. et al. (2025), *UltraVoice* ([arXiv:2510.22588](https://arxiv.org/abs/2510.22588)); Nakata, W. et al. (2026), *DuplexChat* ([arXiv:2607.04941](https://arxiv.org/abs/2607.04941)); Chen, W. et al. (2026), *YODAS v3* ([arXiv:2609.29448](https://arxiv.org/abs/2609.29448)); Ni, Q. et al. (2026), *Emilia2* ([arXiv:2611.13614](https://arxiv.org/abs/2611.13614)).
3. **Curation Funnels, Streaming Loaders, A/V Sync & Model Collapse**: Chung, J. S. & Zisserman, A. (2016), *Out of Time: Automated Lip Sync in the Wild (SyncNet)* (ACCV 2016); Bredin, H. et al. (2019), *pyannote.audio* ([arXiv:1911.01255](https://arxiv.org/abs/1911.01255)); Reddy, C. K. A. et al. (2020/2021), *DNSMOS & DNSMOS P.835* ([arXiv:2010.15258](https://arxiv.org/abs/2010.15258), [arXiv:2110.01763](https://arxiv.org/abs/2110.01763)); Żelasko, P. et al. (2021), *Lhotse* ([arXiv:2110.12561](https://arxiv.org/abs/2110.12561)); Saeki, T. et al. (2022), *UTMOS* ([arXiv:2204.02152](https://arxiv.org/abs/2204.02152)); Bain, M. et al. (2023), *WhisperX* ([arXiv:2303.00747](https://arxiv.org/abs/2303.00747)); Lu, W.-T. et al. (2023), *BS-RoFormer* ([arXiv:2309.02612](https://arxiv.org/abs/2309.02612)); Iashin, V. et al. (2024), *Synchformer* ([arXiv:2401.16423](https://arxiv.org/abs/2401.16423)); Shumailov, I. et al. (2024), *AI models collapse when trained on recursively generated data*, *Nature* 631:755–759 ([DOI:10.1038/s41586-024-07566-y](https://doi.org/10.1038/s41586-024-07566-y)); Medennikov, I. et al. (2025), *Streaming Sortformer* ([arXiv:2507.18446](https://arxiv.org/abs/2507.18446)).
4. **Four-Modality Pretraining Curricula & Anti-Forgetting Systems**: Gemini Team (2024), *Gemini 1.5* ([arXiv:2403.05530](https://arxiv.org/abs/2403.05530)); Défossez, A. et al. (2024), *Moshi* ([arXiv:2410.00037](https://arxiv.org/abs/2410.00037)); Held, W. et al. (2024), *DiVA* ([arXiv:2410.02678](https://arxiv.org/abs/2410.02678)); Zeng, A. et al. (2024), *GLM-4-Voice* ([arXiv:2412.02612](https://arxiv.org/abs/2412.02612)); Fu, C. et al. (2025), *VITA-1.5* ([arXiv:2501.01957](https://arxiv.org/abs/2501.01957)); Liu, Z. et al. (2025), *Ola* ([arXiv:2502.04328](https://arxiv.org/abs/2502.04328)); Abouelenin, A. et al. (2025), *Phi-4-Multimodal* ([arXiv:2503.01743](https://arxiv.org/abs/2503.01743)); Xu, J. et al. (2025), *Qwen2.5-Omni* ([arXiv:2503.20215](https://arxiv.org/abs/2503.20215)) & *Qwen3-Omni* ([arXiv:2509.17765](https://arxiv.org/abs/2509.17765)); KimiTeam (2025), *Kimi-Audio* ([arXiv:2504.18425](https://arxiv.org/abs/2504.18425)); Lu, K.-H. et al. (2025), *DeSTA2.5-Audio* ([arXiv:2507.02768](https://arxiv.org/abs/2507.02768)); Comanici, G. et al. (2025), *Gemini 2.5* ([arXiv:2507.06261](https://arxiv.org/abs/2507.06261)); Goel, A. et al. (2025), *Audio Flamingo 3 & AudioSkills-XL* ([arXiv:2507.08128](https://arxiv.org/abs/2507.08128)); Tongyi Fun Team (2025), *Fun-Audio-Chat* ([arXiv:2512.20156](https://arxiv.org/abs/2512.20156)); Xiaomi MiMo-Audio Core Team (2025), *MiMo-Audio* ([arXiv:2512.23808](https://arxiv.org/abs/2512.23808)); Qwen Team (2026), *Qwen3.5-Omni* ([arXiv:2604.15804](https://arxiv.org/abs/2604.15804)); Cui, J. et al. (2026), *MiniCPM-o 4.5* ([arXiv:2604.27393](https://arxiv.org/abs/2604.27393)).
