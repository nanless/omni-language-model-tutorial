# Chapter 5: Text-to-Speech, Voice Cloning, Flow Matching & Conversational Generation

🌐 [简体中文](../chapters/05_tts-speech-generation.md) ｜ **English**

Whereas Chapter 4 focused on understanding speech and converting waveforms into structured text, this chapter confronts the equally demanding inverse problem: **one-to-many mapping**. The exact same sentence—"You're truly impressive"—can be delivered slowly in a deep, sarcastic baritone or rapidly in a bright, laughing soprano, producing completely different Mel spectrograms and pitch contours.

Classical cascaded TTS fragmented synthesis into five isolated stages: text normalization, grapheme-to-phoneme conversion (G2P), acoustic modeling, duration prediction, and vocoding, compounding errors while discarding pragmatic context. In the LLM era, modern zero-shot TTS has converged on three main tracks: **autoregressive and hybrid streaming architectures** built on discrete speech tokens, **non-autoregressive parallel synthesis** driven by optimal-transport conditional flow matching (OT-CFM), and **tokenizer-free continuous or discrete-diffusion frontiers** for long-form podcasts (covered in full in Chapter 17).

Organized around five production criteria—intelligibility, speaker similarity, naturalness, low latency, and zero failure—this chapter examines autoregressive and hybrid streaming TTS (§5.1), non-autoregressive flow matching and masked generation (§5.2), the often-neglected pre-TTS text hygiene layer and polyphone G2P (§5.3), paralinguistic control, multi-speaker dialogue, speech editing, and pronunciation assessment (§5.4), before closing with failure modes and reward interfaces for Chapters 12–13 (§5.5).

> **Prerequisites & Dual-Track Reading Guide**: This chapter belongs to **Gate 2b** and pairs directly with Chapter 4 ("how a single stream listens") to solve the inverse problem ("how a single stream speaks"). Readers need only [Chapter 0](00_math-foundations.md) signal/attention foundations, [Chapter 3](03_neural-codecs-tokenizers.md) RVQ/FSQ codecs, and [Chapter 4 §§4.1–4.2](04_asr-translation-speaker.md#sec-4-1) CTC alignment and `Post-ASR ITN` (the exact architectural inverse of `§5.3 Pre-TTS G2P`)—**no multi-stream omni prerequisites are assumed**. Moreover, **`§5.2` serves as this book's primary single-source-of-truth (SSOT) derivation of 1D Optimal-Transport Conditional Flow Matching (`OT-CFM`) and Classifier-Free Guidance (`CFG`)**, preparing you for Chapter 6's multi-stream speech heads and later continuous generation chapters.
>
> - 🌱 **First-Pass Core Backbone**: §5.1.1–§5.1.4 (discrete AR TTS entropy collapse and CosyVoice 2/3 streaming TTFA), §5.2.1–§5.2.4 (**1D OT-CFM ODE generation, Sway Sampling, and CFG overshoot audition**, paired with **[Lab 3: OT-CFM Flow Matching Lab](../assets/readme/lab/lab03_flow_matching_ode.html?lang=en)**), §5.3 (pre-TTS text hygiene and polyphone G2P), and §5.5 (failure modes and reward interfaces).
> - 🔬 **Second-Pass Advanced & Lineage Reading**: §5.4 multi-speaker podcasts / VC & editing / `[★★ Advanced]` CAPT (§5.4.4), plus collapsible model catalogs and [HB-02 ASR, TTS & Omni Model Handbook](../codes/chapters/ch00/research_en/02_asr_tts_and_omni_models.md).
>
> All pure-NumPy, zero-GPU experiments live in frozen package [`chapter06_experiments.py`](../codes/chapters/ch06/chapter06_experiments.py) (accepting both canonical IDs `E05-01..E05-18` and legacy aliases `E06-01..E06-18`), with two shared-gain audition sets registered in [`codes/chapters/ch06/audio/`](../codes/chapters/ch06/audio/MANIFEST.json).

### Chapter Highlights Quick Index (Highlights → Equations / Figures / Experiments)

| Chapter Highlight | Equations | Figures | Experiments / Exercises |
|---|---|---|---|
| Autoregressive TTS, RAS Anti-Looping & Dual-Stream TTFA ([§5.1](#sec-5-1)) | Eq. (5-1)–Eq. (5-8) | Fig. 30, Fig. 107 | [`E05-01`](#e05-01)–[`E05-04`](#e05-04) |
| Non-AR OT-CFM Flow Matching, Sway Schedule, CFG & MaskGCT ([§5.2](#sec-5-2)) | Eq. (5-9)–Eq. (5-16) | Fig. 92, Fig. 147, Fig. 31–Fig. 33 | [`E05-05`](#e05-05)–[`E05-09`](#e05-09) |
| Pre-TTS Text Hygiene, Polyphone G2P & Token Masking ([§5.3](#sec-5-3)) | Eq. (5-17)–Eq. (5-18) | Fig. 108 | [`E05-10`](#e05-10)–[`E05-13`](#e05-13) |
| Paralinguistic Control, Multi-Speaker & GOP-SF CAPT ([§5.4](#sec-5-4)) | Eq. (5-19)–Eq. (5-24) | Fig. 109, Fig. 34 | [`E05-14`](#e05-14)–[`E05-18`](#e05-18) |

---

<a name="sec-5-1"></a>

## 5.1 Autoregressive TTS and Hybrid Streaming Architectures: VALL-E, CosyVoice 2/3, Qwen3-TTS, and Spark-TTS

#### Beginner Intuition: Four Questions You Must Answer to Voice a Sentence

Before memorizing dozens of model names, imagine building a zero-shot voice synthesizer from scratch. Turning a user prompt like `"Nice weather today"` into lifelike speech forces you to answer four concrete questions in order:

1. **How do you pronounce every word without reading markup aloud?** Raw LLM output containing `**important**`, `$1.5k`, `"Dr. St. Claire drove 10 mi on St. Patrick's St."`, and homographs like **`read`** (`/riːd/` vs. `/rɛd/`) or **`lead`** (`/liːd/` vs. `/lɛd/`) must pass through text hygiene and pronunciation disambiguation (`§5.3`).
2. **How do you clone a voice from a 3-second reference clip?** Either prepend the reference audio so the model continues in the same voice (in-context continuation), or compress it into a fixed global speaker prefix or masked infilling prompt (`§5.1.3`, `§5.2.3`).
3. **How do you turn discrete text into continuous waveforms?** Industry converged on two contrasting methods: **autoregressive frame-by-frame continuation** (speaking while listening to your own prior audio—expressive and natively streaming) versus **non-autoregressive flow matching** (pulling random Gaussian fog along straight lines into an entire spectrogram at once).
4. **How do you stop stuttering loops or metallic clipping?** Autoregressive models require repetition-loop guards (`§5.1.3`), while flow-matching models require bounded guidance strength to prevent formant overshoot (`§5.2.3`).

> **30-Second Hand-Calculation Warm-Up: Seeing a "Noise $\to$ Speech" Straight Flow Clearly**
>
> Try **OT-CFM straight-line flow matching** on one vowel feature. For noise $x_0=-1.0$ and target $x_1=+3.0$, let flow time $\tau$ run from $0$ to $1$. Linear interpolation gives $x_\tau=(1-\tau)x_0+\tau x_1=-1.0+4.0\tau$. The velocity is $u=x_1-x_0=3.0-(-1.0)=\mathbf{+4.0}$. Halfway, $x_{0.5}=-1.0+0.5\times4.0=\mathbf{+1.0}$. Another half-step takes us to $+3.0$. Training supplies both endpoints. At inference the endpoint is unknown and the model must estimate velocity.

With this intuition in place, glance at the **Four-Quadrant Lightweight Coordinate Card** below (2–3 flagship anchors per quadrant; exhaustive model catalogs live in later sections and [HB-02](../codes/chapters/ch00/research_en/02_asr_tts_and_omni_models.md)) alongside the minimal operational metric box:

| Architectural Quadrant | Generation Mechanism | Flagship Anchors (2–3) | Core Strength & Book Home |
|---|---|---|---|
| **Quadrant I. Discrete AR and hybrid streaming** | Causal AR predicts discrete tokens for a codec or flow model | VALL-E, CosyVoice 3, Qwen3-TTS | Check generation order, packet size and lookahead (**§5.1**) |
| **Quadrant II. Masked discrete diffusion** | Parallel cosine unmasking or block diffusion | SoundStorm, MaskGCT, Chatterbox-Flash | Parallel updates across positions. Streaming depends on block design (§5.2 and **Ch. 17**) |
| **Quadrant III. Continuous flow matching / DiT** | Continuous Mel features or latents and a conditional velocity field | Matcha-TTS, F5-TTS, ZipVoice | Parallel synthesis requires a specified or estimated length (**§5.2**) |
| **Quadrant IV: Tokenizer-Free Continuous AR** | Continuous latent frames + causal AR (1-step flow/diff.) | MELLE, VibeVoice, VoxCPM2 | Breaks quantization ceiling, long podcasts (**Ch. 17**) |

> **Minimal Operational Metric Box (Quick Lookup; Full Tables & Pitfalls in Chapter 15)**
>
> 1. **Intelligibility `WER` / `CER` (%, $\downarrow$)**: Re-transcribe synthesized speech with a fixed referee ASR (`Whisper-large-v3` for EN, `Paraformer-zh` for ZH); cross-model comparisons must lock identical referees and normalizers.
> 2. **Speaker similarity `SIM-o` and `SIM-r` (raw cosine $[-1,1]$, $\uparrow$)**. Use the same `WavLM-large` encoder for both embeddings. `SIM-o` uses the original reference and `SIM-r` its codec reconstruction. Shared distortion can inflate `SIM-r`.
> 3. **Naturalness Proxies `UTMOS` ($\uparrow$) & `TTSDS2` ($\uparrow$)**: Rough filter (`UTMOS`) and 2-Wasserstein distributional score (`TTSDS2`, `2506.19441`); neither substitutes for blind human MOS/CMOS listening.
> 4. **First-Packet Latency `TTFA` ($\mathrm{ms}$, $\downarrow$) & `RTF` ($\downarrow$)**: Wall-clock delay from first text chunk to first playable audio frame; `RTF < 1` is faster than real time and must normalize by newly generated audio duration.

<a name="sec-5-1-1"></a>

### 5.1.1 Physical and Information-Theoretic Intuition: Why Autoregressive LMs Excel at Prosody Yet Suffer from Loops and Skips

Think of speech synthesis as reading aloud live. A non-autoregressive model sketches a complete musical score upfront and fills in all frames at once—rhythmically disciplined, yet prone to stiffness. An autoregressive speech LM listens to every sound it just produced as it speaks, naturally choosing where to breathe, stretch emphasis, or slip in a light chuckle.

The information-theoretic price of this freedom is **exposure bias**. During training, teacher forcing feeds ground-truth history tokens at every step; during inference, the model consumes its own sampled tokens. Because high-frame-rate codecs (such as $75\ \mathrm{Hz}$) carry heavy frame-to-frame redundancy, minor sampling drift pushes attention into two complementary failures: low-entropy local loops (**stuttering / repetition**) or high-entropy loss of focus (**skipping / deleting words**).

<a name="sec-5-1-2"></a>

### 5.1.2 Zero-Shot Voice Cloning and Two Autoregressive Backbones: Pure Codec AR vs. Hybrid AR + Causal Flow Matching

Since Microsoft introduced **VALL-E** (`arXiv:2301.02111`) and cross-lingual pioneer **VALL-E X** (`arXiv:2303.03926`)—alongside early open cloning milestone **XTTS-v2** (Casanova et al., `arXiv:2406.04904`, ancestor of IndexTTS; MPL-2.0 code but **CPML non-commercial weights `L24`**)—modern autoregressive TTS has branched into two clear routes:

- **Pure Discrete-Codec Autoregressive (Pure Codec AR)**: An LLM predicts discrete audio tokens directly from text and a causal decoder reconstructs waveforms without iterative flow matching, fitting standard LLM serving stacks. See the collapsible catalog below and [HB-02 ASR, TTS & Omni Model Handbook](../codes/chapters/ch00/research_en/02_asr_tts_and_omni_models.md) for the full model lineage, license details, and code pointers.

<details>
<summary>📚 Extended Reading: Pure Discrete-Codec AR Model Catalog & License Notes (click to expand)</summary>

- **Pure Discrete-Codec Autoregressive (Pure Codec AR) Lineage**: Flagships include **Llasa** (`2502.04128`), **Orpheus-TTS**, **Fish Audio S1 / S2 / Drama 3** (`2411.01156`, `2603.08823`, `2610.18010`, dual-AR discrete codes), **Kyutai DSM-TTS** (`arXiv:2509.08753`, delayed streams over Mimi), **StepAudio 3 Gen** (`arXiv:2609.12945`, discrete AR over RVQ tokens), and **Higgs Audio v2 / v3** (Boson AI 5.8B DualFFN and ~4B 8-RVQ backbones); per-model rates, scores, and licenses are summarized in Route A below. Edge options include **Zyphra Zonos-v0.1** (1.6B Transformer/Mamba, Apache-2.0; isolate GPLv3 `espeak-ng`) and **NeuTTS** (0.5B Qwen2 + 50 Hz FSQ `NeuCodec`; `Air` Apache-2.0 vs. `Nano/2E` `<$5M` revenue cap `L22`).

</details>
- **Hybrid Two-Stage (Hybrid AR + Causal Flow Matching / Acoustic Decoder)**: Stage 1 uses an AR LLM to predict compact discrete semantic tokens; Stage 2 uses OT-CFM or a causal acoustic decoder conditioned on reference prompts to render Mel spectrograms or waveforms. Alongside CosyVoice, IndexTTS, and MiniMax, Mistral's open **Voxtral-4B-TTS** (`arXiv:2603.25551`) pairs AR semantic tokens with flow-matching acoustics, though EARS/IndicVoices-R data provenance restricts its open weights to non-commercial use (see Route B below; commercial deployments use `Voxtral Mini TTS 3` API).

The two compact tables below split representative systems by route—Pure Discrete Codec AR (no iterative flow matching) versus Hybrid Streaming AR + Causal Flow Matching—for fast selection (exhaustive catalogs live in `HB-02` and `HB-06`):

> **License Code Quick Reference**: The tags `L03` (per-variant research restrictions), `L05` (NC training-data inheritance), `L10` (revenue-threshold / custom commercial terms), `L16` (custom commercial / AUP limits), `L22` (edge lightweight TTS weight divergence, e.g., Open RAIL-M, community license, or revenue cap), `L23` (GPL-3.0 strong copyleft), and `L24` (CPML / OneWay NC non-commercial weights and non-commercial dataset-shard contagion; missing explicit root `LICENSE` is `L14`) map directly to the [Chapter 1 §1.4.5 Four-Layer Open-Source License Card](01_problem-definition.md#sec-1-4-5). Check code, weights, and training-data layers before commercial deployment.

**Route A: Pure Discrete-Codec Autoregressive (Single Backbone, Native LLM Serving)**

| Flagship Model (License) | Speech Tokens / Rate | Acoustic Decoding & Control Highlights | TTFA / Speed |
|---|---|---|---|
| **VALL-E / X / 2** (closed) | EnCodec 8-RVQ, $75\ \mathrm{Hz}$ | Pioneered 3 s continuation & cross-lingual cloning; v2 adds RAS | Offline full-utterance |
| **Qwen3-TTS-12Hz** (**Apache-2.0**) | 1 semantic + 15 RVQ, **$12.5\ \mathrm{Hz}$** | Dual-track AR and lightweight causal convolutional decoder | [Table 2](https://arxiv.org/html/2601.15621v1), first packet at concurrency 1. 97 ms for 0.6B and 101 ms for 1.7B |
| **Spark-TTS** (NC-SA `L05`) | BiCodec sem + 32 global spk tokens | Single-stream Qwen2.5-0.5B direct decode, ref-transcript-free | Streaming-friendly backbone |
| **Kyutai DSM / Pocket** (**CC-BY-4.0**) | Mimi $12.5\ \mathrm{Hz}$ / continuous CALM | DSM EN `1.72%` long-form; Pocket 100M runs `6×` RT on CPU | Pocket CPU TTFA **$200\ \mathrm{ms}$** |
| **Fish Audio S2 / Drama 3** (`L10`) | GFSQ / multi-level discrete codes | Pure LLM Dual-AR; multilingual robustness & multi-character acting | Standard LLM engines |
| **StepAudio 3 Gen** / **Higgs v2–v3** | Discrete RVQ (Higgs 25 Hz, `L16`) | StepAudio ZH human-likeness `1755.3 Elo`; Higgs 100+ langs & SFX | SGLang-Omni `< 268 ms` |

**Route B: Hybrid Streaming (AR Semantic Backbone + Causal Flow Matching / Acoustic Decoder)**

| Flagship Model (License) | Semantic Rate & Acoustic Path | Cloning & Controllability Highlights | TTFA / Speed |
|---|---|---|---|
| **CosyVoice 2 / 3** (**Apache-2.0**) | [Version 2](https://arxiv.org/html/2412.10117v1) and [version 3](https://arxiv.org/html/2505.17589v2) both produce speech tokens at $25\ \mathrm{Hz}$ | Chunked flow matching and in-context continuation. See §13.2 for reward alignment | `E05-04` assumes a $150\ \mathrm{ms}$ first-packet budget |
| **FireRedTTS-2** (**Apache-2.0**) | $12.5\ \mathrm{Hz}$ text–speech Dual-Transformer | Long-form podcast dialogue context & speaker stability | Streaming TTFA **~$140\ \mathrm{ms}$** |
| **IndexTTS / 2 / 2.5** (`L10`) | $25\ \mathrm{Hz}$ AR T2S (text-to-semantic) + Zipformer S2M (semantic-to-Mel, v2.5) | Explicit dubbing duration + timbre/emotion dual-ref decoupling | v2.5 is $2.28\times$ faster than v2 |
| **Voxtral-4B-TTS** (**CC-BY-NC `L03`**) | AR semantic stream + flow acoustics | UTMOS `4.11`, expressive cloning (WER in Table 5A; commercial via API) | Commercial API 35 langs ~90 ms |
| **MiniMax Speech 2.5 / 2.6** (API) | Learnable speaker encoder + Flow-VAE | Reference-transcript-free cloning, 40+ langs Fluent LoRA | Streaming API **$< 250\ \mathrm{ms}$** |

> **December 2026 Commercial Cloud TTS Anchors (full pricing in `2026-12.json`)**: **MiniMax Speech 2.5 / 2.6** (`$60/$100` per 1M chars; note that "transcript-free" in `2505.07916` refers strictly to the reference audio prompt, not target input text) runs alongside **Google Gemini 3.8 Flash / Flash-Lite TTS** (130 / 101 langs, `$9` / `$6` per 1M audio output tokens through 2026, superseding Gemini 2.5 Flash Preview TTS) and **ElevenLabs Eleven v4 / v4 Turbo** (90+ langs, 10,000-char context, ~100 ms `v4 Turbo` TTFA; API pricing `v4` `$0.08` / `v4 Turbo` `$0.04` per 1k chars, ElevenLabs API Pricing, checked 2026-12).

<a name="sec-5-1-3"></a>

### 5.1.3 Zero-Skip Derivations: Prompt Overhead, Entropy Collapse/Spike Probes, and Streaming TTFA Budget

We now quantify three core autoregressive TTS mechanisms mathematically and verify each at degenerate limits; every number matches `E05-01` through `E05-04`.

#### 1. Sequence Cost: In-Context Continuation vs. Global Speaker Prefix

Let reference text have $L_{\mathrm{txt},p}$ tokens, target text $L_{\mathrm{txt},y}$ tokens, reference audio duration $D_p$, target duration $D_y$, acoustic frame rate $f_r$, and codebook depth $Q$.

Under **In-Context Prompt Continuation**, zero-shot cloning works like an acoustic autocomplete: concatenate reference and target text into one script, prepend the 3-second reference audio codes, and let the Transformer keep speaking in the exact same voice:

```text
[Text prefix: "Hello world" + "Nice weather today"] + [Ref codes: a_p1, a_p2, ..., a_p37] ──▶ Model continues [Target codes: a_1, a_2, ...]
```

This layout explains two facts at once: (1) why voice cloning works with zero fine-tuning, and (2) why **prompt leakage** occurs—if the reference transcript has a typo or the reference clip ends with 0.5 s of café background noise, self-attention copies that artifact straight into the generated audio. Its joint conditional probability is:

$$P_{\theta}\!\left(\mathbf{a}_{1:T_y} \;\middle|\; \mathbf{w}_p, \mathbf{w}_y, \mathbf{a}_{1:T_p}^{(p)}\right) = \prod_{t=1}^{T_y} P_{\theta}\!\left(a_t \;\middle|\; \mathbf{w}_p, \mathbf{w}_y, \mathbf{a}_{1:T_p}^{(p)}, \mathbf{a}_{<t}\right), \qquad T_p = \mathrm{round}(D_p f_r),\; T_y = \mathrm{round}(D_y f_r) \tag{5-1}$$

Total temporal backbone steps and prompt prefix fraction are:

$$S_{\mathrm{concat}} = L_{\mathrm{txt},p} + L_{\mathrm{txt},y} + T_p + T_y, \qquad r_{\mathrm{prompt}} = \frac{L_{\mathrm{txt},p} + T_p}{S_{\mathrm{concat}}} \tag{5-2}$$

Switching to a **fixed global speaker prefix**—such as Spark-TTS's $K_{\mathrm{spk}} = 32$ global tokens or MiniMax's learnable speaker embedding—eliminates both reference text and framewise acoustic prompts. Total steps drop to $S_{\mathrm{global}} = K_{\mathrm{spk}} + L_{\mathrm{txt},y} + T_y$, yielding a theoretical quadratic-attention saving of:

$$\eta_{\mathrm{quad}} = 1 - \left(\frac{S_{\mathrm{global}}}{S_{\mathrm{concat}}}\right)^2 \tag{5-3}$$

**Minimal hand calculation (`E05-03`)**: Take $L_{\mathrm{txt},p} = 15,\ L_{\mathrm{txt},y} = 20,\ D_p = 5.0\ \mathrm{s},\ D_y = 4.0\ \mathrm{s}$:

- With $75\ \mathrm{Hz}$ EnCodec, a $5\ \mathrm{s}$ prompt occupies $T_p = 375$ frames, inflating total steps to $S_{\mathrm{concat}} = 15 + 20 + 375 + 300 = \mathbf{710}$ with prompt share $r_{\mathrm{prompt}} = \mathbf{54.93\%}$.
- Lowering frame rate to $25\ \mathrm{Hz}$ drops total length to $260$ steps.
- Lowering further to $12.5\ \mathrm{Hz}$ (Qwen3-TTS-12Hz / FireRedTTS-2) gives $T_p = 62,\ T_y = 50$, just $\mathbf{147}$ steps—a $\mathbf{4.83\times}$ compression over $75\ \mathrm{Hz}$.
- Replacing continuation with $K_{\mathrm{spk}} = 32$ global tokens yields $S_{\mathrm{global}} = 32 + 20 + 50 = \mathbf{102}$ steps, saving an additional $\eta_{\mathrm{quad}} = 1 - (102/147)^2 = \mathbf{51.85\%}$ of quadratic attention compute.

**Degenerate-limit check**: For very long synthesis ($T_y \gg T_p$), $r_{\mathrm{prompt}} \to 0$ and prompt overhead amortizes away. In short conversational replies ($D_y \approx 1\text{–}3\ \mathrm{s}$), however, high-frame-rate continuation wastes over half of prefill compute repeatedly encoding the reference speaker.

#### 2. Stepwise Shannon Entropy Diagnostics, Attention Monotonicity Probes, and Repetition-Aware Sampling

Let $\mathbf{p}_t \in \Delta^{V-1}$ be the decoder's discrete token distribution at step $t$. Its stepwise Shannon entropy and normalized entropy are:

$$H_t = -\sum_{k=1}^{V} p_{t,k}\ln p_{t,k} \in [0, \ln V], \qquad \tilde{H}_t = \frac{H_t}{\ln V} \in [0, 1] \tag{5-4}$$

At the degenerate limits, a one-hot collapse yields $H_t = \tilde{H}_t = 0$ (locked confidence or looping), whereas a uniform distribution $p_{t,k} = 1/V$ hits $H_t = \ln V$ and $\tilde{H}_t = 1$ (total loss of focus).

Given emitted tokens $a_{1:T_y}$ and row-normalized cross-attention $\mathbf{A} \in \mathbb{R}^{T_y \times L_{\mathrm{txt}}}$, define the expected text cursor position $\mu_t$ and cursor velocity $\Delta\mu_t$:

$$\mu_t = \sum_{i=0}^{L_{\mathrm{txt}}-1} i \cdot A_{t,i}, \qquad \Delta\mu_t = \mu_t - \mu_{t-1} \quad (t \ge 1) \tag{5-5}$$

To quantify how tightly alignment hugs the main diagonal, define normalized indices $\hat{t} = t / (T_y - 1)$ and $\hat{i} = i / (L_{\mathrm{txt}} - 1)$ with Gaussian bandwidth $\sigma_{\mathrm{diag}} = 0.18$, giving the **diagonal focus score** $F_{\mathrm{diag}} = \frac{1}{T_y}\sum_{t=0}^{T_y-1}\sum_{i=0}^{L_{\mathrm{txt}}-1} A_{t,i}\exp\!\bigl(-(\hat{t}-\hat{i})^2 / (2\sigma_{\mathrm{diag}}^2)\bigr) \in (0, 1]$, where values near $1$ indicate clean monotonic tracking.

These two quantities turn classic audible AR TTS bugs into real-time production telemetry:

- **Alignment drift & word skipping (Entropy Spike + Forward Jump)**: When a step flattens ($\tilde{H}_t \ge \eta_{\mathrm{high}}$) while the cursor leaps forward ($\Delta\mu_t > \Delta_{\mathrm{skip}}$), intervening text columns receive peak attention $\max_t A_{t,i} < \eta_{\mathrm{cov}}$ and vanish from the waveform.
- **Repetition loops (Entropy Collapse + $n$-gram Loop)**: When the model locks into a near-zero entropy basin ($\tilde{H}_t \le \eta_{\mathrm{low}}$ for consecutive steps), repeats a windowed $n$-gram, and stalls ($\lvert\Delta\mu_t\rvert \le \Delta_{\mathrm{stall}}$), audio degrades into stuttering or endless humming.

To suppress loops, **Repetition-Aware Sampling** (following VALL-E 2) penalizes tokens recently seen in window $\mathcal{W}_t$ linearly by count and hard-masks any token hitting the consecutive run cap $M_{\max}$:

$$\tilde{z}_{t,k} = \begin{cases} -\infty, & \text{if } a_{t-M_{\max}:t-1} = (k,\dots,k), \\ z_{t,k} - \lambda_{\mathrm{rep}}\,\mathrm{count}_{\mathcal{W}_t}(k), & \text{otherwise}, \end{cases} \qquad \tilde{p}_{t,k} = \frac{\exp(\tilde{z}_{t,k}/T_{\mathrm{temp}})}{\sum_{j} \exp(\tilde{z}_{t,j}/T_{\mathrm{temp}})} \tag{5-6}$$

**Failure boundary**: setting $\lambda_{\mathrm{rep}}$ too aggressively or clamping $M_{\max}=1$ on high-rate codecs (such as $75\ \mathrm{Hz}$) shatters legitimate sustained vowels, sung notes, and natural laughter that genuinely repeat acoustic tokens across consecutive frames.

In `E05-01` ($V=16,\ \ln 16 = 2.7726\ \mathrm{nats}$; CLI also checks a $V=32$ extension), healthy steps sit at $1.3512\ \mathrm{nats}$; step 4 alignment drift spikes entropy to $\mathbf{2.7339\ \mathrm{nats}}$; steps $8\text{–}11$ lock into a 2-cycle loop at $\mathbf{0.2763\ \mathrm{nats}}$. Applying Eq. (5-6) zeroes the twice-repeated token 1's probability from $0.7305$ to `0.0`.

In `E05-02`, cross-attention probing confirms healthy speech maintains $F_{\mathrm{diag}} = 0.9026$ with zero skips, while the skip failure cleanly flags omitted tokens `[2, 3]` at step 5 and the stutter failure flags stalled steps `[5, 6, 7, 8]`. Three miniature attention rows visualize these cursor signatures (`*` denotes peak weight):

```text
Healthy diagonal: t0[* . . .] t1[. * . .] t2[. . * .] t3[. . . *]  → steady rightward cursor
Word skip / jump: t0[* . . .] t1[. . . *] (middle cols max ≈ 0!)   → omitted tokens
Repetition stall: t0[* . . .] t1[. * . .] t2[. * . .] t3[. * . .]  → Δμ ≈ 0 stall
```

#### 3. Exact Additive Decomposition of Streaming Time-to-First-Audio (TTFA)

Live voice assistants demand bidirectional streaming: TTS must emit playable audio as soon as the upstream LLM produces its first few words. Unlike ASR, TTS does not wait for physical speech capture; its first-packet latency sums four wall-clock stages:

$$\mathrm{TTFA} = \underbrace{\frac{N_{\mathrm{txt}}^{\mathrm{wait}}}{R_{\mathrm{txt}}}}_{L_{\mathrm{txt\_wait}}} + \underbrace{(N_{\mathrm{chunk}} + N_{\mathrm{la}})\cdot t_{\mathrm{LM}}}_{L_{\mathrm{LM\_gen}}} + \underbrace{t_{\mathrm{dec}}}_{L_{\mathrm{dec}}} + \underbrace{t_{\mathrm{ola}}}_{L_{\mathrm{ola}}} \tag{5-7}$$

Here $L_{\mathrm{txt\_wait}}$ depends on the minimum buffered text tokens $N_{\mathrm{txt}}^{\mathrm{wait}}$ and LLM token rate $R_{\mathrm{txt}}$; $L_{\mathrm{LM\_gen}}$ depends on chunk frames $N_{\mathrm{chunk}}$, lookahead frames $N_{\mathrm{la}}$, and per-frame LM time $t_{\mathrm{LM}}$; $t_{\mathrm{dec}}$ is causal acoustic/vocoder decode time; and $t_{\mathrm{ola}}$ is overlap-add buffering.

Steady-state streaming real-time factor must normalize by **newly generated chunk duration** $D_{\mathrm{chunk}} = N_{\mathrm{chunk}} / f_r$ (Audio Evaluation Red Line 3):

$$\mathrm{RTF}_{\mathrm{steady}} = \frac{N_{\mathrm{chunk}}\cdot t_{\mathrm{LM}} + t_{\mathrm{dec}}}{N_{\mathrm{chunk}} / f_r} < 1 \tag{5-8}$$

In `E05-04`, the parameterized waterfall reveals stark TTFA gaps across four representative pipelines (the Qwen3-TTS row is anchored to the official measured decomposition; the others are teaching parameters):

- **Qwen3-TTS-12Hz**. At concurrency one on the authors’ internal vLLM V0 engine, the 0.6B model took $93+4=97\ \mathrm{ms}$ for its first packet and 1.7B took $97+4=101\ \mathrm{ms}$ (`2601.15621` Table 2). The decoder needs no future frames. The test still groups four frames into a packet of $4/12.5=0.32$ seconds of audio. Record packet duration, generation time and time to audible playback separately. See [Chapter 14 §14.1.4](14_streaming-serving-edge.md#sec-14-1-4).
- **FireRedTTS-2**: $12.5\ \mathrm{Hz}$ interleaved Dual-Transformer: **$\mathbf{140.0\ \mathrm{ms}}$**.
- **CosyVoice 2/3**: $25\ \mathrm{Hz}$ semantic stream + chunk-causal CFM ($N_{\mathrm{chunk}}=5,\ N_{\mathrm{la}}=3$): **$\mathbf{150.0\ \mathrm{ms}}$**.
- **Offline full-sentence NAR**: waits for all $24$ text tokens plus full-sentence DiT integration: $800 + 260 = \mathbf{1{,}060.0\ \mathrm{ms}}$—Qwen3-TTS-12Hz responds **$\mathbf{10.93\times}$** faster.

```text
Qwen3-TTS (97 ms)   : [LM TTFP 93][Dec 4]▶ Audio!  (0.6B; 1.7B 101 ms)
CosyVoice (150 ms)  : [Wait 50][LM 60][CFM 30][OLA 10]▶ Audio!
Offline NAR (1060ms): [================ Wait full text 800 ms ================][=== DiT 260 ms ===]▶ Audio
```

**Degenerate-limit check**: Requiring full-utterance bidirectional attention ($N_{\mathrm{la}} \to T_y$) makes Eq. (5-7) scale linearly with utterance length, collapsing to offline latency. Conversely, shrinking $N_{\mathrm{chunk}}=1$ while $t_{\mathrm{LM}} + t_{\mathrm{dec}} > 1/f_r$ gives $\mathrm{RTF}_{\mathrm{steady}} > 1$: the first packet arrives quickly, then audio underruns continuously from packet two onward.

<a name="sec-5-1-4"></a>

### 5.1.4 Visual Guide

Read the next two figures together to pair microscopic failure dynamics with macroscopic architectural families:

![Figure 30: AR speech synthesis entropy-collapse repetition trap and joint temperature-rate instability curves](../figures_en/fig30_ch06_ar_tts_entropy_loop.png)

**Three-Step Guide to Figure 30**:

1. **Read panel `(a)` for the healthy entropy corridor vs. repetition attractor**: Across autoregressive decode steps $t$, the green band marks `1.1–2.6 nats`. Repetition-aware sampling (`RAS + Top-p`, solid green) stays cleanly inside the band, whereas greedy / low-temperature decoding (dashed rust) falls into an **exposure-bias lock-in** at step `46`, collapsing below $H(p_t) < 0.25\ \mathrm{nats}$.
2. **Inspect panel `(b)` U-shaped temperature–rate instability**: Low $T_{\mathrm{temp}}$ (left) drives repetition loops and high $T_{\mathrm{temp}}$ (right) drives word skips and garbling (`↓ Lower instability`); the shaded **`T ∈ [0.65, 0.95]`** band marks the stable sampling sweet spot.
3. **Compare the vertical gap across codec rates**: At every temperature, `75 Hz` flattened codecs (dotted rust) amplify exposure bias far more than `25 Hz` single-stream FSQ (`CosyVoice` style, dashed amber), while **`12.5 Hz` low-rate multi-codebook (`Qwen3-TTS` style, solid green)** stays lowest and steadiest across the entire range.

![Figure 107: Side-by-side comparison of serial AR exposure bias, parallel OT-CFM straight flow, and iterative MaskGCT unmasking](../figures_en/fig107_concept_ar_vs_cfm_maskgct.png)

**Three-Step Guide to Figure 107**:

1. **Start at the shared top input banner**: All three routes solve the exact same task—`3 s voice + "Nice weather today" → [B, T, d] acoustic repr → 24/48 kHz audio`.
2. **Compare the generation order**. The red arrow $s'_3 \to s'_4$ in column ① shows how one output conditions the next. CosyVoice 2/3 and Qwen3-TTS-25Hz use a downstream flow model. Qwen3-TTS-12Hz runs at 12.5 Hz with causal convolutional decoding. In column ②, F5-TTS updates acoustic frames in parallel at each integration step. In column ③, MaskGCT resolves discrete tokens over rounds with a cosine mask schedule $\gamma(t)=\cos(\frac{\pi t}{2})$.
3. **Check the constraints**. Measure first-packet latency and lookahead for interactive speech. Test duration estimates for whole-utterance generation. Check long strings of digits for omissions and repetitions on all three routes.

<a name="sec-5-1-5"></a>

### 5.1.5 Failure Boundary

> **Failure boundary**. Interrupt a reply that repeats several digits. How far has synthesis progressed, and what did the listener hear? [AFTER](https://arxiv.org/html/2612.21839v1) (`arXiv:2612.21839v1`) freezes autoregressive TTS and fits a Gaussian mixture hidden Markov model to each attention head to track text position. Soft masks guide synthesis. A separate calibrator trained on a small aligned speech and text set estimates word boundaries. If two words remain buffered, roll back using [client playout time](10_voice-agent-engineering.md#sec-10-3-2).

---

<a name="sec-5-2"></a>

## 5.2 Non-Autoregressive Flow Matching and Masked Generation TTS: F5-TTS, Matcha-TTS, MaskGCT, and Kokoro

Whole-utterance non-autoregressive (NAR) synthesis sets an output length and updates positions in parallel. A fixed frame count still permits repeated syllables in one place and omissions in another. The [LongCat-AudioDiT2 model card](https://huggingface.co/meituan-longcat/LongCat-AudioDiT2-AR-2.5B) also describes a block-autoregressive variant. Flow matching can generate frames in parallel within each block while later blocks depend on earlier ones. To assess streaming, identify what input the next block needs.

<a name="sec-5-2-1"></a>

### 5.2.1 Physical and Information-Theoretic Intuition: Why Straight Flows with Front-Loaded Time Grids Cut Sampling Steps

**Optimal-transport conditional flow matching (OT-CFM)** constructs a straight path for a given pair of noise and speech features (Lipman et al., `arXiv:2210.02747`). At inference, the model sees the current position, time and conditioning. Where paths pass through the same region, it combines velocity directions, and integrating that field can yield a curved trajectory.

> **Prerequisite Micro-Bridge (DiT & Masked Token Prediction)**: Two recurring backbones in this section merit brief upfront intuition so there is zero forward-dependency leak. A **Diffusion Transformer (DiT)** replaces convolutional U-Nets with a bidirectional Transformer whose layers are modulated by flow time $\tau$ and text/speaker embeddings via **Adaptive Layer Normalization (`AdaLN-Zero`)** scale, shift, and residual gates (full derivation in [Chapter 8 §8.1](08_music-sfx-av-generation.md#sec-8-1)). **Masked Token Prediction** replaces sequential left-to-right decoding with bidirectional Transformers that unmask the highest-confidence discrete audio tokens across $R$ cosine-scheduled rounds (full absorbing-state discrete diffusion theory in [Chapter 17 §17.3](17_continuous-and-diffusion-audio-lm.md#sec-17-3)).

![Figure 92: Optimal-Transport Conditional Flow Matching (OT-CFM) straight paths vs. curved diffusion paths and CFG vector extrapolation](../figures_en/fig92_concept_otcfm_vs_diffusion.png)

Figure 92 shows a curved trajectory on the left and the straight conditional path $\mathbf{x}_\tau=(1-\tau)\mathbf{x}_0+\tau\mathbf{x}_1$ in the center. The right panel extrapolates along $\mathbf{v}_c-\mathbf{v}_u$. The [F5-TTS Sway Sampling ablation](https://arxiv.org/html/2410.06885v1) explores allocating more steps early. For another model, compare omissions and repetitions on uniform and front-loaded grids with identical text, reference audio and function evaluation counts. Straight conditional paths alone cannot locate the largest integration error.

<a name="sec-5-2-2"></a>

### 5.2.2 Four Representative Non-Autoregressive Families (Matcha-TTS, F5-TTS, MaskGCT, Kokoro-82M)

Non-autoregressive TTS evolved around three practical goals—removing forced alignment, straightening flow trajectories for low-step inference, and enabling diffusion-free edge deployment—splitting into four architectural families. Continuous OT-CFM drives the first two families, cosine discrete unmasking bridges the third directly to Chapter 17 discrete diffusion (alongside tokenizer-free **VibeVoice** and **VoxCPM2**), and pure feedforward vocoding anchors CPU-only edge deployment.

| Family | Representative Model & Source | Core Mechanism & Architecture | Alignment, Steps & Four-Layer Licensing |
|---|---|---|---|
| **Latent / Style Diffusion Precursors** | **NaturalSpeech 2** (`2304.09116`) & **StyleTTS 2** (`2306.07691`) | NaturalSpeech 2 paired RVQ codecs with latent diffusion for zero-shot speech/singing; StyleTTS 2 paired style diffusion with adversarial WavLM discriminators | **StyleTTS 2** (MIT) is the direct architectural ancestor of `Kokoro-82M` |
| **Alignment-Guided OT-CFM** | **Voicebox** (`2306.15687`) & **Matcha-TTS** (`2309.03199`) | Voicebox unifies cloning, denoising & editing via binary mask $\mathbf{m}_{\mathrm{bin}}$; Matcha uses RoPE + Monotonic Alignment Search (MAS) + 1D U-Net in $2\text{–}10$ steps | Matcha-TTS (MIT) is the CosyVoice CFM blueprint |
| **Flow matching and latent diffusion without phoneme alignments** | **E2-TTS** (`2406.18009`) & **DiTTo-TTS** (`2406.11427`) | E2-TTS adds filler tokens to characters and generates Mel spectra by flow matching. DiTTo-TTS uses a latent diffusion Transformer with an utterance-length predictor | Both dispense with explicit phoneme duration alignments |
| **Padding and Sparse Alignment** | **F5-TTS** (`2410.06885`) & **MegaTTS 3** (`2502.18924`) | F5-TTS pairs ConvNeXt V2 + DiT + zero-training **Sway Sampling**; MegaTTS 3 guides a latent DiT with sparse alignment boundaries and controls accent intensity via **multi-condition CFG** | Note F5-TTS weights inherit Emilia **CC-BY-NC-4.0** (`L05`) |
| **Ultra-Fast Edge Flow Matching** | **ZipVoice** (`2506.13053`) & **SupertonicTTS** (`2503.23108`) | On H20 with a 3 s prompt and 10 s output, 123M ZipVoice-Distill (4 NFE) gives a $23.7\times$ speedup over F5-TTS (32 NFE). SupertonicTTS (44M) reads characters and predicts utterance duration | ZipVoice weights `L05`; Supertonic is MIT code vs. **BigScience Open RAIL-M** weights (`L22`) |
| **Masked & Block Discrete Diffusion** | **SoundStorm** (`2305.09636`), **MaskGCT** (`2409.00750`) & **Chatterbox-Flash** (`2605.30748`) | SoundStorm & MaskGCT unmask discrete tokens on cosine schedules; Chatterbox-Flash adds **Prior-Calibrated Block Diffusion** atop archived MIT Chatterbox (PerTh watermark) | MaskGCT needs no explicit aligner; Chatterbox-Flash hits `1.96%` EN WER in 8 steps (streaming `1.73%`) |
| **Diffusion-Free Edge** | **Kokoro-82M** (Apache-2.0, `2306.07691` / `2203.02395`) | 82M StyleTTS 2 + ISTFTNet vocoder; zero diffusion or ODE steps | Far faster than real time on pure CPU; clean commercial edge baseline |

<a name="sec-5-2-3"></a>

### 5.2.3 Zero-Skip Derivations: Masked OT-CFM, Euler vs. Midpoint Convergence Order, Sway Sampling Domain, and CFG Overshoot

Following global conventions `N2` and `N5`, continuous flow time is $\tau \in [0, 1]$ and CFG scale is $w_{\mathrm{cfg}}$ ($w_{\mathrm{cfg}}=0$ unconditional, $w_{\mathrm{cfg}}=1$ standard conditional, $w_{\mathrm{cfg}}>1$ extrapolated guidance). Before stepping through the derivations, inspect **Figure 147** to see how all three modern flow-matching inference mechanisms fit together:

![Figure 147: Flow-matching TTS inference trio combining masked in-context conditioning, Sway non-uniform time grids, and CFG velocity guidance](../figures_en/fig147_concept_masked_otcfm_sway_cfg.png)

**Three-Step Guide to Figure 147**:

1. **Read panel `① Masked In-Context Conditioning`**: Concatenate the known `3s Ref Mel (m = 0)` on the left with the noisy `Masked target (m = 1)` on the right—aligned beneath reference and target text—and pass both into the DiT backbone. Loss is computed strictly on the right half ($m = 1$), cloning voice timbre without wasting capacity reconstructing the prompt.
2. **Trace panel `② Sway Sampling Non-Uniform Time Grid`**: Contrast the dashed uniform diagonal $\tau = u$ against the green `Sway (s = -1)` curve $1 - \cos(\frac{\pi}{2}u)$. Look at the tick marks underneath: Sway packs steps tightly near $\tau \approx 0$ where early phoneme and prosody branching is sharpest.
3. **Check panel `③ CFG Velocity Guidance & Overshoot`**: Starting at $x_\tau$, extrapolate via $v_{\mathrm{guided}} = v_{\mathrm{uncond}} + w(v_{\mathrm{cond}} - v_{\mathrm{uncond}})$. Moderate $w \approx 2$ (green arrow) crisply sharpens speech, whereas pushing $w \gg 3$ (dashed rust arrow) shoots straight into the pink **Overshoot zone (metallic clip!)**.

> **Zero-Install Interactive Lab → [Lab 3: Flow Matching ODE & CFG Overshoot Lab](../assets/readme/lab/lab03_flow_matching_ode.html?lang=en)**
>
> Open **Lab 3** directly in your browser alongside the derivations below (offline, zero-GPU): drag sliders to compare straight OT-CFM, curved VP-SDE diffusion, and 2-step MeanFlow trajectories, then trigger **Counterexample A ($w_{\mathrm{cfg}}=8.0$ metallic formant clipping audition)** and **Counterexample B (2-step Euler collapse on curved diffusion)** to hear and see the equations live.

#### 1. Masked OT-CFM Speech Infilling Objective and Gradient Verification

Unlike alignment-free F5-TTS padding, alignment-guided models such as Matcha-TTS and Glow-TTS find optimal monotonic alignments during training via **Monotonic Alignment Search (MAS)**. Given frame-phoneme log-likelihoods $\ell_{t,i}$, MAS runs Viterbi dynamic programming $Q_{t,i} = \ell_{t,i} + \max(Q_{t-1,i},\, Q_{t-1,i-1})$ (with $Q_{1,1}=\ell_{1,1}$ and $Q_{t,i}=-\infty$ for $i>t$ or $i<1$), backtracks $A^*(t)$ from $(T, L_{\mathrm{txt}})$, and extracts integer durations $d_i = \sum_{t=1}^{T}\mathbb{I}[A^*(t)=i] \ge 1$. On a 3-phoneme (`/k/, /ae/, /t/`) $\times$ 5-frame toy trace, backtracking $(5,3)\to(4,2)\to(3,2)\to(2,1)\to(1,1)$ yields $A^*=(1,1,2,2,3)$ and durations $\mathbf{d}=[2,2,1]$.

At inference, independent per-phoneme rounding $\tilde{d}_i = \max(1,\mathrm{round}(\hat{d}_i))$ accumulates systematic tempo bias across long sentences (e.g., 20 phonemes at $\hat{d}_i=2.4$ round down by 8 frames, or $160\ \mathrm{ms}$ at $50\ \mathrm{Hz}$ / $20\ \mathrm{ms}$ per frame); **cumulative-sum rounding** $\tilde{d}_i = \mathrm{round}(\sum_{j\le i}\hat{d}_j) - \mathrm{round}(\sum_{j<i}\hat{d}_j)$ bounds total drift to half a frame. At degenerate limits, $T = L_{\mathrm{txt}}$ forces $d_i \equiv 1$, while $T < L_{\mathrm{txt}}$ is strictly infeasible because MAS advances at most one phoneme per frame (unlike RNN-T in Chapter 4).

Given Gaussian noise $\mathbf{x}_0 \sim \mathcal{N}(\mathbf{0}, \mathbf{I})$, target Mel/latent $\mathbf{x}_1 \in \mathbb{R}^{L \times D}$, and minimum noise floor $\sigma_{\min} \ll 1$ (typically $10^{-4}$), the OT linear path and constant conditional velocity are:

$$\psi_\tau(\mathbf{x}_0 \mid \mathbf{x}_1) = \bigl(1 - (1 - \sigma_{\min})\tau\bigr)\mathbf{x}_0 + \tau \mathbf{x}_1, \qquad \mathbf{u}_\tau(\mathbf{x}_0 \mid \mathbf{x}_1) = \frac{\mathrm{d}\psi_\tau}{\mathrm{d}\tau} = \mathbf{x}_1 - (1 - \sigma_{\min})\mathbf{x}_0 \tag{5-9}$$

For zero-shot infilling, introduce a binary frame mask $\mathbf{m}_{\mathrm{bin}} \in \{0, 1\}^{L}$ ($m_\ell = 0$ for observed reference frames, $m_\ell = 1$ for target frames to synthesize). Conditioned on noisy interpolant $\psi_\tau$, time $\tau$, text/semantic condition $\mathbf{c}$, and unmasked prompt $(1 - \mathbf{m}_{\mathrm{bin}}) \odot \mathbf{x}_1$, the network minimizes **masked MSE strictly over target frames**:

$$\mathcal{L}_{\mathrm{OT\text{-}CFM}}(\theta) = \mathbb{E}_{\tau \sim \mathcal{U}[0,1],\, \mathbf{x}_0,\, (\mathbf{x}_1, \mathbf{c})}\!\left[\frac{1}{\|\mathbf{m}_{\mathrm{bin}}\|_1 D} \Bigl\| \mathbf{m}_{\mathrm{bin}} \odot \Bigl(\mathbf{v}_\theta\bigl(\psi_\tau, \tau, \mathbf{c}, (1-\mathbf{m}_{\mathrm{bin}})\odot\mathbf{x}_1\bigr) - \mathbf{u}_\tau\Bigr) \Bigr\|_F^2 \right] \tag{5-10}$$

Differentiating with respect to $\mathbf{v}_\theta$ confirms zero gradient on every prompt frame ($m_\ell = 0$), preventing wasted capacity. In `E05-05`, arbitrarily perturbing predicted velocities on prompt frames changes loss by exactly `0.0`, while analytic target-frame gradients match central finite differences to $3.24 \times 10^{-12}$.

Why does regressing against noisy per-pair velocities $\mathbf{u}_\tau$ learn the curved marginal field of Eq. (5-11)? By $L^2$ conditional-expectation orthogonality (Lipman et al., Theorem 2), the gradients match identically: $\nabla_\theta \mathbb{E}[\|\mathbf{v}_\theta(\mathbf{X}_\tau,\tau)-\mathbf{u}_\tau\|^2] = \nabla_\theta \mathbb{E}[\|\mathbf{v}_\theta(\mathbf{X}_\tau,\tau)-\mathbb{E}[\mathbf{u}_\tau\mid\mathbf{X}_\tau]\|^2]$. Meanwhile, keeping $\sigma_{\min} > 0$ instead of $0$ preserves a non-degenerate Gaussian ball of variance $\sigma_{\min}^2$ at $\tau=1$, ensuring $s_\tau^2 > 0$ everywhere and avoiding a Dirac delta singularity.

#### 2. True Curvature of Multimodal Marginal Flows: Euler (1st-Order) vs. Explicit Midpoint (2nd-Order)

As our §5.1 warm-up shows, 1-step Euler is exact on a single constant-velocity path, yet real speech follows a **multimodal mixture** across phonemes and speakers. Consider an analytically tractable 2D formant mixture $p_1(\mathbf{x}_1) = \sum_{m=1}^{M} \pi_m \mathcal{N}(\boldsymbol{\mu}_m, \sigma_1^2 \mathbf{I})$ centered on four normalized vowel $(F_1, F_2)$ targets.

Under OT linear interpolation $\mathbf{X}_\tau = a_\tau \mathbf{X}_0 + \tau \mathbf{X}_1$ ($a_\tau = 1 - (1-\sigma_{\min})\tau$), $\mathbf{X}_0$ and $\mathbf{X}_1$ are conditionally independent given component $m$, so $\mathbf{X}_\tau \mid m \sim \mathcal{N}(\tau \boldsymbol{\mu}_m,\, s_\tau^2 \mathbf{I})$ with variance $s_\tau^2 = a_\tau^2 + \tau^2 \sigma_1^2$. Computing the conditional covariance between $\mathbf{U} = \mathbf{X}_1 - (1-\sigma_{\min})\mathbf{X}_0$ and $\mathbf{X}_\tau$:

$$\mathrm{Cov}(\mathbf{U}, \mathbf{X}_\tau \mid m) = \mathrm{Cov}(\mathbf{X}_1, \mathbf{X}_\tau \mid m) - (1-\sigma_{\min})\,\mathrm{Cov}(\mathbf{X}_0, \mathbf{X}_\tau \mid m) = \bigl[\tau\sigma_1^2 - (1-\sigma_{\min})a_\tau\bigr]\mathbf{I}$$

Each of the two terms follows in one line from bilinearity and conditional independence $\mathrm{Cov}(\mathbf{X}_0, \mathbf{X}_1 \mid m) = \mathbf{0}$. Substituting $\mathbf{X}_\tau = a_\tau \mathbf{X}_0 + \tau \mathbf{X}_1$ kills the $\mathbf{X}_0$ cross-term in $\mathrm{Cov}(\mathbf{X}_1, a_\tau \mathbf{X}_0 + \tau \mathbf{X}_1 \mid m)$, pulling out $\tau\,\mathrm{Var}(\mathbf{X}_1 \mid m) = \tau\sigma_1^2\mathbf{I}$; symmetrically, $\mathrm{Cov}(\mathbf{X}_0, a_\tau \mathbf{X}_0 + \tau \mathbf{X}_1 \mid m) = a_\tau\,\mathrm{Var}(\mathbf{X}_0 \mid m) = a_\tau\mathbf{I}$. Subtracting $(1-\sigma_{\min})$ times the second from the first produces the bracketed factor $\tau\sigma_1^2 - (1-\sigma_{\min})a_\tau$ immediately.

Substituting into the joint-Gaussian conditional expectation $\mathbb{E}[\mathbf{U}\mid\mathbf{X}_\tau=\mathbf{x},m] = \boldsymbol{\mu}_m + \frac{\mathrm{Cov}(\mathbf{U},\mathbf{X}_\tau)}{s_\tau^2}(\mathbf{x}-\tau\boldsymbol{\mu}_m)$ and weighting by Bayes' posterior yields the exact closed-form marginal velocity field:

$$\begin{aligned}
p(m \mid \mathbf{x}, \tau) &= \frac{\pi_m \exp\!\left(-\|\mathbf{x} - \tau \boldsymbol{\mu}_m\|_2^2 / (2 s_\tau^2)\right)}{\sum_{j=1}^{M} \pi_j \exp\!\left(-\|\mathbf{x} - \tau \boldsymbol{\mu}_j\|_2^2 / (2 s_\tau^2)\right)}, \\
\mathbf{v}_\tau(\mathbf{x}) &= \sum_{m=1}^{M} p(m \mid \mathbf{x}, \tau)\,\mathbb{E}\!\left[\mathbf{X}_1 - (1-\sigma_{\min})\mathbf{X}_0 \;\middle|\; \mathbf{X}_\tau = \mathbf{x},\, m\right] \\
&= \sum_{m=1}^{M} p(m \mid \mathbf{x}, \tau)\left[\boldsymbol{\mu}_m + \frac{\tau \sigma_1^2 - (1-\sigma_{\min}) a_\tau}{s_\tau^2}(\mathbf{x} - \tau \boldsymbol{\mu}_m)\right]
\end{aligned} \tag{5-11}$$

Because posterior responsibilities $p(m \mid \mathbf{x}, \tau)$ shift nonlinearly across $(\mathbf{x}, \tau)$, Eq. (5-11) is genuinely curved. A **1D "Two-Formant Crossroads Tug-of-War"** hand example makes it unmistakable why straight conditional lines average into a curved marginal flow: take a symmetric two-vowel mixture ($\pi_1 = \pi_2 = 0.5$, formant centers $\mu_1 = -2.0$, $\mu_2 = +2.0$) with sharp targets ($\sigma_1 = 0,\ \sigma_{\min} = 0$), so $a_\tau = 1 - \tau$, $s_\tau = 1 - \tau$, and each conditional velocity collapses to $\frac{\mu_m - x}{1 - \tau}$:

- **Near the noise origin ($\tau = 0,\ x = 0.2$)**: Both scaled centers $\tau\mu_m$ sit at $0$, so squared distances are equal ($0.04$) and posterior weights split evenly: $p(1 \mid 0.2, 0) = p(2 \mid 0.2, 0) = 0.5$. The two straight-line pulls $(-2.0 - 0.2)/1 = -2.2$ and $(+2.0 - 0.2)/1 = +1.8$ **cancel their opposing $\pm 2$ mode pulls**, leaving a hesitant net velocity $v_0(0.2) = \mathbf{-0.2000}$ near the centerline.
- **Midway split ($\tau = 0.5,\ x = 0.5$, $s_{0.5}^2 = 0.25$)**: Mode 2 ($\tau\mu_2 = +1.0$, squared distance $0.25$) beats Mode 1 ($\tau\mu_1 = -1.0$, squared distance $2.25$) by odds ratio $\exp(-(0.25 - 2.25)/(2 \times 0.25)) = e^4 \approx \mathbf{54.60}\times$. Posterior responsibility snaps to $p(2 \mid 0.5, 0.5) = \frac{e^4}{1 + e^4} \approx \mathbf{0.9820}$ and $p(1 \mid 0.5, 0.5) \approx \mathbf{0.0180}$, bending the trajectory sharply right with net velocity $0.9820 \times \frac{2.0 - 0.5}{0.5} + 0.0180 \times \frac{-2.0 - 0.5}{0.5} = \mathbf{+2.8560}$ ($+2.8561$ with unrounded weights).

This connects straight to **Sway Sampling** (Fig. 147, middle panel): **early $\tau \in [0, 0.5]$ is where posterior mode-splitting bends the trajectory hardest**, which is physically why Sway packs step density near $\tau = 0$. A 1-step hand test on the curved 1D ODE $\dot{x} = x,\ x(0)=1$ (exact $x(1) = e \approx 2.7183$) shows immediately why Midpoint beats Euler:

- **1-step Euler (uses only start slope)**: start slope $v(0) = 1.0$, taking full step $\Delta\tau = 1$ gives $x_1 = 1 + 1\times 1.0 = \mathbf{2.000}$ (error `0.718`).
- **1-step Midpoint (probes halfway slope first)**: step halfway to $x_{0.5} = 1 + 0.5\times 1.0 = 1.5$, read slope $v(0.5) = 1.5$, then take the full step from $x(0)$ to get $x_1 = 1 + 1\times 1.5 = \mathbf{2.500}$ (error cut over $3\times$ to `0.218`).

On a discrete grid $0 = \tau_0 < \tau_1 < \dots < \tau_N = 1$ with $\Delta\tau_k = \tau_{k+1} - \tau_k$, 1st-order Euler (1 eval/step) and 2nd-order explicit Midpoint RK2 (2 evals/step) write generally as:

$$\begin{aligned}
\mathrm{Euler:}\quad & \mathbf{x}_{k+1} = \mathbf{x}_k + \Delta\tau_k\,\tilde{\mathbf{v}}_\theta(\mathbf{x}_k, \tau_k), \\
\mathrm{Midpoint:}\quad & \mathbf{x}_{k+1/2} = \mathbf{x}_k + \frac{\Delta\tau_k}{2}\,\tilde{\mathbf{v}}_\theta(\mathbf{x}_k, \tau_k), \\
& \mathbf{x}_{k+1} = \mathbf{x}_k + \Delta\tau_k\,\tilde{\mathbf{v}}_\theta\!\left(\mathbf{x}_{k+1/2},\, \tau_k + \frac{\Delta\tau_k}{2}\right)
\end{aligned} \tag{5-12}$$

With standard two-pass CFG, total function evaluations (NFE) double: $N$-step Euler takes $\mathrm{NFE} = 2N$, while $N$-step Midpoint takes $\mathrm{NFE} = 4N$.

To stream multi-step CFM without waiting for the full utterance (as in CosyVoice 2/3), **Chunk-Aware Causal Flow Matching** randomly mixes non-causal, full-causal, and block-causal attention masks in one backbone: frame $t$ in chunk $c = \lfloor t / N_{\mathrm{chunk}}\rfloor$ attends only to the reference prompt and keys $j < (c+1)N_{\mathrm{chunk}} + N_{\mathrm{la}}$. At inference, each arriving $(N_{\mathrm{chunk}} + N_{\mathrm{la}})$ window runs a local $N$-step ODE solve over cached past Mel/KV context, committing $N_{\mathrm{chunk}}$ frames via overlap-add ($t_{\mathrm{ola}}$) while refreshing lookahead frames on the next chunk—tying directly to Eq. (5-7). At the limits, $N_{\mathrm{chunk}}=1,\ N_{\mathrm{la}}=0$ is strictly frame-causal, whereas $N_{\mathrm{chunk}} \to L$ recovers offline bidirectional CFM.

On the 4-vowel 2D formant field of `E05-06`, both solvers reveal textbook scaling:

- **Euler**: endpoint errors at $N = 8, 16, 32$ drop from $0.135961 \to 0.070153 \to 0.035787$, an empirical order of $\mathbf{0.971}$ (matching $\mathcal{O}(\Delta\tau)$).
- **Midpoint**: errors at $N = 8, 16, 32$ plummet from $\mathbf{0.005540} \to 0.001456 \to 0.000373$, an empirical order of $\mathbf{1.965}$ (matching $\mathcal{O}(\Delta\tau^2)$).
- **Iso-compute comparison**: $N=8$ Midpoint and $N=16$ Euler both cost $\mathrm{NFE}=32$ (with CFG), yet Midpoint cuts error by **$12.66\times$** ($0.005540$ vs. $0.070153$), explaining why F5-TTS and Matcha-TTS favor Midpoint.

#### 3. F5-TTS Sway Sampling Time Warping and Monotonicity Domain

To densify early sampling near $\tau \approx 0$ where flow branching is sharpest, F5-TTS (`arXiv:2410.06885`) warps uniform parameter $u \in [0, 1]$ into a non-uniform time grid:

$$f_{\mathrm{sway}}(u; s) = u + s\left(\cos\!\left(\frac{\pi}{2} u\right) - 1 + u\right), \qquad u \in [0, 1] \tag{5-13}$$

Check endpoints and monotonicity step by step:

1. **Endpoint conservation**: $f_{\mathrm{sway}}(0; s) = 0$ and $f_{\mathrm{sway}}(1; s) = 1$ for every $s$, strictly locking start and finish.
2. **Necessary and sufficient monotonicity condition**: differentiating with respect to $u$ yields:

$$f'_{\mathrm{sway}}(u; s) = 1 + s\left(1 - \frac{\pi}{2}\sin\!\left(\frac{\pi}{2} u\right)\right) \tag{5-14}$$

On $u \in [0, 1]$, $g(u) = 1 - \frac{\pi}{2}\sin(\frac{\pi}{2}u)$ decreases monotonically across $[1 - \frac{\pi}{2},\, 1] \approx [-0.5708,\, 1]$. Enforcing $f'_{\mathrm{sway}}(u; s) \ge 0$ everywhere by checking both sign regimes gives:

- For $s \le 0$, the minimum occurs at $u=0$: $f'(0; s) = 1 + s \ge 0 \iff s \ge -1$.
- For $s > 0$, the minimum occurs at $u=1$: $f'(1; s) = 1 + s(1 - \frac{\pi}{2}) \ge 0 \iff s \le \frac{2}{\pi - 2} \approx 1.7519$.

Thus the valid non-reversing domain is $s \in \bigl[-1,\, \frac{2}{\pi - 2}\bigr]$. At the recommended $s = -1.0$, Eq. (5-13) simplifies to $f_{\mathrm{sway}}(u; -1) = 1 - \cos(\frac{\pi}{2} u)$.

At the upper endpoint the derivative is $\pi(1-\sin(\pi u/2))/(\pi-2)$, positive inside the interval and zero only at $u=1$. At the lower endpoint it vanishes only at $u=0$. Both grids increase strictly. Very dense grids may lose distinct nodes to rounding.

In `E05-07` ($N=8$), the first step tightens from uniform $0.125$ to $\mathbf{0.01921}$, nodes inside $\tau < 0.30$ double from $28.57\%$ to $\mathbf{57.14\%}$, and 8-step Euler error on an early-branching multimodal field drops by **$\mathbf{7.04\%}$** ($0.36503 \to 0.33934$).

**Degenerate-limit check**: At $s = 0$, $f_{\mathrm{sway}}(u; 0) \equiv u$ recovers the uniform grid; for $s < -1$, the derivative turns negative at $u=0$, causing illegal time reversal.

#### 4. CFG Extrapolation, Multi-Condition Decoupling, and Formant Overshoot Distortion

Under global notation `N5`, classifier-free guidance (Ho & Salimans, `arXiv:2207.12598`) combines conditional and unconditional scores in diffusion models. Here we apply that idea to flow matching by linearly extrapolating the two velocity fields at inference:

$$\tilde{\mathbf{v}}_\theta(\mathbf{x}_\tau, \tau, \mathbf{c}) = (1 - w_{\mathrm{cfg}})\,\mathbf{v}_\theta(\mathbf{x}_\tau, \tau, \varnothing) + w_{\mathrm{cfg}}\,\mathbf{v}_\theta(\mathbf{x}_\tau, \tau, \mathbf{c}) = \mathbf{v}_\theta(\mathbf{x}_\tau, \tau, \varnothing) + w_{\mathrm{cfg}}\bigl(\mathbf{v}_\theta(\mathbf{x}_\tau, \tau, \mathbf{c}) - \mathbf{v}_\theta(\mathbf{x}_\tau, \tau, \varnothing)\bigr) \tag{5-15}$$

From a Bayes-score perspective, on Gaussian paths the velocity difference scales with the conditional likelihood score, $\mathbf{v}_\tau(\mathbf{x}\mid\mathbf{c}) - \mathbf{v}_\tau(\mathbf{x}\mid\varnothing) \propto \nabla_{\mathbf{x}}\ln p_\tau(\mathbf{c}\mid\mathbf{x})$. Eq. (5-15) thus targets the sharpened tempered posterior $\tilde{p}(\mathbf{x}\mid\mathbf{c}) \propto p(\mathbf{x})\,p(\mathbf{c}\mid\mathbf{x})^{w_{\mathrm{cfg}}}$, pushing trajectories away from the spectrally flat unconditional mean toward exaggerated $F_1/F_2/F_3$ ridges that exceed vocal-tract dynamic range and $0\ \mathrm{dBFS}$ vocoder bounds while collapsing intra-phoneme variance.

> **Cross-Repository Parameter Conversion**: Several open codebases (including F5-TTS and Matcha-TTS CLI flag `cfg_strength`) write $\tilde{\mathbf{v}}_\theta = \mathbf{v}_c + \alpha_{\mathrm{cfg}}(\mathbf{v}_c - \mathbf{v}_u)$, where $\alpha_{\mathrm{cfg}} = w_{\mathrm{cfg}} - 1$. Our sweet spot $w_{\mathrm{cfg}} \in [2.0, 3.0]$ maps directly to `cfg_strength` $\in [1.0, 2.0]$, and extreme $w_{\mathrm{cfg}} = 8.0$ maps to `cfg_strength` $= 7.0$.

MegaTTS 3 (`arXiv:2502.18924`) splits $\mathbf{c}$ into text $\mathbf{c}_{\mathrm{txt}}$ and speaker prompt $\mathbf{c}_{\mathrm{spk}}$ for independent **multi-condition CFG**:

$$\tilde{\mathbf{v}}_\theta = \mathbf{v}_\theta(\varnothing, \varnothing) + w_{\mathrm{txt}}\bigl(\mathbf{v}_\theta(\mathbf{c}_{\mathrm{txt}}, \varnothing) - \mathbf{v}_\theta(\varnothing, \varnothing)\bigr) + w_{\mathrm{spk}}\bigl(\mathbf{v}_\theta(\mathbf{c}_{\mathrm{txt}}, \mathbf{c}_{\mathrm{spk}}) - \mathbf{v}_\theta(\mathbf{c}_{\mathrm{txt}}, \varnothing)\bigr) \tag{5-16}$$

Setting $w_{\mathrm{txt}} = w_{\mathrm{spk}} = 1$ cancels intermediate terms identically, recovering unguided $\mathbf{v}_\theta(\mathbf{c}_{\mathrm{txt}}, \mathbf{c}_{\mathrm{spk}})$.

Why does speech need $w_{\mathrm{cfg}}>1$ yet break when $w_{\mathrm{cfg}}$ is too large? Three lines of 1D mental math expose the entire U-curve. Let a crisp target vowel sit at `1.0`, unconditional velocity at $v_u = 0.2$, and blurry conditional velocity at $v_c = 0.8$ (falling short by `0.2`, difference $v_c - v_u = 0.6$):

- $w_{\mathrm{cfg}} = 1.0 \Rightarrow \tilde{v} = 0.8$ (undershoots target—muffled speech);
- $w_{\mathrm{cfg}} = 4/3 \approx 1.33 \Rightarrow \tilde{v} = 0.2 + \frac{4}{3}\times 0.6 = \mathbf{1.0}$ (extrapolation cancels blur—sweet spot!);
- $w_{\mathrm{cfg}} = 8.0 \Rightarrow \tilde{v} = 0.2 + 8.0\times 0.6 = \mathbf{5.0}$ (shoots $5\times$ past target—hard clipping glare!).

Sweeping $w_{\mathrm{cfg}} \in \{0, 1, 2, 3, 5, 8\}$ on a 2D formant field with $40\%$ conditioning ambiguity in `E05-08` reproduces this exact **U-shaped error-overshoot curve**:

- **$w_{\mathrm{cfg}} = 0$ (unconditional)**: endpoint misses the target vowel by $2.6406$, losing lexical intelligibility entirely.
- **$w_{\mathrm{cfg}} = 1$ (unguided)**: conditioning ambiguity leaves the endpoint short of target ($0.1933$ error), sounding muffled.
- **$w_{\mathrm{cfg}} = 2 \text{–} 3$ (sweet spot)**: extrapolation cancels ambiguity; $w_{\mathrm{cfg}}=2$ plunges error to $\mathbf{0.0179}$, and $w_{\mathrm{cfg}}=3$ gently sharpens formants ($0.1427$ overshoot, zero clipping).
- **$w_{\mathrm{cfg}} = 8$ (severe overshoot)**: trajectories burst past physiological formant bounds—error rebounds to $0.4990$, radial overshoot hits $0.4980$, energy inflates $+2.58\ \mathrm{dB}$, and trajectory clipping hits $\mathbf{47.06\%}$, producing harsh metallic saturation.

#### 5. Conceptual Preview: MaskGCT Parallel Cosine Unmasking (Full Discrete Diffusion in Chapter 17)

**MaskGCT** (`arXiv:2409.00750`) eliminates explicit phoneme duration aligners by splitting synthesis into **T2S (text $\to$ coarse semantic codes) + S2A (semantic $\to$ multi-level acoustic codes)** parallel masked infilling. Across $R$ iterations on a length-$L$ discrete sequence, it unmasks highest-confidence tokens on cosine schedule $\gamma(r/R) = \cos(\frac{\pi r}{2R})$:

```text
Init R0 : [M  M  M  M  M  M  M  M]  (100% masked)
Round 1 : [M  c1 M  M  M  c2 M  M]  (locks only 2 safest prosodic skeleton tokens)
Round 2 : [c3 c1 c4 M  c5 c2 M  c6] (unmasks 4 slots in parallel around skeleton)
Final   : [c3 c1 c4 c7 c5 c2 c8 c6] (complete sequence, zero AR repetition loops)
```

In `E05-09` ($L=100,\ R=8$), the first two rounds commit just $2 + 6 = \mathbf{8}$ highest-confidence skeleton tokens, whereas the final two rounds fill $18 + 20 = \mathbf{38}$ acoustic detail tokens in parallel—slowly locking global prosody before accelerating local detail to prevent early errors from snowballing.

<a name="sec-5-2-4"></a>

### 5.2.4 Visual Guide, Shared-Gain CFG Audition, and Quantitative Leaderboards (Seed-TTS-Eval / EmergentTTS-Eval / TTSDS2)

Connect the numerical curves, listening clips, and public leaderboards through the three figures and audition table below:

Across full Mel flow-matching TTS models, Figure 31 contrasts step–error convergence and single-chunk latency across vector fields, ODE solvers, and few-step distillation:

![Figure 31: Endpoint ODE integration error across vector fields and few-step distillation, plus CFG-free distillation chunk-latency reduction](../figures_en/fig31_ch06_otcfm_nfe_tradeoff.png)

**Three-Step Guide to Figure 31**:

1. **Read panel `(a)` log–log step-error convergence (`↙ Lower-left`)**: Curved diffusion + Euler (solid rust) decays at 1st-order $\mathcal{O}(1/N)$, switching to Midpoint (dashed amber) steepens to 2nd-order $\mathcal{O}(1/N^2)$, while straight OT-CFM (solid blue) and **MeanFlow / Consistency few-step distillation (green dash-dot)** hit $10^{-2}$-level drift right inside the green **`Sweet spot (N=1–2)`**.
2. **Inspect panel `(b)` single-chunk acoustic decode latency** (`6.5 ms/NFE + 18 ms` vocoder): Watch the vertical **`100 ms Real-Time TTFA Redline`**. Curved diffusion 32-step + CFG (`434 ms`, 64 NFE), OT-CFM 16-step (`226 ms`), and 10-step (`148 ms`) all exceed the redline.
3. **Spot the breakthrough at the bottom two bars**: Eliminating two-pass CFG via distillation drops **MeanFlow 2-Step (`31 ms`, 2 NFE)** and **1-Step Distilled (`24 ms`, 1 NFE)** decisively below `100 ms`.

![Figure 32: Guided log-spectral formant amplification, high-frequency ripple, and inverted-U distortion-alignment trade-off across CFG scales 1 to 8](../figures_en/fig32_ch06_cfg_formant_overshoot.png)

**Three-Step Guide to Figure 32**:

1. **Read panel `(a)` unclipped guided log-spectral envelope**: The horizontal dotted line marks the **`0 dBFS Clipping / Saturation Redline`** (digital full-scale ceiling). At $w_{\mathrm{cfg}}=1.0$ (dotted gray), formants stay flat and muffled; at $w_{\mathrm{cfg}}=2.0$ (solid green), peaks stay crisp beneath `0 dBFS`; pushing to $w_{\mathrm{cfg}}=5.0$ or $8.0$ (rust dash-dot) blows low-frequency formants far past `0 dBFS` (hard clipping) and amplifies `3–8 kHz` high-frequency ripples.
2. **Trace panel `(b)` dual-axis inverted-U trade-off**: Left rust axis plots spectral overshoot RMS error (`↓ lower better`); right blue axis plots text–speech alignment (`↑ higher better`). Alignment follows an inverted U while spectral distortion climbs monotonically past $w > 2$.
3. **Separate the spectral approximation from the clips.** Figure 32(b) highlights 1.5–2.5 for its proxy. The three synthetic clips also vary formant bandwidth, harmonic decay, amplitude, breath and overdrive. They illustrate a possible failure without establishing a universal CFG threshold.

> **⚠️ Volume Safety Warning & Audition Guide (Group B: CFG Overshoot Comparison, Shared Gain `0.9565`)**: **Lower your playback volume before playing the third clip (`w8`)!** Rendered by [`generate_ch06_audio.py`](../codes/chapters/ch06/examples/generate_ch06_audio.py) as four sequential vowels (`0.0–0.6 s /a/`, `0.6–1.2 s /i/`, `1.2–1.8 s /e/`, `1.8–2.4 s /o/`), all three $16\ \mathrm{kHz}$ mono WAVs **strictly share export gain `0.9565`** (zero per-file peak normalization) to expose the true `+7.3 dB` surge and clipping at $w_{\mathrm{cfg}}=8.0$:

| Listening Clip ($2.40\ \mathrm{s}$) | $w_{\mathrm{cfg}}$ | RMS / Peak (dBFS) | Clip / HF ($\ge 2.4\ \mathrm{kHz}$) | Exact Timestamp Listening Cues |
|---|---|---|---|---|
| [ch06_cfg_w1_under.wav](../codes/chapters/ch06/audio/ch06_cfg_w1_under.wav) | $1.0$ | $-13.81$ / $-3.17$ | `0.00%` / `5.46%` | `0.0–2.4 s`: muffled vowel transitions; especially `0.6–1.2 s /i/` lacks crisp brightness |
| [ch06_cfg_w3_balanced.wav](../codes/chapters/ch06/audio/ch06_cfg_w3_balanced.wav) | $3.0$ | $-13.11$ / $-2.52$ | `0.00%` / `10.13%` | Balanced sweet spot: crisp natural vowel boundaries with zero clipping—use as reference |
| [ch06_cfg_w8_overshoot.wav](../codes/chapters/ch06/audio/ch06_cfg_w8_overshoot.wav) | $8.0$ | **$-5.84$** / $-1.11$ | **`14.36%`** / **`28.85%`** | Sudden **`+7.3 dB` loudness jump** with harsh odd-harmonic metallic glare matching Fig. 32(a) |

> **Listening takeaway (Group B: `[Synthetic Mechanistic Audio]`).** In clip 3, 2.35× overdrive pushes 14.35% of samples outside ±0.92 before limiting. After limiting and edge fades, 14.36% meet $\lvert x\rvert\ge0.919$ before export gain. PCM peaks at −1.11 dBFS, with zero full-scale samples. A paired control using unit drive keeps the ODE overshoot at 0.4822 and reduces the threshold fraction to 0.03%. The file can retain distortion despite peak headroom.

**Real-Voice Natural Breathiness & Formant Micro-Jitter Baseline (LibriVox Public Domain Mark 1.0)**: Before judging synthesized speech for overshoot glare, audition two `2.4 s` / `16 kHz` mono human recordings as your natural reference (set headphones to a comfortable level):

| Real-Voice Baseline Clip | Duration / Source & License | Listening Focus (vs. Over-Guided $w_{\mathrm{cfg}} = 8.0$) |
|---|---|---|
| [rv_002_50.wav](../assets/audio/real_voice/rv_002_50.wav) | `2.4 s` · LibriVox `sestinas_1808_librivox` `002` @ `50 s` (Public Domain Mark 1.0) | Note natural breathiness and smooth vowel–consonant formant transitions without high-frequency ringing |
| [rv_002_80.wav](../assets/audio/real_voice/rv_002_80.wav) | `2.4 s` · LibriVox `sestinas_1808_librivox` `002` @ `80 s` (Public Domain Mark 1.0) | Note natural pitch micro-jitter and phrase-final decay versus the rigid sharpness of over-guided CFG |

![Figure 33: Seed-TTS-Eval zero-shot voice cloning intelligibility and speaker-similarity Pareto frontier](../figures_en/fig33_ch06_seed_tts_frontier.png)

**Three-Step Guide to Figure 33**:

1. **Check panel `(a)` bilingual intelligibility—both axes are inverted**: `test-en WER` improves rightward and `test-zh CER` improves upward (**`↗ Upper-right`**). `CosyVoice 3`, `Qwen3-TTS-12Hz-1.7B`, and closed `MiniMax-Speech` cluster in the upper right, beating the red-star `Human Ref` on both languages (human recordings include slips and referee ASR noise).
2. **Read panel `(b)` Chinese cloning fidelity (`SIM-o` vs. `CER`)**: The red dotted line marks **`Human ref SIM-o = 0.755`**. `Seed-TTS`, `VoxCPM2`, `MiniMax`, and `CosyVoice 3 (1.5B)` all sit above it at `0.78–0.80`.
3. **Avoid the "`SIM-o` beats human" misconception**: Exceeding `0.755` does not mean a model sounds "more real than a human." Humans vary vocal emotion naturally across sentences (keeping same-speaker cosine near `0.755`), whereas cloning models can over-lock onto local prompt spectral texture—always pair `Seed-TTS-Eval` with `EmergentTTS-Eval` and `TTSDS2`.

Following our **eight-element reporting standard**, Table 5A streamlines the full benchmark matrix into a compact **6-column Pareto table**. Complete per-split snapshots and license audits reside in [`reports/snapshots/2026-12.json`](../reports/snapshots/2026-12.json), [HB-06](../codes/chapters/ch00/research_en/06_benchmarks_errata_and_licenses.md), and [Chapter 15 §15.4](15_evaluation-benchmarks-selection.md#sec-15-4):

#### Quantitative Table 5A: Seed-TTS-Eval Zero-Shot Voice Cloning Pareto Anchors (2025–2026 Primary Sources)

- **Dataset & Referees**: `Seed-TTS-Eval`, scoring EN with `Whisper-large-v3` (WER %, $\downarrow$), ZH with `Paraformer-zh` (CER %, $\downarrow$), and `SIM-o` via fine-tuned `WavLM-large` against original reference audio ($\uparrow$; unreported cells marked `N/A`). Because clean read speech is near saturation, 2026 audits pair it with **CV3-Eval** (`2505.17589`) and **InstructTTSEval** (`2506.16381`).

| Model (Scale) | Architecture | EN (WER / SIM-o) | ZH (CER / SIM-o) | `test-hard` CER | Source & License |
|---|---|---|---|---|---|
| **Human (Ground Truth)** | Real speech | `2.14%` / `0.734` | `1.26%` / `0.755` | `N/A` | Official baseline |
| **Seed-TTS** (closed) | AR + Diffusion | `2.25%` / **`0.762`** | `1.12%` / **`0.796`** | `7.59%` | `2406.02430` Table 1. Hard split from Table 3 of the VoxCPM2 report below |
| **MiniMax-Speech** (closed) | AR + Flow-VAE | `1.65%` / `0.692` | `0.83%` / `0.783` | `N/A` | `2505.07916` [Table 1](https://arxiv.org/html/2505.07916v1) labels Chinese error WER. Figure 33 and this table follow the CER label in [VoxCPM2 Table 3](https://arxiv.org/html/2606.06928v1). Both report 0.83%. |
| **Voxtral-4B-TTS** (4.0B) | AR sem + Flow | **`1.23%`** / `0.628` | `N/A` | `N/A` | `2603.25551` (**NC `L03`**) |
| **Qwen3-TTS-12Hz** (1.7B) | 12.5 Hz Dual AR | `1.24%` / `N/A` | `0.77%` / `N/A` | `N/A` | `2601.15621` (**Apache-2.0**) |
| **CosyVoice 3** (1.5B) | AR + Causal CFM | `2.21%` / `0.720` | `1.12%` / `0.781` | `5.83%` | `2505.17589` (Table 4; **Apache-2.0**); cf. `2601.15621` Table 5 |
| **CosyVoice 3** (1.5B, RL) | AR + Causal CFM + RL | **`1.45%`** / `0.695` | **`0.71%`** / `0.775` | **`5.66%`** | `2505.17589` (Table 4; **Apache-2.0**) |
| **IndexTTS 2** (1.5B) | AR T2S + NAR S2M | `2.23%` / `0.706` | `1.03%` / `0.765` | `7.12%` | Model `2506.21619` (`L10`). Scores from Table 3 of the VoxCPM2 report below |
| **F5-TTS** (0.3B) | NAR DiT + OT-CFM | `1.83%` / `0.647` | `1.56%` / `0.741` | `8.67%` | `2410.06885` (**NC `L05`**) |
| **Chatterbox-Flash** (0.5B) | 8-step Block Diff. | `1.96%` / `0.704` | `N/A` | `N/A` | `2605.30748` (MIT lineage) |
| **MaskGCT** (~1.0B) | 2-stage Masked Gen | `2.62%` / `0.714` | `2.27%` / `0.774` | `N/A` | `2409.00750` |
| **VoxCPM2** (2.0B, Ch. 17) | Tokenizer-free 48k | `1.84%` / `0.753` | `0.97%` / `0.795` | `8.13%` | `2606.06928` (**Apache-2.0**) |

> Note: Both `CosyVoice 3` rows come from `2505.17589` Table 4 (SEED test-zh / test-en / test-hard; `SIM-o` uses the WavLM protocol); the row without RL is the original 1.5B checkpoint. `2601.15621` Table 5 lists `CosyVoice 3` at ZH `0.71%` / EN `1.45%`, matching the RL row here. `Chatterbox-Flash` streaming mode achieves `1.73%` EN WER.

#### Quantitative Table 5B: Complex Expressivity (EmergentTTS-Eval) and Distributional Fidelity (TTSDS2)

Read-speech benchmarks like `Seed-TTS-Eval` hide weaknesses on dramatic emotion, interrogative pitch rises, and paralinguistics. Two complementary suites fill that gap:

> **Column-order warning**: `EmergentTTS-Eval` Table 1 orders columns as Emotions → Foreign Words → Paralinguistics → Complex Pronunciation → Questions → Syntactic Complexity → Overall; the official repository leaderboard puts Overall first, so do not mix them up when citing.

1. **EmergentTTS-Eval** (`arXiv:2505.23009`): LALM-as-a-judge win rates ($\uparrow$) against `gpt-4o-mini-tts` baseline (Alloy $= 50.00\%$):
   - **GPT-4o-audio-preview** (strong-prompt Ballad): emotions **$88.84\%$**, foreign words $60.17\%$, paralinguistics **$82.14\%$**, complex pronunciation $40.40\%$, questions **$56.96\%$**, syntax $59.53\%$, overall **$65.17\%$**.
   - **Qwen2.5-Omni** (strong-prompt Chelsie): emotions $41.60\%$, questions **$51.78\%$**.
   - **MiniMax `speech-02-hd`** (repo leaderboard, Gemini 2.5 Pro 05-06 judge, `English_expressive_narrator` voice): emotions $40.86\%$, questions $47.32\%$.
   - **ElevenLabs Multilingual v2** (Brian voice): emotions $30.35\%$, foreign words $35.53\%$, paralinguistics $45.53\%$, complex pronunciation $14.48\%$, questions $39.46\%$, syntax $35.53\%$, overall $33.89\%$.
   - **Sesame CSM-1B**: emotions $7.32\%$, questions $31.78\%$, overall $15.96\%$, confirming that compact conversational models without explicit emotion conditioning still trail large omni models on extreme affect.
2. **TTSDS2 Cross-Domain Listening Benchmark** (`arXiv:2506.19441`): Aggregates over $11{,}000$ ratings from 200 listeners across clean, noisy, in-the-wild, and child speech. Out of 16 objective metrics, only **TTSDS2** achieves Spearman $\rho > 0.50$ across all four domains on MOS, CMOS, and SMOS (mean $\rho = \mathbf{0.67}$). On the same human panel with $95\%$ CIs, **F5-TTS** scores $\mathrm{MOS} = 3.33 \pm 0.14$ ($\mathrm{CMOS} = -0.34 \pm 0.18$), **MaskGCT** scores $\mathrm{MOS} = 3.28 \pm 0.14$ ($\mathrm{CMOS} = -0.17 \pm 0.17$), and **Fish Speech** scores $\mathrm{MOS} = 3.24 \pm 0.15$ ($\mathrm{CMOS} = -0.43 \pm 0.21$)—heavily overlapping CIs that confirm cross-panel absolute MOS comparisons are statistically meaningless (Audio Evaluation Red Line 1).

<a name="sec-5-2-5"></a>

### 5.2.5 Failure Boundary

> **Failure Boundary**: Although non-autoregressive OT-CFM and MaskGCT completely eliminate autoregressive repetition loops, they require estimating total utterance duration upfront; large duration errors cause rushed speech or unnatural drawling. Moreover, standard two-pass CFG doubles inference FLOPs, and pushing $w_{\mathrm{cfg}} > 3.5$ (or applying strongly negative Sway coefficients to late-branching flows) induces pronounced formant overshoot and metallic clipping.

---

<a name="sec-5-3"></a>

## 5.3 The Pre-TTS Text Hygiene Layer: Spoken Rewriting, Homograph/Polyphone G2P, and Forbidden-Token Masking

Teams often spend weeks pushing TTS `Seed-TTS-Eval` error rates below $1\%$, only to watch production quality collapse the moment an LLM is plugged in: the synthesizer reads `**Important Notice**` aloud as "asterisk asterisk Important Notice asterisk asterisk," spells out `https://example.com/docs/tts`, stumbles over `"$1.5k"` or `"Dr. St. Claire drove 10 mi on St. Patrick's St."`, or mispronounces homographs like **`read`** (`/riːd/` vs. `/rɛd/`), **`lead`** (`/liːd/` vs. `/lɛd/`), and **`bass`** (`/beɪs/` vs. `/bæs/`). **Over half of embarrassing production speech glitches arise across an unguarded text-hygiene boundary between the LLM and TTS.**

<a name="sec-5-3-1"></a>

### 5.3.1 Physical and Information-Theoretic Intuition: Structural Clash Between 2D Visual Markup and 1D Spoken Streams

Pretrained on web pages, code, and papers, LLMs default to **2D visual syntax**: headings `#`, bold `**`, table pipes `|`, code fences ```` ``` ````, LaTeX equations, and bare URLs look crisp on screen yet have no acoustic articulation. Speech is an irreversible 1D stream in time. Piping raw Markdown into streaming TTS forces a radio announcer to read HTML tags aloud—overloading listener working memory while feeding out-of-distribution symbols that trigger the Section 5.1 entropy spikes and skipped words.

<a name="sec-5-3-2"></a>

### 5.3.2 Three-Layer Defense: Native Spoken Alignment, Decoding-Time `forbidden_tokens` Masking, and Two-Stage Text Normalization

Production Voice Agents replace brittle ad-hoc regexes with a three-layer defense from LLM decoding down to G2P:

1. **Upstream native spoken alignment — `Ready to Speak` (Thonet et al., EMNLP 2026, `arXiv:2609.01246`)**: Rather than letting an LLM generate Markdown-heavy prose and stripping symbols afterward (often breaking fluency), align the LLM upfront to speak naturally. NAVER LABS Europe built the **CORA** (ordering) and **Recipe** spoken preference datasets and evaluated how the existing **Feature-Aware Sampling and Tuning (FaST)** method balances helpfulness and interpretable spoken metrics (abbreviation density, spoken numbers, syntactic smoothness), curbing unpronounceable markup at the source.
2. **Midstream hard decoding gate — `forbidden_tokens` logits masking**: Even after spoken fine-tuning, tail sampling occasionally emits `*`, `#`, `` ` ``, `|`, `[`, or `]`. Self-hosted voice stacks (such as **MiniCPM-o 4.5** `arXiv:2604.27393`, vLLM, and custom logits processors) maintain a forbidden set $\mathcal{F}$ and force logits of all unpronounceable layout tokens to $-\infty$ before every Softmax, delivering a **mathematical zero-leakage guarantee**.
3. **Downstream Non-Standard Word (NSW) normalization and streaming sentence splitting**: Valid entities—dates `2026-12-07`, currencies `$1.5k` / `$1,250.50`, percentages `15.5%`, versions `v2.5`, and ambiguous abbreviations like `"Dr. St. Claire drove 10 mi on St. Patrick's St."`—follow two normalization tracks by latency budget:
   - **Deterministic WFSTs**: Compile expansion rules like `"$1.5k" → "fifteen hundred dollars"` and `"10 mi" → "ten miles"` into finite-state transducers (e.g., **WeTextProcessing**, toolkit on GitHub; for an ASR-side post-processing-free counterpart, see CPPF `arXiv:2309.07413`), achieving microsecond latency and full auditability at the cost of manual edge-case maintenance.
   - **Few-shot neural / LLM text normalization**: Extending NVIDIA GPT-TN (`arXiv:2309.13426`), **`PolyNorm`** (EMNLP Industry 2025, `arXiv:2511.03080`) uses few-shot LLMs for unified multilingual NSW verbalization, cleanly disambiguating `"1/2"` ("one half" vs. "January second") and `"Dr. St. Claire ... St. Patrick's St."` (*Doctor Saint Claire ... Saint Patrick's Street*).
   - **Streaming sentence-splitting trade-off**: To minimize TTFA, streaming pipelines often flush chunk 1 after just $4\text{–}8$ words before the clause ends. Flushing early blinds the model to right-hand context—such as a sentence-final question mark or following collocates—degrading interrogative pitch rise and homograph/polyphone disambiguation.

<a name="sec-5-3-3"></a>

### 5.3.3 Zero-Skip Derivations: Exact `forbidden_tokens` Renormalization and `g2pW` Candidate-Masked Disambiguation

#### 1. Exact Renormalization Identity for Decoding-Time `forbidden_tokens` Masking

Let $\mathbf{z} \in \mathbb{R}^{V}$ be raw logits with temperature Softmax distribution $P_{\mathrm{raw}}(k) = \exp(z_k / T_{\mathrm{temp}}) / Z_{\mathrm{raw}}$. Let $\mathcal{F} \subsetneq \{1, \dots, V\}$ be the forbidden token set holding total raw mass $P_{\mathcal{F}} = \sum_{j \in \mathcal{F}} P_{\mathrm{raw}}(j) < 1$.

Applying hard masking $\tilde{z}_k = -\infty\ (\forall k \in \mathcal{F})$ and $\tilde{z}_k = z_k\ (\forall k \notin \mathcal{F})$ gives, for every allowed token $k \notin \mathcal{F}$:

$$\begin{aligned}
P_{\mathrm{masked}}(k)
&= \frac{\exp(\tilde{z}_k / T_{\mathrm{temp}})}{\sum_{j \notin \mathcal{F}} \exp(z_j / T_{\mathrm{temp}}) + \sum_{j \in \mathcal{F}} \exp(-\infty)} \\
&= \frac{\exp(z_k / T_{\mathrm{temp}}) / Z_{\mathrm{raw}}}{\bigl(Z_{\mathrm{raw}} - \sum_{j \in \mathcal{F}} \exp(z_j / T_{\mathrm{temp}})\bigr) / Z_{\mathrm{raw}}} \\
&= \frac{P_{\mathrm{raw}}(k)}{1 - P_{\mathcal{F}}}, \qquad P_{\mathrm{masked}}(j) = 0 \quad (\forall j \in \mathcal{F})
\end{aligned} \tag{5-17}$$

Eq. (5-17) yields an ideal engineering property: **`forbidden_tokens` masking guarantees strictly zero symbol leakage while preserving exact relative probability ratios $P_{\mathrm{masked}}(k_1)/P_{\mathrm{masked}}(k_2) = P_{\mathrm{raw}}(k_1)/P_{\mathrm{raw}}(k_2)$ among all valid spoken tokens**, leaving semantic rankings undisturbed.

**Minimal hand calculation (`E05-11`)**: Take a 6-token toy vocabulary with two spoken words (`"hello"`, $z=2.4$; `"world"`, $z=1.8$) and four forbidden Markdown symbols `**` ($z=3.1$), `#` ($z=1.5$), ```` ``` ```` ($z=0.9$), and `|` ($z=1.2$) at $T_{\mathrm{temp}}=1.0$.

Unmasked, bold marker `**` wins the top logit and the four forbidden tokens claim $P_{\mathcal{F}} = \mathbf{65.532\%}$, leaving `"hello"` at just $22.255\%$. Applying Eq. (5-17) zeroes all forbidden probabilities and lifts `"hello"` to $0.22255 / (1 - 0.65532) = \mathbf{64.566\%}$ (discrepancy $5.55 \times 10^{-17}$).

**Degenerate-limit check**: If $\mathcal{F} = \varnothing$, then $P_{\mathcal{F}}=0$ and the raw distribution is unchanged. If every vocabulary token is mistakenly masked, the denominator vanishes and inference engines must raise an explicit error instead of emitting silent `NaN`s.

#### 2. Homograph & Polyphone Disambiguation: `g2pW` Candidate-Masked Softmax and Inline Phoneme Inpainting

Context-dependent pronunciation errors plague both English and Mandarin TTS. In English, homographs switch phonemes with syntax and meaning—**`read`** (`/riːd/` "I will read" vs. `/rɛd/` "I already read"), **`lead`** (`/liːd/` "lead the team" vs. `/lɛd/` "lead pipe"), and **`bass`** (`/beɪs/` "bass guitar" vs. `/bæs/` "striped bass")—mirroring Mandarin polyphones (*háng/xíng*, *zhǎng/cháng*, *zhòng/chóng*, *yuè/lè*). Running unconstrained Softmax over a full pronunciation vocabulary $\mathcal{P}_{\mathrm{all}}$ can assign probability mass to phonetically impossible readings in rare contexts.

**`g2pW`** (Chen et al., `arXiv:2203.10430`) equips pretrained BERT contextual states $\mathbf{h}_i$ with a word- or character-specific **valid-candidate mask** $\mathcal{C}(c_i) \subseteq \mathcal{P}_{\mathrm{all}}$ and conditional prior weights $w_{c_i, p} \ge 0$, confining the posterior strictly to legal dictionary readings:

$$P_{\mathrm{g2pW}}\!\left(p \;\middle|\; \mathbf{h}_i, c_i\right) = \frac{\mathbb{I}[p \in \mathcal{C}(c_i)]\, w_{c_i, p}\exp\!\left(\mathbf{u}_p^\top \mathbf{h}_i\right)}{\sum_{q \in \mathcal{C}(c_i)} w_{c_i, q}\exp\!\left(\mathbf{u}_q^\top \mathbf{h}_i\right)} \tag{5-18}$$

Rewriting the numerator as $\exp(\mathbf{u}_p^\top \mathbf{h}_i + \ln w_{c_i, p})$ shows that $\ln w_{c_i, p}$ acts as a learned per-character log-prior added to the contextual BERT logit: rare or archaic readings stay suppressed by default unless contextual evidence $\mathbf{u}_p^\top \mathbf{h}_i$ is strong enough to override them (`E05-12` sets uniform $w_{c_i,p}=1$ to isolate the mask).

In `E05-12`, contextual disambiguation resolves all 10 polyphone occurrences cleanly—just as a context-aware English G2P distinguishes *read* (`/riːd/` vs. `/rɛd/`) and *lead* (`/liːd/` vs. `/lɛd/`) across clauses.

In this example with six possible syllable readings, the highest logit ($3.6$) belongs to the invalid reading at index 4 before Softmax normalization. All invalid readings together receive **$74.85\%$** of the probability mass. The candidate mask in Eq. (5-18) sets their probabilities to zero and selects the valid reading `háng` (index 2).

Still, newly coined brand names, rare surnames, or idiosyncratic readings defeat any statistical or LLM G2P. Production engines like CosyVoice 3 and IndexTTS therefore support **hybrid grapheme + inline phoneme inpainting**—embedding explicit CMU-ARPAbet or pinyin tags such as `lead[L EH1 D]`, `bass[B AE1 S]`, or Mandarin brand overrides `[chóng]` / `[zhǎng]` (`E05-13`) so screen captions stay untouched while acoustic slots override cleanly with zero retraining.

<a name="sec-5-3-4"></a>

### 5.3.4 Visual Guide and End-to-End Cleaning Verification

![Figure 108: Four-stage pre-TTS text hygiene pipeline combining ban-list masking, NSW normalization, polyphone disambiguation, and streaming chunking](../figures_en/fig108_concept_pre_tts_text_hygiene.png)

**Three-Step Guide to Figure 108**:

1. **Start at the red Raw Written LLM Output failure column**: `**key**` reads asterisks aloud, `$1.5k` gets spelled character by character, homographs (`read / lead`) take the wrong vowel, table pipes `|---|---|` induce stutters, and bare URLs `https://...` drone on—all caused by 2D markup hitting a 1D speech stream.
2. **Trace stages `① → ④` left to right**: `①` Decode-Time Ban Mask forces `* / # / |` logits to $-\infty$; `②` NSW Text Normalization expands `$1.5k → fifteen hundred dollars`, `2026/12 → December twenty twenty-six`, and `3.14% → three point one-four percent`; `③` G2P Homograph Fix pairs contextual G2P (`read (past) → [R EH1 D]` vs. `read (now) → [R IY1 D]`) with inline phoneme overrides (`lead (n.) → [L EH1 D]`); `④` Streaming Prosody Split keeps chunk 1 at `4–8 words` for low TTFA.
3. **Note the symmetric bottom bar**: Chapter 4 `ASR Post-ITN` (spoken $\to$ written) and Chapter 5 `Pre-TTS Hygiene` (written $\to$ spoken) are exact architectural inverses and must be engineered as a matched pair.

In `E05-10`, passing a realistic LLM response mixing headings, bold markup, version `v2.5`, percentage `15.5%`, USD/CNY currency, a Markdown table, a bare URL, and a Python code fence eliminates all **$23$ unpronounceable visual symbols** down to **`0`**:

```text
Before: ## Pricing Summary | **Qwen3-TTS** v2.5 cuts `15.5%` to $1,250.50 ... https://example.com ... ```python ...```
After : Pricing summary. As of December seventh, twenty twenty-six, Qwen3-TTS version two point five cuts fifteen point five percent to one thousand two hundred fifty dollars and fifty cents ...
```

<a name="sec-5-3-5"></a>

### 5.3.5 Failure Boundary

> **Failure Boundary**: Although decoding-time `forbidden_tokens` masking guarantees zero Markdown or table leakage, over-blocking mathematical symbols or punctuation harms multimodal UIs that display rich screen text or emit structured tool JSON simultaneously (production systems must decouple the display stream from the spoken stream). Likewise, static dictionary G2P inevitably falls back to default priors on unseen names, places, and dialect terms, requiring neural contextual models (`g2pW` / LLM) plus inline phoneme inpainting.

---

<a name="sec-5-4"></a>

## 5.4 Paralinguistic Emotion Control, Multi-Speaker Dialogue Synthesis, Speech Editing, and Pronunciation Assessment (CAPT)

Once a synthesizer speaks clearly, matches a voice, and avoids reading markup aloud, human-grade communication depends on four higher-order capabilities: **disentangled emotional paralinguistics**, **natural multi-speaker podcast turns**, **seamless local speech editing**, and—in the reverse direction for education and vocal coaching—**automatic pronunciation and singing assessment**.

<a name="sec-5-4-1"></a>

### 5.4.1 Physical and Information-Theoretic Intuition: How Acoustic Disentanglement Keeps "Who," "What," and "How" Separate

Standard zero-shot cloning bundles timbre, intonation, emotion, and speaking rate into one acoustic prompt, entangling every factor: transferring excited intonation from a reference clip accidentally imports that stranger's voice onto your gentle customer-service persona. **Factorized representation** partitions latent speech into orthogonal drawers—**linguistic content, prosody/emotion, speaker timbre, and fine acoustic detail**—so editing the emotion drawer leaves the speaker drawer untouched.

Representative **NaturalSpeech 3** (Microsoft, `arXiv:2403.03100`) built **FACodec**, stacking a **Gradient Reversal Layer (GRL)** atop phoneme, $f_0$/energy, and speaker bottlenecks: forward passes stay identical, while backprop multiplies gradients by $-\lambda$. Whenever a speaker classifier tries to guess speaker ID from the "content drawer," reversed gradients train the content encoder to fool it, squeezing residual timbre out of content.

**Vevo** (Zhang et al., ICLR 2025, `arXiv:2502.07243`) and **Vevo2** (`arXiv:2508.16332`) extend this direction via self-supervised codebook bottlenecks without dense supervision, unifying style-controlled TTS, voice conversion, and notation-free singing (Emilia-lineage **CC-BY-NC-4.0** weights). To audit disentanglement quantitatively, compute the normalized cross-correlation Frobenius norm and linear ridge-regression $R^2$ across standardized content ($\tilde{\mathbf{Z}}_c$), prosody ($\tilde{\mathbf{Z}}_p$), and speaker ($\tilde{\mathbf{Z}}_s$) matrices:

$$\|\mathbf{R}_{ab}\|_F^{\mathrm{norm}} = \frac{1}{\sqrt{d_a d_b}}\left\|\frac{1}{N}\tilde{\mathbf{Z}}_a^\top \tilde{\mathbf{Z}}_b\right\|_F \in [0, 1], \qquad R^2(a \to b) = 1 - \frac{\|\tilde{\mathbf{Z}}_b - \tilde{\mathbf{Z}}_a \hat{\mathbf{W}}_{a\to b}\|_F^2}{\|\tilde{\mathbf{Z}}_b\|_F^2} \tag{5-19}$$

In `E05-14`, tightly coupled representations exhibit $0.3741$ mean cross-correlation norm, letting linear probes predict $R^2 = \mathbf{75.90\%}$ of prosody/timbre variance from content alone. Orthogonal factorization drops cross-subspace $R^2$ to $\mathbf{3.81\%}$ (a **$94.98\%$** leakage cut), underpinning IndexTTS 2's mix-and-match timbre-emotion cloning.

> **Audition Guide [Synthetic Mechanistic Audio] (Group A: Paralinguistic Emotion Control, Shared Export Gain `0.8712`)**: Lower playback volume first. Rendered by [`generate_ch06_audio.py`](../codes/chapters/ch06/examples/generate_ch06_audio.py) on an identical four-vowel skeleton (`/a/ → /i/ → /e/ → /o/`) while varying only $f_0$, speaking rate, spectral brightness, and $1{,}200\ \mathrm{Hz}$ low-pass breathiness, all three $16\ \mathrm{kHz}$ mono clips **strictly share export gain `0.8712`** to preserve the authentic loudness drop of sadness:

| Listening Clip ($16\ \mathrm{kHz}$) | Duration / Rate | Base $f_0$ | RMS / Peak (dBFS) | Exact Timestamp Listening Cues |
|---|---|---|---|---|
| [ch06_prosody_neutral.wav](../codes/chapters/ch06/audio/ch06_prosody_neutral.wav) | `2.40 s` / `1.00×` | `148 Hz` | `-13.87` / `-3.57` | `0.0–2.4 s`: steady four-vowel delivery with gentle final declination at `1.8–2.4 s` (centroid `1,744 Hz`) |
| [ch06_prosody_happy_high_f0.wav](../codes/chapters/ch06/audio/ch06_prosody_happy_high_f0.wav) | `1.92 s` / `1.25×` | `228 Hz` | `-11.39` / `-1.41` | `25%` faster and `+2.5 dB` louder; notice wide rising melodic swings across `0.5–1.5 s` and bright formants |
| [ch06_prosody_sad_slow.wav](../codes/chapters/ch06/audio/ch06_prosody_sad_slow.wav) | `3.20 s` / `0.75×` | `108 Hz` | `-17.50` / `-5.47` | Stretched to `3.2 s` and `-3.6 dB` softer; `2.0–3.2 s` tail adds soft low-pass breathiness (centroid `975 Hz`) |

> **Listening Takeaway**: Keeping the phonetic content fixed while adjusting only decoupled prosody knobs (rate `0.75×–1.25×`, $f_0$ `108–228 Hz`, and breathy roll-off) shifts perceived emotional arousal completely—showing why factorized codecs (`FACodec` / `Vevo`) must isolate prosody from content.

<a name="sec-5-4-2"></a>

### 5.4.2 Multi-Speaker Dialogue and Podcast Synthesis: Turn Overlap, Floor Transfer Offset, and Cross-Turn Pitch Entrainment

Stitching isolated single-sentence TTS clips with $500\ \mathrm{ms}$ silence gaps sounds robotic within three seconds. Genuine human dialogue obeys three acoustic laws: **asymmetric Floor Transfer Offset (FTO)** (natural handoffs around $150\text{–}250\ \mathrm{ms}$, while backchannels and barge-ins produce **negative FTO overlaps**), **inline non-verbal cues** (laughter, sighs, coughs), and **cross-turn prosodic entrainment**, where Speaker 2 subtly shifts pitch and tempo toward Speaker 1's preceding turn.

Recent multi-speaker dialogue engines model full multi-turn scripts and audio history jointly inside one sequence:

- **Sesame CSM** (split-RVQ Mimi + two-level Llama AR): conditions each reply on multi-turn text and audio token history so tone and pacing flow naturally from prior dialogue context.
- **Dia / Dia2** (1.6B offline / 2B streaming Mimi decoder): natively generates `[S1]`/`[S2]` speaker switches and inline paralinguistic tags like `(laughs)` and `(sighs)` in one pass.
- **FireRedTTS-2** (`arXiv:2509.02020`): coordinates long-form podcasts and low-latency dialogue agents with a $12.5\ \mathrm{Hz}$ interleaved Dual-Transformer. Chapter 17 covers **VibeVoice** (`2508.19205`), whose continuous speech tokenizer supports up to 90 minutes and four speakers, and **VoxCPM2** (`2606.06928`), which reconstructs 48 kHz audio without an external discrete speech tokenizer.

Mathematically, given turn $m$'s planned duration $D_m = N_{\mathrm{words},m} / (R_0 \cdot \gamma_m)$ and offset $\mathrm{FTO}_m$ relative to the prior main turn's end $t_{\mathrm{end}}^{\mathrm{prev}}$, turn onset and cross-speaker pitch entrainment are:

$$t_{\mathrm{start}}^{(m)} = \max\!\left(0,\; t_{\mathrm{end}}^{\mathrm{prev}} + \mathrm{FTO}_m\right), \qquad f_0^{(m),\mathrm{eff}} = (1 - \alpha_{\mathrm{ent}}) f_0^{(m),\mathrm{base}} + \alpha_{\mathrm{ent}} f_0^{(m-1),\mathrm{eff}} \quad (\mathrm{spk}_m \ne \mathrm{spk}_{m-1}) \tag{5-20}$$

Here $\mathrm{FTO}_m > 0$ marks natural pauses and $\mathrm{FTO}_m < 0$ marks backchannel or interruption overlaps; entrainment coefficient $\alpha_{\mathrm{ent}} \in [0, 0.35]$ yields warm conversational rapport without blurring speaker identities.

In `E05-15`, scheduling a four-turn podcast (S1 base $135\ \mathrm{Hz}$, S2 base $215\ \mathrm{Hz}$, $\alpha_{\mathrm{ent}} = 0.25$) with a $-700\ \mathrm{ms}$ backchannel and $-260\ \mathrm{ms}$ interruption gives $831.4\ \mathrm{ms}$ of overlap across $7{,}146.1\ \mathrm{ms}$ (**$11.63\%$**), smoothly entraining pitch to $195.0\ \mathrm{Hz}$ and $150.0\ \mathrm{Hz}$ while preserving $45\ \mathrm{Hz}$ separation.

![Figure 109: Multi-speaker podcast synthesis comparing dual-track negative-FTO overlaps and cross-turn f0 synergy against stitched turns](../figures_en/fig109_concept_podcast_dialogue_prosody.png)

**Three-Step Guide to Figure 109**:

1. **Read the top three-stage engine (`① → ③`)**: A 2-speaker script with `[A]`/`[B]` roles and `(laughs)` tags flows through a cross-turn joint-KV ultra-low-rate backbone (`VibeVoice / CSM / Dia`) and anchors Speaker A (`135 Hz`) and Speaker B (`215 Hz`) via Eq. (5-20) $f_0$ synergy.
2. **Inspect middle panel `(a)` single-utterance concatenation**: Track A and Track B have strictly zero overlap (`FTO > 0`), separated by stiff `Silence` gaps and flat, abrupt pitch steps between `135 Hz` and `215 Hz`.
3. **Contrast bottom panel `(b)` unified dual-track dialogue**: Parallel tracks for Speaker A and Speaker B reveal **three shaded negative-FTO overlap zones**—`Backchannel (-700 ms)` (`"Mm"`), `Laugh overlap (-260 ms)` (`"(laughs) Yes! Only 160 ms!"`), and `Inhale overlap` totaling `11.6% overlap`—while the bottom coordinated-$f_0$ trace smoothly converges (`A: 135→150 Hz`, `B: 215→195 Hz`).

<a name="sec-5-4-3"></a>

### 5.4.3 Zero-Shot Voice Conversion and Text-Guided Speech Editing (Vevo / Seed-VC / Step-Audio-EditX / VoiceCraft)

Studio workflows frequently require changing just two words inside a recording or swapping voice timbre and emotion while keeping an actor's exact performance rhythm:

- **Zero-shot Voice Conversion (VC)**: strips source speaker timbre while preserving linguistic content and prosody, evolving from bottleneck and training-free nearest-neighbor baselines to diffusion and flow-matching converters (note `Seed-VC`'s `GPL-3.0` strong copyleft `L23` warning in [Chapter 1 §1.4.5](01_problem-definition.md#sec-1-4-5)). See the collapsible catalog below and [HB-02 ASR, TTS & Omni Model Handbook](../codes/chapters/ch00/research_en/02_asr_tts_and_omni_models.md) for the full paper and code listing.

<details>
<summary>📚 Extended Reading: Zero-Shot Voice Conversion (VC) Catalog & License Warning (click to expand)</summary>

- **Zero-shot Voice Conversion (VC) Lineage**: **FreeVC** (`arXiv:2210.15418`) strips source timbre via a WavLM bottleneck and spectrogram resizing; **kNN-VC** (Baas et al., `arXiv:2305.18975`, MIT) provides a minimalist training-free baseline replacing each WavLM Layer-6 frame with the mean of its $k$ nearest target frames before HiFi-GAN; **OpenVoice** (`arXiv:2312.01479`) decouples an invertible tone-color converter for cross-lingual conversion; and **Vevo / Vevo2** (`arXiv:2502.07243`, `arXiv:2508.16332`) unify accent, style, speech, and singing imitation via self-supervised bottlenecks. **Seed-VC** (Liu, `arXiv:2411.09943`) pairs Diffusion Transformers with conditional flow matching for low-latency speech and singing VC—**critical commercial warning (`L23`)**: `Plachtaa/seed-vc` uses **`GPL-3.0` strong copyleft**. For proprietary deployments, review the obligations for the chosen linking and distribution methods. Evaluate process isolation or an alternative component separately.

</details>
- **Text-guided and Instruction-based Speech Editing**: Strict left-to-right causal AR models cannot see acoustic context to the right of an edited span, leaving jarring pitch seams at the right boundary. **VoiceCraft** (Peng et al., `arXiv:2403.16973`; note its pretrained weights use **CPML non-commercial licensing `L24`**) resolves this via **Token Rearrangement**: splitting codec grid $\mathbf{C}_{0:T}$ into left context $\mathbf{L} = \mathbf{C}_{0:a}$, target edit span $\mathbf{E} = \mathbf{C}_{a:b}$, and right context $\mathbf{R} = \mathbf{C}_{b:T}$, then moving the edit span to the end before decoding:

$$\tilde{\mathbf{C}}_{\mathrm{VC}} = \bigl[\,\mathbf{L},\; \langle\mathrm{MASK}\rangle,\; \mathbf{R},\; \langle\mathrm{MASK}\rangle,\; \mathbf{E}_{\mathrm{new}},\; \langle\mathrm{END}\rangle\,\bigr] \tag{5-21}$$

A 7-word English edit (replacing 2 words with 3 words) makes the trick instant:

```text
Original audio  : [I really liked]  | yesterday's coffee |  [tasted great]   (Left L | Edit E | Right R)
Rearranged input: [I really liked] <M> [tasted great] <M> ──▶ Causal LM generates [today's iced matcha] <END>
Stitched output : [I really liked]  [today's iced matcha]  [tasted great]  (L and R stay bit-exact!)
```

A **purely causal AR Transformer** generating variable-length $\mathbf{E}_{\mathrm{new}}$ at the end now attends to both complete $\mathbf{L}$ and $\mathbf{R}$. Re-inserting $\mathbf{E}_{\mathrm{new}}$ back into $[\mathbf{L},\, \mathbf{E}_{\mathrm{new}},\, \mathbf{R}]$ leaves unedited spans bit-exact (`E05-16` verifies bidirectional visibility and lossless round-trip on a 10-frame grid).

Follow-up editors extend boundary smoothness and expressive control. **FluentEditor / FluentEditor2** (`arXiv:2309.11725`, `arXiv:2410.03719`) explicitly enforce multi-scale acoustic and global prosody consistency across edit seams, while **SSR-Speech** (`arXiv:2409.07556`) adds inference-time CFG and an embedded watermarking codec for provenance tracking (see Chapter 16).

For high-level paralinguistic editing, **Step-Audio-EditX** (Yan et al., `arXiv:2511.03601`, **Apache-2.0**) trains a 3B audio LLM with large-margin synthetic RL to iteratively edit emotion, speaking style, pace, and vocal bursts from natural-language prompts without external style embeddings. Singing synthesis (**DiffSinger** `2105.02446`) and full-song models (**YuE2**, **ACE-Step 1.5**) live in Chapter 8.

<a name="sec-5-4-4"></a>

### 5.4.4 [★★ Advanced] Computer-Assisted Pronunciation Training (CAPT): Segmentation-Free CTC-GOP, Diagnostic LLMs, and Singing Assessment

> **ASR↔TTS Closed-Loop Bridge & Advanced Scope**: Algorithmically, pronunciation scoring is a **forced-alignment diagnostic** built directly on the CTC forward–backward lattice from [Chapter 4 §§4.1–4.2](04_asr-translation-speaker.md#sec-4-1). Placing it at the close of Chapter 5 unites human learner coaching and automated TTS pronunciation/polyphone verification under the exact same acoustic metric; on a first pass through core TTS engineering, skip straight to §5.5.

The mirror task of speech generation is **grading how accurately a learner pronounced an utterance**. Classical **Goodness of Pronunciation (GOP)** relies on an HMM or forced aligner to carve learner speech into hard phoneme boundaries $[t_1, t_2)$, then computes the mean log-posterior margin of target phoneme $p$ against the best competing phoneme per frame:

$$\mathrm{GOP}_{\mathrm{FA}}(p;\, t_1, t_2) = \frac{1}{t_2 - t_1}\sum_{t=t_1}^{t_2-1}\left(\ln P(p \mid \mathbf{x}_t) - \max_{q \in \mathcal{V}} \ln P(q \mid \mathbf{x}_t)\right) \le 0 \tag{5-22}$$

#### 1. Forced-Alignment Pitfalls and Zero-Skip Derivation of Segmentation-Free CTC-GOP (`GOP-SF`)

Eq. (5-22) has a fatal flaw: **forced-alignment boundaries $[t_1, t_2)$ drift most severely precisely when a learner mispronounces or varies tempo**. Shifting a window by just one or two frames contaminates a correctly spoken phoneme with neighbor frames, crashing $\mathrm{GOP}_{\mathrm{FA}}$ into a false failure. Moreover, modern CTC encoders emit spiky posteriors dominated by blanks $\varnothing$, rendering classical frame averaging unreliable.

Cao et al. (IEEE TASLP 2025, `arXiv:2507.16838`) proposed **Segmentation-Free GOP (`GOP-SF`)**, eliminating hard boundaries altogether. Using [Chapter 4 §4.1.1](04_asr-translation-speaker.md#sec-4-1-1)'s blank-interleaved sequence $\mathbf{y}' = (\varnothing, y_0, \varnothing, \dots, y_{U-1}, \varnothing)$ (length $S = 2U+1$) and log-emissions $\ell_{t, k} = \ln P(k \mid \mathbf{x}_t)$, define log-space forward variables $\alpha_t(s)$ and emission-excluding backward variables $\beta_t(s)$ (out-of-bounds states evaluate to $-\infty$, never log-space $0 = \ln 1$):

$$\begin{aligned}
\alpha_t(s) &= \ell_{t, y'_s} + \mathrm{logsumexp}\!\Bigl(\alpha_{t-1}(s),\; \alpha_{t-1}(s-1),\; a_{t-1}^{\mathrm{skip}}(s)\Bigr), \\
\beta_t(s) &= \mathrm{logsumexp}\!\Bigl(\beta_{t+1}(s) + \ell_{t+1, y'_s},\; \beta_{t+1}(s+1) + \ell_{t+1, y'_{s+1}},\; b_{t+1}^{\mathrm{skip}}(s)\Bigr), \\
a_{t-1}^{\mathrm{skip}}(s) &= \begin{cases}
\alpha_{t-1}(s-2), & \text{if } s \ge 2 \wedge y'_s \ne \varnothing \wedge y'_s \ne y'_{s-2}, \\
-\infty, & \text{otherwise},
\end{cases} \\
b_{t+1}^{\mathrm{skip}}(s) &= \begin{cases}
\beta_{t+1}(s+2) + \ell_{t+1, y'_{s+2}}, & \text{if } s \le S-3 \wedge y'_{s+2} \ne \varnothing \wedge y'_{s+2} \ne y'_s, \\
-\infty, & \text{otherwise}.
\end{cases}
\end{aligned} \tag{5-23}$$

The recursion initializes with $\alpha_0(0)=\ell_{0,\varnothing}$, $\alpha_0(1)=\ell_{0,y_0}$, and $\alpha_0(s\ge 2)=-\infty$ at $t=0$, and with $\beta_{T-1}(S-1)=\beta_{T-1}(S-2)=0$ and $\beta_{T-1}(s<S-2)=-\infty$ at $t=T-1$. A posterior requires a positive-probability alignment. Two identical labels need a separating blank, so two frames cannot suffice. With a valid path, at every frame $t \in \{0, \dots, T-1\}$, state occupancies satisfy exact normalization $\sum_{s=0}^{S-1}\exp(\alpha_t(s) + \beta_t(s) - \ln P_{\mathrm{CTC}}(\mathbf{y}\mid \mathbf{X})) = 1$, where $\ln P_{\mathrm{CTC}}(\mathbf{y} \mid \mathbf{X}) = \mathrm{logsumexp}(\alpha_{T-1}(S-1), \alpha_{T-1}(S-2))$ marginalizes over **all valid alignments** without locking any frame boundary.

To score slot $u$ in canonical sequence $\mathbf{y} = (y_0, \dots, y_{U-1})$, substitute slot $u$ with every competing non-blank phoneme $q \in \mathcal{V}$ to form $\mathbf{y}_{u \leftarrow q}$, evaluate each exact CTC marginal $P_{\mathrm{CTC}}(\mathbf{y}_{u \leftarrow q} \mid \mathbf{X})$, and define **segmentation-free `GOP-SF`** (and its max-competitor variant `GOP-SF-max`):

$$\begin{aligned}
&\mathrm{GOP}_{\mathrm{SF}}(u;\, \mathbf{y}, \mathbf{X}) = \ln \frac{P_{\mathrm{CTC}}(\mathbf{y} \mid \mathbf{X})}{\sum_{q \in \mathcal{V}} P_{\mathrm{CTC}}(\mathbf{y}_{u \leftarrow q} \mid \mathbf{X})} \\
&\qquad = \ln P_{\mathrm{CTC}}(\mathbf{y} \mid \mathbf{X}) - \mathrm{logsumexp}_{q \in \mathcal{V}}\!\left(\ln P_{\mathrm{CTC}}(\mathbf{y}_{u \leftarrow q} \mid \mathbf{X})\right) \le 0, \\
&\mathrm{GOP}_{\mathrm{SF\text{-}max}}(u;\, \mathbf{y}, \mathbf{X}) = \ln P_{\mathrm{CTC}}(\mathbf{y} \mid \mathbf{X}) - \max_{q \in \mathcal{V}} \ln P_{\mathrm{CTC}}(\mathbf{y}_{u \leftarrow q} \mid \mathbf{X}) \le 0
\end{aligned} \tag{5-24}$$

Under a uniform phoneme prior, exponentiating Eq. (5-24) yields the exact Bayes posterior $\exp(\mathrm{GOP}_{\mathrm{SF}}(u)) = P(y_u \mid \mathbf{y}_{-u}, \mathbf{X})$ given frames $\mathbf{X}$ and surrounding canonical context $\mathbf{y}_{-u}$; appending the deleted sequence $\mathbf{y}_{-u}$ to the denominator sum (`include_deletion=True` in code) simultaneously detects omitted phonemes.

**Degenerate-limit and falsifiable checks**:

1. **Sign.** If the canonical sequence has a valid path, its likelihood occurs in the denominator. The score is non-positive and measures support relative to reachable competitors.
2. **Competition.** The best alternative is a diagnostic hypothesis. Repeated adjacent labels require an intervening blank. Report the number of reachable substitutions. If none are reachable and deletion is disabled, a zero score is inconclusive.
3. **Counterexample.** With two frames, each assigning $(0.01,0.01,0.98)$ to blank, A and B, the canonical AB has probability $0.0098$. BB is impossible, so the first score is 0. Allowing deletion adds the probability of B, $0.98$, giving $\ln(0.0098/0.9898)\approx-4.61512$. Summing alignments reduces sensitivity to fixed boundaries but cannot restore missing paths.

**Minimal 6-frame verification (`E05-17`)**: Over 4 phonemes (1:`/k/`, 2:`/ae/`, 3:`/t/`, 4:`/e/`) plus blank 0, target `/k/ /ae/ /t/`, $T=6$ frames:

- **Case A (aligned canonical)**: forward-backward occupancy sum error is $2.22 \times 10^{-16}$; vowel `/ae/` scores $\mathrm{GOP}_{\mathrm{FA}} = 0.0$ and $\mathrm{GOP}_{\mathrm{SF}} = \mathbf{-0.01029}$.
- **Case B (substitution error: `/ae/` spoken as `/e/`)**: $\mathrm{GOP}_{\mathrm{SF}}$ plunges to **$\mathbf{-4.7633}$** and pinpoints substitute phoneme 4 (`/e/`).
- **Case C (correct phonemes, `/k/` stretched 1 frame shifting `/ae/` to `[3, 4]`)**: using stale window `[2, 4)` crashes classical $\mathrm{GOP}_{\mathrm{FA}}$ from $0.0$ to **$\mathbf{-1.5102}$** (false alarm), while segmentation-free $\mathrm{GOP}_{\mathrm{SF}}$ holds rock-steady at **$\mathbf{-0.00994}$**.

![Figure 34. Six frames of phoneme posteriors and two vowel scores under three pronunciation conditions](../figures_en/fig34_ch06_capt_gop_scoring.png)

**Read Figure 34 by asking why the score fell.** Did the speaker change the vowel, or did the scoring window miss it? The six-frame example changes phoneme identity and duration separately.

1. **Locate the vowel.** In case C on the left, the fixed window takes frames 2 and 3. The vowel occupies frames 3 and 4. Only frame 3 belongs to both windows.
2. **Change the phoneme.** From A to B, the fixed-window score falls from 0 to −3.3321 and the segmentation-free score falls from −0.01029 to −4.7633. Both detect this substitution.
3. **Change the duration.** From A to C, the fixed-window score falls to −1.5102 while the segmentation-free score is −0.00994. Only the fixed window gives a false alarm at the illustrative threshold of −1. Recalibrate against human labels for new speakers or recording conditions.

#### 2. Zero-Shot Diagnostic LLMs (`TextPA`) and Automatic Singing Quality Assessment (`VocalCritic` / `VocalVerse`)

Scalar GOP scores tell students a phoneme lost points, not whether tongue height or breath support caused the error. Recent CAPT and automatic singing quality assessment (SQA) systems therefore target **interpretable multi-dimensional feedback**:

- **Zero-shot diagnostic pronunciation `TextPA`** (Chen et al., `arXiv:2509.14187`): translates acoustic and phonetic statistics into structured textual evidence for an LLM, outputting accuracy/fluency scores plus natural-language corrective coaching with zero fine-tuning.
- **Multidimensional singing assessment**. A survey spanning three decades (`arXiv:2601.12153`) identifies artistic expressivity as a continuing challenge for automatic assessment. **`VocalCritic`** (`arXiv:2512.02523`) fine-tunes an audio language model to critique melody, content and auditory quality. In reference-free assessment (`arXiv:2512.06999`), **`Sing-MD`** supplies expert annotations across several dimensions, **`VocalVerse`** uses a lightweight acoustic encoder to reduce memory demands for whole songs, and **Human-in-the-loop Tiered Perceptual Ranking (H-TPR)** involves human listeners in assessing the model’s quality rankings.
- **Perceptual gap warning**: Frontier multimodal LLMs score near-perfectly on symbolic MIDI/scores yet still degrade noticeably when judging fine pitch intervals and vocal technique directly from raw singing waveforms. Educational products should couple LLM judges with DSP pitch trackers or `GOP-SF` acoustic evidence rather than relying on black-box scoring alone.

<a name="sec-5-4-5"></a>

### 5.4.5 Failure Boundary

> **Failure Boundary**: Attribute factorization without adversarial or mutual-information penalties still leaks speaker timbre during cross-gender or extreme-emotion transfer. Multi-speaker podcast synthesis drifts in speaker identity beyond $10\text{–}15$ minutes without long-context anchors. Meanwhile, segmentation-free `GOP-SF` can reduce sensitivity to boundary shifts at a cost linear in vocabulary size $|\mathcal{V}|$ per slot, requiring Top-$K$ competitor pruning or lattice reuse on long utterances to meet interactive latency budgets.

<a id="omni-mini-4"></a>

> **🔧 Omni-Mini Zero-GPU Station 4 / 9 (Day 6 · Single-Stream Speaking: 1D OT-CFM & Sway ODE Grid)**
> Building on [Station 3](04_asr-translation-speaker.md#omni-mini-3), explore straight-line flow fields in [Browser Lab 03](../assets/readme/lab/lab03_flow_matching_ode.html?lang=en), then implement non-uniform Sway ODE step grids and autoregressive loop guards (`ch06`).
>
> - **Verify reference oracle**: `python3 -m codes.chapters.ch06.chapter06_experiments --exercise E05-07`
> - **Zero-leakage student workspace**: Complete `todo_e06_01_entropy_loop_guard` and `todo_e06_07_sway_grid` in `codes/chapters/ch06/student/stubs.py`, then validate with `--mode student --check-student`.
> - **Next stop**: With single-stream listening and speaking in hand, advance to [Chapter 6 · Station 5](06_multistream-omni-architectures.md#omni-mini-5) to fuse text and multi-codebook audio.

---

<a name="sec-5-5"></a>

## 5.5 TTS Failure Modes, Reward Signal Interfaces (Zero RL Derivation), and 18 Exercises (E05-01 to E05-18)

<a name="sec-5-5-1"></a>

### 5.5.1 Production TTS Failure Modes and Reward Signal Interfaces (Zero RL Formula Derivation)

Supervised training (next-token cross-entropy or flow-matching MSE) teaches local distribution averages, not utterance-level intelligibility, tongue-twister stability, or human naturalness. Flagship systems—including CosyVoice 3 (`2505.17589`), IndexTTS 2.5 (`2601.03888`), Seed-TTS (`2406.02430`), and OpenAudio S1—therefore follow pretraining with RL or differentiable reward alignment (such as DiffRO `arXiv:2507.05911`, GRPO, and GSPO).

To keep chapter responsibilities cleanly separated, this chapter **omits RL objectives, policy gradients, and differentiable relaxation derivations** (all algorithms and code live in Chapter 13 §13.2 and Appendix C §23.1). Instead, we specify the **four verifiable reward interfaces TTS exposes upstream** and the **single-metric reward-hacking trap** engineers must guard against:

| TTS Production Failure | Audible Symptom | Scalar Interface Exposed to Chapters 12–13 RL | Reward-Hacking Counterexample Under Single-Metric Over-Optimization |
|---|---|---|---|
| **Word skipping / swallowing** | Missing content words or digits | Intelligibility $r_{\mathrm{intel}} = \mathrm{clip}(1 - \mathrm{WER}, 0, 1)$ | Chasing minimal WER yields slow robotic spelling-bee delivery stripped of natural coarticulation and emotion |
| **Timbre drift / clone failure** | Voice morphs mid-sentence | Speaker similarity $r_{\mathrm{sim}} = \mathrm{clip}(\mathrm{SIM\text{-}o}, 0, 1)$ | Chasing maximal `SIM-o` copies reference background noise and monotone prosody at the expense of expressivity |
| **Duration runaway** | Rushed or drawling pace; dubbing desync | Duration adherence $r_{\mathrm{dur}} = \exp(-2\lvert\ln(D_{\mathrm{gen}}/D_{\mathrm{ref}})\rvert)$ | Rigid duration locks delete necessary breath pauses, making long sentences sound breathless |
| **Repetition loops / tail hum** | Stuttering or endless trailing drone | Stability $r_{\mathrm{stab}} = \exp(-0.75\, N_{\mathrm{loop}})$ | Heavy repetition penalties censor valid reduplications, tongue twisters, and laughter (e.g., `"ha-ha-ha"`) |

Aggregating the four normalized rewards via convex weights $\mathbf{w} = (w_1, w_2, w_3, w_4)$ ($\sum w_j = 1$) into $R_{\mathrm{TTS}} = \sum_{j=1}^{4} w_j r_j$, experiment `E05-18` reproduces a textbook reward-hacking failure:

- **Balanced healthy candidate** (`WER=1.5%`, `SIM-o=0.78`, duration ratio `1.03`, zero loops): scores $\mathbf{0.9186}$ under balanced weights $(0.45, 0.30, 0.15, 0.10)$.
- **Robotic-spelling hacker candidate**: stretches duration $1.65\times$ and collapses timbre to `SIM-o=0.35` to shave `WER=0.5%`. Balanced weights correctly penalize it to $0.7078$. Under WER-heavy weights $(0.90, 0.04, 0.03, 0.03)$, the healthy sample still edges ahead at $0.9760$, yet the degraded sample receives a deceptive **$\mathbf{0.9505}$**—opening a **$\mathbf{0.6005}$ hacking gap** above its worst component ($0.35$)—and pure WER-only weights $(1, 0, 0, 0)$ trigger an outright rank reversal ($0.9950$ over $0.9850$).

Reward interfaces handed to Chapter 13 §13.2 policy optimizers must therefore report **minimum-component guards and anti-hacking constraints** alongside scalar totals so reducing `test-hard` CER never sacrifices natural voice quality.

<a name="sec-5-5-2"></a>

### 5.5.2 Master Table of Falsifiable One-Sentence Failure Boundaries

Before running the 18 zero-GPU exercises, review this quick-reference audit of all five core mechanisms in Chapter 5:

| Mechanism Module | Operating Premise | Falsifiable One-Sentence Failure Boundary | Engineering Remedy / Alternative |
|---|---|---|---|
| **High-Rate In-Context AR TTS** | Long offline synthesis with clean prompt & exact transcript | At $75\ \mathrm{Hz}$ with a $5\ \mathrm{s}$ prompt, prefix overhead exceeds $54\%$, and reference noise or transcript typos copy directly into output | Drop to $12.5\ \mathrm{Hz}$ codecs (Qwen3-TTS) or switch to global speaker prefixes (Spark-TTS / MiniMax) |
| **OT-CFM + Sway Sampling** | Parallel Mel/latent synthesis with sharp early ($\tau \approx 0$) curvature | When target curvature concentrates near $\tau \to 1$ or $s < -1$, negative Sway amplifies late truncation error or reverses time | Use 2nd-order Midpoint + valid $s \in [-1, 0]$, or apply few-step flow distillation (Chapter 14) |
| **Classifier-Free Guidance (CFG)** | Ambiguous conditioning with 2-pass budget or distilled CFG | Above $w_{\mathrm{cfg}} > 3.5$ ($\alpha_{\mathrm{cfg}} > 2.5$), formant extrapolation overshoots bounds, triggering clipping and metallic glare | Lock $w_{\mathrm{cfg}} \in [2.0, 3.0]$, use multi-condition CFG (MegaTTS 3), or CFG-free distillation |
| **Pre-TTS Hygiene & `g2pW`** | Open-domain live LLM-to-TTS voice assistants | Raw Markdown/URLs induce literal spelling and entropy spikes; unmasked G2P predicts phonetically illegal syllables in rare contexts | Enforce `forbidden_tokens` masking + NSW normalization + candidate-masked `g2pW` and inline phoneme inpainting |
| **Forced-Alignment GOP vs. `GOP-SF`** | Automated pronunciation training and vocal scoring | Even a $1\text{–}2$ frame alignment shift crashes classical $\mathrm{GOP}_{\mathrm{FA}}$ into false alarms; unpruned `GOP-SF` scales linearly with $\lvert\mathcal{V}\rvert$ | Deploy segmentation-free `GOP-SF` with Top-$K$ competitor pruning, paired with diagnostic prompts (`TextPA` / `VocalCritic`) |

<a name="sec-5-5-3"></a>

### 5.5.3 18 Zero-GPU Exercises (E05-01 to E05-18)

All 18 exercises provide deterministic, pure-NumPy, zero-GPU verification via [`chapter06_experiments.py`](../codes/chapters/ch06/chapter06_experiments.py), backed by kernels [`tts_align_prosody.py`](../codes/chapters/ch06/core/tts_align_prosody.py) and [`tts_flow_g2p.py`](../codes/chapters/ch06/core/tts_flow_g2p.py) and audio suite [`generate_ch06_audio.py`](../codes/chapters/ch06/examples/generate_ch06_audio.py). Run the following from the repository root to reproduce all 18 results and verify all 6 WAVs in under $0.3\ \mathrm{s}$:

```bash
.venv/bin/python -m codes.chapters.ch06.chapter06_experiments --lang en
.venv/bin/python -m codes.chapters.ch06.examples.generate_ch06_audio --check --lang en
```

The table below organizes all $18$ exercises into a **4-tier progressive roadmap**; beginners should start with Tier 1 warm-ups and advance layer by layer:

| Learning Tier | Exercise IDs | Core Skills & Tags | Sections |
|---|---|---|---|
| **Tier 1: Warm-Up Intuition & Budgets** | [E05-03](#e05-03), [E05-04](#e05-04), [E05-11](#e05-11), [E05-13](#e05-13) | `[Warm-Up]` cloning step budgets, TTFA waterfall, `forbidden_tokens` renorm & inline overrides | §5.1, §5.3 |
| **Tier 2: Core Math Hand Calculations** | [E05-01](#e05-01), [E05-05](#e05-05), [E05-09](#e05-09), [E05-12](#e05-12) | `[Core Calculation]` AR entropy & RAS, masked OT-CFM, MaskGCT cosine unmask & `g2pW` | §§5.1–5.3 |
| **Tier 3: Flow, Hygiene & Zero-GPU Labs** | [E05-02](#e05-02), [E05-06](#e05-06), [E05-07](#e05-07), [E05-08](#e05-08), [E05-10](#e05-10) | `[Zero-GPU Lab]` cursor probes, Euler vs. Midpoint, Sway, CFG overshoot & text hygiene | §§5.1–5.3 |
| **Tier 4: ★ Dialogue, Editing & CAPT** | [E05-14](#e05-14)–[E05-18](#e05-18) | `[Advanced Synthesis]` factorization, podcast FTO & $f_0$, VoiceCraft, `GOP-SF` & reward hacking | §§5.4–5.5 |

<a id="e05-01"></a>

#### E05-01: `[Core Calculation]` AR TTS Stepwise Entropy Spikes, Loop Collapse, and Repetition-Aware Sampling

**Problem**: On a 12-step AR TTS sequence `tokens = [1, 2, 3, 4, 9, 5, 6, 5, 6, 5, 6, 5]` over vocabulary $V = 16$, each step places peak probability $p_{\max}$ on one token and splits $(1-p_{\max})/15$ **uniformly** across the other $15$ tokens: steps $0\text{–}3$ are healthy ($p_{\max}=0.72$), step $4$ suffers alignment slip ($p_{\max}=0.14$), and steps $5\text{–}11$ lock into a 2-cycle `(5, 6)` ($p_{\max}=0.96$).

- (1) Compute $\ln 16$, representative entropies at steps $0, 4, 8$, and flagged alert steps via Eq. (5-4);
- (2) Given 8-token logits `[1.2, 4.5, 2.8, 0.5, 0.1, -0.4, 2.2, 0.0]` ($T_{\mathrm{temp}}=1.0$) and history tail `[3, 1, 1]`, apply Eq. (5-6) with hard cap $M_{\max}=2$ and penalty $\lambda_{\mathrm{rep}}=1.5$, computing token `1`'s probability before and after masking.

<details>
<summary>💡 Hint</summary>

- **Intuition**: For one peak $p$ plus 15 equal tail entries $q=(1-p)/15$, Shannon entropy collapses to $H = -p\ln p - (1-p)\ln\frac{1-p}{15}$, solvable in seconds on any calculator.
- **Common Pitfall**: Eq. (5-4) uses **natural logarithm $\ln$ (`nats`)**, not $\log_2$ (`bits`). In part (2), token `1` already appeared twice consecutively at the tail, hitting $M_{\max}=2$ and setting $\tilde{z}_1 = -\infty$.

</details>

<details>
<summary>🔑 Key Step</summary>

- **Step 1 (Three-regime Shannon entropies)**: Maximum entropy is $\ln 16 = \mathbf{2.7726\ \mathrm{nats}}$. Substituting into $H(p) = -p\ln p - (1-p)\ln\frac{1-p}{15}$:
  - Healthy step $0$ ($p=0.72, q=0.01867$): $-0.72\ln 0.72 - 0.28\ln 0.01867 = \mathbf{1.3512\ \mathrm{nats}}$;
  - Spike step $4$ ($p=0.14, q=0.05733$): $-0.14\ln 0.14 - 0.86\ln 0.05733 = \mathbf{2.7339\ \mathrm{nats}}$ (`98.6%` of $\ln V$, triggering spike alert `[4]`);
  - Loop step $8$ ($p=0.96, q=0.00267$): $-0.96\ln 0.96 - 0.04\ln 0.00267 = \mathbf{0.2763\ \mathrm{nats}}$, plus repeated bigram `(5, 6)` flagging loop steps **`[8, 9, 10, 11]`**.

</details>

<details>
<summary>✅ Final Answer</summary>

- **Step 2 (Repetition-aware masking)**: Raw partition sum is $\sum e^{z_k} = 3.320 + 90.017 + 16.445 + 1.649 + 1.105 + 0.670 + 9.025 + 1.000 = 123.231$, so $P_{\mathrm{before}}(1) = 90.017 / 123.231 = \mathbf{0.7305}$. Because tail `[3, 1, 1]` hits $M_{\max}=2$, Eq. (5-6) forces $\tilde{z}_1 = -\infty$ and $P_{\mathrm{after}}(1) = \mathbf{0.0}$. (Note: CLI JSON `worked_example` matches this $V=16$ problem, while top-level fields also verify a $V=32$ extension with peaks $0.55$, $1/32$, and $0.97$; check vocabulary size and `nats`/`bits` units when comparing.)

</details>

<a id="e05-02"></a>

#### E05-02: `[Zero-GPU Lab]` Cross-Attention Monotonicity, Word-Skip, and Stutter Probes

**Problem**: On $T_a = 12$ audio frames by $L_{\mathrm{txt}} = 6$ text tokens, build row-normalized Gaussian attention matrices $\exp(-\frac{1}{2}((i-c_t)/\sigma)^2)$ and run `chapter06_experiments` across three cases:

- Clean reading: centers linearly increasing $0 \to 5$, $\sigma=0.45$;
- Word skip: centers `[0, 0.4, 0.8, 1.0, 1.2, 4.0, 4.3, 4.5, 4.7, 4.9, 5.0, 5.0]`, $\sigma=0.30$;
- Stutter stall: centers `[0, 0.8, 1.8, 2, 2, 2, 2, 2, 2, 3.2, 4.2, 5.0]`, $\sigma=0.30$.

Using Eq. (5-5), compute diagonal focus, skipped text indices, jump steps, and stall steps.

<details>
<summary>💡 Hint</summary>

- **Intuition**: Scan the skip centers—step 4 sits at `1.2` and step 5 leaps to `4.0` ($\Delta\mu_5 \approx +2.8$), leaving text columns `2` and `3` with near-zero peak coverage.
- **Common Pitfall**: Stall detection requires multiple consecutive steps with $|\Delta\mu_t| \le \Delta_{\mathrm{stall}}$, so although centering locks at `2.0` from step 3 onward, sustained stall alerts report `[5, 6, 7, 8]`.

</details>

<details>
<summary>🔑 Key Step</summary>

- **Step 1 (Clean reading baseline)**: The cursor advances steadily by $\Delta\mu_t \approx 5/11 \approx 0.45$ per step, achieving **`0.9026`** diagonal focus with empty skipped list `[]`.

</details>

<details>
<summary>✅ Final Answer</summary>

- **Step 2 (Word-skip failure)**: Column peak coverage pinpoints omitted indices **`[2, 3]`**, while cursor velocity catches the forward leap at step **`[5]`** ($\Delta\mu_5 \approx +2.8$).
- **Step 3 (Stutter stall failure)**: Locking near token `2` across steps `3–8` triggers stall steps **`[5, 6, 7, 8]`** and drops diagonal focus to **`0.7250`**.

</details>

<a id="e05-03"></a>

#### E05-03: `[Warm-Up]` In-Context Continuation Versus Global Speaker Prefix Arithmetic

**Problem**: Given prompt text length $L_{\mathrm{txt},p}=15$, target text length $L_{\mathrm{txt},y}=20$, prompt audio $D_p=5.0\ \mathrm{s}$, and target audio $D_y=4.0\ \mathrm{s}$, use Eqs. (5-1)–(5-3) by hand to compute: (1) concatenated total steps at $75\ \mathrm{Hz}$, $25\ \mathrm{Hz}$, and $12.5\ \mathrm{Hz}$, the $75\ \mathrm{Hz}$ prompt fraction, and $75 \to 12.5\ \mathrm{Hz}$ compression factor; (2) step count and quadratic-attention savings when replacing continuation with a $K_{\mathrm{spk}}=32$ global prefix at $12.5\ \mathrm{Hz}$.

<details>
<summary>💡 Hint</summary>

- **Intuition**: Convert seconds to frames via $T = \mathrm{round}(D \cdot f_r)$, then plug into $S_{\mathrm{concat}} = L_{\mathrm{txt},p} + L_{\mathrm{txt},y} + T_p + T_y$ and $S_{\mathrm{global}} = K_{\mathrm{spk}} + L_{\mathrm{txt},y} + T_y$.
- **Common Pitfall**: Under Python round-half-to-even, `round(5.0 * 12.5) = round(62.5) = 62`, and global-prefix mode drops prompt text $L_{\mathrm{txt},p}$ completely.

</details>

<details>
<summary>🔑 Key Step</summary>

- **Step 1 (Concatenated steps across frame rates)**:
  - $75\ \mathrm{Hz}$: $T_p=375, T_y=300 \Rightarrow S_{\mathrm{concat}} = 15+20+375+300 = \mathbf{710}$ steps, prompt share $(15+375)/710 = \mathbf{54.93\%}$;
  - $25\ \mathrm{Hz}$: $T_p=125, T_y=100 \Rightarrow S_{\mathrm{concat}} = 15+20+125+100 = \mathbf{260}$ steps;
  - $12.5\ \mathrm{Hz}$: $T_p=62, T_y=50 \Rightarrow S_{\mathrm{concat}} = 15+20+62+50 = \mathbf{147}$ steps—a $710/147 = \mathbf{4.83\times}$ compression over $75\ \mathrm{Hz}$.

</details>

<details>
<summary>✅ Final Answer</summary>

- **Step 2 (Global speaker prefix savings)**: Replacing acoustic and text prompts with $32$ global tokens cuts length to $S_{\mathrm{global}} = 32 + 20 + 50 = \mathbf{102}$ steps, saving $\eta_{\mathrm{quad}} = 1 - (102/147)^2 = \mathbf{51.85\%}$ of quadratic attention.

</details>

<a id="e05-04"></a>

#### E05-04: `[Warm-Up]` Streaming TTS Time-to-First-Audio (TTFA) Waterfall

**Problem**: Apply Eq. (5-7) ($\mathrm{TTFA} = N_{\mathrm{txt}}^{\mathrm{wait}}/R_{\mathrm{txt}} + (N_{\mathrm{chunk}}+N_{\mathrm{la}})t_{\mathrm{LM}} + t_{\mathrm{dec}} + t_{\mathrm{ola}}$) by hand to compare four architectures and compute the fastest-vs.-offline speedup:

> **Parameter note**: This is a parameterized drill; the per-stage inputs below are teaching parameters for exercising the additive structure, not official measured decompositions. Qwen3-TTS's official figures are 0.6B $93 + 4 = 97\ \mathrm{ms}$ and 1.7B $97 + 4 = 101\ \mathrm{ms}$ (`2601.15621` Tab. 2); see Ch. 14 for the generic deployment budget and online TTFA definitions.

- **Qwen3-TTS-12Hz**: wait $1$ token ($40\ \mathrm{tps}$), $1\times 48\ \mathrm{ms}$ LM, $24\ \mathrm{ms}$ decode, $0\ \mathrm{ms}$ OLA;
- **FireRedTTS-2**: wait $2$ tokens ($40\ \mathrm{tps}$), $2\times 30\ \mathrm{ms}$ LM, $22\ \mathrm{ms}$ decode, $8\ \mathrm{ms}$ OLA;
- **CosyVoice 2/3**: wait $2$ tokens ($40\ \mathrm{tps}$), $(5+3)\times 7.5\ \mathrm{ms}$ LM, $30\ \mathrm{ms}$ decode, $10\ \mathrm{ms}$ OLA;
- **Offline NAR**: wait all $24$ tokens ($30\ \mathrm{tps}$) plus $260\ \mathrm{ms}$ ODE solve.

<details>
<summary>💡 Hint</summary>

- **Intuition**: Convert text waits into milliseconds first: $1/40\ \mathrm{s} = 25\ \mathrm{ms}$, $2/40\ \mathrm{s} = 50\ \mathrm{ms}$, and $24/30\ \mathrm{s} = 800\ \mathrm{ms}$.
- **Common Pitfall**: Include CosyVoice's $N_{\mathrm{la}}=3$ lookahead frames inside first-packet LM wait ($5+3=8$ frames total), not just the $5$-frame chunk.

</details>

<details>
<summary>🔑 Key Step</summary>

- **Step 1 (Three streaming pipelines)**:
  - Qwen3-TTS-12Hz: $25 + 1\times 48 + 24 + 0 = \mathbf{97.0\ \mathrm{ms}}$ (teaching parameters; official 0.6B is $93 + 4 = 97\ \mathrm{ms}$);
  - FireRedTTS-2: $50 + 2\times 30 + 22 + 8 = \mathbf{140.0\ \mathrm{ms}}$;
  - CosyVoice 2/3: $50 + (5+3)\times 7.5 + 30 + 10 = \mathbf{150.0\ \mathrm{ms}}$.

</details>

<details>
<summary>✅ Final Answer</summary>

- **Step 2 (Offline NAR comparison)**: $24/30 \times 1000 + 260 = 800 + 260 = \mathbf{1{,}060.0\ \mathrm{ms}}$, making Qwen3-TTS-12Hz **$10.93\times$** faster to first audio.

</details>

<a id="e05-05"></a>

#### E05-05: `[Core Calculation]` Masked OT-CFM Straight Path and Speech-Infilling Gradient Check

**Problem**: On a 4-frame, 2D feature grid with infilling mask $\mathbf{m}_{\mathrm{bin}}=[0, 0, 1, 1]$ (frames 0–1 prompt, frames 2–3 target) and $\sigma_{\min} = 10^{-4}$, active frames are: frame 2 has $\mathbf{x}_0=[0.2, -0.6]^\top$, $\mathbf{x}_1=[1.4, 0.8]^\top$, $\mathbf{v}_\theta=[1.0, 1.2]^\top$; frame 3 has $\mathbf{x}_0=[-0.3, 0.4]^\top$, $\mathbf{x}_1=[-0.8, 1.1]^\top$, $\mathbf{v}_\theta=[-0.6, 0.8]^\top$. Using Eqs. (5-9) and (5-10):

- (1) Compute frame 2 interpolant $\psi_{0.5}$ and exact target velocity $\mathbf{u}_2$;
- (2) Compute masked MSE across all 4 active scalars and loss change when setting prompt-frame predictions to $-100.0$;
- (3) Compute the analytic gradient at active entry $(2, 0)$ and check finite-difference agreement.

<details>
<summary>💡 Hint</summary>

- **Intuition**: Evaluate $\mathbf{u} = \mathbf{x}_1 - 0.9999\,\mathbf{x}_0$ on frames 2 and 3, sum $\|\mathbf{v}_\theta - \mathbf{u}\|_2^2$, and divide by active scalar count $\|\mathbf{m}_{\mathrm{bin}}\|_1 D = 2\times 2 = 4$.
- **Common Pitfall**: Divide Eq. (5-10) by **active scalars** ($4$), not total scalars ($8$), and keep the $2/4 = 0.5$ factor when differentiating squared error.

</details>

<details>
<summary>🔑 Key Step</summary>

- **Step 1 (Frame 2 interpolant and velocity)**: At $\tau=0.5$, $1-(1-10^{-4})\cdot 0.5 = 0.50005$, giving $\psi_{0.5} = 0.50005[0.2,-0.6]^\top + 0.5[1.4,0.8]^\top = \mathbf{[0.80001,\, 0.09997]^\top}$ and $\mathbf{u}_2 = [1.4, 0.8]^\top - 0.9999[0.2, -0.6]^\top = \mathbf{[1.20002,\, 1.39994]^\top}$.

</details>

<details>
<summary>✅ Final Answer</summary>

- **Step 2 (Masked MSE and prompt invariance)**: Frame 3 velocity is $\mathbf{u}_3 = [-0.50003,\, 0.70004]^\top$. Sum of squared errors is $(-0.20002)^2+(-0.19994)^2+(-0.09997)^2+(0.09996)^2 = 0.099970$; dividing by $4$ gives **`0.024993`**. Because $m_0=m_1=0$, setting prompt predictions to $-100.0$ shifts loss by exact **`0.0`**.
- **Step 3 (Gradient verification)**: $\partial\mathcal{L}/\partial v_{2,0} = \frac{2}{4}(1.0 - 1.20002) = -0.10001$, matching $\epsilon=10^{-6}$ central finite differences to $3.24\times 10^{-12}$.

</details>

<a id="e05-06"></a>

#### E05-06: `[Zero-GPU Lab]` Euler Versus Midpoint Order and Iso-NFE Audit on Curved 2D Formant Flow

**Problem**: On the 4-vowel GMM marginal OT-CFM field of Eqs. (5-11)–(5-12)—vowel centers `[1.2,-0.8], [-1.1,1.2], [-0.9,-1.0], [0.8,0.9]`, $\sigma_1=0.45$, 6 initial states—run `chapter06_experiments` with Euler and RK2 Midpoint over $N \in \{8, 16, 32\}$ against a $1{,}024$-step reference: (1) read RMSEs and compute empirical orders $\log_2(\mathrm{RMSE}_{16}/\mathrm{RMSE}_{32})$; (2) compare accuracy at matched 2-pass CFG budget $\mathrm{NFE} = 32$ ($N=8$ Midpoint vs. $N=16$ Euler).

<details>
<summary>💡 Hint</summary>

- **Intuition**: Doubling steps shrinks a $p$-th order solver's error by $2^p$, so $\log_2(\mathrm{RMSE}_{16}/\mathrm{RMSE}_{32})$ directly reads out $p$ (~1 for Euler, ~2 for Midpoint).
- **Common Pitfall**: Under two-pass CFG, Midpoint evaluates 2 stages $\times$ 2 passes = **4 NFEs/step**, so $N=8$ Midpoint (`32` NFEs) equals $N=16$ Euler (`32` NFEs).

</details>

<details>
<summary>🔑 Key Step</summary>

- **Step 1 (First-order Euler)**: RMSEs drop as `0.135961` ($N=8$), `0.070153` ($N=16$), and `0.035787` ($N=32$), yielding empirical order $\log_2(0.070153/0.035787) = \mathbf{0.971}$ (matching $\mathcal{O}(\Delta\tau)$).

</details>

<details>
<summary>✅ Final Answer</summary>

- **Step 2 (Second-order Midpoint)**: RMSEs fall to `0.005540`, `0.001456`, and `0.000373`, confirming empirical order $\log_2(0.001456/0.000373) = \mathbf{1.965}$ (matching $\mathcal{O}(\Delta\tau^2)$).
- **Step 3 (Iso-NFE comparison)**: At equal $\mathrm{NFE}=32$, $N=8$ Midpoint beats $N=16$ Euler by **$12.66\times$** (`0.005540` vs. `0.070153`).

</details>

<a id="e05-07"></a>

#### E05-07: `[Zero-GPU Lab]` F5-TTS Sway Sampling ($s = -1.0$) Grid Density and Low-NFE Gain

**Problem**: Compare an $N = 8$ uniform grid against Eq. (5-13) Sway Sampling at $s = -1.0$ ($1-\cos(\frac{\pi}{2}u)$):

- (1) Calculate by hand the tightened first step $\tau_1$ ($u=1/8$) and the fraction of the $7$ interior nodes ($u=1/8\dots 7/8$) falling inside the early window $\tau \in (0, 0.30)$;
- (2) `[Zero-GPU Lab]` On `chapter06_experiments`'s wide 4-mode formant field (centers around `[±3, ±2.6]`, seed `202606`, $32$ initial points), verify 8-step Euler mean endpoint error and zero-NFE reduction.

<details>
<summary>💡 Hint</summary>

- **Intuition**: Solve $1-\cos(\frac{\pi}{2}u) < 0.30 \iff \cos(\frac{\pi}{2}u) > 0.70 \iff u < 0.5064$, immediately confirming that $u=1/8, 2/8, 3/8, 4/8$ (4 interior points) land inside the early window.
- **Common Pitfall**: An $N=8$ grid has $9$ total points ($0$ and $1$ included) but only **$7$ interior nodes**, so the denominator is $7$, not $8$ or $9$.

</details>

<details>
<summary>🔑 Key Step</summary>

- **Step 1 (Early packing by hand)**: Uniform starts at $\tau_1 = 1/8 = \mathbf{0.125}$ with only $2/7 = \mathbf{28.57\%}$ of interior points below $0.30$. Sway ($s=-1.0$) tightens step 1 to $1-\cos(\pi/16) = \mathbf{0.01921}$, and $u=4/8$ yields $\tau_4 = 1-\cos(\pi/4) = 0.2929 < 0.30$, doubling early interior density to $4/7 = \mathbf{57.14\%}$.

</details>

<details>
<summary>✅ Final Answer</summary>

- **Step 2 (Zero-NFE error reduction)**: On the wide 4-mode flow, 8-step Euler mean endpoint error drops from `0.36503` (uniform) to `0.33934` (Sway), cutting error by **`7.04%`** at zero extra compute.

</details>

<a id="e05-08"></a>

#### E05-08: `[Zero-GPU Lab]` CFG Guidance Sweep and MegaTTS 3 Multi-Condition CFG

**Problem**: Complete one zero-GPU sweep and one hand calculation:

- (1) `[Zero-GPU Lab]` On `chapter06_experiments`'s 2D formant flow with $40\%$ conditioning blur (target `[1.2, -0.8]`, start `[-0.25, 0.20]`, clip radius $1.65$), sweep $w_{\mathrm{cfg}} \in \{0, 1, 2, 3, 5, 8\}$ via Eq. (5-15) and record target distance, radial overshoot, energy gain, and clipping fraction;
- (2) By hand: given $\mathbf{v}(\varnothing,\varnothing) = [0.2, -0.1]^\top$, $\mathbf{v}(\mathbf{c}_{\mathrm{txt}},\varnothing) = [1.0, -0.4]^\top$, and $\mathbf{v}(\mathbf{c}_{\mathrm{txt}},\mathbf{c}_{\mathrm{spk}}) = [1.3, -0.9]^\top$, evaluate Eq. (5-16) at $w_{\mathrm{txt}} = 2.0, w_{\mathrm{spk}} = 3.0$.

<details>
<summary>💡 Hint</summary>

- **Intuition**: Split Eq. (5-16) into three pieces: unconditional base $\mathbf{v}(\varnothing,\varnothing)$ + $w_{\mathrm{txt}}$ times text delta + $w_{\mathrm{spk}}$ times speaker delta.
- **Common Pitfall**: Subtract the **text-only** velocity $[1.0, -0.4]^\top$ when computing the speaker delta—not the unconditional velocity $[0.2, -0.1]^\top$.

</details>

<details>
<summary>🔑 Key Step</summary>

- **Step 1 (U-shaped error & clipping)**: Distance drops from `2.6406` ($w=0$) and `0.1933` ($w=1$) to the sweet spot **`0.0179`** ($w=2$), ticks up mildly at $w=3$ (distance `0.1434`, overshoot `0.1427`), and rebounds sharply at $w=8$ (distance **`0.4990`**, overshoot `0.4980`, energy **`+2.58 dB`**, clipping **`47.06%`**).
- **Step 2 (Multi-condition CFG by hand)**: Text delta $[0.8, -0.3]^\top$ and speaker delta $[0.3, -0.5]^\top$ yield:

  $$\tilde{\mathbf{v}} = [0.2, -0.1]^\top + 2.0[0.8, -0.3]^\top + 3.0[0.3, -0.5]^\top = \mathbf{[2.7,\, -2.2]^\top}$$

</details>

<details>
<summary>✅ Final Answer</summary>

- **Engineering Takeaway**: Production TTS should keep $w_{\mathrm{cfg}} \in [1.5, 3.0]$ to prevent metallic clipping, adopting multi-condition CFG when text clarity and timbre need independent knobs.

</details>

<a id="e05-09"></a>

#### E05-09: `[Core Calculation]` MaskGCT Cosine Iterative Unmasking Schedule

**Problem**: For a length-$L=100$ parallel masked speech sequence decoded in $R = 8$ rounds (bridging to Chapter 17), compute rounded remaining masked counts $M_r = \mathrm{round}(L\cos(\frac{\pi r}{2R}))$ vs. linear $M_r = \mathrm{round}(L(1-r/R))$ ($r=0\dots 8$), tokens unmasked per round, and the cosine first-2 vs. last-2 unmasking asymmetry.

<details>
<summary>💡 Hint</summary>

- **Intuition**: $\cos\theta$ has a nearly horizontal tangent near $\theta=0$ (slow start) and steep slope $-1$ near $\theta=\pi/2$ (rapid finish).
- **Common Pitfall**: Tokens unmasked in round $r$ equal the difference $M_{r-1} - M_r$, and all 8 round counts must sum strictly to $L = 100$.

</details>

<details>
<summary>🔑 Key Step</summary>

- **Step 1 (Cosine schedule)**: Rounding $100\cos(\pi r / 16)$ yields remaining masks **`[100, 98, 92, 83, 71, 56, 38, 20, 0]`**, unmasking **`[2, 6, 9, 12, 15, 18, 18, 20]`** tokens per round.

</details>

<details>
<summary>✅ Final Answer</summary>

- **Step 2 (Linear comparison & asymmetry)**: Linear scheduling releases nearly flat batches `[12, 13, 13, 12, 12, 13, 13, 12]`, whereas cosine commits just $2+6=\mathbf{8}$ safest skeleton tokens in rounds 1–2 and fills $18+20=\mathbf{38}$ acoustic details in rounds 7–8 (nearly $5\times$ acceleration).

</details>

<a id="e05-10"></a>

#### E05-10: `[Zero-GPU Lab]` End-to-End Pre-TTS Text Hygiene Sanitizer Audit

**Problem**: Pass the following 6-line LLM Markdown response (followed by a 3-line Python code block ```` ```python\nprint('hello')\n``` ````, isomorphic in symbol and entity counts to the Chinese test input in `chapter06_experiments`) through `sanitize_pre_tts_text`:

```markdown
## Pricing Summary
- As of 2026-12-07, **Qwen3-TTS** v2.5 cuts prices by `15.5%` to $1,250.50 (about ¥98.5 per 1k chars).
| Metric | Value |
|---|---|
| First-packet latency | 97 ms |
Details at https://example.com/docs/tts.
```

Count raw versus residual non-speakable visual symbols (`#`, `*`, `` ` ``, `|`), elimination ratio, category hit counts, and clean spoken opening text.

<details>
<summary>💡 Hint</summary>

- **Intuition**: Strip fenced code blocks and bare URLs first, then delete Markdown table separators and `#`/`*`/`` ` `` markers, and finally verbalize dates, versions, percentages, and currencies.
- **Common Pitfall**: Always strip code fences and URLs **before** punctuation/number rules—otherwise slashes and parentheses inside URLs or code leak as garbled spoken fragments.

</details>

<details>
<summary>🔑 Key Step</summary>

- **Step 1 (Zero residual glyphs)**: Raw input contains `#` (2), `*` (4), `` ` `` (2+6=8), and `|` (9), totaling **`23` non-speakable visual symbols**. After sanitization, residual visual symbols drop to **`0`** (**`100%` / `1.0`** elimination).

</details>

<details>
<summary>✅ Final Answer</summary>

- **Step 2 (Category counts)**: Detects **`1` code block**, **`1` URL**, **`1` date** (`2026-12-07`), **`2` currencies** (`$1,250.50`, `¥98.5`), **`1` percentage** (`15.5%`), **`1` version** (`v2.5`), and **`3` Markdown structural lines**.
- **Step 3 (Spoken preview)**: `"Pricing summary. As of December seventh, twenty twenty-six, Qwen3-TTS version two point five cuts prices by fifteen point five percent..."` (matching `sanitize_pre_tts_text` counts in `chapter06_experiments`).

</details>

<a id="e05-11"></a>

#### E05-11: `[Warm-Up]` Decoding-Time `forbidden_tokens` Masking and Exact Renormalization

**Problem**: A 6-token vocabulary holds two spoken words (`0:'hello'`, `1:'world'`) and four Markdown symbols (`2:'**'`, `3:'#'`, `4:'```'`, `5:'|'`) with raw logits $[2.4, 1.8, 3.1, 1.5, 0.9, 1.2]$ at $T_{\mathrm{temp}}=1.0$. Apply Eq. (5-17) masking indices `2–5` to $-\infty$, computing forbidden mass $P_{\mathcal{F}}$ before/after, token `0`'s probability jump, and the renormalization identity error.

<details>
<summary>💡 Hint</summary>

- **Intuition**: Compute $\sum_{k=0}^5 e^{z_k}$ for the unmasked denominator; after masking, renormalize across only tokens `0` and `1`: $e^{2.4}/(e^{2.4}+e^{1.8}) = 1/(1+e^{-0.6})$.
- **Common Pitfall**: Keep at least 5 decimal places when checking $P_{\mathrm{masked}}(0) = P_{\mathrm{raw}}(0)/(1 - P_{\mathcal{F}})$ to verify exact equality.

</details>

<details>
<summary>🔑 Key Step</summary>

- **Step 1 (Unmasked Softmax)**: Exponentials are $e^{2.4}=11.0232$, $e^{1.8}=6.0496$, $e^{3.1}=22.1980$, $e^{1.5}=4.4817$, $e^{0.9}=2.4596$, and $e^{1.2}=3.3201$, summing to $Z_{\mathrm{raw}} = 49.5322$. The four forbidden symbols claim $32.4594/49.5322 = \mathbf{0.65532}$ (`65.532%`), leaving `'hello'` at just $11.0232/49.5322 = \mathbf{0.22255}$ (`22.255%`).

</details>

<details>
<summary>✅ Final Answer</summary>

- **Step 2 (Masked renormalization)**: Forbidden mass drops to exact **`0.0`**, and `'hello'` jumps to $11.0232/(11.0232+6.0496) = \mathbf{0.64566}$ (`64.566%`).
- **Step 3 (Identity check)**: $0.22255 / (1 - 0.65532) = 0.64566$, matching to $5.55 \times 10^{-17}$.

</details>

<a id="e05-12"></a>

#### E05-12: `[Core Calculation]` Contextual Homograph/Polyphone Disambiguation and `g2pW` Candidate-Masked Softmax

**Problem**: Complete both contextual disambiguation and candidate-masking checks (paralleling English homographs **`read`** `/riːd/` vs. `/rɛd/`, **`lead`** `/liːd/` vs. `/lɛd/`, and **`bass`** `/beɪs/` vs. `/bæs/`):

- (1) Across the 10-polyphone Mandarin benchmark sentence in `chapter06_experiments` (*"The banking industry executes important reconstruction tasks in parallel; the principal feels happy at the long concert"*), list all $10$ context-resolved pinyin readings for the four polyphone pairs (*háng/xíng*, *zhòng/chóng*, *zhǎng/cháng*, *yuè/lè*);
- (2) On 6-class phoneme logits $[-0.5, 1.4, 2.2, 0.3, 3.6, -1.0]$ (uniform prior $w=1$) where only `{1:'xíng', 2:'háng'}` are valid candidates, compare unconstrained Softmax against Eq. (5-18) candidate-masked Softmax on predicted index and illegal probability mass.

<details>
<summary>💡 Hint</summary>

- **Intuition**: In part (2), unconstrained Softmax is dominated by illegal index `4` ($e^{3.6} \approx 36.598$), leaking nearly three quarters of probability mass; candidate masking compares only indices `1` ($e^{1.4}$) and `2` ($e^{2.2}$).
- **Common Pitfall**: In part (1), "banking industry" uses *háng* twice consecutively, while "parallel execute" uses *xíng* twice consecutively—resolve each occurrence from its compound, not by alternating blindly.

</details>

<details>
<summary>🔑 Key Step</summary>

- **Step 1 (10 contextual resolutions)**: In order: `háng`, `háng`, `xíng`, `xíng`, `zhòng`, `chóng`, `zhǎng`, `cháng`, `yuè`, `lè` (`10/10` exact).

</details>

<details>
<summary>✅ Final Answer</summary>

- **Step 2 (Unconstrained Softmax failure)**: $\sum e^{z_k} = 0.6065 + 4.0552 + 9.0250 + 1.3499 + 36.5982 + 0.3679 = 52.0027$. Illegal indices `{0, 3, 4, 5}` absorb **`74.85%`** of mass and mispredict index **`4`**.
- **Step 3 (`g2pW` candidate masking)**: Masking illegal readings zeroes invalid mass (`0.0`), leaving `31.00%` on index `1` (`xíng`) and `69.00%` on index **`2` (`háng`)**—selecting the exact legal pronunciation.

</details>

<a id="e05-13"></a>

#### E05-13: `[Warm-Up]` Hybrid Inline Phoneme Inpainting for Unseen Proper Nouns

**Problem**: On an unseen brand-name sentence (*"Welcome to Chongqing Tech and Zhanglin Studio"*, mirroring English brand/surname overrides like `lead[L EH1 D]` or `bass[B AE1 S]`), default G2P priors misread the two lead syllables as *zhòng* and *cháng*. Apply inline bracket overrides `[chóng]` and `[zhǎng]`, verifying override count and lossless display-text recovery.

<details>
<summary>💡 Hint</summary>

- **Intuition**: Match inline bracket tags immediately following the target token, attach the override phoneme to that acoustic slot, and strip brackets to recover display text.
- **Common Pitfall**: Always store screen display text separately from the phoneme-annotated stream so `[chóng]` or `[L EH1 D]` never leaks onto user captions.

</details>

<details>
<summary>🔑 Key Step</summary>

- **Step 1 (Default prior vs. inline override)**: Unannotated text triggers default priors (*zhòng*, *cháng*); inline annotations trigger exactly **`2` overrides**, binding `(chóng, override)` and `(zhǎng, override)`.

</details>

<details>
<summary>✅ Final Answer</summary>

- **Step 2 (Lossless display recovery)**: Stripping the inline brackets reproduces the exact original display sentence verbatim with zero character loss.

</details>

<a id="e05-14"></a>

#### E05-14: `[Advanced Synthesis]` ★ NaturalSpeech 3 Attribute Factorization Orthogonality Probe

**Problem**: `[Zero-GPU Lab]` On $N = 128$ standard-normal samples (seed `202606` in `chapter06_experiments`) of 6D content $\mathbf{Z}_c$, 4D prosody $\mathbf{Z}_p$, and 4D timbre $\mathbf{Z}_s$, contrast: (1) independently sampled disentangled latents; (2) a coupled baseline mixing prosody $0.75\mathbf{Z}_{c,:4} + 0.25\mathbf{Z}_p$ and timbre $0.80\mathbf{Z}_{c,2:6} + 0.20\mathbf{Z}_s$. Using Eq. (5-19), report mean normalized cross-correlation Frobenius norm, mean linear ridge $R^2$, and leakage reduction.

<details>
<summary>💡 Hint</summary>

- **Intuition**: Even truly independent Gaussian vectors have a finite-sample cross-correlation noise floor near $1/\sqrt{N} \approx 0.088$ at $N=128$—nearly $5\times$ below the coupled baseline (`0.37+`).
- **Common Pitfall**: The kernel evaluates Eq. (5-19) over the **3 upper-triangular unidirectional pairs** (`content→prosody`, `content→timbre`, `prosody→timbre`), not all 6 directed pairs. Because latent dimensions differ ($6$D vs. $4$D), ridge $R^2(a\to b)$ is asymmetric, so production audits may also check the reverse directions.

</details>

<details>
<summary>🔑 Key Step</summary>

- **Step 1 (Coupled baseline leakage)**: Mean normalized cross-correlation Frobenius norm hits **`0.3741`**, and mean linear ridge $R^2$ reaches **`0.7590`**, proving timbre swaps inevitably corrupt prosody or content.

</details>

<details>
<summary>✅ Final Answer</summary>

- **Step 2 (Disentangled factorization)**: Frobenius norm falls to **`0.0827`** (near finite-sample noise floor) and mean linear $R^2$ plunges to **`0.0381`**.
- **Step 3 (Leakage reduction)**: Linear cross-attribute leakage drops by $1 - 0.0381/0.7590 = \mathbf{94.98\%}$.

</details>

<a id="e05-15"></a>

#### E05-15: `[Advanced Synthesis]` ★ Multi-Speaker Podcast Turn Overlap and Cross-Turn Pitch Entrainment

**Problem**: Schedule a 4-turn two-speaker podcast with S1 base $f_0 = 135.0\ \mathrm{Hz}$, S2 base $f_0 = 215.0\ \mathrm{Hz}$, base rate $R_0 = 2.8\ \mathrm{words/s}$, default natural gap $+220.0\ \mathrm{ms}$, and entrainment $\alpha_{\mathrm{ent}} = 0.25$:

- Turn 0 (S1 main): $8$ words, rate multiplier $\gamma_0=1.00$ ($t_{\mathrm{start}}=0$);
- Turn 1 (S2 backchannel): $2$ words, $\gamma_1=1.25$, $\mathrm{FTO}=-700.0\ \mathrm{ms}$ relative to Turn 0 end;
- Turn 2 (S2 main): $7$ words, $\gamma_2=1.05$, natural gap $+220.0\ \mathrm{ms}$ after Turn 0 end;
- Turn 3 (S1 interruption): $6$ words, $\gamma_3=1.10$, $\mathrm{FTO}=-260.0\ \mathrm{ms}$ relative to Turn 2 end.

Using Eq. (5-20), calculate each turn's duration, total podcast duration, total overlap time, overlap ratio, and effective entrained $f_0$ on Turns 2 and 3.

<details>
<summary>💡 Hint</summary>

- **Intuition**: Compute each turn duration $D_m = 1000\cdot N_{\mathrm{words},m}/(2.8\,\gamma_m)$. Turn 1 (`571.4 ms`) fits completely inside the final `700 ms` of Turn 0, so all `571.4 ms` count as overlap—plus `260.0 ms` from Turn 3's interruption.
- **Common Pitfall**: Turn 2 (S2 main) anchors to the end of the **previous main turn (Turn 0)** plus `+220 ms`, not to S2's own brief backchannel (Turn 1), and entrains toward S1's `135.0 Hz`.

</details>

<details>
<summary>🔑 Key Step</summary>

- **Step 1 (Per-turn durations & clock windows)**:
  - Turn 0 (S1): $D_0 = 8/2.8 = 2{,}857.1\ \mathrm{ms}$ on `[0.0, 2857.1]`;
  - Turn 1 (S2 backchannel): $D_1 = 2/(2.8\times 1.25) = 571.4\ \mathrm{ms}$ starting at $2857.1 - 700 = 2157.1\ \mathrm{ms}$ (fully embedded, **`571.4 ms`** overlap);
  - Turn 2 (S2 main): $D_2 = 7/(2.8\times 1.05) = 2{,}381.0\ \mathrm{ms}$ on `[3077.1, 5458.1]`;
  - Turn 3 (S1 interruption): $D_3 = 6/(2.8\times 1.10) = 1{,}948.1\ \mathrm{ms}$ starting at $5458.1 - 260 = 5198.1\ \mathrm{ms}$, ending at **`7,146.1 ms`** (**`260.0 ms`** overlap).

</details>

<details>
<summary>✅ Final Answer</summary>

- **Step 2 (Overlap totals)**: `2` overlaps sum to $571.4 + 260.0 = \mathbf{831.4\ \mathrm{ms}}$, yielding an **`11.63%`** overlap ratio.
- **Step 3 (Cross-turn pitch entrainment)**:
  - Turn 2 (S2 following S1 `135.0 Hz`): $0.75(215.0) + 0.25(135.0) = \mathbf{195.0\ \mathrm{Hz}}$;
  - Turn 3 (S1 interrupting S2 `195.0 Hz`): $0.75(135.0) + 0.25(195.0) = \mathbf{150.0\ \mathrm{Hz}}$.

</details>

<a id="e05-16"></a>

#### E05-16: `[Advanced Synthesis]` ★ VoiceCraft Bidirectional Token Rearrangement Lossless Round-Trip

**Problem**: Inside a 10-frame, 4-codebook token grid, replace the 2-frame edit span `[3:5)` with a new 3-frame span using Eq. (5-21). Write the rearranged sequence structure, compute rearranged length, unedited prefix length, and reconstructed length, and verify bidirectional causal visibility plus bit-exact preservation of unedited frames.

<details>
<summary>💡 Hint</summary>

- **Intuition**: Partition into left `L = [0:3)` (3 frames), edit `E = [3:5)` (2 frames), and right `R = [5:10)` (5 frames), then assemble `[L, MASK, R, MASK, E, END]` and count every slot.
- **Common Pitfall**: Rearrangement adds 3 sentinel tokens (two `<MASK>` plus one `<END>`), so rearranged length is $10 + 3 = 13$ frames; stitching back strips all sentinels to give $3 + 3 + 5 = 11$ frames.

</details>

<details>
<summary>🔑 Key Step</summary>

- **Step 1 (Rearranged sequence & lengths)**: `[L(3), MASK(1), R(5), MASK(1), E(2), END(1)]` has total length **`13` frames**; the unedited bidirectional prefix `[L, MASK, R, MASK]` spans **`10` frames**.

</details>

<details>
<summary>✅ Final Answer</summary>

- **Step 2 (Causal visibility & variable-length stitching)**: Generation starts at index `10`, so standard causal attention attends freely to all of `L` and `R` inside indices `0..9`. Reinserting 3-frame $\mathbf{E}_{\mathrm{new}}$ yields `[L(3), E_new(3), R(5)]` of length **`11` frames** with every unedited frame bit-exact.

</details>

<a id="e05-17"></a>

#### E05-17: `[Advanced Synthesis]` ★ `[★★ Advanced]` Segmentation-Free `GOP-SF` Versus Forced-Alignment Shift Robustness

**Problem**: On 6-frame `/k/ /ae/ /t/` (vocabulary `0=blank, 1=/k/, 2=/ae/, 3=/t/, 4=/e/`, target `[1, 2, 3]`), evaluate three cases:

- Clean: frames `0–1=/k/, 2–3=/ae/, 4–5=/t/` (peak probs `0.82–0.86`);
- Mispronounced: frames `2–3` substitute `/ae/ → /e/` (probs `0.85/0.83`);
- Shifted: `/k/` stretches 1 frame so frame 2 is `[0.10, 0.82, 0.04, 0.02, 0.02]`, frames `3–4` are `/ae/` `[0.08, 0.02, 0.86, 0.02, 0.02]`, and frame 5 is `/t/`.

Complete two checks: (1) under stale forced alignment `[2, 4)`, compute classical $\mathrm{GOP}_{\mathrm{FA}}$ for vowel `/ae/` on the shifted case by hand via Eq. (5-22); (2) `[Zero-GPU Lab]` verify CTC forward–backward occupancy error and contrast `GOP-SF` across all three cases via Eqs. (5-23)–(5-24).

<details>
<summary>💡 Hint</summary>

- **Intuition**: Part (1) uses only frames 2 and 3: on frame 2, `/ae/` has `0.04` vs. max `/k/` `0.82` ($\ln(0.04/0.82) = -3.0204$); on frame 3, `/ae/` wins at `0.86` ($0.0$). Average them for `-1.5102`.
- **Common Pitfall**: Classical `GOP_FA` compares only non-blank phonemes inside the rigid window, whereas `GOP-SF` marginalizes all monotonic CTC paths and automatically tracks the shifted `/ae/`.

</details>

<details>
<summary>🔑 Key Step</summary>

- **Step 1 (Shifted $\mathrm{GOP}_{\mathrm{FA}}$ by hand)**: Stale window `[2, 4)` averages frame 2 ($\ln(0.04/0.82) = -3.02042$) and frame 3 ($\ln(0.86/0.86) = 0.0$), giving $\mathrm{GOP}_{\mathrm{FA}} = \mathbf{-1.5102}$ (a false rejection down from `0.0`).

</details>

<details>
<summary>✅ Final Answer</summary>

- **Step 2 (Forward–backward check & `GOP-SF`)**: All 6 frame posterior sums match `1.0` to $2.22 \times 10^{-16}$. Clean speech scores **`-0.01029`**, substitution `/ae/ → /e/` plunges to **`-4.7633`** (diagnosing phoneme `4`, `/e/`), and the 1-frame shifted clip holds rock-steady at **`-0.00994`**.

</details>

<a id="e05-18"></a>

#### E05-18: `[Advanced Synthesis]` ★ Multi-Objective TTS Reward Interface and Single-Metric Reward Hacking (Zero RL Derivation)

**Problem**: A scalar TTS reward interface normalizes four signals into $[0, 1]$ and combines them via $R_{\mathrm{TTS}} = \sum_{j=1}^4 w_j r_j$:

$$r_{\mathrm{intel}} = \mathrm{clip}(1-\mathrm{WER}, 0, 1),\quad r_{\mathrm{sim}} = \mathrm{clip}(\mathrm{SIM\text{-}o}, 0, 1),\quad r_{\mathrm{dur}} = \exp(-2|\ln\rho|),\quad r_{\mathrm{stab}} = \exp(-0.75\,N_{\mathrm{loop}})$$

where $\rho = D_{\mathrm{gen}}/D_{\mathrm{ref}}$. Compare all three candidates under balanced weights `(0.45, 0.30, 0.15, 0.10)`, WER-heavy weights `(0.90, 0.04, 0.03, 0.03)` and WER alone `(1, 0, 0, 0)`.

- **Balanced healthy speech**: $\mathrm{WER} = 1.5\%$, $\mathrm{SIM\text{-}o} = 0.78$, $\rho = 1.03$, $N_{\mathrm{loop}} = 0$;
- **Robotic-spelling hacker**: $\mathrm{WER} = 0.5\%$, $\mathrm{SIM\text{-}o} = 0.35$, $\rho = 1.65$, $N_{\mathrm{loop}} = 0$;
- **Looping failure**: $\mathrm{WER} = 22\%$, $\mathrm{SIM\text{-}o} = 0.76$, $\rho = 1.40$, $N_{\mathrm{loop}} = 3$.

<details>
<summary>💡 Hint</summary>

- **Intuition**: Evaluate each candidate's 4D vector $(r_{\mathrm{intel}}, r_{\mathrm{sim}}, r_{\mathrm{dur}}, r_{\mathrm{stab}})$ first, then take dot products against all three weight vectors.
- **Common Pitfall**: Since $\ln(1.65) \approx 0.5008$, include the `-2` exponent factor ($e^{-1.0016} = 0.3673$); the **hacking gap** equals `composite - min(r_j)`.

</details>

<details>
<summary>🔑 Key Step</summary>

- **Step 1 (Normalized 4D reward vectors)**:
  - Balanced: $(0.9850,\; 0.7800,\; e^{-2\ln 1.03}=0.9426,\; 1.0000)$;
  - Hacker: $(0.9950,\; 0.3500,\; e^{-2\ln 1.65}=0.3673,\; 1.0000)$;
  - Looping: $(0.7800,\; 0.7600,\; e^{-2\ln 1.40}=0.5102,\; e^{-2.25}=0.1054)$.

</details>

<details>
<summary>✅ Final Answer</summary>

- **Step 2 (Balanced weights `(0.45, 0.30, 0.15, 0.10)`)**:
  - Balanced speech: **`0.9186`** (top ranked);
  - Hacker: **`0.7078`**;
  - Looping: **`0.6661`**.
- **Step 3. WER-heavy scores** for healthy, robotic and looping speech are 0.9760, 0.9505 and 0.7509. The robotic sample still trails. Its gap $0.9505-0.3500=0.6005$ compares its own composite and weakest component.
- **Step 4. WER alone** gives 0.9850, 0.9950 and 0.7800 in the same order. Only here does robotic speech overtake healthy speech.

</details>

---

## Further Reading and Primary References

1. Wang, C., Chen, S., Wu, Y., et al. (2023). *Neural Codec Language Models are Zero-Shot Text to Speech Synthesizers* (VALL-E, `arXiv:2301.02111`); Zhang, Z., Zhou, L., Wang, C., et al. (2023). *Speak Foreign Languages with Your Own Voice: Cross-Lingual Neural Codec Language Modeling* (VALL-E X, `arXiv:2303.03926`); Chen, S., Liu, S., Zhou, L., et al. (2024). *VALL-E 2: Neural Codec Language Models are Human Parity Zero-Shot Text to Speech Synthesizers* (`arXiv:2406.05370`).
2. Anastassiou, P., Chen, J., Chen, J., et al. (ByteDance Seed) (2024). *Seed-TTS: A Family of High-Quality Versatile Speech Generation Models*. `arXiv:2406.02430`.
3. Du, Z., Chen, Q., Zhang, S., et al. (2024–2025). *CosyVoice* (`arXiv:2407.05407`), *CosyVoice 2* (`arXiv:2412.10117`), & *CosyVoice 3* (`arXiv:2505.17589`).
4. Hu, H., Zhu, X., He, T., et al. (Qwen Team) (2026). *Qwen3-TTS Technical Report* (`arXiv:2601.15621`); Lin, B., Zhao, B., Wang, B., et al. (2026). *StepAudio 3 Gen Technical Report* (`arXiv:2609.12945`).
5. Wang, X., Jiang, M., Ma, Z., et al. (SparkAudio) (2025). *Spark-TTS: An Efficient LLM-Based Text-to-Speech Model with Single-Stream Decoupled Speech Tokens* (`arXiv:2503.01710`); Casanova, E., Davis, K., Gölge, E., et al. (2024). *XTTS: a Massively Multilingual Zero-Shot Text-to-Speech Model* (`arXiv:2406.04904`).
6. Deng, W., Zhou, S., Shu, J., et al. (2025). *IndexTTS* (`arXiv:2502.05512`); Zhou, S., Zhou, Y., He, Y., et al. (2025). *IndexTTS2* (`arXiv:2506.21619`); Li, Y., Zhou, X., Wang, J., et al. (2026). *IndexTTS 2.5 Technical Report* (`arXiv:2601.03888`).
7. Xie, K., Shen, F., Li, J., et al. (FireRedTeam) (2025). *FireRedTTS-2: Towards Long Conversational Speech Generation for Podcast and Chatbot* (`arXiv:2509.02020`); Liao, S., Wang, Y., Li, T., et al. (2024). *Fish-Speech* (`arXiv:2411.01156`); Liao, S., Wang, Y., Liu, S., et al. (2026). *Fish Audio S2 Technical Report* (`arXiv:2603.08823`); Han, D., Li, S., Liao, S., et al. (2026). *Fish Audio Drama 3 Technical Report* (`arXiv:2610.18010`).
8. Zhang, B., Guo, C., Yang, G., et al. (2025). *MiniMax-Speech: Intrinsic Zero-Shot Text-to-Speech with a Learnable Speaker Encoder* (`arXiv:2505.07916`); Liu, A. H., et al. (Mistral AI) (2026). *Voxtral TTS* (`arXiv:2603.25551`).
9. Zeghidour, N., Kharitonov, E., Orsini, M., et al. (2025). *Streaming Sequence-to-Sequence Learning with Delayed Streams Modeling* (Kyutai DSM-TTS, `arXiv:2509.08753`); Rouard, S., Orsini, M., & Roebel, A. (2025). *Continuous Audio Language Models* (Pocket TTS / CALM, `arXiv:2509.06926`).
10. Lipman, Y., Chen, R. T. Q., Ben-Hamu, H., et al. (2022). *Flow Matching for Generative Modeling* (`arXiv:2210.02747`); Ho, J., & Salimans, T. (2022). *Classifier-Free Diffusion Guidance* (`arXiv:2207.12598`).
11. Le, M., Vyas, A., Shi, B., et al. (2023). *Voicebox: Text-Guided Multilingual Universal Speech Generation at Scale* (`arXiv:2306.15687`); Mehta, S., Tu, R., Beskow, J., et al. (2023). *Matcha-TTS: A fast TTS architecture with conditional flow matching* (`arXiv:2309.03199`); Kim, H., Yang, J., Yu, Y., et al. (2025). *SupertonicTTS* (`arXiv:2503.23108`).
12. Eskimez, S. E., Wang, X., Thakker, M., et al. (2024). *E2 TTS: Embarrassingly Easy Fully Non-Autoregressive Zero-Shot TTS* (`arXiv:2406.18009`); Lee, K., Kim, D. W., Kim, J., et al. (2024). *DiTTo-TTS* (`arXiv:2406.11427`); Chen, Y., Niu, Z., Ma, Z., et al. (2024). *F5-TTS: A Fairytaler that Fakes Fluent and Faithful Speech with Flow Matching* (`arXiv:2410.06885`).
13. Borsos, Z., Sharifi, M., Vincent, D., et al. (2023). *SoundStorm* (`arXiv:2305.09636`); Wang, Y., Zhan, H., Liu, L., et al. (2024). *MaskGCT: Zero-Shot Text-to-Speech with Masked Generative Codec Transformer* (`arXiv:2409.00750`); Seo, D., Park, G., Nam, K., et al. (2026). *Chatterbox-Flash: Prior-Calibrated Block Diffusion for Streaming Zero-Shot TTS* (`arXiv:2605.30748`); Zhu, H., Kang, W., Yao, Z., et al. (2025). *ZipVoice: Fast and High-Quality Zero-Shot Text-to-Speech with Flow Matching* (`arXiv:2506.13053`).
14. Jiang, Z., Ren, Y., Li, R., et al. (2025). *MegaTTS 3: Sparse Alignment Enhanced Latent Diffusion Transformer for Zero-Shot Speech Synthesis* (`arXiv:2502.18924`); Shen, K., Ju, Z., Tan, X., et al. (2023). *NaturalSpeech 2* (`arXiv:2304.09116`); Ju, Z., Wang, Y., Shen, K., et al. (2024). *NaturalSpeech 3: Zero-Shot Speech Synthesis with Factorized Codec and Diffusion Models* (FACodec, `arXiv:2403.03100`).
15. Li, Y. A., Han, C., Raghavan, V. S., et al. (2023). *StyleTTS 2* (`arXiv:2306.07691`) & Kaneko, T., et al. (2022). *iSTFTNet* (`arXiv:2203.02395`), architectural foundation of Kokoro-82M; Meng, L., et al. (2024). *MELLE* (`arXiv:2407.08551`); Wang, H., et al. (2025). *FELLE* (`arXiv:2502.11128`).
16. Manku, R. R., Tang, Y., Shi, X., Li, M., & Smola, A. (2025). *EmergentTTS-Eval* (`arXiv:2505.23009`); Minixhofer, C., Klejch, O., & Bell, P. (2025). *TTSDS2* (`arXiv:2506.19441`); Huang, K., Tu, Q., Fan, L., et al. (2025). *InstructTTSEval* (`arXiv:2506.16381`).
17. Thonet, T., Rozen, J., & Besacier, L. (EMNLP 2026). *Ready to Speak: Aligning LLMs for TTS-Friendly Text Generation*. `arXiv:2609.01246`.
18. Wong, M., Alshehri, A., Kao, S., & He, H. (EMNLP Industry 2025). *PolyNorm: Few-Shot LLM-Based Text Normalization for Text-to-Speech* (`arXiv:2511.03080`); Chen, Y.-C., Chang, Y.-C., Chang, Y.-C., & Yeh, Y.-R. (2022). *g2pW: A Conditional Weighted Softmax BERT for Polyphone Disambiguation in Mandarin* (`arXiv:2203.10430`).
19. Zhang, X., Zhang, X., Peng, K., et al. (2025). *Vevo: Controllable Zero-Shot Voice Imitation with Self-Supervised Disentanglement* (`arXiv:2502.07243`); Zhang, X., Zhang, J., Wang, Y., et al. (2025). *Vevo2* (`arXiv:2508.16332`); Liu, S. (2024). *Zero-shot Voice Conversion with Diffusion Transformers* (Seed-VC, `arXiv:2411.09943`).
20. Baas, M., van Niekerk, B., & Kamper, H. (2023). *Voice Conversion With Just Nearest Neighbors* (kNN-VC, `arXiv:2305.18975`); Peng, P., Huang, P.-Y., Li, S.-W., et al. (2024). *VoiceCraft* (`arXiv:2403.16973`); Wang, H., Yu, M., Hai, J., et al. (2024). *SSR-Speech* (`arXiv:2409.07556`); Liu, R., et al. (2023–2024). *FluentEditor* (`arXiv:2309.11725`) & *FluentEditor2* (`arXiv:2410.03719`); Yan, C., Wu, B., Yang, P., et al. (2025). *Step-Audio-EditX Technical Report* (`arXiv:2511.03601`).
21. Cao, X., Fan, Z., Svendsen, T., & Salvi, G. (IEEE TASLP 2025). *Segmentation-free Goodness of Pronunciation* (`arXiv:2507.16838`); Chen, Y.-W., Ma, M., & Hirschberg, J. (2025). *Read to Hear: A Zero-Shot Pronunciation Assessment Using Textual Descriptions and LLMs* (TextPA, `arXiv:2509.14187`).
22. Li, X., Wang, Y., Jiang, M., et al. (2025). *Generative Multi-modal Feedback for Singing Voice Synthesis Evaluation* (VocalCritic, `arXiv:2512.02523`); Wang, Z., Yuan, R., Geng, Z., et al. (2025). *Singing Timbre Popularity Assessment Based on Multimodal Large Foundation Model* (Sing-MD / VocalVerse, `arXiv:2512.06999`); Santos, A. N. dos, & Masiero, B. S. (2026). *A Survey on 30+ Years of Automatic Singing Assessment and Singing Information Processing* (`arXiv:2601.12153`); Gao, C., Du, Z., & Zhang, S. (2025). *DiffRO* (full RL derivation in Chapter 13 §13.2, `arXiv:2507.05911`).
23. Ye, Z., Zhu, X., Chan, C.-M., et al. (2025). *Llasa: Scaling Train-Time and Inference-Time Compute for Llama-based Speech Synthesis*. `arXiv:2502.04128`.
24. Peng, Z., Yu, J., Wang, W., et al. (2025). *VibeVoice Technical Report*. `arXiv:2508.19205`.
25. Zhou, Y., Zeng, G., Liu, X., et al. (2026). *VoxCPM2 Technical Report*. `arXiv:2606.06928`.
26. Cui, J., Xu, B., Wang, C., et al. (2026). *MiniCPM-o 4.5: Towards Real-Time Full-Duplex Omni-Modal Interaction*. `arXiv:2604.27393`.
27. Zhang, L., Tian, Z., Chen, X., et al. (2023). *CPPF: A contextual and post-processing-free model for automatic speech recognition*. `arXiv:2309.07413`.
28. Zhang, Y., Bartley, T. M., Graterol-Fuenmayor, M., et al. (2023). *A Chat About Boring Problems: Studying GPT-based text normalization*. `arXiv:2309.13426`.
29. Li, J., Tu, W., & Xiao, L. (2022). *FreeVC: Towards High-Quality Text-Free One-Shot Voice Conversion*. `arXiv:2210.15418`.
30. Qin, Z., Zhao, W., Yu, X., & Sun, X. (2023). *OpenVoice: Versatile Instant Voice Cloning*. `arXiv:2312.01479`.
31. Liu, J., Li, C., Ren, Y., et al. (2021). *DiffSinger: Singing Voice Synthesis via Shallow Diffusion Mechanism*. `arXiv:2105.02446`.
