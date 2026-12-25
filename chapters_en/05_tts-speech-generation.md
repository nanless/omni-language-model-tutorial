# Chapter 5: Text-to-Speech, Zero-Shot Cloning, Flow Matching & Conversational Synthesis

🌐 [简体中文](../chapters/05_tts-speech-generation.md) ｜ **English**

> **Prerequisites & Reading Guide**: This chapter builds on [Chapter 0](00_math-foundations.md) (signals and attention), [Chapter 3](03_neural-codecs-tokenizers.md) (discrete codecs), and [Chapter 4 §4.1–§4.2](04_asr-translation-speaker.md#sec-4-1) (CTC alignment and `Post-ASR ITN`, the inverse of `§5.3`). **Section `§5.2` is this book's Single Source of Truth (SSOT) for Optimal-Transport Conditional Flow Matching (OT-CFM), Sway Sampling, Dual-CFG, and streaming Time-to-First-Audio (TTFA)** and can be read without multi-stream omni prerequisites. Continuous tokenizer-free backbones (VibeVoice, VoxCPM2) and full discrete diffusion theory reside in [Chapter 17](17_continuous-and-diffusion-audio-lm.md), while audio RL policy derivations reside in [Chapter 13 §13.2](13_audio-reinforcement-learning.md#sec-13-2). Complete ecosystem tables, license matrices, and commercial pricing live in [`ecosystem.html`](../site_en/ecosystem.html) and [HB-02](../codes/chapters/ch00/research_en/02_asr_tts_and_omni_models.md); all 18 pure-NumPy zero-GPU exercises live in the frozen package [`chapter06_experiments.py`](../codes/chapters/ch06/chapter06_experiments.py) under IDs `E05-01..E05-18` (with compatibility aliases `E06-01..E06-18`), paired with two shared-gain audio sets in [`MANIFEST.json`](../codes/chapters/ch06/audio/MANIFEST.json).

Chapter 4 solved the many-to-one problem of transcribing continuous waveforms into clean text. This chapter tackles the exact opposite one-to-many inverse problem: the single sentence *"You are truly impressive"* can be spoken slowly by a deep male voice dripping with sarcasm or lightly by a bright female voice with a chuckle—producing completely different Mel spectrograms, pitch contours, and pause rhythms. Modern zero-shot TTS bypasses classic five-stage cascade errors and converges around five engineering goals—intelligibility, speaker similarity, naturalness, fast startup, and stability—along two primary backbones: **autoregressive & hybrid streaming architectures over discrete speech tokens (§5.1)** and **non-autoregressive flow matching & masked generation (§5.2)**, followed by **Pre-TTS text hygiene (§5.3)**, **paralinguistic disentanglement, multi-speaker podcasts, and local editing (§5.4)**, and **failure boundaries, reward interfaces, and exercises (§5.5)**.

### Core Notation Quick Reference

| Symbol | Meaning & Intuition | Typical Dimension / Units |
|---|---|---|
| $f_r,\; T_p,\; T_y$ | Audio codec frame rate, prompt frame count, and target synthesis frame count | `Hz`, frames, frames |
| $H_t,\; \tilde{H}_t,\; \mu_t$ | Step-$t$ Shannon entropy, normalized entropy, and cross-attention text cursor | `nats`, $[0,1]$, token index |
| $N_{\mathrm{chunk}},\; N_{\mathrm{la}},\; \mathrm{TTFA}$ | Streaming first-chunk frames, lookahead frames, and Time-to-First-Audio | frames, frames, `ms` |
| $\tau,\; \psi_\tau,\; \mathbf{u}_\tau,\; \mathbf{v}_\theta$ | Continuous flow time, linear interpolant, target velocity, and predicted velocity | $[0,1]$, $\mathbb{R}^{L\times D}$ |
| $\mathbf{m}_{\mathrm{bin}},\; f_{\mathrm{sway}}(u; s)$ | Binary infilling frame mask ($0$ keeps prompt / $1$ generates) and Sway warp | $\{0,1\}^L$, $[0,1]$ |
| $w_{\mathrm{cfg}},\; w_{\mathrm{txt}},\; w_{\mathrm{spk}}$ | Single-condition and decoupled Dual-CFG scales (`cfg_strength` $= w_{\mathrm{cfg}}-1$) | Dimensionless scalar |
| $\mathcal{F},\; \mathcal{C}(c_i)$ | Forbidden formatting token set at decoding and legal readings of character $c_i$ | Vocab subset, syllable set |

> **Minimal Operational Metrics Box (Four TTS Evaluation Suites; full protocol & pitfalls in [Chapter 15 §15.4](15_evaluation-benchmarks-selection.md#sec-15-4))**
>
> - **Intelligibility `WER` / `CER` (%, $\downarrow$)**: Transcribe synthesized audio with a locked reference ASR (`Whisper-large-v3` for EN, `Paraformer-zh` for ZH); cross-system comparisons must share both ASR and text normalizer.
> - **Speaker Similarity `SIM-o` vs. `SIM-r` (cosine $[-1,1]$, $\uparrow$)**: Extracted via the same `WavLM-large` speaker model; `SIM-o` compares against raw reference audio, whereas `SIM-r` compares against codec-reconstructed audio (shared quantization artifacts inflate `SIM-r`).
> - **Subjective Proxies `UTMOS` / `TTSDS2` ($\uparrow$)**: `UTMOS` screens coarse defects and `TTSDS2` tracks human listening via 2-Wasserstein distance (`2506.19441`), yet neither replaces matched-panel blind MOS or CMOS.
> - **Startup Latency `TTFA` (`ms`, $\downarrow$) & Steady `RTF` ($\downarrow$)**: Wall-clock delay from first text arrival to first playable audio packet; `RTF < 1` runs faster than real time and must normalize by newly generated chunk duration.

---

<a name="sec-5-1"></a>

## 5.1 Autoregressive & Hybrid Streaming TTS: From VALL-E to Qwen3-TTS & CosyVoice 3

Start from engineering intuition. Building a zero-shot TTS system that speaks *"The weather is lovely today"* in a target voice requires answering four sequential questions:

- **How do we speak exact words instead of raw markup?** LLM outputs like `**important**`, `$1.5k`, and heteronyms (*lead*, Mandarin *yínháng hángzhǎng*) must pass through Pre-TTS text hygiene and pronunciation disambiguation (§5.3).
- **How do we sound like the speaker from 3 seconds of audio?** Either prepend reference audio tokens for in-context continuation, or compress them into a fixed global speaker prefix or masked infilling prompt (§5.1.3, §5.2.3).
- **How do we turn text into waveforms?** Two mainstreams emerged: autoregressive frame-by-frame continuation (naturally streaming and expressive) and non-autoregressive flow matching (sculpting full spectrograms along straight vector fields).
- **How do we block stutter loops and metallic clipping?** AR monitors step entropy with repetition-aware sampling, while flow matching caps guidance scale against formant overshoot.

<a name="sec-5-1-1"></a>

### 5.1.1 Physical & Information-Theoretic Intuition: Why Exposure Bias Causes Loops & Skips

Think of speech synthesis as live reading aloud. Non-autoregressive models lay down an utterance-wide duration blueprint first and paint all frames in parallel—steady in rhythm, yet sometimes flat in cadence. Autoregressive speech language models listen to their own previous syllable as they speak, unlocking spontaneous breathing, emphasis, and pauses.

The price of that freedom is **Exposure Bias**. During teacher-forced training, the model always reads ground-truth history tokens; at inference, it feeds on its own sampled outputs. At high codec rates such as $75\ \mathrm{Hz}$, adjacent frames are highly redundant, so minor self-generated jitter drives the attention cursor toward two complementary failures: probability mass collapses onto a low-entropy repetition loop (stuttering), or flattens out and skips straight past content words (omissions).

<a name="sec-5-1-2"></a>

### 5.1.2 Two Autoregressive Mainstreams & 2026-12 Representative Anchors

![Figure 107: Side-by-Side Comparison of Three Zero-Shot TTS Paradigms: AR Exposure Bias, Parallel OT-CFM Straight Flow & Parallel MaskGCT](../figures_en/fig107_concept_ar_vs_cfm_maskgct.png)

**Three Questions to Read Figure 107**: (1) **Do all three routes share the same inputs?** Yes—the top bar feeds a `3 s` voice prompt and text to produce `[B, T, d]` acoustic features and waveforms. (2) **Where does generation order diverge?** Left AR advances step by step (red arrows carry exposure bias), center OT-CFM updates all Mel frames in parallel along straight vector fields, and right MaskGCT iteratively unmasks discrete tokens on a cosine schedule. (3) **What should production QA test first?** Interactive AR requires TTFA and repeated-digit loop checks; parallel whole-sentence models require duration-prediction error audits.

For zero-shot cloning, autoregressive and hybrid streaming TTS converged onto two backbones. **Pure Discrete Codec AR** lets an LLM directly predict discrete audio tokens decoded by a causal vocoder, skipping multi-step flow matching and fitting LLM serving engines natively. **Hybrid Streaming AR + Causal Flow Matching** lets an LLM emit low-rate semantic tokens refined into acoustic detail by chunk-aware causal CFM. The table below retains 5 anchors; the full 30+ model matrix and four-layer licenses (`L03/L05/L10/L16/L22/L24`) reside in [`ecosystem.html`](../site_en/ecosystem.html) and [Chapter 1 §1.4.5](01_problem-definition.md#sec-1-4-5):

| Representative Family (Status & License) | Paradigm & Representation | Key Engineering Traits | Representative Latency / Accuracy |
|---|---|---|---|
| **Qwen3-TTS-12Hz** (Open, **Apache-2.0**) | Pure discrete dual-track AR, $12.5\ \mathrm{Hz}$ (1 semantic + 15 RVQ) | Causal conv waveform decoder, zero ODE steps; native vLLM streaming | Official single-stream TTFA `0.6B = 97 ms` (`93 + 4`), `1.7B = 101 ms` (`97 + 4`) |
| **CosyVoice 3** (1.5B closed / `0.5B-2512` **Apache-2.0**) | Hybrid streaming, $25\ \mathrm{Hz}$ FSQ + chunk-aware causal CFM | In-context continuation + DiffRO/RL; isolate closed 1.5B vs. open 0.5B | CosyVoice 2 measured `150 ms` (2-token lookahead); 1.5B RL `ZH 0.71%`, 0.5B CV3-Eval `ZH 2.89%` |
| **FireRedTTS-2** / **MOSS-TTS** (Open, **Apache-2.0**) | $12.5\ \mathrm{Hz}$ causal discrete AR (dual Transformer / MOSS Tokenizer) | Native multi-turn podcast context and cross-turn timbre anchoring | FireRedTTS-2 TTFA `~140 ms`; Seed-TTS-Eval `ZH 1.14% / EN 1.95%` |
| **Fish Audio S2-Pro / Drama 3** (`L10` split) | Pure LLM dual-level discrete AR + `44.1 kHz` streaming DAC | Expressive multilingual cloning; commercial API is closed **S3 Pro** (`$15/1M` bytes) | **License audit**: `S2-Pro` is Research License (no free commercial); `Drama 3` is FACL (`<$500k` rev) |
| **VibeVoice-Realtime-0.5B** / **Kyutai Pocket TTS** | Lightweight continuous streaming AR (`7.5 Hz` / CALM; Pocket gated CC-BY-4.0) | Breaks discrete quantization ceiling for edge and CPU-only streaming | Pocket 100M CPU `6×` real-time, TTFA `~200 ms`; full continuous AR in Chapter 17 |

> **2026-12 Commercial Cloud & Sunset Notice**: As of `2026-12-25`, commercial leaders include **Qwen-Audio-3.1-TTS** (AA Voice Arena #1, `~1365 Elo`), **Mistral Voxtral Mini TTS 3.1** (released `2026-12-21`, 39 languages / 43 voices / `~90 ms` TTFA, flat `$13/1M` chars, AA #4), **Fish Audio S3 Pro** (`2026-12-02`, AA #5), **Seed TTS 3.0**, **MiniMax Speech 2.8 Turbo / HD** (`$60/$100` per 1M chars, `<250 ms` streaming), **Google Gemini 3.8 Flash / Flash-Lite TTS** (`$9 / $6` per 1M output audio tokens through end-2026, doubling to `$18 / $12` on `2027-01-01`), and **ElevenLabs Eleven v4 / v4 Turbo** (`$0.08 / $0.04` per 1k chars). Permanently sunset Hume Octave (`2026-11-13`) and OpenAI `tts-1` / `tts-1-hd` / `gpt-4o-mini-tts` (scheduled EOL `2027-01-06`, migrating to `gpt-realtime-2.1-mini`) are excluded from active selection and archived in [`ecosystem.html`](../site_en/ecosystem.html).

<a name="sec-5-1-3"></a>

### 5.1.3 Core Mathematical Derivations: Zero-Shot Continuation, Entropy & RAS, and Streaming TTFA

#### Core Equation 1: In-Context Acoustic Continuation Likelihood (`E05-03`)

The simplest zero-shot cloning formulation concatenates reference text and target text, prepends 3–5 seconds of discrete reference audio codes, and lets an autoregressive LM continue speaking as the same person:

$$
P_{\theta}\!\left(\mathbf{a}_{1:T_y} \;\middle|\; \mathbf{w}_p, \mathbf{w}_y, \mathbf{a}_{1:T_p}^{(p)}\right) = \prod_{t=1}^{T_y} P_{\theta}\!\left(a_t \;\middle|\; \mathbf{w}_p, \mathbf{w}_y, \mathbf{a}_{1:T_p}^{(p)}, \mathbf{a}_{<t}\right), \qquad T_p = \mathrm{round}(D_p f_r),\; T_y = \mathrm{round}(D_y f_r) \tag{5-1}
$$

| Symbol | Role | Plain-English Meaning | Dimension / Units & Range |
|---|---|---|---|
| $\mathbf{w}_p,\; \mathbf{w}_y$ | Input | Prompt transcript and target text token sequences | Discrete token sequences of lengths $L_{\mathrm{txt},p}, L_{\mathrm{txt},y}$ |
| $\mathbf{a}_{1:T_p}^{(p)}$ | Input | Discrete acoustic prefix extracted from reference audio | Integer sequence of length $T_p$ frames |
| $\mathbf{a}_{1:T_y}$ | Target | Target speech token sequence generated frame by frame | Integer sequence of length $T_y$ frames |
| $D_p,\; D_y$ | Input | Reference prompt duration and target speech duration | Seconds (`s`), positive reals |
| $f_r$ | Control | Codec frame rate governing autoregressive steps per second | `Hz`; modern streaming typically `12.5` or `25` |

> **30-Second Hand Calculation**: Set $L_{\mathrm{txt},p} = 15$, $L_{\mathrm{txt},y} = 20$, $D_p = 5.0\ \mathrm{s}$, and $D_y = 4.0\ \mathrm{s}$. At $75\ \mathrm{Hz}$, $T_p = 375$ and $T_y = 300$, totaling $15 + 20 + 375 + 300 = \mathbf{710}$ steps where the prompt consumes $\mathbf{54.93\%}$. Dropping frame rate to $12.5\ \mathrm{Hz}$ yields $T_p = \mathrm{round}(62.5) = 62$ (Python round-half-to-even) and $T_y = 50$, shrinking total steps `4.83×` to $\mathbf{147}$. Switching further to a Spark-TTS-style $K_{\mathrm{spk}} = 32$ global speaker prefix cuts length to $\mathbf{102}$ steps, saving another $\mathbf{51.85\%}$ in quadratic self-attention compute (see proof drawer and `E05-03`).

> **Failure Boundary**: In-context continuation leaks trailing cafe noise, breaths, and prompt transcript typos directly into generated speech (**prompt leakage**). For short conversational replies ($D_y \approx 1\text{–}3\ \mathrm{s}$), high-rate concatenation wastes over half of prefill compute re-encoding the prompt, favoring low-rate codecs or global speaker embeddings.

<details data-pdf-mode="open-compact"><summary>Derivation Proof: Prompt Step Share and Global Speaker Prefix Quadratic Attention Savings (Eqs. 5-2, 5-3, E05-03)</summary>

Using prompt/target text lengths $L_{\mathrm{txt},p}, L_{\mathrm{txt},y}$ and frame counts $T_p, T_y$ from Eq. (5-1), concatenated total length $S_{\mathrm{concat}}$ (steps) and prompt fraction $r_{\mathrm{prompt}} \in [0, 1)$ are:

$$
S_{\mathrm{concat}} = L_{\mathrm{txt},p} + L_{\mathrm{txt},y} + T_p + T_y, \qquad r_{\mathrm{prompt}} = \frac{L_{\mathrm{txt},p} + T_p}{S_{\mathrm{concat}}} \tag{5-2}
$$

Replacing prompt text and frame-level audio with a fixed $K_{\mathrm{spk}}$-token global speaker prefix reduces sequence length to $S_{\mathrm{global}} = K_{\mathrm{spk}} + L_{\mathrm{txt},y} + T_y$. Because full self-attention scales as $\mathcal{O}(S^2)$, the quadratic compute saving $\eta_{\mathrm{quad}} \in [0, 1)$ is:

$$
\eta_{\mathrm{quad}} = 1 - \left(\frac{S_{\mathrm{global}}}{S_{\mathrm{concat}}}\right)^2 \tag{5-3}
$$

Degenerate limit: when $T_y \gg T_p$, $r_{\mathrm{prompt}} \to 0$ as long prose amortizes prompt overhead; for short replies, $r_{\mathrm{prompt}}$ exceeds $50\%$.

</details>

#### Core Equation 2: Stepwise AR Shannon Entropy & Instability Fingerprint (`E05-01`)

To catch stutter loops and skipped words in milliseconds, monitor the Shannon entropy $H_t$ of the decoder's output distribution $\mathbf{p}_t$ at every step:

$$
H_t = -\sum_{k=1}^{V} p_{t,k}\ln p_{t,k} \in [0, \ln V], \qquad \tilde{H}_t = \frac{H_t}{\ln V} \in [0, 1] \tag{5-4}
$$

| Symbol | Role | Plain-English Meaning | Dimension / Units & Range |
|---|---|---|---|
| $V$ | Control | Discrete vocabulary size of the active audio codebook | Positive integer, typically $1{,}024 \text{–} 6{,}561$ |
| $p_{t,k}$ | State | Probability assigned to audio token $k$ at step $t$ | Scalar, $p_{t,k} \in [0,1]$, $\sum_k p_{t,k} = 1$ |
| $H_t$ | Target | Step-$t$ Shannon entropy using natural logarithm $\ln$ | Units `nats`, range $[0, \ln V]$ |
| $\tilde{H}_t$ | Target | Relative uncertainty normalized by maximum entropy | Dimensionless, range $[0, 1]$ |

> **30-Second Hand Calculation**: On `E05-01` ($V = 16$, $\ln 16 = \mathbf{2.7726\ \mathrm{nats}}$), each distribution puts mass $p_{\max}$ on one token and splits $q = (1-p_{\max})/15$ across the rest, giving closed-form entropy $-p_{\max}\ln p_{\max} - (1-p_{\max})\ln q$. A healthy step ($p_{\max}=0.72$) gives $H_0 = \mathbf{1.3512\ \mathrm{nats}}$; defocused step 4 ($p_{\max}=0.14$) spikes to $H_4 = \mathbf{2.7339\ \mathrm{nats}}$ ($\tilde{H}_4 = 98.6\%$, triggering a skip alarm); looping step 8 ($p_{\max}=0.96$) collapses to $H_8 = \mathbf{0.2763\ \mathrm{nats}}$ ($\tilde{H}_8 = 10.0\%$, triggering a low-entropy loop alarm).

> **Failure Boundary**: Low entropy alone does not prove a loop—steady sustained vowels and natural silences also dip briefly in entropy. Production monitors must pair low entropy with sliding-window $n$-gram repeats or cursor stalls (Eq. 5-5 below) to avoid clipping clean long vowels.

<details data-pdf-mode="open-compact"><summary>Derivation Proof: Cross-Attention Text Cursor Position, Velocity & Diagonal Focus (Eq. 5-5, E05-02)</summary>

Given row-normalized cross-attention $\mathbf{A} \in \mathbb{R}^{T_y \times L_{\mathrm{txt}}}$ where $A_{t,i} \ge 0$ is frame $t$'s weight on 0-indexed text token $i \in \{0,\dots,L_{\mathrm{txt}}-1\}$ ($\sum_i A_{t,i} = 1$), expected cursor position $\mu_t$ (text token index) and advance velocity $\Delta\mu_t$ (tokens/frame) are:

$$
\mu_t = \sum_{i=0}^{L_{\mathrm{txt}}-1} i \cdot A_{t,i}, \qquad \Delta\mu_t = \mu_t - \mu_{t-1} \quad (t \ge 1) \tag{5-5}
$$

With normalized coordinates $\hat{t} = t/(T_y-1)$, $\hat{i} = i/(L_{\mathrm{txt}}-1)$ and bandwidth $\sigma_{\mathrm{diag}} = 0.18$, diagonal focus $F_{\mathrm{diag}} = \frac{1}{T_y}\sum_{t,i} A_{t,i}\exp(-(\hat{t}-\hat{i})^2 / (2\sigma_{\mathrm{diag}}^2)) \in (0, 1]$ nears $1$ under tight monotonic alignment. In `E05-02`, healthy speech scores $F_{\mathrm{diag}} = 0.9026$ with zero skipped tokens; skipping flags uncovered indices `[2, 3]` and forward jump `[5]`; stuttering flags stalled steps `[5, 6, 7, 8]` ($F_{\mathrm{diag}} = 0.7250$).

</details>

#### Core Equation 3: Repetition-Aware Sampling RAS (`E05-01`)

To break local loops once detected, VALL-E 2's **Repetition-Aware Sampling (RAS)** penalizes logits by sliding-window counts before softmax and hard-masks any token hitting the consecutive repeat cap $M_{\max}$:

$$
\tilde{z}_{t,k} = \begin{cases} -\infty, & \text{if } a_{t-M_{\max}:t-1} = (k,\dots,k), \\ z_{t,k} - \lambda_{\mathrm{rep}}\,\mathrm{count}_{\mathcal{W}_t}(k), & \text{otherwise}, \end{cases} \qquad \tilde{p}_{t,k} = \frac{\exp(\tilde{z}_{t,k}/T_{\mathrm{temp}})}{\sum_{j} \exp(\tilde{z}_{t,j}/T_{\mathrm{temp}})} \tag{5-6}
$$

| Symbol | Role | Plain-English Meaning | Dimension / Units & Range |
|---|---|---|---|
| $z_{t,k},\; \tilde{z}_{t,k}$ | Input / State | Pre- and post-penalty logits for token $k$ | Reals, $\mathbb{R} \cup \{-\infty\}$ |
| $\mathcal{W}_t,\; \mathrm{count}_{\mathcal{W}_t}(k)$ | State | Recent history window and count of token $k$ inside it | Non-negative integer |
| $\lambda_{\mathrm{rep}},\; M_{\max}$ | Control | Frequency penalty weight and maximum consecutive identical tokens | $\lambda_{\mathrm{rep}} \ge 0$, positive integer $M_{\max}$ |
| $T_{\mathrm{temp}},\; \tilde{p}_{t,k}$ | Control / Target | Sampling temperature (subscripted to separate from time $T$) and new probability | $T_{\mathrm{temp}} > 0$, $\tilde{p}_{t,k} \in [0,1]$ |

> **30-Second Hand Calculation**: Using `E05-01`'s 8-token logits `[1.2, 4.5, 2.8, 0.5, 0.1, -0.4, 2.2, 0.0]` ($T_{\mathrm{temp}} = 1.0$), unmasked token `1` holds probability $e^{4.5} / 123.231 = \mathbf{0.7305}$. When recent history ends in `[3, 1, 1]` under $M_{\max} = 2$, token `1` hits the hard mask $\tilde{z}_{t,1} = -\infty$ and drops strictly to **`0.0`**, forcing the sampler out of the loop.

> **Failure Boundary**: Setting $\lambda_{\mathrm{rep}}$ too high or $M_{\max}=1$ on high-rate codecs ($75\ \mathrm{Hz}$) breaks legitimate multi-frame steady states—such as long vowels, held singing notes, and laughter—into crackling glitches.

#### Core Equation 4: Four-Stage Streaming TTFA Budget & Steady Real-Time Factor (`E05-04`)

Unlike Chapter 4 ASR, which waits for real-world sound to elapse, streaming TTS **Time-to-First-Audio (TTFA)** is the exact wall-clock sum of four stages: upstream text wait, autoregressive LM generation, causal acoustic decoding, and overlap-add (OLA) cross-fading:

$$
\mathrm{TTFA} = \underbrace{1000\cdot\frac{N_{\mathrm{txt}}^{\mathrm{wait}}}{R_{\mathrm{txt}}}}_{L_{\mathrm{txt\text{-}wait}}} + \underbrace{(N_{\mathrm{chunk}} + N_{\mathrm{la}})\,t_{\mathrm{LM}}}_{L_{\mathrm{LM\text{-}gen}}} + \underbrace{t_{\mathrm{dec}}}_{L_{\mathrm{dec}}} + \underbrace{t_{\mathrm{ola}}}_{L_{\mathrm{ola}}} \tag{5-7}
$$

| Symbol | Role | Plain-English Meaning | Dimension / Units & Range |
|---|---|---|---|
| $N_{\mathrm{txt}}^{\mathrm{wait}},\; R_{\mathrm{txt}}$ | Input | Text tokens buffered before synthesis starts and upstream LLM token rate | tokens, `tokens/s`; `×1000` converts to `ms` |
| $N_{\mathrm{chunk}},\; N_{\mathrm{la}}$ | Control | First-packet speech frames and causal decoder lookahead frames | Positive / non-negative integers |
| $t_{\mathrm{LM}},\; t_{\mathrm{dec}},\; t_{\mathrm{ola}}$ | State | Per-frame LM time, causal decode time, and OLA cross-fade buffer | Milliseconds (`ms`), all $\ge 0$ |
| $\mathrm{TTFA}$ | Target | End-to-end startup latency from first token to first playable audio packet | Milliseconds (`ms`); interactive target `< 200 ms` |

Fast startup means nothing if playback stutters on packet two; continuous audio requires **steady-state real-time factor** normalized by newly produced chunk duration $N_{\mathrm{chunk}}/f_r$ (Evaluation Red Line 3):

$$
\mathrm{RTF}_{\mathrm{steady}} = \frac{(N_{\mathrm{chunk}}\,t_{\mathrm{LM}} + t_{\mathrm{dec}})/1000}{N_{\mathrm{chunk}} / f_r} = \frac{f_r\,(t_{\mathrm{LM}} + t_{\mathrm{dec}}/N_{\mathrm{chunk}})}{1000} < 1 \tag{5-8}
$$

> **Symbol Gloss**: Retaining Eq. (5-7) units—$t_{\mathrm{LM}}, t_{\mathrm{dec}}$ in milliseconds (`ms`) and $f_r$ in Hertz (`Hz`)—dividing the numerator by `1000` converts per-chunk compute into seconds before dividing by newly emitted audio duration $N_{\mathrm{chunk}}/f_r$ (`s`). Playback avoids buffer underruns only when $\mathrm{RTF}_{\mathrm{steady}} < 1$.

> **30-Second Hand Calculation & Strict Protocol Separation (Must Read)**: Engineering reports must never mix **official measured protocols** with **pedagogical breakdowns**:
>
> - **Official Anchor 1 (Qwen3-TTS-12Hz, `arXiv:2601.15621` Table 2)**: Internal vLLM V0 single-stream measurement records `0.6B` TTFA **`97 ms = 93 ms` (LM TTFP) + `4 ms` (causal decode)** and `1.7B` **`101 ms = 97 + 4 ms`** (zero decoder lookahead, 4-frame = `320 ms` packet payload; keep packet duration separate from startup compute latency; vLLM-Omni H100/H200 reaches `64 ms`).
> - **Official Anchor 2 (CosyVoice 2, `arXiv:2412.10117`)**: Officially measured at `~150 ms` under 2-token lookahead (`160 ms` algorithmic floor at 3-token lookahead)—not directly comparable to Qwen3-TTS's `97 ms` protocol. The `110 ms + 40 ms = 150 ms` split in the figure below is a pedagogical four-stage illustration calibrated to that `150 ms` total, not per-stage timings from the paper.
> - **Pedagogical Breakdown (`E05-04`)**: Summing Eq. (5-7) terms gives Qwen3-TTS pedagogical params $25 + 48 + 24 + 0 = \mathbf{97.0\ \mathrm{ms}}$, FireRedTTS-2 $50 + 60 + 22 + 8 = \mathbf{140.0\ \mathrm{ms}}$, CosyVoice 2/3 pedagogical breakdown (setting $N_{\mathrm{la}}=3$ under idealized concurrent step timing to match the `150 ms` total) $50 + (5+3)\times 7.5 + 30 + 10 = \mathbf{150.0\ \mathrm{ms}}$, vs. offline whole-sentence NAR waiting 24 tokens ($800\ \mathrm{ms}$) plus $260\ \mathrm{ms}$ ODE = $\mathbf{1{,}060.0\ \mathrm{ms}}$—streaming starts **`10.93×`** faster.

> **Failure Boundary**: Bidirectional whole-sentence attention ($N_{\mathrm{la}} \to T_y$) makes Eq. (5-7) scale linearly with sentence length, collapsing into offline mode. Conversely, shrinking $N_{\mathrm{chunk}} = 1$ to game TTFA while $t_{\mathrm{LM}} + t_{\mathrm{dec}} > 1000/f_r$ drives $\mathrm{RTF}_{\mathrm{steady}} > 1$, causing immediate stuttering right after the first syllable.

![Figure 5-SVG: Streaming TTS Time-to-First-Audio (TTFA) Waterfall Breakdown](../figures_en/svg/svg_ch05_ttfa_waterfall.svg)

**Three Questions to Read Figure 5-SVG**: (1) **What do the bar colors represent?** Panels `(a)` and `(b)` group Eq. (5-7) into two compute segments—indigo for text wait + LM first-chunk generation, amber for CFM / causal vocoder decode + OLA—followed by the green playback window and dashed teal background continuation compute (shorter than playback implies $\mathrm{RTF}_{\mathrm{steady}} < 1$), while the bottom brick-red bar exposes offline whole-sentence waiting. (2) **How do the two streaming protocols compare?** `Qwen3-TTS-12Hz (0.6B)` officially logs `97 ms (93 + 4)` emitting a 4-frame `320 ms` zero-lookahead packet, whereas `CosyVoice 2` logs `~150 ms` at 2-token lookahead (drawn as a pedagogical `110 ms + 40 ms` split matching `E05-04`, `200 ms` first packet, rather than per-stage paper measurements) under different lookahead boundaries. (3) **Why does offline NAR take `1,060 ms`?** The bottom brick-red wait burns `800 ms` waiting for all 24 text tokens before `260 ms` of ODE integration (`7.1×–10.9×` slower).

<a name="sec-5-1-4"></a>

### 5.1.4 Visual Walkthrough & Section Failure Boundary

![Figure 30: AR TTS Exposure-Bias Entropy Collapse Loop Trap and Joint Temperature–Frame-Rate Instability Curves](../figures_en/fig30_ch06_ar_tts_entropy_loop.png)

**Three Questions to Read Figure 30**: (1) **Where do the green and red curves split in panel `(a)`?** Greedy/low-temperature decoding drops below the `1.1–2.6 nats` healthy corridor at step `46` and locks into a `< 0.25 nats` repetition attractor, whereas RAS + Top-$p$ stays inside the corridor throughout. (2) **Why is panel `(b)` U-shaped?** Low temperature triggers loops, high temperature triggers skips, leaving a sweet spot around $T_{\mathrm{temp}} \in [0.65, 0.95]$. (3) **What does the vertical gap across frame rates prove?** At $T_{\mathrm{temp}} = 0.8$, low-rate `12.5 Hz` multi-codebook AR suffers only `0.70%` instability vs. `1.26%` at `25 Hz` and `2.09%` at `75 Hz`—fewer autoregressive steps accumulate less exposure bias.

> **Section Failure Boundary**: When users barge in mid-sentence during repeated digit strings, AR audio buffers alone cannot tell which exact word reached the listener's ear. `AFTER` (`arXiv:2612.21839`) adds GMM-HMM alignment tracking on frozen AR TTS, yet dialogue state rollback must still anchor to the client playback clock defined in [Chapter 10 §10.3.2](10_voice-agent-engineering.md#sec-10-3-2).

---

<a name="sec-5-2"></a>

## 5.2 Non-Autoregressive Flow Matching & Masked TTS: OT-CFM, Sway Sampling & Dual-CFG (SSOT)

If autoregressive TTS speaks one syllable at a time, whole-sentence non-autoregressive (NAR) TTS sets total duration up front and sculpts random white noise into a full spectrogram in parallel along a smooth velocity field. Note two caveats: fixing total frame count does not automatically eliminate local syllable repetition or skips, and block-autoregressive hybrids like `LongCat-AudioDiT2-AR-2.5B` render flow matching inside blocks while conditioning on past blocks, so streaming depends on cross-block lookahead.

<a name="sec-5-2-1"></a>

### 5.2.1 Physical & Information-Theoretic Intuition: Straight Flows, DiT & Front-Loaded Grids

**Optimal-Transport Conditional Flow Matching (OT-CFM, Lipman et al., `arXiv:2210.02747`)** connects every noise draw $\mathbf{x}_0$ and target Mel spectrogram $\mathbf{x}_1$ with a straight, constant-velocity path. Because the target is unknown at inference, many conditional lines cross the same point early on ($\tau \approx 0$, the multi-phoneme "intersection"), curving the learned marginal velocity field near $\tau = 0$ before straightening out as $\tau \to 1$ once the mode commits—the exact physical reason **Sway Sampling** concentrates finite steps near $\tau = 0$.

> **Micro-Bridge (DiT & Masked Parallel Generation)**: Two network templates dominate this section. **Diffusion Transformers (DiT)** replace convolutional U-Nets with bidirectional Transformers predicting continuous velocities via **Adaptive Layer Norm (AdaLN-Zero)** conditioned on flow time $\tau$ and text/timbre ([Chapter 8 §8.1](08_music-sfx-av-generation.md#sec-8-1)). **Masked Parallel Generation (MaskGCT)** iteratively unmasks the highest-confidence discrete tokens across $R$ rounds on a cosine schedule (continuous-time absorbing discrete diffusion theory lives in [Chapter 17 §17.3](17_continuous-and-diffusion-audio-lm.md#sec-17-3)).

![Figure 92: Optimal-Transport Conditional Flow Matching Straight Paths vs. Curved Diffusion Paths & CFG Geometry](../figures_en/fig92_concept_otcfm_vs_diffusion.png)

**Three Questions to Read Figure 92**: (1) **Why does classical diffusion need dozens of steps on the left?** Large Euler tangent steps overshoot high-curvature bends off the data manifold. (2) **Why does center OT-CFM need far fewer steps?** Straight conditional paths $\mathbf{x}_\tau = (1-\tau)\mathbf{x}_0 + \tau\mathbf{x}_1$ maintain constant velocity, straightening transport geometry. (3) **Where does right CFG point?** Starting from unconditional velocity $\mathbf{v}_u$, it extrapolates along the conditional increment $\mathbf{v}_c - \mathbf{v}_u$ to sharpen phonetic and speaker contrast.

<a name="sec-5-2-2"></a>

### 5.2.2 2026-12 Non-Autoregressive & Ultra-Light Edge Anchors

From 2023 to 2026, NAR and edge TTS advanced along three axes: straightening flows into few-step distillation, removing explicit phoneme aligners, and shrinking total download sizes down to `11.5 MB` (decimal). Five milestone anchors follow (earlier StyleTTS 2 / Voicebox / E2-TTS / SoundStorm / Supertonic / NeuTTS lineage and licenses live in [`ecosystem.html`](../site_en/ecosystem.html)):

| Representative Model (Release & License) | Paradigm & Core Mechanism | Steps / Speed & Scale | Key Measured Anchors & Compliance |
|---|---|---|---|
| **LongCat-AudioDiT2** (`2026-12`, **MIT**) | NAR 3.5B / Block-AR 2.5B DiT + **NFT + DMDR 2-step distillation** | **2 steps** at **`33.6× RTFx`** | Seed-TTS-Eval `ZH CER 1.08%`, `ZH SIM-o 0.822`, `EN WER 1.31%`, `ZH-Hard 5.01%` |
| **F5-TTS** (`2410.06885`, `L05` NC weights) / **Matcha-TTS** (MIT) | ConvNeXt V2 + DiT + **Sway Sampling** / MAS + 1D U-Net | F5 default 32 NFE; ZipVoice-Distill 4 NFE (`23.7×` faster) | F5-TTS `EN 1.83% / ZH 1.56%`; weights inherit Emilia CC-BY-NC-4.0 |
| **Chatterbox-Flash** (`2605.30748`, MIT lineage) / **MaskGCT** | Prior-calibrated block diffusion / 2-stage cosine masked tokens | Chatterbox-Flash **8-step** streaming block diffusion | EN WER `1.96%` (streaming `1.73%`, UTMOS `4.09`); alignment-free |
| **Gradium Phonon** (`2026-12-15`) | Ultra-light edge synthesis (`4.5M / 6.8M / 13M` + `2.7M` codec) | Download size down to **`11.5 MB`** (decimal), 15 languages | Built for browsers, wearables, and MCU storage envelopes |
| **KittenTTS 2** (`L22`) / **Kokoro-82M** (**Apache-2.0**) | `1.6-bit` ternary 1.7B (16 langs, 115 voices) / 82M feedforward | Far faster than real time on CPU, zero ODE loops | **License alert**: `KittenTTS 2` uses Stellon Labs Community License (`<$1M` rev); use `Kokoro-82M` for zero-risk commercial baseline |

<a name="sec-5-2-3"></a>

### 5.2.3 Zero-Skip Derivations: OT-CFM, ODE Solvers, Sway Sampling & Dual-CFG

Following global notation `N2` and `N5`, continuous flow time is $\tau \in [0, 1]$ and CFG scale is $w_{\mathrm{cfg}}$ ($w_{\mathrm{cfg}}=0$ unconditional, $w_{\mathrm{cfg}}=1$ standard conditional, $w_{\mathrm{cfg}}>1$ sharpened extrapolation). **Figure 147** maps the three-stage inference workflow—masked conditioning, Sway time grid, and CFG steering:

![Figure 147: Three-Stage Modern Flow-Matching TTS Inference: Masked Context Conditioning, Sway Sampling & CFG Velocity Steering](../figures_en/fig147_concept_masked_otcfm_sway_cfg.png)

**Three Questions to Read Figure 147**: (1) **How does stage ① preserve timbre without fine-tuning?** Left reference Mel frames are tagged $m=0$ and passed intact as context, while loss backpropagates only over right-hand target noise frames $m=1$. (2) **How do stage ②'s time ticks shift?** `Sway (s=-1)` packs over half of all nodes into early $\tau < 0.30$ to stabilize early mode-splitting turns. (3) **Why does stage ③'s red dashed arrow exit the safe zone?** Pushing $w_{\mathrm{cfg}} \gg 3$ linearly extrapolates formants along $\mathbf{v}_c - \mathbf{v}_u$ into the pink overshoot distortion region.

#### Core Equation 5: OT-CFM Straight Conditional Path & Constant Target Velocity (`E05-05`)

Given Gaussian noise $\mathbf{x}_0 \sim \mathcal{N}(\mathbf{0}, \mathbf{I})$, target acoustic matrix $\mathbf{x}_1 \in \mathbb{R}^{L \times D}$, and a tiny terminal noise floor $\sigma_{\min} \ll 1$ (typically $10^{-4}$, preventing a degenerate zero-variance Dirac singularity at $\tau=1$), the OT conditional path and constant velocity are:

$$
\psi_\tau(\mathbf{x}_0 \mid \mathbf{x}_1) = \bigl(1 - (1 - \sigma_{\min})\tau\bigr)\mathbf{x}_0 + \tau \mathbf{x}_1, \qquad \mathbf{u}_\tau(\mathbf{x}_0 \mid \mathbf{x}_1) = \frac{\mathrm{d}\psi_\tau}{\mathrm{d}\tau} = \mathbf{x}_1 - (1 - \sigma_{\min})\mathbf{x}_0 \tag{5-9}
$$

| Symbol | Role | Plain-English Meaning | Dimension / Units & Range |
|---|---|---|---|
| $\tau$ | Input | Continuous flow-matching time ($0$ pure noise, $1$ clean spectrogram) | Scalar, $\tau \in [0, 1]$ |
| $\mathbf{x}_0,\; \mathbf{x}_1$ | Input / Target | Initial Gaussian noise and target Mel / latent frame matrix | $\mathbb{R}^{L \times D}$ ($L$ frames, $D$ channels) |
| $\sigma_{\min}$ | Control | Minimal terminal standard deviation ensuring strictly positive path variance | Positive scalar, typically $10^{-4}$ |
| $\psi_\tau,\; \mathbf{u}_\tau$ | State / Target | Noisy interpolant at time $\tau$ and constant conditional velocity target | $\mathbb{R}^{L \times D}$ |

> **30-Second Hand Calculation**: Take frame 2 of `E05-05` with $\mathbf{x}_0 = [0.2, -0.6]^\top$, $\mathbf{x}_1 = [1.4, 0.8]^\top$, $\sigma_{\min} = 10^{-4}$, and $\tau = 0.5$. With weight $1 - 0.9999\times 0.5 = 0.50005$, the midpoint state is $\psi_{0.5} = 0.50005[0.2,-0.6]^\top + 0.5[1.4,0.8]^\top = \mathbf{[0.80001,\, 0.09997]^\top}$, and the constant target velocity is $\mathbf{u} = [1.4, 0.8]^\top - 0.9999[0.2, -0.6]^\top = \mathbf{[1.20002,\, 1.39994]^\top}$.

> **Failure Boundary**: Individual conditional paths are straight, but $\mathbf{x}_1$ is unknown at inference. Where countless phoneme and speaker paths intersect, their marginal average velocity still curves, preventing high-fidelity 1-step Euler synthesis without distillation.

#### Core Equation 6: Masked OT-CFM Speech Infilling Objective (`E05-05`)

For zero-shot cloning, apply a binary frame mask $\mathbf{m}_{\mathrm{bin}} \in \{0, 1\}^L$ ($m_\ell = 0$ keeps prompt timbre frames, $m_\ell = 1$ marks frames to generate). The velocity network takes noisy $\psi_\tau$, time $\tau$, text condition $\mathbf{c}$, and unmasked prompt $(1-\mathbf{m}_{\mathrm{bin}})\odot\mathbf{x}_1$, computing MSE strictly over generated frames:

$$
\mathcal{L}_{\mathrm{OT\text{-}CFM}}(\theta) = \mathbb{E}_{\tau \sim \mathcal{U}[0,1],\, \mathbf{x}_0,\, (\mathbf{x}_1, \mathbf{c})}\!\left[\frac{1}{\|\mathbf{m}_{\mathrm{bin}}\|_1 D} \Bigl\| \mathbf{m}_{\mathrm{bin}} \odot \Bigl(\mathbf{v}_\theta\bigl(\psi_\tau, \tau, \mathbf{c}, (1-\mathbf{m}_{\mathrm{bin}})\odot\mathbf{x}_1\bigr) - \mathbf{u}_\tau\Bigr) \Bigr\|_F^2 \right] \tag{5-10}
$$

| Symbol | Role | Plain-English Meaning | Dimension / Units & Range |
|---|---|---|---|
| $\mathbf{m}_{\mathrm{bin}}$ | Control | Binary frame mask ($0$ intact prompt, $1$ active loss region) | $\{0, 1\}^L$, active frames $\Vert \mathbf{m}_{\mathrm{bin}}\Vert _1 = \sum_\ell m_\ell \ge 1$ |
| $\odot,\; \Vert \cdot\Vert _F$ | Operator | Feature-broadcast elementwise product and Frobenius norm | Broadcast to $L \times D$; $\Vert \mathbf{A}\Vert _F^2 = \sum_{\ell,d} A_{\ell,d}^2$ |
| $\mathbf{c},\; \mathcal{U}[0,1]$ | Input | Text/phoneme/semantic conditioning; uniform flow-time distribution | Feature tensor; $\tau \in [0, 1]$ |
| $\mathbf{v}_\theta(\cdot)$ | Target | Instantaneous velocity field predicted by the neural network | $\mathbb{R}^{L \times D}$ |
| $\mathcal{L}_{\mathrm{OT\text{-}CFM}}$ | Target | Masked conditional flow-matching MSE over active frames only | Non-negative scalar |

> **30-Second Hand Calculation**: On `E05-05` ($L=4, D=2$, $\mathbf{m}_{\mathrm{bin}} = [0, 0, 1, 1]$, $\|\mathbf{m}_{\mathrm{bin}}\|_1 D = 4$), predicted velocities `[1.0, 1.2]` and `[-0.6, 0.8]` on frames 2 and 3 vs. targets `[1.20002, 1.39994]` and `[-0.50003, 0.70004]` sum to squared error `0.099970`, giving masked loss `0.099970 / 4 =` **`0.024993`**. Perturbing prompt frames to `-100.0` changes loss by exactly **`0.0`**, and analytic gradient `-0.10001` at `(2, 0)` matches finite difference to $3.24 \times 10^{-12}$.

> **Failure Boundary**: By $L^2$ conditional-expectation orthogonality (Lipman et al. Theorem 2), regressing straight conditional velocities shares exact gradients with the true curved marginal velocity; however, overly small mask ratios turn the model into a short gap-filler unable to synthesize full utterances. Alignment-guided pipelines (like Matcha-TTS) separately use Monotonic Alignment Search (MAS) and rounded prefix-sum durations to bound total duration error within half a frame.

<details data-pdf-mode="open-compact"><summary>Derivation Proof: Closed-Form Multimodal GMM Marginal Velocity & Intersection Tug-of-War (Eq. 5-11, E05-06)</summary>

Consider a multimodal Gaussian mixture target $p_1(\mathbf{x}_1) = \sum_{m=1}^{M} \pi_m \mathcal{N}(\boldsymbol{\mu}_m, \sigma_1^2 \mathbf{I})$, where $M$ is component count ($M = 4$ 2D vowel clusters in `E05-06`), $\pi_m \ge 0$ ($\sum_m \pi_m = 1$) are mixture weights, $\boldsymbol{\mu}_m \in \mathbb{R}^D$ are means, and $\sigma_1 > 0$ is shared isotropic standard deviation.

Under OT interpolation $\mathbf{X}_\tau = a_\tau \mathbf{X}_0 + \tau \mathbf{X}_1$ with $a_\tau = 1 - (1-\sigma_{\min})\tau$, component $m$ yields $\mathbf{X}_\tau \mid m \sim \mathcal{N}(\tau\boldsymbol{\mu}_m,\, s_\tau^2\mathbf{I})$ where $s_\tau^2 = a_\tau^2 + \tau^2\sigma_1^2$.

Since $\mathrm{Cov}(\mathbf{X}_0, \mathbf{X}_1 \mid m) = \mathbf{0}$, $\mathrm{Cov}(\mathbf{U}, \mathbf{X}_\tau \mid m) = [\tau\sigma_1^2 - (1-\sigma_{\min})a_\tau]\mathbf{I}$. Weighting Gaussian conditional expectations by posterior responsibilities $p(m \mid \mathbf{x}, \tau)$ yields the exact closed-form marginal velocity field $\mathbf{v}_\tau(\mathbf{x})$:

$$
\begin{aligned}
p(m \mid \mathbf{x}, \tau) &= \frac{\pi_m \exp\!\left(-\|\mathbf{x} - \tau \boldsymbol{\mu}_m\|_2^2 / (2 s_\tau^2)\right)}{\sum_{j=1}^{M} \pi_j \exp\!\left(-\|\mathbf{x} - \tau \boldsymbol{\mu}_j\|_2^2 / (2 s_\tau^2)\right)}, \\
\mathbf{v}_\tau(\mathbf{x}) &= \sum_{m=1}^{M} p(m \mid \mathbf{x}, \tau)\,\mathbb{E}\!\left[\mathbf{X}_1 - (1-\sigma_{\min})\mathbf{X}_0 \;\middle|\; \mathbf{X}_\tau = \mathbf{x},\, m\right] \\
&= \sum_{m=1}^{M} p(m \mid \mathbf{x}, \tau)\left[\boldsymbol{\mu}_m + \frac{\tau \sigma_1^2 - (1-\sigma_{\min}) a_\tau}{s_\tau^2}(\mathbf{x} - \tau \boldsymbol{\mu}_m)\right]
\end{aligned} \tag{5-11}
$$

**1D intersection check**: For symmetric modes $\mu_1 = -2, \mu_2 = +2$ ($\pi_1=\pi_2=0.5, \sigma_1 = \sigma_{\min} = 0$), at $(\tau=0, x=0.2)$ both posteriors split `0.5 / 0.5`, cancelling $\pm 2$ pulls down to net velocity `-0.2000`. By $(\tau=0.5, x=0.5)$, the right posterior surges to $e^4 / (1+e^4) \approx 0.9820$ and net velocity bends sharply to `+2.8561`—two straight lines average into a curve whose sharpest turn sits early in time.

</details>

#### Core Equation 7: First-Order Euler & Second-Order Midpoint (RK2) ODE Integrators (`E05-06`)

At inference, integrate the guided velocity $\tilde{\mathbf{v}}_\theta$ across a discrete time grid $0 = \tau_0 < \tau_1 < \dots < \tau_N = 1$ ($\Delta\tau_k = \tau_{k+1} - \tau_k$) from noise to spectrogram. Euler takes one tangent step from the start; Midpoint probes halfway to sample the midpoint slope before taking the full step:

$$
\begin{aligned}
\mathrm{Euler:}\quad & \mathbf{x}_{k+1} = \mathbf{x}_k + \Delta\tau_k\,\tilde{\mathbf{v}}_\theta(\mathbf{x}_k, \tau_k), \\
\mathrm{Midpoint:}\quad & \mathbf{x}_{k+1/2} = \mathbf{x}_k + \frac{\Delta\tau_k}{2}\,\tilde{\mathbf{v}}_\theta(\mathbf{x}_k, \tau_k), \\
& \mathbf{x}_{k+1} = \mathbf{x}_k + \Delta\tau_k\,\tilde{\mathbf{v}}_\theta\!\left(\mathbf{x}_{k+1/2},\, \tau_k + \frac{\Delta\tau_k}{2}\right)
\end{aligned} \tag{5-12}
$$

| Symbol | Role | Plain-English Meaning | Dimension / Units & Range |
|---|---|---|---|
| $\tau_k,\; \Delta\tau_k$ | Control | Grid node $k$ and step size $\tau_{k+1} - \tau_k$ | $[0, 1]$, $\sum_{k=0}^{N-1} \Delta\tau_k = 1$ |
| $\mathbf{x}_k,\; \mathbf{x}_{k+1/2}$ | State | Acoustic state at step $k$ and midpoint trial state | $\mathbb{R}^{L \times D}$ |
| $\tilde{\mathbf{v}}_\theta(\cdot)$ | State | CFG-guided velocity evaluation | $\mathbb{R}^{L \times D}$ |
| $N,\; \mathrm{NFE}$ | Control | Discrete solver steps and total neural function evaluations | With 2-pass CFG: Euler $\mathrm{NFE}=2N$, Midpoint $\mathrm{NFE}=4N$ |

> **30-Second Hand Calculation**: On curved scalar ODE $\dot{x} = x,\ x(0)=1$ (exact $x(1) = e \approx 2.7183$) in 1 step: Euler lands at $1 + 1\times 1 = \mathbf{2.000}$ (error `0.718`); Midpoint probes $x_{0.5} = 1.5$ and uses slope $1.5$ to reach $1 + 1\times 1.5 = \mathbf{2.500}$ (cutting error `> 3×` to `0.218`). On `E05-06`'s curved 2D four-vowel flow at equal `NFE = 32` budget (2-pass CFG), $N=8$ Midpoint achieves **`0.005540`** RMSE—**`12.66×`** tighter than $N=16$ Euler (`0.070153`), with empirical convergence orders `1.965` vs. `0.971`.

> **Failure Boundary**: Under ultra-low distilled budgets ($1\text{–}2$ NFE), Midpoint's double evaluation halves step count; switch to few-step consistency/distribution-matching distillation (`LongCat-AudioDiT2` 2-step or [Chapter 14](14_streaming-serving-edge.md) MeanFlow). For CosyVoice 2/3-style streaming, training randomly mixes chunk-causal masks so inference integrates ODEs only over the new window $(N_{\mathrm{chunk}} + N_{\mathrm{la}})$.

#### Core Equation 8: F5-TTS Sway Sampling Non-Uniform Time Warp (`E05-07`)

Because multimodal turns concentrate near $\tau \approx 0$, inference can warp uniform parameter $u \in [0, 1]$ into a front-loaded grid with zero retraining via F5-TTS's single-parameter cosine warp (`arXiv:2410.06885`):

$$
f_{\mathrm{sway}}(u; s) = u + s\left(\cos\!\left(\frac{\pi}{2} u\right) - 1 + u\right), \qquad u \in [0, 1] \tag{5-13}
$$

| Symbol | Role | Plain-English Meaning | Dimension / Units & Range |
|---|---|---|---|
| $u$ | Input | Uniform grid parameter (e.g., $k / N$) | Scalar, $u \in [0, 1]$ |
| $s$ | Control | Warp coefficient (negative front-loads early steps, positive back-loads) | Valid monotonic domain $s \in [-1,\, 2/(\pi-2)] \approx [-1, 1.7519]$ |
| $f_{\mathrm{sway}}(u; s)$ | Target | Warped non-uniform flow-time node $\tau_k$ | Exact endpoints $f(0)=0,\ f(1)=1$ |

> **30-Second Hand Calculation**: At the paper default $s = -1.0$, Eq. (5-13) simplifies to $f_{\mathrm{sway}}(u; -1) = 1 - \cos(\frac{\pi}{2}u)$. For $N = 8$ steps, the first step shrinks from $u_1 = 1/8 = \mathbf{0.125}$ down to $1 - \cos(\pi/16) = \mathbf{0.01921}$, doubling the share of 7 interior nodes inside early window $\tau \in (0, 0.30)$ from `2/7` (`28.57%`) to `4/7` (**`57.14%`**). On `E05-07`'s wide four-vowel flow, 8-step Euler endpoint error drops **`7.04%`** for free (`0.36503 → 0.33934`).

> **Failure Boundary**: Setting $s < -1$ makes the initial derivative $1 + s < 0$, illegally reversing flow time. If a target domain's curvature unusually clusters near $\tau \to 1$, negative $s$ widens final steps and amplifies high-frequency truncation error—always ablate against uniform grids at matched NFE on new models.

<details data-pdf-mode="open-compact"><summary>Derivation Proof: First Derivative of Sway Sampling and Non-Reversing Monotonic Domain (Eq. 5-14, E05-07)</summary>

Differentiating Eq. (5-13) with respect to $u$ gives:

$$
f'_{\mathrm{sway}}(u; s) = 1 + s\left(1 - \frac{\pi}{2}\sin\!\left(\frac{\pi}{2} u\right)\right) \tag{5-14}
$$

On $u \in [0, 1]$, $g(u) = 1 - \frac{\pi}{2}\sin(\frac{\pi}{2}u)$ decreases strictly over $[1 - \frac{\pi}{2},\, 1] \approx [-0.5708,\, 1]$. Ensuring $f'_{\mathrm{sway}}(u; s) \ge 0$ everywhere requires: for $s \le 0$ (minimum at $u=0$), $1 + s \ge 0 \iff s \ge -1$; for $s > 0$ (minimum at $u=1$), $1 + s(1 - \frac{\pi}{2}) \ge 0 \iff s \le \frac{2}{\pi - 2} \approx 1.7519$. Derivatives vanish only at boundary points and stay strictly positive inside $(0, 1)$, guaranteeing strictly increasing grids (check floating-point collisions at extreme $N$). Setting $s = 0$ recovers the uniform grid.

</details>

#### Core Equation 9: Classifier-Free Guidance (CFG) Extrapolation & Formant Overshoot (`E05-08`)

Using plain conditional velocity $\mathbf{v}_\theta(\mathbf{x}_\tau, \tau, \mathbf{c})$ often yields muffled articulation due to training-data ambiguity. Classifier-Free Guidance (Ho & Salimans, `arXiv:2207.12598`) extrapolates past the conditional prediction along the conditional-minus-unconditional difference vector:

$$
\tilde{\mathbf{v}}_\theta(\mathbf{x}_\tau, \tau, \mathbf{c}) = (1 - w_{\mathrm{cfg}})\,\mathbf{v}_\theta(\mathbf{x}_\tau, \tau, \varnothing) + w_{\mathrm{cfg}}\,\mathbf{v}_\theta(\mathbf{x}_\tau, \tau, \mathbf{c}) = \mathbf{v}_\theta(\mathbf{x}_\tau, \tau, \varnothing) + w_{\mathrm{cfg}}\bigl(\mathbf{v}_\theta(\mathbf{x}_\tau, \tau, \mathbf{c}) - \mathbf{v}_\theta(\mathbf{x}_\tau, \tau, \varnothing)\bigr) \tag{5-15}
$$

| Symbol | Role | Plain-English Meaning | Dimension / Units & Range |
|---|---|---|---|
| $\mathbf{v}_\theta(\cdot, \mathbf{c}),\; \mathbf{v}_\theta(\cdot, \varnothing)$ | State | Text/timbre-conditioned velocity vs. condition-dropped unconditional velocity | $\mathbb{R}^{L \times D}$, two forward passes |
| $w_{\mathrm{cfg}}$ | Control | CFG guidance scale (open-source `cfg_strength` $= w_{\mathrm{cfg}} - 1$) | Real scalar; sweet spot $w_{\mathrm{cfg}} \in [2.0, 3.0]$ |
| $\tilde{\mathbf{v}}_\theta$ | Target | Guided velocity passed into the ODE solver | $\mathbb{R}^{L \times D}$ |

> **30-Second Hand Calculation**: Suppose a 1D crisp vowel sits at `1.0`, unconditional velocity is $v_u = 0.2$, and ambiguity-damped conditional velocity is $v_c = 0.8$ (gap $0.6$). $w_{\mathrm{cfg}} = 1.0$ stops short at `0.8` (muffled); $w_{\mathrm{cfg}} = 4/3$ hits $0.2 + \frac{4}{3}\times 0.6 = \mathbf{1.0}$ dead-on; cranking $w_{\mathrm{cfg}} = 8.0$ blasts to $0.2 + 8\times 0.6 = \mathbf{5.0}$, overshooting the envelope. `E05-08` reproduces the full U-curve on a 40%-ambiguous 2D formant flow: $w_{\mathrm{cfg}} = 2$ lands closest (`0.0179`, zero clipping), whereas $w_{\mathrm{cfg}} = 8$ rebounds to error `0.4990`, `+2.58 dB` energy boost, and **`47.06%`** clipping.

> **Failure Boundary**: Standard two-pass CFG doubles inference compute. Past $w_{\mathrm{cfg}} > 3.5$ (`cfg_strength > 2.5`), extrapolation pushes $F_1/F_2/F_3$ formant ridges past vocal-tract dynamics and `0 dBFS` vocoder ceilings, creating harsh metallic buzz and clipping.

#### Core Equation 10: MegaTTS 3 Decoupled Dual-CFG (`E05-08`)

A single scalar $w_{\mathrm{cfg}}$ couples pronunciation clarity and speaker accent, creating a tug-of-war between heavy accent and slurred words. MegaTTS 3 (`arXiv:2502.18924`) splits conditioning into text $\mathbf{c}_{\mathrm{txt}}$ and timbre $\mathbf{c}_{\mathrm{spk}}$ with independent knobs:

$$
\tilde{\mathbf{v}}_\theta = \mathbf{v}_\theta(\varnothing, \varnothing) + w_{\mathrm{txt}}\bigl(\mathbf{v}_\theta(\mathbf{c}_{\mathrm{txt}}, \varnothing) - \mathbf{v}_\theta(\varnothing, \varnothing)\bigr) + w_{\mathrm{spk}}\bigl(\mathbf{v}_\theta(\mathbf{c}_{\mathrm{txt}}, \mathbf{c}_{\mathrm{spk}}) - \mathbf{v}_\theta(\mathbf{c}_{\mathrm{txt}}, \varnothing)\bigr) \tag{5-16}
$$

| Symbol | Role | Plain-English Meaning | Dimension / Units & Range |
|---|---|---|---|
| $\mathbf{v}_\theta(\varnothing, \varnothing)$ | State | Pure unconditional base velocity (no text, no timbre) | $\mathbb{R}^{L \times D}$ |
| $\mathbf{v}_\theta(\mathbf{c}_{\mathrm{txt}}, \varnothing)$ | State | Text-only intermediate velocity (timbre dropped) | $\mathbb{R}^{L \times D}$ |
| $\mathbf{v}_\theta(\mathbf{c}_{\mathrm{txt}}, \mathbf{c}_{\mathrm{spk}})$ | State | Joint text-and-timbre conditional velocity | $\mathbb{R}^{L \times D}$ |
| $w_{\mathrm{txt}},\; w_{\mathrm{spk}}$ | Control | Independent clarity and timbre/accent guidance weights | Scalars; both `1` recovers joint velocity |

> **30-Second Hand Calculation**: Using `E05-08` velocities `[0.2, -0.1]`, `[1.0, -0.4]`, and `[1.3, -0.9]` with $w_{\mathrm{txt}} = 2.0, w_{\mathrm{spk}} = 3.0$: the text delta is `[0.8, -0.3]` and the speaker delta is `[0.3, -0.5]`, yielding $[0.2, -0.1]^\top + 2.0[0.8, -0.3]^\top + 3.0[0.3, -0.5]^\top = \mathbf{[2.7,\, -2.2]^\top}$.

> **Failure Boundary**: Dual-CFG demands three forward passes per ODE step (+50% compute over standard CFG), and training must drop $\mathbf{c}_{\mathrm{spk}}$ and $\mathbf{c}_{\mathrm{txt}}$ independently or the intermediate $\mathbf{v}_\theta(\mathbf{c}_{\mathrm{txt}}, \varnothing)$ query goes out of distribution and drifts timbre.

<div class="sim-embed-card" data-sim-src="../assets/readme/lab/lab03_flow_matching_ode.html?embed=1&lang=en" data-sim-title="Lab 3 / Sim-05 Interactive Lab: OT-CFM Straight Flow, 1–2 Step Distillation & CFG Formant Overshoot">
  <div class="sim-embed-bar">
    <div class="sim-embed-info">
      Lab 3 / Sim-05 Interactive Lab: OT-CFM Straight Flow, 1–2 Step Distillation &amp; CFG Formant Overshoot
      <span class="sim-embed-sub">Load on demand · Switch across five vector-field and few-step distillation presets, drag NFE and w_cfg sliders, and toggle both counterexamples to inspect drift and clipping audio</span>
    </div>
    <div class="sim-embed-actions">
      <button type="button" class="sim-activate-btn" aria-expanded="false">Expand Interactive Micro-Simulator</button>
      <a class="btn-link" href="../assets/readme/lab/lab03_flow_matching_ode.html?lang=en" target="_blank" rel="noopener">Open in new tab</a>
    </div>
  </div>
  <div class="sim-embed-stage"></div>
</div>

> **Lab 3 / Sim-05 Checkpoints** (offline link: [Lab 3 / Sim-05 Interactive Lab](../assets/readme/lab/lab03_flow_matching_ode.html?lang=en)): (1) At `NFE = 2 / 4 / 8`, switch between `OT-CFM Straight Path` and `Curved Diffusion (VP-SDE)` (or toggle Counterexample B: 2-step naive Euler collapse) to see how curvature amplifies discrete drift; (2) click `2-Step MeanFlow Distilled`, `LongCat-AudioDiT2 (2-Step)`, and `MeanFlowSE (1-NFE)` to see effective forward passes drop to `2 pass` and `1 pass`; (3) push $w_{\mathrm{cfg}}$ from `2.0` up to `8.0` (or toggle Counterexample A) with audio enabled to hear formant overshoot and metallic clipping firsthand (Sway grids and RK2 Midpoint are verified independently in zero-GPU scripts `E05-06 / E05-07`).

Meanwhile, the discrete NAR track **MaskGCT** (`arXiv:2409.00750`) eliminates explicit phoneme aligners by splitting synthesis into `T2S` (text-to-semantic) and `S2A` (semantic-to-acoustic), iteratively unmasking tokens along the cosine schedule $\gamma(r/R) = \cos(\frac{\pi r}{2R})$:

- **Slow early unmasking sets the skeleton**: Because cosine starts flat, the first two rounds lock only a handful of highest-confidence prosody anchors (`2 + 6 = 8` tokens out of $L=100, R=8$ in `E05-09`), avoiding early error cascades.
- **Fast late unmasking fills detail**: Once global context stabilizes, the final two rounds reveal `18 + 20 = 38` acoustic detail tokens in parallel—an almost `5×` front-to-back acceleration compared with uniform linear unmasking (`12–13`/round)—with zero autoregressive loops.

> **2026-12 Selection Summary**: For interactive real-time voice output, prioritize low-rate streaming AR (`Qwen3-TTS-12Hz`) or 2-step distilled flow matching (`LongCat-AudioDiT2`); for ultra-light edge deployment, weigh storage and commercial licensing across `Gradium Phonon`, `Kokoro-82M`, `Kyutai Pocket TTS`, and `KittenTTS 2`.

<a name="sec-5-2-4"></a>

### 5.2.4 Visual Walkthrough, Shared-Gain CFG Audio & 2026-12 Quantitative Frontier

![Figure 31: ODE Step–Error Convergence Across Vector Fields and Few-Step / CFG-Free Distillation Latency Compression](../figures_en/fig31_ch06_otcfm_nfe_tradeoff.png)

**Three Questions to Read Figure 31**: (1) **How do slopes diverge in panel `(a)`?** Curved diffusion + Euler decays at first-order $\mathcal{O}(1/N)$, Midpoint steepens to second-order $\mathcal{O}(1/N^2)$, and OT-CFM plus few-step distillation hits $10^{-2}$ in 1–2 steps. (2) **Which red line divides real-time from offline in panel `(b)`?** The `100 ms` TTFA line disqualifies 32-step curved diffusion (`434 ms`) and 16-step OT-CFM (`226 ms`). (3) **How do the bottom two bars drop below `31 ms`?** CFG-free distillation eliminates the second forward pass before 1–2 step flow distillation compresses ODE steps.

![Figure 32: Formant Log-Spectrum Amplification, High-Frequency Ripple & Alignment–Distortion Trade-off Across CFG 1 to 8](../figures_en/fig32_ch06_cfg_formant_overshoot.png)

**Three Questions to Read Figure 32**: (1) **Which line marks distortion danger in panel `(a)`?** The horizontal `0 dBFS` dashed ceiling marks vocoder full scale: $w_{\mathrm{cfg}} = 2.0$ stays crisp below the line, while $w_{\mathrm{cfg}} = 5.0 / 8.0$ breaches it with heavy `3–8 kHz` ripple. (2) **Where is panel `(b)`'s sweet spot?** Spectral alignment peaks in an inverted U while distortion climbs steeply past $w_{\mathrm{cfg}} > 2$, putting the balance around `1.5–2.5`. (3) **How do the audio demos relate to the plot?** The three real-speech modulated clips below layer spectral tilt and overdrive limiting to make overshoot audible rather than replaying a single formula.

> **Volume Safety Warning (Group B: CFG Overshoot Listening, Shared Gain `0.9565`)**: Lower playback volume before clicking `w8`. All three `16 kHz` mono WAVs from [`generate_ch06_audio.py`](../codes/chapters/ch06/examples/generate_ch06_audio.py) apply physical CFG spectral modulation and overdrive limiting to real speech (English female master `en_female_clean.wav`) at one shared export gain to expose the `+12.42 dB` loudness surge relative to `w3` and clipping honestly; compare against two real LibriVox speech clips (Public Domain Mark 1.0, [rv_002_50.wav](../assets/audio/real_voice/rv_002_50.wav) and [rv_002_80.wav](../assets/audio/real_voice/rv_002_80.wav)) for natural breathiness and smooth formant transitions:

| Audio File (2.40 s, Real Female Speech Master) | $w_{\mathrm{cfg}}$ | RMS / Peak (dBFS) | Clipping / HF Share ($\ge 2.4$ kHz) | Listening Cue |
|---|---|---|---|---|
| [ch06_cfg_w1_under.wav](../codes/chapters/ch06/audio/ch06_cfg_w1_under.wav) | $1.0$ | `-20.10` / `-3.74` | `0.00%` / `0.25%` | Blurred upper formants with soft low-pass rolloff |
| [ch06_cfg_w3_balanced.wav](../codes/chapters/ch06/audio/ch06_cfg_w3_balanced.wav) | $3.0$ | `-18.02` / `-1.90` | `0.00%` / `3.72%` | Crisp, natural formants, zero clipping—reference midpoint |
| [ch06_cfg_w8_overshoot.wav](../codes/chapters/ch06/audio/ch06_cfg_w8_overshoot.wav) | $8.0$ | **`-5.60`** / `-1.11` | **`14.36%`** / **`17.14%`** | `+12.42 dB` surge over `w3` with bright ringing and harsh `2.35×` overdrive clipping |

![Figure 33: Seed-TTS-Eval Zero-Shot Voice Cloning Intelligibility and Speaker-Similarity Pareto Frontier](../figures_en/fig33_ch06_seed_tts_frontier.png)

**Three Questions to Read Figure 33**: (1) **Why is the top-right corner best in panel `(a)`?** Both axes are inverted (further right means lower EN WER; higher up means lower ZH CER). (2) **Does scoring above human `SIM-o = 0.755` in panel `(b)` mean "more human"?** No—real speakers vary naturally across sentences, whereas models can overfit static prompt acoustics. (3) **What should we test once clean sets saturate?** Add `test-hard`, multilingual `CV3-Eval` (`2505.17589`), `InstructTTSEval` (`2506.16381`), `TTSDS2` (mean Spearman $\rho = 0.67$ across four domains, `2506.19441`), and blind **AA Voice Arena 2026-12**.

#### Table 5-1: Seed-TTS-Eval Zero-Shot Cloning Representative Anchors (EN `Whisper-large-v3` WER $\downarrow$ / ZH `Paraformer-zh` CER $\downarrow$ / `WavLM` `SIM-o` $\uparrow$)

| Representative Model (Scale & Track) | EN (WER / SIM-o) | ZH (CER / SIM-o) | `test-hard` CER | Provenance, License & Protocol |
|---|---|---|---|---|
| **Human (Reference Baseline)** | `2.14%` / `0.734` | `1.26%` / `0.755` | `N/A` | Official baseline; clean splits near saturation |
| **LongCat-AudioDiT2** (3.5B NAR, 2-step) | `1.31%` / `N/A` | `1.08%` / **`0.822`** | **`5.01%`** | `2026-12`, **MIT**, `33.6× RTFx` |
| **Qwen3-TTS-12Hz** (1.7B, discrete AR) | **`1.24%`** / `N/A` | `0.77%` / `N/A` | `N/A` | `2601.15621`, **Apache-2.0**, `101 ms` single-stream TTFA |
| **CosyVoice 3** (1.5B RL, AR + CFM) | `1.45%` / `0.695` | **`0.71%`** / `0.775` | `5.66%` | `2505.17589` Table 4 (**1.5B closed**; open `0.5B-2512` CV3-Eval `ZH 2.89% / EN 3.68%`) |
| **VoxCPM2** (2.0B, tokenizer-free 48k) | `1.84%` / **`0.753`** | `0.97%` / `0.795` | `8.13%` | `2606.06928`, **Apache-2.0**, detailed in Chapter 17 |

> **Additional Evaluation Boundaries (EmergentTTS-Eval & TTSDS2)**: `EmergentTTS-Eval` (`2505.23009`) is a static `2025-05` expressiveness baseline anchored at 50% win rate against retiring Alloy; full static matrices for `F5-TTS`, `Voxtral-4B-TTS`, `IndexTTS 2`, and `Fish Audio S2` CV3-Eval are archived in [`ecosystem.html`](../site_en/ecosystem.html) and [`reports/snapshots/2026-12.json`](../reports/snapshots/2026-12.json). Matched-panel `TTSDS2` listening places `F5-TTS` ($3.33\pm 0.14$), `MaskGCT` ($3.28\pm 0.14$), and `Fish Speech` ($3.24\pm 0.15$) inside overlapping confidence intervals—confirming why raw MOS cannot be compared across panels.

> **Section Failure Boundary**: Parallel OT-CFM and MaskGCT eliminate AR loops but depend on upfront frame-count prediction, where duration errors produce rushed or dragged cadence; two-pass CFG doubles compute, and $w_{\mathrm{cfg}} > 3.5$ or invalid Sway parameters trigger metallic clipping.

---

<a name="sec-5-3"></a>

## 5.3 Pre-TTS Text Hygiene: Spoken Rewriting, Polyphone G2P & Forbidden-Token Masking

Even after pushing acoustic CER below `1%`, more than half of embarrassing production incidents happen across the LLM-to-TTS boundary: reading `**important**` aloud as *"asterisk asterisk important"*, spelling raw Markdown table pipes and URLs for half a minute, or mispronouncing heteronyms (such as Mandarin *yínháng hángyè* misread as *xíngyè*). LLMs output **2D visual layout syntax**, whereas speech is an **un-rewindable 1D time stream**; unseen markup characters also trigger the §5.1 entropy spikes that cause skipped words.

<a name="sec-5-3-1"></a>

### 5.3.1 Three-Layer Defense in Depth: Spoken Alignment, Decoding Hard Masks & Two-Stage TN

Production Voice Agents place three guardrails ahead of the acoustic engine:

- **Upstream native spoken alignment**: `Ready to Speak` (Thonet et al., EMNLP 2026, `arXiv:2609.01246`) introduces CORA ordering and Recipe spoken-preference corpora so LLMs natively generate speakable phrasing instead of relying on brittle post-hoc stripping.
- **Midstream decoding hard gate (`forbidden_tokens`)**: Inside MiniCPM-o 4.5 (`2604.27393`) or vLLM, setting logits of `*`, `#`, `` ` ``, and `|` to $-\infty$ before every softmax gives a mathematical zero-leakage guarantee.
- **Downstream Non-Standard Word (NSW) normalization & streaming chunking**: Deterministic WFSTs (`WeTextProcessing`, counterpart to ASR-side post-processing-free CPPF `2309.07413`) expand dates, currency, percentages, and version numbers in microseconds, while context-ambiguous forms (`1/2` as fraction vs. date) fall back to few-shot neural `PolyNorm` (`2511.03080`, following GPT-TN `2309.13426`). Streaming chunkers often flush the first 8–15 characters for low TTFA, trading away trailing question marks and right-hand context needed for rising intonation and polyphone disambiguation.

<a name="sec-5-3-2"></a>

### 5.3.2 Core Mathematical Derivations: Exact Forbidden-Mask Renormalization & `g2pW` Candidate Masking

#### Core Equation 11: Decoding `forbidden_tokens` Masking & Exact Renormalization Identity (`E05-11`)

Let the raw token distribution be $P_{\mathrm{raw}}(k) = \exp(z_k / T_{\mathrm{temp}}) / Z_{\mathrm{raw}}$ with partition function $Z_{\mathrm{raw}} = \sum_{j=1}^{V} \exp(z_j / T_{\mathrm{temp}})$ and temperature $T_{\mathrm{temp}} > 0$, and let forbidden set $\mathcal{F}$ hold total raw probability mass $P_{\mathcal{F}} = \sum_{j \in \mathcal{F}} P_{\mathrm{raw}}(j) < 1$. Setting $\tilde{z}_j = -\infty$ for all $j \in \mathcal{F}$ renormalizes all legal spoken tokens in exact proportion:

$$
\begin{aligned}
P_{\mathrm{masked}}(k)
&= \frac{\exp(\tilde{z}_k / T_{\mathrm{temp}})}{\sum_{j \notin \mathcal{F}} \exp(z_j / T_{\mathrm{temp}}) + \sum_{j \in \mathcal{F}} \exp(-\infty)} \\
&= \frac{P_{\mathrm{raw}}(k)}{1 - P_{\mathcal{F}}}, \qquad P_{\mathrm{masked}}(j) = 0 \quad (\forall j \in \mathcal{F})
\end{aligned} \tag{5-17}
$$

| Symbol | Role | Plain-English Meaning | Dimension / Units & Range |
|---|---|---|---|
| $z_k,\; \tilde{z}_k$ | Input / State | Pre- and post-mask text logits for token $k$ | Reals; $\tilde{z}_j = -\infty$ for all $j \in \mathcal{F}$ |
| $\mathcal{F},\; P_{\mathcal{F}}$ | Control / State | Set of unspeakable forbidden tokens and their raw mass | $\mathcal{F} \subsetneq \{1,\dots,V\}$, $P_{\mathcal{F}} \in [0, 1)$ |
| $P_{\mathrm{raw}}(k),\; P_{\mathrm{masked}}(k)$ | State / Target | Single-step token probabilities before and after masking | $[0, 1]$; relative odds among legal tokens stay invariant |

> **30-Second Hand Calculation**: On `E05-11`'s 6-token vocabulary (spoken words `hello: 2.4`, `world: 1.8`, and four Markdown symbols `**: 3.1`, `#: 1.5`, ```` ```: 0.9 ````, `|: 1.2` at $T_{\mathrm{temp}} = 1.0$), the four forbidden symbols initially steal $P_{\mathcal{F}} = \mathbf{65.532\%}$, leaving `hello` at `22.255%`. Applying Eq. (5-17) zeroes all forbidden mass and lifts `hello` to $0.22255 / (1 - 0.65532) = \mathbf{64.566\%}$ (numerical error $5.55 \times 10^{-17}$), keeping the `hello`/`world` odds fixed at $e^{2.4}/e^{1.8} = e^{0.6}$.

> **Failure Boundary**: If an application simultaneously renders rich Markdown tables on screen or emits JSON tool calls, banning `*`, `#`, `{`, `}` on a single text stream breaks UI and tool execution—split into independent screen-display and speech-synthesis streams. Masking the entire vocabulary zeroes the denominator and must raise an explicit error rather than emitting `NaN`.

#### Core Equation 12: Mandarin Polyphone `g2pW` Candidate-Masked Weighted Softmax (`E05-12`)

Unconstrained classification over all 1,300+ tonal Mandarin syllables $\mathcal{P}_{\mathrm{all}}$ can predict dictionary-impossible readings in rare contexts. **`g2pW`** (`arXiv:2203.10430`) masks BERT contextual state $\mathbf{h}_i$ down to the legal candidate set $\mathcal{C}(c_i)$ of character $c_i$ weighted by character-specific priors $w_{c_i, p}$:

$$
P_{\mathrm{g2pW}}\!\left(p \;\middle|\; \mathbf{h}_i, c_i\right) = \frac{\mathbb{I}[p \in \mathcal{C}(c_i)]\, w_{c_i, p}\exp\!\left(\mathbf{u}_p^\top \mathbf{h}_i\right)}{\sum_{q \in \mathcal{C}(c_i)} w_{c_i, q}\exp\!\left(\mathbf{u}_q^\top \mathbf{h}_i\right)} \tag{5-18}
$$

| Symbol | Role | Plain-English Meaning | Dimension / Units & Range |
|---|---|---|---|
| $c_i,\; \mathbf{h}_i$ | Input | Position-$i$ character and its pretrained encoder context vector | Character, $\mathbb{R}^{d}$ |
| $\mathcal{C}(c_i)$ | Control | Dictionary-legal candidate pronunciations for character $c_i$ | $\mathcal{C}(c_i) \subseteq \mathcal{P}_{\mathrm{all}}$ |
| $\mathbb{I}[\cdot],\; p, q$ | Control / Index | Indicator function (`1` if true else `0`) and candidate syllable indices | $\{0, 1\}$; $p, q \in \mathcal{P}_{\mathrm{all}}$ |
| $w_{c_i, p},\; \mathbf{u}_p$ | Control / State | Character-conditioned prior weight and syllable classifier weight vector | $w_{c_i, p} \ge 0$, $\mathbb{R}^{d}$ |
| $P_{\mathrm{g2pW}}(p \mid \mathbf{h}_i, c_i)$ | Target | Constrained polyphone posterior probability | $[0, 1]$; illegal readings strictly `0` |

> **30-Second Hand Calculation**: On `E05-12`'s 6-syllable logits `[-0.5, 1.4, 2.2, 0.3, 3.6, -1.0]` (uniform $w = 1$), the Mandarin polyphone character *xíng/háng* permits only `{1: 'xíng', 2: 'háng'}`. Unconstrained softmax is hijacked by index `4` ($e^{3.6} \approx 36.60$), leaking **`74.85%`** mass onto illegal readings and mispredicting `4`. Eq. (5-18) zeroes all illegal readings and selects **`2` (`háng`, `69.00%`)** over `1` (`31.00%`).

> **Failure Boundary**: Unseen brand names or rare surnames (e.g., *Chóngqīng Tech* vs. *zhòng*, *Zhǎnglín Studio* vs. *cháng*) still cause neural G2P to revert to common priors. Production engines (CosyVoice 3, IndexTTS) add **hybrid inline phonetic overrides** (`E05-13`) that overwrite individual character phonemes while stripping display tags cleanly.

![Figure 108: Four-Stage Pre-TTS Text Hygiene Pipeline: Spoken Alignment, Forbidden-Token Masking, NSW Normalization & Polyphone Patching](../figures_en/fig108_concept_pre_tts_text_hygiene.png)

**Three Questions to Read Figure 108**: (1) **Which production glitches populate the left red box?** Reading asterisks aloud, spelling bare URLs, splitting `$1.5k` character by character, and mispronouncing heteronyms. (2) **In what sequence does the four-stage center pipeline run?** `forbidden_tokens` blocks markup first, followed by NSW expansion, homograph/polyphone disambiguation, and 4–8-word streaming chunking (8–15 characters in Chinese). (3) **What cross-chapter symmetry sits at bottom?** Chapter 4 `ASR Post-ITN` (spoken → written) and `Pre-TTS` (written → spoken) are exact inverses and should be audited as a matched pair.

---

<a name="sec-5-4"></a>

## 5.4 Paralinguistic Disentanglement, Multi-Speaker Podcasts & Voice Editing

Once a system speaks accurately, matches timbre, and avoids raw markup, advanced synthesis expands along three directions: **attribute disentanglement** separating what is said, who speaks, and how it is spoken; **multi-speaker podcast synthesis** capturing overlapping backchannels and prosodic convergence; and **zero-shot voice conversion & local editing** without full re-recording.

<a name="sec-5-4-1"></a>

### 5.4.1 Attribute Factorization & Paralinguistic Emotion Listening

Plain zero-shot cloning bundles timbre, emotion, and speaking rate into one prompt, so swapping to an excited reference often drags along a stranger's voice. **NaturalSpeech 3** (`arXiv:2403.03100`) uses **FACodec** with phoneme/$f_0$/speaker bottlenecks and gradient reversal to push content, prosody, and timbre into nearly orthogonal subspaces; **Vevo / Vevo2** (`2502.07243`, `2508.16332`, Emilia NC weights) achieves label-free style–timbre separation via self-supervised codebook bottlenecks. Experiment `E05-14` confirms that orthogonal factorization cuts cross-attribute linear predictability $R^2$ from `75.90%` down to **`3.81%`** (`94.98%` leakage reduction).

> **Listening Guide (Group A: Paralinguistic Emotion Comparison, Real English Speech Masters, Shared Gain `0.8854`)**: Lower volume before playback. All three `16 kHz` WAVs come from three distinct real English speakers (`en_female_clean.wav`, `en_expressive_fast.wav`, and `en_calm_slow.wav`), contrasting high/medium/low arousal through speaking rate, loudness, and spectral brightness (note that the `happy` clip comes from a lower-pitched speaker than the neutral female clip and expresses high arousal via `1.25×` brisk tempo, brighter `784.0 Hz` centroid, and `+1.01 dB` loudness):

| Audio File (16 kHz) | Duration / Rate | Measured $f_0$ | RMS / Peak (dBFS) | Listening Cue |
|---|---|---|---|---|
| [ch06_prosody_neutral.wav](../codes/chapters/ch06/audio/ch06_prosody_neutral.wav) | `2.40 s` / `1.00×` | `200.0 Hz` | `-18.78` / `-2.62` | Real neutral English female speech (`en_female_clean.wav`), steady pace (centroid `620.8 Hz`) |
| [ch06_prosody_happy_high_f0.wav](../codes/chapters/ch06/audio/ch06_prosody_happy_high_f0.wav) | `1.92 s` / `1.25×` | `158.4 Hz` | `-17.77` / `-1.41` | Real expressive fast speech (`en_expressive_fast.wav`), `25%` brisker, `+1.01 dB` louder, brighter spectrum (centroid `784.0 Hz`) |
| [ch06_prosody_sad_slow.wav](../codes/chapters/ch06/audio/ch06_prosody_sad_slow.wav) | `3.20 s` / `0.75×` | `92.5 Hz` | `-22.88` / `-5.39` | Real calm slow speech (`en_calm_slow.wav`), `3.20 s` slow cadence, `-4.10 dB` softer, darker timbre (centroid `408.0 Hz`) |

<a name="sec-5-4-2"></a>

### 5.4.2 Multi-Speaker Podcast Dialogue & Zero-Shot Local Voice Editing

Stitching single-sentence TTS clips with rigid `500 ms` pauses immediately sounds robotic. Natural dialogues exhibit **asymmetric Floor Transfer Offsets (FTO)** (`+150–250 ms` smooth turns vs. negative-FTO overlaps for backchannels and barge-ins), paralinguistic cues like laughs and sighs, and **cross-turn pitch entrainment** (the responder's $f_0$ drifts gently toward the prior speaker). **Sesame CSM**, **Dia / Dia2**, **FireRedTTS-2**, **MOSS-TTS (TTSD)**, and Chapter 17's **VibeVoice / VoxCPM2** ingest multi-turn text and audio into one unified context to coordinate overlaps and emotional continuity in a single pass.

![Figure 109: Multi-Speaker Podcast Dual-Track Negative-FTO Overlap Scheduling & Cross-Turn Pitch Entrainment](../figures_en/fig109_concept_podcast_dialogue_prosody.png)

**Three Questions to Read Figure 109**: (1) **Why does panel `(a)` sound stitched?** Tracks never overlap and $f_0$ jumps rigidly between `135 Hz` and `215 Hz`. (2) **What are the three shaded overlap zones in panel `(b)`?** A `-700 ms` backchannel, `-260 ms` laughter barge-in, and breath-in overlap, reaching `11.63%` total overlap (`E05-15`). (3) **How does the bottom entrainment curve stay warm without losing identity?** Entrainment factor $\alpha_{\mathrm{ent}} = 0.25$ nudges voices gently to `150 Hz` and `195 Hz` while keeping a clear `45 Hz` timbre margin.

For local retakes and voice conversion, two lineages specialize cleanly: **zero-shot Voice Conversion (VC)** spans training-free `kNN-VC` (MIT), cross-lingual `OpenVoice`, disentangled `Vevo`, and low-latency flow-matching `Seed-VC` (note `Seed-VC`'s strong-copyleft `GPL-3.0` license `L23`); **text/instruction voice editing** moves edited spans to sequence end in **VoiceCraft** (`2403.16973`, CPML non-commercial `L24`) so a causal Transformer attends bidirectionally before lossless re-insertion (`E05-16`), extended by **FluentEditor2** (`2410.03719`), watermark-aware **SSR-Speech** (`2409.07556`), and open **Step-Audio-EditX** (`2511.03601`, Apache-2.0, iterative emotion/laughter editing).

<details data-pdf-mode="open-compact"><summary>Derivation Proof: Attribute Orthogonality Probe, Podcast FTO/Entrainment Schedule & VoiceCraft Token Rearrangement (Eqs. 5-19 to 5-21)</summary>

**(1) Attribute factorization orthogonality and linear leakage probe (Eq. 5-19, `E05-14`)**: Given zero-mean, unit-variance standardized attribute matrices $\tilde{\mathbf{Z}}_a \in \mathbb{R}^{N \times d_a}$ and $\tilde{\mathbf{Z}}_b \in \mathbb{R}^{N \times d_b}$ over $N$ samples ($a, b \in \{\mathrm{content}, \mathrm{prosody}, \mathrm{timbre}\}$), define normalized cross-correlation Frobenius norm and ridge-probe explained variance $R^2$:

$$
\|\mathbf{R}_{ab}\|_F^{\mathrm{norm}} = \frac{1}{\sqrt{d_a d_b}}\left\|\frac{1}{N}\tilde{\mathbf{Z}}_a^\top \tilde{\mathbf{Z}}_b\right\|_F \in [0, 1], \qquad R^2(a \to b) = 1 - \frac{\|\tilde{\mathbf{Z}}_b - \tilde{\mathbf{Z}}_a \hat{\mathbf{W}}_{a\to b}\|_F^2}{\|\tilde{\mathbf{Z}}_b\|_F^2} \tag{5-19}
$$

where $\hat{\mathbf{W}}_{a\to b} = (\tilde{\mathbf{Z}}_a^\top \tilde{\mathbf{Z}}_a + \lambda N \mathbf{I})^{-1}\tilde{\mathbf{Z}}_a^\top \tilde{\mathbf{Z}}_b \in \mathbb{R}^{d_a \times d_b}$ (`E05-14` sets $\lambda = 10^{-4}$). Factorization reduces cross-correlation norm from `0.3741` to `0.0827` and linear $R^2$ from `0.7590` to `0.0381`.

**(2) Podcast FTO scheduling and cross-turn pitch entrainment (Eq. 5-20, `E05-15`)**: For 0-indexed turn $m$ with $N_{\mathrm{words},m}$ words, base rate $R_0$ (`words/s`), rate factor $\gamma_m > 0$, planned duration $D_m = 1000\cdot N_{\mathrm{words},m} / (R_0\gamma_m)$ (`ms`), offset $\mathrm{FTO}_m$ (`ms`, negative for overlap) relative to prior main turn end $t_{\mathrm{end}}^{\mathrm{prev}}$, and entrainment $\alpha_{\mathrm{ent}} \in [0, 0.35]$:

$$
t_{\mathrm{start}}^{(m)} = \max\!\left(0,\; t_{\mathrm{end}}^{\mathrm{prev}} + \mathrm{FTO}_m\right), \qquad f_0^{(m),\mathrm{eff}} = \begin{cases} (1 - \alpha_{\mathrm{ent}}) f_0^{(m),\mathrm{base}} + \alpha_{\mathrm{ent}} f_0^{\mathrm{prev},\mathrm{eff}}, & \text{if } m \ge 1 \text{ and } \mathrm{spk}_m \ne \mathrm{spk}_{\mathrm{prev}}, \\ f_0^{(m),\mathrm{base}}, & \text{otherwise} \end{cases} \tag{5-20}
$$

Boundary rule: turn $m=0$ and consecutive same-speaker turns ($\mathrm{spk}_m = \mathrm{spk}_{\mathrm{prev}}$) retain $f_0^{(m),\mathrm{base}}$; brief backchannels finishing before $t_{\mathrm{end}}^{\mathrm{prev}}$ do not overwrite the main-floor clock $t_{\mathrm{end}}^{\mathrm{prev}}$ or main-speaker anchor $(\mathrm{spk}_{\mathrm{prev}}, f_0^{\mathrm{prev},\mathrm{eff}})$.

**(3) VoiceCraft bidirectional causal rearrangement (Eq. 5-21, `E05-16`)**: Split codec grid $\mathbf{C} \in \mathbb{Z}^{T \times Q}$ ($T \ge 2$) across edit span $[a, b)$ into left context $\mathbf{L} = \mathbf{C}_{0:a}$, masked span $\mathbf{E} = \mathbf{C}_{a:b}$, and right context $\mathbf{R} = \mathbf{C}_{b:T}$, moving the edit span to sequence end so a causal Transformer generates variable-length replacement $\mathbf{E}_{\mathrm{new}} \in \mathbb{Z}^{T_{\mathrm{new}} \times Q}$:

$$
\tilde{\mathbf{C}}_{\mathrm{VC}} = \bigl[\,\mathbf{L},\; \langle\mathrm{MASK}\rangle,\; \mathbf{R},\; \langle\mathrm{MASK}\rangle,\; \mathbf{E}_{\mathrm{new}},\; \langle\mathrm{END}\rangle\,\bigr] \tag{5-21}
$$

Single-frame sentinels $\langle\mathrm{MASK}\rangle$ (`-1`) and $\langle\mathrm{END}\rangle$ (`-2`) delimit the gap and completion; stripping sentinels reinserts $\mathbf{E}_{\mathrm{new}}$ losslessly into final length $T - (b-a) + T_{\mathrm{new}}$.

</details>

<a id="sec-5-4-4"></a>

<details data-pdf-mode="open-compact"><summary>Advanced Track (§5.4.4): Computer-Assisted Pronunciation Assessment (CAPT), Segmentation-Free GOP-SF & Singing Quality (Eqs. 5-22 to 5-24)</summary>

Pronunciation scoring rests on recognition-alignment diagnostics and forms a shared ruler for both human language coaching and closed-loop TTS pronunciation QA. Classical forced-alignment **Goodness of Pronunciation (GOP)** relies on a half-open frame window $[t_1, t_2)$ ($0 \le t_1 < t_2 \le T$) over non-blank phoneme set $\mathcal{V}$, averaging natural log-posterior margins of target phoneme $p \in \mathcal{V}$ against each frame's strongest competitor $q \in \mathcal{V}$ (feature vector $\mathbf{x}_t$, units `nats`):

$$
\mathrm{GOP}_{\mathrm{FA}}(p;\, t_1, t_2) = \frac{1}{t_2 - t_1}\sum_{t=t_1}^{t_2-1}\left(\ln P(p \mid \mathbf{x}_t) - \max_{q \in \mathcal{V}} \ln P(q \mid \mathbf{x}_t)\right) \le 0 \tag{5-22}
$$

Learner tempo shifts easily misalign hard boundaries by 1–2 frames, causing $\mathrm{GOP}_{\mathrm{FA}}$ to falsely penalize accurate speech. Cao et al. (IEEE TASLP 2025, `arXiv:2507.16838`) proposed **Segmentation-Free CTC-GOP (`GOP-SF`)**: for length-$T$ features $\mathbf{X} = (\mathbf{x}_0,\dots,\mathbf{x}_{T-1})$ and blank-interleaved length-$S = 2U + 1$ target $\mathbf{y}'$, reuse the CTC log-domain forward $\alpha_t(s)$ and backward $\beta_t(s)$ recursion from [Chapter 4 §4.1.1](04_asr-translation-speaker.md#sec-4-1-1) in 0-based indexing (units `nats`):

$$
\ln P_{\mathrm{CTC}}(\mathbf{y} \mid \mathbf{X}) = \mathrm{logsumexp}\!\bigl(\alpha_{T-1}(S-1),\; \alpha_{T-1}(S-2)\bigr), \qquad \sum_{s=0}^{S-1}\exp\!\bigl(\alpha_t(s) + \beta_t(s) - \ln P_{\mathrm{CTC}}(\mathbf{y}\mid\mathbf{X})\bigr) = 1 \tag{5-23}
$$

Replacing slot $u$ of canonical sequence $\mathbf{y}$ with every competing phoneme $q \in \mathcal{V}$ to form $\mathbf{y}_{u \leftarrow q}$, define full-path `GOP-SF` and max-competitor `GOP-SF-max`:

$$
\begin{aligned}
\mathrm{GOP}_{\mathrm{SF}}(u;\, \mathbf{y}, \mathbf{X}) &= \ln P_{\mathrm{CTC}}(\mathbf{y} \mid \mathbf{X}) - \mathrm{logsumexp}_{q \in \mathcal{V}}\!\left(\ln P_{\mathrm{CTC}}(\mathbf{y}_{u \leftarrow q} \mid \mathbf{X})\right) \le 0, \\
\mathrm{GOP}_{\mathrm{SF\text{-}max}}(u;\, \mathbf{y}, \mathbf{X}) &= \ln P_{\mathrm{CTC}}(\mathbf{y} \mid \mathbf{X}) - \max_{q \in \mathcal{V}} \ln P_{\mathrm{CTC}}(\mathbf{y}_{u \leftarrow q} \mid \mathbf{X}) \le 0
\end{aligned} \tag{5-24}
$$

On `E05-17`'s 6-frame `/k/ /ae/ /t/` example (see **Figure 34** below), prolonging `/k/` by 1 frame shifts `/ae/` to the half-open span `[3, 5)`: stale-window $\mathrm{GOP}_{\mathrm{FA}}$ on `[2, 4)` crashes to **`-1.5102`** (false alarm), whereas segmentation-free $\mathrm{GOP}_{\mathrm{SF}}$ holds steady at **`-0.00994`** (clean `-0.01029`; true `/e/` error drops to `-4.7633`). On short clips where adjacent identical-phoneme substitutions become unreachable, report reachable competitor count and optionally include deletion paths (`include_deletion=True`). For interpretable coaching, `TextPA` (`2509.14187`) translates acoustic stats into structured LLM feedback; singing evaluation spans `VocalCritic` (`2512.02523`), `Sing-MD / VocalVerse` (`2512.06999`), and a 30-year survey (`2601.12153`), still best grounded in pitch DSP or `GOP-SF` evidence.

![Figure 34: Forced-alignment GOP-FA versus segmentation-free GOP-SF under boundary drift](../figures_en/fig34_ch06_capt_gop_scoring.png)

**Two Steps to Read Figure 34**: (1) Compare the stale `[2, 4)` forced window against the shifted `[3, 5)` span—forced-alignment `GOP-FA` absorbs a `/k/` frame and collapses to `-1.5102` on an accurate vowel. (2) Full-path segmentation-free `GOP-SF` marginalizes over all valid CTC alignments, staying at `-0.00994` under drift and dropping to `-4.7633` only on a genuine `/e/` mispronunciation.

</details>

> **Section Failure Boundary**: Without adversarial or mutual-information constraints, disentangled prosody transfers still leak timbre across genders or extreme emotions; multi-speaker podcasts beyond 10–15 minutes drift speaker roles without persistent anchors; `GOP-SF` scales linearly with vocabulary size $|\mathcal{V}|$ per slot, requiring Top-$K$ competitor pruning in production.

---

<a name="sec-5-5"></a>

## 5.5 Failure Modes, Reward Interface (Zero RL Derivation) & Exercises (E05-01 – E05-18)

<a name="sec-5-5-1"></a>

### 5.5.1 Four-Dimensional Reward Interface for Upstream RL & Flow Post-Training

Supervised training averages over local modes, so flagship TTS systems (CosyVoice 3, IndexTTS 2.5, LongCat-AudioDiT2) attach reward alignment post-training. Keeping all RL policy gradients and SDE derivations strictly in [Chapter 13 §13.2](13_audio-reinforcement-learning.md#sec-13-2), this section specifies only the normalized four-dimensional TTS reward interface $R_{\mathrm{TTS}} = \sum_{j=1}^{4} w_j r_j$ and its single-metric reward-hacking traps:

| TTS Failure Mode | Normalized Reward Signal Exposed to Ch. 13 | Single-Metric Over-Optimization Counterexample |
|---|---|---|
| **Omissions / slurring** | Intelligibility $r_{\mathrm{intel}} = \mathrm{clip}(1 - \mathrm{WER}, 0, 1)$ | Chasing pure WER produces slow, robotic announcer speech devoid of emotion |
| **Timbre drift** | Speaker fidelity $r_{\mathrm{sim}} = \mathrm{clip}(\mathrm{SIM\text{-}o}, 0, 1)$ | Chasing pure `SIM-o` copies prompt background noise and flat cadence |
| **Duration drift** | Duration fit $r_{\mathrm{dur}} = \exp(-2\lvert\ln(D_{\mathrm{gen}}/D_{\mathrm{ref}})\rvert)$ | Rigid duration locking deletes natural breaths, making long sentences breathless |
| **Loops / buzz** | Stability $r_{\mathrm{stab}} = \exp(-0.75\, N_{\mathrm{loop}})$ | Over-penalizing repeats damages valid reduplications, tongue twisters, and laughs |

In 2026, continuous flow-matching TTS post-training consumes this interface via two complementary routes: **`FlowTTS-GRPO`** converts deterministic ODEs into equivalent stochastic trajectories to compute black-box group advantages ([Chapter 13 §13.2.4](13_audio-reinforcement-learning.md#sec-13-2-4)), while **`DiffusionNFT`** (paired with DMDR few-step distillation in `LongCat-AudioDiT2`) applies positive/negative reward weighting directly onto the forward flow-matching velocity objective to protect high-frequency detail from reverse SDE noise. Both routes require **worst-component minimum guardrails**: `E05-18` shows that under WER-heavy weights `(0.90, 0.04, 0.03, 0.03)`, a robotic hack whose timbre collapses to `0.35` and pace drags `1.65×` still games **`0.9505`** (a `0.6005` gap above its weakest dimension) and overtakes healthy speech outright under pure-WER `(1, 0, 0, 0)`.

<a name="sec-5-5-2"></a>

### 5.5.2 Five-Group Chapter Failure-Boundary Matrix

| Mechanism Module | Valid Regime | Falsifiable One-Line Failure Boundary | Engineering Remedy / Alternative |
|---|---|---|---|
| **High-Rate In-Context AR** | Clean prompt + exact transcript, offline long form | At `75 Hz`, 5 s prompt consumes `> 54%` of steps and leaks noise/typos | Drop to `12.5 Hz` (Qwen3-TTS) or use global speaker prefix (Spark-TTS) |
| **OT-CFM + Sway Sampling** | Parallel synthesis with strong early $\tau \approx 0$ turns | Late-curved targets or $s < -1$ enlarge truncation error or reverse time | Switch to RK2 Midpoint + valid $s \in [-1, 0]$ or 2-step flow distillation |
| **Classifier-Free Guidance** | Ambiguous conditioning with 2-pass compute headroom | $w_{\mathrm{cfg}} > 3.5$ (`cfg_strength > 2.5`) pushes formants into metallic clipping | Clamp $w_{\mathrm{cfg}} \in [2.0, 3.0]$, adopt Dual-CFG, or distill CFG away |
| **Pre-TTS Hygiene & `g2pW`** | Open-domain LLM-driven live voice output | Raw markup triggers spelling/entropy spikes; unmasked G2P outputs illegal syllables | Split-stream `forbidden_tokens` + NSW TN + candidate mask & inline pinyin |
| **Reward Alignment & `GOP-SF`** | Post-training alignment & pronunciation QA | Pure-WER target lets robotic speech beat natural speech; unpruned `GOP-SF` scales as $\lvert\mathcal{V}\rvert$ | Enforce 4D worst-component floor; add Top-$K$ competitor pruning |

<a id="omni-mini-4"></a>

> **Omni-Mini Zero-GPU Station 4 / 9 (Day 6 · Single-Stream Speaking Loop)**: Continuing from [Chapter 4 Station 3](04_asr-translation-speaker.md#omni-mini-3), inspect OT-CFM and CFG overshoot in [Lab 3 / Sim-05](../assets/readme/lab/lab03_flow_matching_ode.html?lang=en), then run `python3 -m codes.chapters.ch06.chapter06_experiments --exercise E05-07` and `--mode student --check-student` to complete `codes/chapters/ch06/student/stubs.py`. Next stop: [Chapter 6 Station 5](06_multistream-omni-architectures.md#omni-mini-5).

<a name="sec-5-5-3"></a>

### 5.5.3 Core Exercises (5 Core Inline, 13 Extended in Drawer)

Run both commands from the repository root to verify all 18 deterministic exercises in `< 0.3 s` and audit all 6 shared-gain WAVs:

```bash
.venv/bin/python -m codes.chapters.ch06.chapter06_experiments
.venv/bin/python -m codes.chapters.ch06.examples.generate_ch06_audio --check
```

<a id="e05-01"></a>

#### E05-01 (Core 1 · Hand Calculation): Stepwise AR Entropy Fingerprint & Repetition-Aware Sampling

**Problem**: On a 12-step sequence `[1,2,3,4,9,5,6,5,6,5,6,5]` over $V = 16$, each step puts $p_{\max}$ on one token and splits $(1-p_{\max})/15$ across the rest: steps `0–3` healthy ($0.72$), step `4` defocused ($0.14$), steps `5–11` 2-cycle loop ($0.96$). (1) Using Eq. (5-4), hand-compute $\ln 16$, entropies at steps `0 / 4 / 8`, and alarm indices; (2) given 8-token logits `[1.2, 4.5, 2.8, 0.5, 0.1, -0.4, 2.2, 0.0]` ($T_{\mathrm{temp}}=1.0$) and trailing history `[3, 1, 1]`, apply Eq. (5-6) with $M_{\max}=2, \lambda_{\mathrm{rep}}=1.5$ to compute token `1`'s probability before and after masking.

<details><summary>Hint</summary>

Closed-form entropy for a single peak with uniform tail is $H = -p\ln p - (1-p)\ln\frac{1-p}{15}$ (`nats`); two consecutive trailing `1`s trigger the hard mask directly.

</details>
<details><summary>Key Step</summary>

$\ln 16 = \mathbf{2.7726\ \mathrm{nats}}$; entropies are **`1.3512`** (step 0), **`2.7339`** (step 4, high-entropy alarm `[4]`), and **`0.2763`** (step 8, triggering 2-gram loop alarms `[8, 9, 10, 11]`).

</details>
<details><summary>Final Answer</summary>

Pre-mask $P(1) = e^{4.5} / 123.231 = \mathbf{0.7305}$; hitting $M_{\max}=2$ sets $\tilde{z}_1 = -\infty$ so probability drops strictly to **`0.0`** (script also includes a $V=32$ cross-check).

</details>

<a id="e05-04"></a>

#### E05-04 (Core 2 · Hand Calculation): Streaming TTFA Waterfall & Protocol Calibration

**Problem**: Compute Eq. (5-7) TTFA and offline-to-streaming speedup for the four pedagogical parameterizations below, and explicitly state the boundary separating pedagogical splits from official measurements (official `Qwen3-TTS-12Hz 0.6B` = `93 + 4 = 97 ms`, `1.7B` = `97 + 4 = 101 ms`; `CosyVoice 2` = `150 ms`):

- **Qwen3-TTS-12Hz (pedagogical)**: wait `1` token (`40 tps`), `1 × 48 ms` LM, `24 ms` decode, `0 ms` OLA;
- **FireRedTTS-2**: wait `2` tokens (`40 tps`), `2 × 30 ms` LM, `22 ms` decode, `8 ms` OLA;
- **CosyVoice 2/3**: wait `2` tokens (`40 tps`), `(5 + 3) × 7.5 ms` LM, `30 ms` decode, `10 ms` OLA;
- **Offline NAR**: wait all `24` tokens (`30 tps`) plus `260 ms` ODE integration.

<details><summary>Hint</summary>

Convert text waits first: `1/40 s = 25 ms`, `2/40 s = 50 ms`, `24/30 s = 800 ms`; include CosyVoice's 3 lookahead frames in first-packet LM generation (`5 + 3 = 8` frames).

</details>
<details><summary>Key Step</summary>

The three streaming sums are `25 + 48 + 24 + 0 = 97.0 ms`, `50 + 60 + 22 + 8 = 140.0 ms`, and `50 + 60 + 30 + 10 = 150.0 ms`; note that Qwen3-TTS's official `0.6B` split is `93 ms` LM TTFP + `4 ms` causal decode.

</details>
<details><summary>Final Answer</summary>

Offline NAR totals $800 + 260 = \mathbf{1{,}060.0\ \mathrm{ms}}$, **`10.93×`** slower to start than `97.0 ms`.

</details>

<a id="e05-05"></a>

#### E05-05 (Core 3 · Hand Calculation): Masked OT-CFM Straight Path & Infilling Gradient Check

**Problem**: Given 4-frame, 2D mask $\mathbf{m}_{\mathrm{bin}} = [0, 0, 1, 1]$ and $\sigma_{\min} = 10^{-4}$: frame 2 has $\mathbf{x}_0 = [0.2, -0.6]^\top$, $\mathbf{x}_1 = [1.4, 0.8]^\top$, $\mathbf{v}_\theta = [1.0, 1.2]^\top$; frame 3 has $\mathbf{x}_0 = [-0.3, 0.4]^\top$, $\mathbf{x}_1 = [-0.8, 1.1]^\top$, $\mathbf{v}_\theta = [-0.6, 0.8]^\top$. Under Eqs. (5-9)–(5-10): (1) compute frame-2 $\psi_{0.5}$ and $\mathbf{u}_2$; (2) compute masked MSE and loss change when prompt predictions are set to `-100.0`; (3) verify analytic vs. finite-difference gradient at `(2, 0)`.

<details><summary>Hint</summary>

Active scalar count is $\|\mathbf{m}_{\mathrm{bin}}\|_1 D = 2 \times 2 = 4$, giving derivative factor $2 / 4 = 0.5$.

</details>
<details><summary>Key Step</summary>

Frame 2 gives $\psi_{0.5} = \mathbf{[0.80001,\, 0.09997]^\top}$ and $\mathbf{u}_2 = \mathbf{[1.20002,\, 1.39994]^\top}$; frame 3 gives $\mathbf{u}_3 = [-0.50003,\, 0.70004]^\top$.

</details>
<details><summary>Final Answer</summary>

Squared error sum `0.099970` divided by `4` yields **`0.024993`**; prompt perturbation delta is exactly **`0.0`**; analytic gradient `-0.10001` matches finite difference within `3.24 × 10⁻¹²`.

</details>

<a id="e05-07"></a>

#### E05-07 (Core 4 · Zero-GPU Lab): F5-TTS Sway Sampling ($s = -1.0$) Density & Low-NFE Gain

**Problem**: Compare uniform vs. Eq. (5-13) Sway Sampling ($s = -1.0$, i.e., $1 - \cos(\frac{\pi}{2}u)$) at $N = 8$: (1) hand-compute $\tau_1$ and the fraction of 7 interior nodes inside $\tau \in (0, 0.30)$; (2) run the zero-GPU lab on the wide four-vowel flow (seed `202606`, 32 trajectories) to verify 8-step Euler mean endpoint error reduction.

<details><summary>Hint</summary>

Solving $1 - \cos(\frac{\pi}{2}u) < 0.30$ yields $u < 0.5064$, placing $u = 1/8 \dots 4/8$ (4 interior nodes) inside the early window.

</details>
<details><summary>Key Step</summary>

The first step compresses from `0.125` to $1 - \cos(\pi/16) = \mathbf{0.01921}$, doubling early interior node share from `2/7` (`28.57%`) to `4/7` (**`57.14%`**).

</details>
<details><summary>Final Answer</summary>

Mean 8-step Euler endpoint error falls from `0.36503` to `0.33934`—a **`7.04%`** error reduction at zero extra NFE.

</details>

<a id="e05-08"></a>

#### E05-08 (Core 5 · Zero-GPU Lab): CFG Scale Sweep & MegaTTS 3 Dual-CFG

**Problem**: (1) Run the zero-GPU Eq. (5-15) sweep over $w_{\mathrm{cfg}} \in \{0, 1, 2, 3, 5, 8\}$ on the 40%-ambiguous 2D formant flow, recording endpoint error, energy ratio, and clipping fraction; (2) hand-compute Eq. (5-16) Dual-CFG for unconditional `[0.2, -0.1]`, text-only `[1.0, -0.4]`, and joint `[1.3, -0.9]` at $w_{\mathrm{txt}}=2.0, w_{\mathrm{spk}}=3.0$.

<details><summary>Hint</summary>

For part (2), subtract the **text-only velocity** `[1.0, -0.4]` from the joint velocity before multiplying by $w_{\mathrm{spk}} = 3.0$.

</details>
<details><summary>Key Step</summary>

Single-CFG traces a sharp U-curve: `2.6406` ($w_{\mathrm{cfg}}=0$), `0.1933` ($1$), optimal **`0.0179`** ($2$), rebounding to **`0.4990`** at $w_{\mathrm{cfg}}=8$ (`+2.58 dB` energy, **`47.06%`** clipping).

</details>
<details><summary>Final Answer</summary>

Dual-CFG velocity equals $[0.2,-0.1]^\top + 2.0[0.8,-0.3]^\top + 3.0[0.3,-0.5]^\top = \mathbf{[2.7,\, -2.2]^\top}$.

</details>

<details><summary>Extended Exercises: Remaining 13 Tiered Labs & Solutions (E05-02, 03, 06, 09–18)</summary>

<a id="e05-02"></a>

#### E05-02: Cross-Attention Monotonicity, Skip Jumps & Stutter Stall Probes

**Problem** (zero-GPU lab): On a $T_y = 12, L_{\mathrm{txt}} = 6$ Gaussian attention matrix under Eq. (5-5), compare healthy reading, word skipping, and stuttering on diagonal focus, uncovered indices, jump steps, and stall steps.

<details><summary>Final Answer</summary>

Healthy speech scores `0.9026` focus with `[]` skips; skipping flags uncovered `[2, 3]` and jump `[5]`; stuttering flags stalled steps `[5, 6, 7, 8]` (`0.7250` focus).

</details>

<a id="e05-03"></a>

#### E05-03: In-Context Continuation vs. Global Speaker Prefix Cost Arithmetic

**Problem** (hand calculation): With $L_{\mathrm{txt},p}=15, L_{\mathrm{txt},y}=20, D_p=5.0\ \mathrm{s}, D_y=4.0\ \mathrm{s}$, compute Eqs. (5-1)–(5-3) total steps and prompt shares at `75 / 25 / 12.5 Hz`, plus quadratic attention savings from switching `12.5 Hz` to $K_{\mathrm{spk}}=32$.

<details><summary>Final Answer</summary>

Total steps are `710` (`54.93%` prompt), `260`, and `147` (`4.83×` shorter than `75 Hz`); a 32-token global prefix trims length to `102`, saving `51.85%` quadratic attention.

</details>

<a id="e05-06"></a>

#### E05-06: Euler vs. Midpoint Convergence Order & Iso-NFE Audit on Curved 2D Flow

**Problem** (zero-GPU lab): Integrate the four-vowel GMM marginal OT-CFM field (Eqs. 5-11 and 5-12) at $N \in \{8, 16, 32\}$ with Euler and RK2 Midpoint; verify empirical orders and iso-`NFE = 32` accuracy ratio.

<details><summary>Final Answer</summary>

Euler RMSEs are `0.135961 / 0.070153 / 0.035787` (order `0.971`); Midpoint gives `0.005540 / 0.001456 / 0.000373` (order `1.965`), beating Euler by `12.66×` at `NFE = 32`.

</details>

<a id="e05-09"></a>

#### E05-09: MaskGCT Cosine Iterative Unmasking vs. Linear Schedule

**Problem** (hand calculation): For $L = 100, R = 8$, tabulate remaining masked counts and newly unmasked tokens per round for cosine $M_r = \mathrm{round}(100\cos(\frac{\pi r}{16}))$ vs. linear schedules.

<details><summary>Final Answer</summary>

Cosine remaining masks are `[100, 98, 92, 83, 71, 56, 38, 20, 0]`, unmasking `[2, 6, 9, 12, 15, 18, 18, 20]` (`8` tokens in rounds 1–2 vs. `38` in rounds 7–8); linear unmasks `[12, 13, 13, 12, 12, 13, 13, 12]`.

</details>

<a id="e05-10"></a>

#### E05-10: Pre-TTS Text Hygiene Sanitizer Audit

**Problem** (zero-GPU lab): Pass the raw LLM Markdown snippet in `chapter06_experiments` (heading, bold `**Qwen3-TTS**`, version `v2.5`, `15.5%`, dual currencies `$1,250.50` and `¥98.5`, date `2026-12-07`, Markdown table, bare URL `https://example.com/docs/tts`, and 3-line Python code fence) through `sanitize_pre_tts_text` and audit symbol removal and pattern hits.

<details><summary>Final Answer</summary>

All `23` unspeakable visual symbols drop to `0` (`100%` elimination), matching `1` code block, `1` URL, `1` date, `2` currencies, `1` percentage, `1` version number, and `3` Markdown layout lines cleanly into spoken prose.

</details>

<a id="e05-11"></a>

#### E05-11: Decoding `forbidden_tokens` Masking & Exact Renormalization Identity

**Problem** (hand calculation): On 6-token logits `[2.4, 1.8, 3.1, 1.5, 0.9, 1.2]` (last four are forbidden Markdown symbols, $T_{\mathrm{temp}}=1.0$), apply Eq. (5-17) and check renormalization accuracy.

<details><summary>Final Answer</summary>

Forbidden tokens hold $P_{\mathcal{F}} = 0.65532$ and drop to `0.0`; token 0 (`hello`) rises from `0.22255` to `0.64566`, matching $0.22255 / (1 - 0.65532)$ to `5.55 × 10⁻¹⁷`.

</details>

<a id="e05-12"></a>

#### E05-12: Mandarin Polyphone Disambiguation & `g2pW` Candidate-Masked Softmax

**Problem** (hand calculation): (1) Assign pinyin to all 10 polyphones in the `E05-12` Mandarin benchmark sentence ("bank industry executes important reconstruction in parallel; principal feels joyful at a long concert"); (2) on 6-class logits `[-0.5, 1.4, 2.2, 0.3, 3.6, -1.0]`, compare unconstrained softmax vs. Eq. (5-18) constrained to `{1: 'xíng', 2: 'háng'}`.

<details><summary>Final Answer</summary>

The 10 readings are `háng, háng, xíng, xíng, zhòng, chóng, zhǎng, cháng, yuè, lè`; unconstrained softmax leaks `74.85%` onto illegal readings and picks `4`, whereas `g2pW` zeroes illegal mass and picks index `2` (`háng`, `69.00%`).

</details>

<a id="e05-13"></a>

#### E05-13: Hybrid Inline Pinyin Overrides for Unseen Proper Nouns

**Problem** (zero-GPU lab): Run the inline pinyin parser on the `E05-13` Mandarin brand-name string containing two inline overrides (`[chóng]` and `[zhǎng]`) and check override counts and clean display-text recovery.

<details><summary>Final Answer</summary>

Exactly `2` phoneme overrides (`chóng` and `zhǎng`) fire while stripping inline brackets to recover clean display text losslessly.

</details>

<a id="e05-14"></a>

#### E05-14: NaturalSpeech 3 Attribute Factorization Orthogonality Probe

**Problem** (zero-GPU lab): On seed `202606` ($N=128$), compute Eq. (5-19) normalized cross-correlation norm and linear ridge $R^2$ for disentangled vs. coupled embeddings.

<details><summary>Final Answer</summary>

Coupled embeddings show cross-correlation `0.3741` and mean $R^2 = 0.7590$; disentangled embeddings drop to `0.0827` and `0.0381` (`94.98%` leakage cut).

</details>

<a id="e05-15"></a>

#### E05-15: Multi-Speaker Podcast Overlap & Cross-Turn Pitch Entrainment

**Problem** (hand calculation): With S1 base `135.0 Hz`, S2 base `215.0 Hz`, $R_0 = 2.8\ \mathrm{words/s}$, and $\alpha_{\mathrm{ent}} = 0.25$, schedule 0-indexed turns 0–3: turn 0 S1 main 8 words ($\gamma=1.0$), turn 1 S2 2-word backchannel ($\gamma=1.25, \mathrm{FTO}=-700\ \mathrm{ms}$, ends before turn 0 finishes so main floor stays with S1), turn 2 S2 main 7 words ($\gamma=1.05, +220\ \mathrm{ms}$), turn 3 S1 6-word barge-in ($\gamma=1.10, -260\ \mathrm{ms}$). Compute total length, overlap ratio, and effective $f_0$ for turns 2 and 3 via Eq. (5-20).

<details><summary>Final Answer</summary>

Total length is `7,146.1 ms` with `571.4 + 260.0 = 831.4 ms` overlap (`11.63%`); effective $f_0$ is `195.0 Hz` on turn 2 (S2) and `150.0 Hz` on turn 3 (S1).

</details>

<a id="e05-16"></a>

#### E05-16: VoiceCraft Bidirectional Token Rearrangement Round-Trip

**Problem** (hand calculation & zero-GPU lab): Replace span `[3:5)` (2 frames) of a 10-frame, 4-codebook grid with 3 new frames under Eq. (5-21); report rearranged length, unedited prefix length, and restored length.

<details><summary>Final Answer</summary>

Rearranged layout `[L(3), MASK(1), R(5), MASK(1), E(2), END(1)]` has total length `13` and 10-frame bidirectional prefix; reinserting 3 new frames restores length `11` with bit-exact left/right context.

</details>

<a id="e05-17"></a>

#### E05-17: Segmentation-Free `GOP-SF` vs. Forced-Alignment GOP Under Boundary Shift

**Problem** (hand calculation & zero-GPU lab): On the 6-frame `/k/ /ae/ /t/` clip with `/k/` extended by 1 frame, hand-compute stale-window `[2, 4)` $\mathrm{GOP}_{\mathrm{FA}}$ (Eq. 5-22) and verify `GOP-SF` (Eqs. 5-23–5-24) on clean, mispronounced, and shifted cases.

<details><summary>Final Answer</summary>

Stale-window $\mathrm{GOP}_{\mathrm{FA}} = (\ln(0.04/0.82) + 0)/2 = \mathbf{-1.5102}$ (false alarm); forward–backward occupancy error is `2.22 × 10⁻¹⁶`; `GOP-SF` scores `-0.01029` (clean), `-4.7633` (mispronounced `/e/`), and steady **`-0.00994`** (shifted).

</details>

<a id="e05-18"></a>

#### E05-18: TTS Reward-Hacking Audit & `FlowTTS-GRPO` vs. `DiffusionNFT` Comparison

**Problem** (hand calculation & mechanism analysis): (1) Using §5.5.1's 4D interface ($\rho = D_{\mathrm{gen}}/D_{\mathrm{ref}}$, loop count `loop`), score balanced speech (`WER 1.5% / SIM-o 0.78 / ρ=1.03 / loop=0`), a robotic hack (`0.5% / 0.35 / 1.65 / 0`), and a looping sample (`22% / 0.76 / 1.40 / 3`) under balanced `(0.45, 0.30, 0.15, 0.10)`, WER-heavy `(0.90, 0.04, 0.03, 0.03)`, and pure-WER `(1, 0, 0, 0)` weights; (2) without deriving RL policy formulas, compare `FlowTTS-GRPO` and `DiffusionNFT` on sampling cost, high-frequency fidelity, and guardrail requirements (derivations in [Chapter 13 §13.2.4](13_audio-reinforcement-learning.md#sec-13-2-4)).

<details><summary>Final Answer</summary>

(1) Balanced weights give **`0.9186`, `0.7078`, `0.6661`**; WER-heavy weights give `0.9760`, **`0.9505`**, `0.7509` (hack sits **`0.6005`** above its `0.35` weakest dimension); pure WER lets the hack (`0.9950`) beat healthy speech (`0.9850`). (2) `FlowTTS-GRPO` consumes arbitrary non-differentiable external judges at the cost of multi-step stochastic SDE noise that can soften high frequencies; `DiffusionNFT` stays in forward velocity supervision to preserve few-step distillation and crisp highs but is sensitive to reward ranking quality—both need a worst-component floor.

</details>

</details>

---

## Further Reading & Core References

1. **Discrete AR & Hybrid Streaming TTS**: VALL-E / X / 2 (`arXiv:2301.02111`, `2303.03926`, `2406.05370`); XTTS-v2 (`arXiv:2406.04904`); Seed-TTS (`arXiv:2406.02430`); CosyVoice 1–3 (`arXiv:2407.05407`, `2412.10117`, `2505.17589`); Qwen3-TTS (`arXiv:2601.15621`); Spark-TTS (`arXiv:2503.01710`); IndexTTS 1–2.5 (`arXiv:2502.05512`, `2506.21619`, `2601.03888`); MiniMax-Speech (`arXiv:2505.07916`); Voxtral TTS (`arXiv:2603.25551`); Fish Audio S1/S2/Drama 3 (`arXiv:2411.01156`, `2603.08823`, `2610.18010`); StepAudio 3 Gen (`arXiv:2609.12945`); FireRedTTS-2 (`arXiv:2509.02020`); Kyutai DSM-TTS & Pocket TTS (`arXiv:2509.08753`, `2509.06926`); AFTER (`arXiv:2612.21839`).
2. **Flow Matching, Guidance, Masked Diffusion & Edge TTS**: OT-CFM (`arXiv:2210.02747`); CFG (`arXiv:2207.12598`); Voicebox (`arXiv:2306.15687`); Matcha-TTS (`arXiv:2309.03199`); E2-TTS (`arXiv:2406.18009`); DiTTo-TTS (`arXiv:2406.11427`); F5-TTS (`arXiv:2410.06885`); MegaTTS 3 (`arXiv:2502.18924`); ZipVoice (`arXiv:2506.13053`); SupertonicTTS (`arXiv:2503.23108`); SoundStorm (`arXiv:2305.09636`); MaskGCT (`arXiv:2409.00750`); Chatterbox-Flash (`arXiv:2605.30748`); StyleTTS 2 & iSTFTNet (`arXiv:2306.07691`, `2203.02395`); VibeVoice (`arXiv:2508.19205`); VoxCPM2 (`arXiv:2606.06928`).
3. **Pre-TTS Text Hygiene & Polyphone Disambiguation**: Ready to Speak (`arXiv:2609.01246`); MiniCPM-o 4.5 (`arXiv:2604.27393`); PolyNorm (`arXiv:2511.03080`); GPT-TN (`arXiv:2309.13426`); CPPF (`arXiv:2309.07413`); g2pW (`arXiv:2203.10430`).
4. **Disentanglement, Voice Editing, Pronunciation & Benchmarks**: NaturalSpeech 2/3 (`arXiv:2304.09116`, `2403.03100`); Vevo / Vevo2 (`arXiv:2502.07243`, `2508.16332`); FreeVC (`arXiv:2210.15418`); kNN-VC (`arXiv:2305.18975`); OpenVoice (`arXiv:2312.01479`); Seed-VC (`arXiv:2411.09943`); VoiceCraft (`arXiv:2403.16973`); FluentEditor 1–2 (`arXiv:2309.11725`, `2410.03719`); SSR-Speech (`arXiv:2409.07556`); Step-Audio-EditX (`arXiv:2511.03601`); GOP-SF (`arXiv:2507.16838`); TextPA (`arXiv:2509.14187`); VocalCritic (`arXiv:2512.02523`); Sing-MD / VocalVerse (`arXiv:2512.06999`); Singing Survey (`arXiv:2601.12153`); EmergentTTS-Eval (`arXiv:2505.23009`); TTSDS2 (`arXiv:2506.19441`); InstructTTSEval (`arXiv:2506.16381`); DiffRO (`arXiv:2507.05911`).
