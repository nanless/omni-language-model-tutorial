# Chapter 1: Problem Definition, Rate Mismatch & Six Paradigms

🌐 [简体中文](../chapters/01_problem-definition.md) ｜ **English**

> **Prerequisite Gate**: Chapter 0, Gate 1A (basic real arithmetic, logarithms and decibels, discrete probability, and information entropy). This chapter strictly respects Gate 1A and omits internal derivations of quantizers, attention matrices, or RL; a few scaling laws for delay patterns, KV caches, and information bottlenecks are framed as **`[Forward Preview]`** intuition boxes with full proofs deferred to later gates, Chapters 3–4, Chapter 14, and Appendix C.

When you say to your phone, "Push my flight to Shanghai tomorrow morning back by two hours," the microphone does not receive a dozen words. It captures a continuous air-pressure wave fluctuating tens of thousands of times per second.

The central problem of modern speech and omni-modal foundation models is straightforward: how can a language model built for discrete text understand semantics, tone, and ambient sounds directly from acoustic waves—and respond naturally within a few hundred milliseconds?

This chapter builds four foundational pillars for the rest of the book. First, we draw strict boundaries among five core system classes by modality domain and duplex control tier. Second, we quantify the audio-to-text rate mismatch and context explosion with hand-verifiable examples.

Third, we trace the 2021–2026 evolution and classify all systems into six paradigms (Paradigms A–F). Fourth, we define hop-normalized `RTF` and end-to-end `V2V` latency, then dissect the Data Processing Inequality and the "Voice Tax." Every numerical example maps to the pure-NumPy kernel [`rate_mismatch.py`](../codes/chapters/ch01/core/rate_mismatch.py) and 12 exercises in [`chapter01_experiments.py`](../codes/chapters/ch01/chapter01_experiments.py).

### Chapter Highlights Quick Index (Highlights → Equations / Figures / Experiments)

| Chapter Highlight | Equations | Figures | Experiments / Exercises |
|---|---|---|---|
| Five System Classes & L0–L3 Duplex Hierarchy ([§1.1](#sec-1-1)) | Eq. (1-1) | Fig. 93 | [`E01-01`](#e01-01) |
| Audio-Text Rate Mismatch & Attention/KV Explosion ([§1.2](#sec-1-2)) | Eq. (1-2)–Eq. (1-7) | Fig. 6, Fig. 7 | [`E01-02`](#e01-02)–[`E01-06`](#e01-06) |
| Six Architectural Paradigms (A–F) & Evolution ([§1.3](#sec-1-3)) | Eq. (1-8) | Fig. 94 | [`E01-07`](#e01-07) |
| Latency Metrics (`RTF`/`TTFA`/`V2V`) & Voice Tax ([§1.4](#sec-1-4)) | Eq. (1-9)–Eq. (1-14) | Fig. 8 | [`E01-08`](#e01-08)–[`E01-12`](#e01-12) |
| 11 Core Evaluation Metrics & 4-Layer License Quick Card ([§1.4.5](#sec-1-4-5)) | Bridges Eq. (1-9) & Ch. 15 Eq. (15-9) | Figs. 65–68 (Ch. 15) | Full audit: Ch. 11 / Ch. 15 / HB-06 |

---

<a name="sec-1-1"></a>

## 1.1 Strict Boundaries Among Five Core Concepts (ALM, SLM, SDM, OLM & Voice Agent)

Papers and product briefs routinely blur audio models, speech models, dialogue models, omni-modal models, and voice agents together. Before memorizing definitions, ground yourself in **one concrete 3-second real utterance**: inside a noisy cafe, you let out a soft sigh and say sarcastically, *"Sure, great job—and push my Shanghai flight tomorrow morning back two hours."*

At a $16\ \mathrm{kHz}$ sampling rate, those $3$ seconds form **$48{,}000$ continuous real samples** packing four completely different layers of information at once:

| Information Layer | Concrete Example (Inside Those 3 Seconds) | Approx. Info Rate | Preserved by Plain Text? |
|---|---|---|---|
| **① Literal wording** | "Sure, great job—push my Shanghai flight back two hours" | $\approx 40\ \mathrm{bps}$ | Yes ($12\text{–}25$ words) |
| **② Tone & prosody** | Drawn-out stress and falling sarcasm contour | $\approx 50\text{–}100\ \mathrm{bps}$ | **Lost** (looks like praise, means complaint) |
| **③ Speaker paralinguistics** | Audible sigh, speaker identity, urgency & pacing | $\approx 100\text{–}300\ \mathrm{bps}$ | **Lost** (hides who spoke and how urgent) |
| **④ Acoustic scene cues** | Cafe chatter, clinking cups, boarding PA behind you | Hundreds–thousands $\mathrm{bps}$ | **Erased** (filtered out by ASR) |

Different applications read different layers and interact differently—some answer offline, some handle live barge-in, and some invoke booking APIs. That is why research and industry divide systems into five strict contracts defined by modality domain, temporal synchrony, and external action space.

<a name="sec-1-1-1"></a>

### 1.1.1 Modality Domains and Formal System Contracts

We adopt six canonical signal and action spaces throughout the book (the superscript `*` is the Kleene star, meaning any finite token sequence built from the vocabulary):

$$\begin{aligned}
\mathcal{T} &= \mathcal{V}_{\mathrm{text}}^{*}, \qquad
\mathcal{S} \subset \mathbb{R}^{T_{\mathrm{wav}}}, \qquad
\mathcal{A} = \mathcal{S} \cup \mathcal{M} \cup \mathcal{E}, \\
\mathcal{I} &= \text{still images}, \qquad
\mathcal{V} = \text{time-indexed video}, \qquad
\mathcal{U}_{\mathrm{tool}} = \text{external tools and actions}.
\end{aligned} \tag{1-1}$$

In Eq. (1-1), $\mathcal{T}$ denotes discrete token sequences over a text vocabulary, $\mathcal{S}$ denotes spoken human waveforms (carrying words, timbre, and prosody), and $\mathcal{A}$ denotes general acoustic waveforms spanning speech $\mathcal{S}$, music $\mathcal{M}$, and environmental sound $\mathcal{E}$. Still images $\mathcal{I}$, timestamped video streams $\mathcal{V}$, and external tool/state actions $\mathcal{U}_{\mathrm{tool}}$ complete the contract.

These six spaces cleanly separate five distinct system families (internal architectures are unpacked in Chapters 2–10):

1. **Audio Language Model (ALM / LALM)**: Operates over the general acoustic domain $\mathcal{A}$ for understanding or generation. Understanding LALMs follow $\mathcal{A} \times \mathcal{T} \to \mathcal{T}$ (SALMONN, Qwen2-Audio, Audio Flamingo 3), whereas generative ALMs follow $\mathcal{A} \cup \mathcal{T} \to \mathcal{A} \cup \mathcal{T}$ (AudioLM, MusicGen). Their acoustic scope is strictly wider than speech-only models, and most understanding LALMs run offline in turn-based mode.
2. **Speech Language Model (SLM / SpeechLM)**: Focuses on spoken language $\mathcal{S}$ while bypassing an explicit transcribe-then-synthesize text bottleneck. Following Arora et al. (`arXiv:2504.08528`) and Cui et al. (`arXiv:2410.03751`), SLMs include textless speech-only models $\mathcal{S} \to \mathcal{S}$ (GSLM, TWIST) and joint speech–text models $\mathcal{S} \cup \mathcal{T} \to \mathcal{S} \cup \mathcal{T}$ (Spirit-LM, GLM-4-Voice, MiMo-Audio).
3. **Spoken Dialogue Model (SDM)**: A real-time, multi-turn conversational branch of SLMs or omni models that explicitly handles turn-taking, pauses, backchannels, and interruptions. **Half-duplex SDMs** alternate listening and speaking (e.g., LLaMA-Omni), whereas **full-duplex SDMs** simultaneously process user stream $\mathbf{x}^{(\mathrm{usr})}(t)$ and system stream $\mathbf{y}^{(\mathrm{sys})}(t)$ on a shared clock (dGSLM, Moshi, Freeze-Omni, PersonaPlex; see Chapter 9).
4. **Omni-Modal Language Model (OLM / Omni-MLLM)**: A single unified architecture natively ingesting at least three heterogeneous modalities—such as $\mathcal{T} \cup \mathcal{A} \cup \mathcal{I} \cup \mathcal{V}$—and natively outputting at least two (typically synchronized streaming text and speech). Representatives include GPT-4o, Gemini Live, Qwen2.5/3/3.5-Omni, and MiniCPM-o 4.5, adding visual perception and audiovisual time alignment (see Chapter 6).
5. **Voice Agent**. We study voice agents as systems. Negi et al. (`arXiv:2609.30798`) focus on when to speak, how to recover from interruption, and how to verify task outcomes. Agents can use streaming cascades (LiveKit, Pipecat) or native speech interfaces (OpenAI / Gemini Live API). Deployment needs determine how to configure real-time transport, acoustic echo cancellation (AEC), interruption handling, external tool execution $\mathcal{U}_{\mathrm{tool}}$, and persistent state (see Chapter 10).

The table below summarizes the formal I/O contracts of all five families:

| Class | Input Modality Domain | Output Modality Domain | Temporal Mode | External Tools $\mathcal{U}_{\mathrm{tool}}$ | Representative Systems |
|---|---|---|---|---|---|
| **ALM / LALM** | $\mathcal{A}$ + $\mathcal{T}$ | $\mathcal{T}$ or $\mathcal{A} \cup \mathcal{T}$ | Offline / turn-based | Optional | SALMONN, Qwen2-Audio, Audio Flamingo 3 |
| **SLM / SpeechLM** | $\mathcal{S}$ + $\mathcal{T}$ | $\mathcal{S}$ + $\mathcal{T}$ | Offline / streaming | Optional | GSLM, AudioLM, Spirit-LM, GLM-4-Voice, MiMo-Audio |
| **SDM (Half-Duplex)** | $\mathcal{S}$ + $\mathcal{T}$ | $\mathcal{S}$ + $\mathcal{T}$ | Streaming alternating turns | Optional | LLaMA-Omni, LLaMA-Omni 2, GLM-4-Voice |
| **SDM (Full-Duplex)** | Continuous $\mathcal{S}^{(\mathrm{usr})}(t)$ | Continuous $\mathcal{S}^{(\mathrm{sys})}(t)$ + $\mathcal{T}$ | Synchronous duplex L0–L3 | Optional | dGSLM, Moshi, SyncLLM, Freeze-Omni, PersonaPlex |
| **OLM / Omni** | $\mathcal{T} \cup \mathcal{A} \cup \mathcal{I} \cup \mathcal{V}$ | $\mathcal{T} \cup \mathcal{S}$ (or + images) | Turn-based / full-duplex | Native or API | GPT-4o, Gemini Live, Qwen3/3.5-Omni, MiniCPM-o 4.5 |
| **Voice Agent** | Live speech and optional observations | Speech and optional tool calls | Live interaction and state management | **Task-dependent** | LiveKit/Pipecat cascades, OpenAI/Gemini Live API |

<a name="sec-1-1-2"></a>

### 1.1.2 The L0–L3 Full-Duplex Hierarchy and Concept Inclusion Map

For full-duplex spoken dialogue, Lu et al. (`arXiv:2606.19453`) classify systems into **four architectural tiers (L0–L3)** according to where the idle/listen/speak/wait/overlap decision state machine resides:

- **L0 (External module control)**: External VAD, endpointing modules, or orchestration logic outside the LM trigger truncation and playback (such as LiveKit/Pipecat cascaded pipelines). Hot-swapping is easy, yet acoustic thresholds readily mistake friendly backchannels for interruptions.
- **L1 (Hidden-state sidecar prediction)**: A lightweight classifier reads backbone hidden states at every chunk to decide whether to continue speaking, yield the floor, or wait (Freeze-Omni, MinMo).
- **L2 (Token-level synchronous dual stream)**: One sequence model tracks user and system streams on a fixed frame clock—either via parallel dual tracks (Moshi) or **time-division multiplexing (TDM)** alternating short user and assistant slices along one timeline (MiniCPM-o 4.5)—learning interruptions and backchannels natively.
- **L3 (Shared continuous latent state)**: Incoming user audio and outgoing system audio causally update one shared continuous latent state without discrete chunk borders. As `arXiv:2606.19453` notes, L3 remains an open research frontier as of mid-2026 with no production deployment yet.

Figure 93 distinguishes architectures by where control resides. Can the system keep listening and watching after it acts? [DuplexWorld-Omni](https://arxiv.org/html/2612.14354v1) places relevant cues and distractions in three-stage tasks in simulated environments. One correct answer does not tell us whether the next action will reflect the resulting scene change.

![Figure 93: Concept boundaries across five model classes and the L0-L3 full-duplex hierarchy](../figures_en/fig93_concept_five_model_boundaries.png)

Read Figure 93 in three quick steps to lock in all five boundaries:

1. **Outermost red dashed frame (`⑤ Voice Agent`)**. The frame marks the engineering boundary of this example. Consider transport, echo and interruption handling for both L0 cascades and native omni models. The tool-using task shown here also needs external tools $\mathcal{U}_{\mathrm{tool}}$ and suitable guardrails.
2. **Left nested boxes (`② SLM → ③ SDM` inside `① ALM` inside `④ OLM`)**: Speech-focused `② SLM` evolves via dual-stream concurrency into `③ SDM`; both sit inside general-audio `① ALM`, which `④ OLM` expands with images and video ($\mathcal{I}/\mathcal{V}$) to stream synchronized text and speech.
3. **Right vertical ladder (`L0 → L3`)**: Control sinks steadily deeper—from external VAD scripts (L0), hidden-state sidecars (L1), and fixed-clock dual streams or TDM (L2) down to frontier continuous shared latent states (L3).

> **Falsifiable Classification Criterion**: A system that outputs only text without an external tool loop—even with strong music and environmental-sound reasoning—is an ALM, not an SDM or Voice Agent. Similarly, an end-to-end speech model that drops microphone input while speaking is at most a half-duplex SDM and does not meet L0–L3 full-duplex criteria.

---

<a name="sec-1-2"></a>

## 1.2 The Audio-to-Text Modality Rate Mismatch and Context Explosion

Why cannot raw microphone samples enter a standard language model directly? Because audio and text differ in temporal density by nearly four orders of magnitude—a gap that quadratic self-attention quickly amplifies into context-window and GPU-memory failure.

<a name="sec-1-2-1"></a>

### 1.2.1 From 24 kHz Waveforms to 4 tok/s Speech: 60-Second and 10-Minute Hand Calculations

Let mono audio have duration $D$ seconds, frame rate $f_r\ \mathrm{Hz}$, and $Q$ parallel discrete streams per step. The temporal step count $T_{\mathrm{aud}}$ and flattened token count $N_{\mathrm{flat}}$ are:

$$T_{\mathrm{aud}} = \lfloor f_r D \rfloor, \qquad N_{\mathrm{flat}} = T_{\mathrm{aud}} \cdot Q = \lfloor f_r D \rfloor \cdot Q. \tag{1-2}$$

> **`[Forward Preview]` Delay-Pattern Intuition**: Concatenating $Q$ parallel streams end to end multiplies sequence length by $Q$. A **delay pattern** staggers adjacent codebooks by one step—like voices entering a musical canon—so all $Q$ streams advance concurrently at the cost of only $Q - 1$ warm-up steps; see [Ch. 6 §6.1](06_multistream-omni-architectures.md#sec-6-1) for full scheduling mechanics.

Accordingly, diagonal delay patterns or parallel temporal steps reduce backbone step counts to:

$$N_{\mathrm{delay}} = T_{\mathrm{aud}} + Q - 1, \qquad N_{\mathrm{par}} = T_{\mathrm{aud}}. \tag{1-3}$$

Boundary check: for any single-stream representation ($Q = 1$), Eqs. (1-2) and (1-3) collapse identically to $N_{\mathrm{flat}} = N_{\mathrm{delay}} = N_{\mathrm{par}} = T_{\mathrm{aud}}$.

Return to our **3-second flight-rebooking clip** to see this three-order-of-magnitude shrinkage firsthand. At $16\ \mathrm{kHz}$, those $3$ seconds span **$48{,}000$ waveform samples**; a $10\ \mathrm{ms}$ hop turns them into **$300$ Log-Mel frames** at $100\ \mathrm{Hz}$.

A $12.5\ \mathrm{Hz}$ neural codec trims them further to **$\lfloor 12.5 \times 3 \rfloor = 37$ steps**, while spoken text ($\approx 4\ \mathrm{tok/s}$) needs only **$12$ tokens**! Every compression tier puts the downstream language model on a dramatic diet.

Now scale up to realistic call durations—**60 seconds (1 minute)** and **600 seconds (10 minutes)**—against the $f_{\mathrm{txt}} = 4\ \mathrm{tok/s}$ spoken text baseline (consistent with Figure 0 and Exercise `E01-02`):

1. **24 kHz raw PCM** ($f_r = 24{,}000\ \mathrm{Hz}, Q = 1$): $1{,}440{,}000$ samples in 60 s and $14{,}400{,}000$ in 10 min—**$6{,}000\times$** the text rate.
2. **100 Hz Log-Mel spectrogram** (10 ms hop, $Q = 1$): $6{,}000$ frames in 60 s and $60{,}000$ in 10 min—**$25\times$** text.
3. **50 Hz SSL features** (HuBERT/Whisper 20 ms hop, $Q = 1$): $3{,}000$ frames in 60 s and $30{,}000$ in 10 min—**$12.5\times$** text.
4. **75 Hz × 8 EnCodec** (24 kHz codec, $Q = 8$): flattened rate reaches $600\ \mathrm{tok/s}$, producing $36{,}000$ tokens in 60 s and **$360{,}000$ tokens** in 10 min—**$150\times$** text.
5. **12.5 Hz × 8 Mimi** (80 ms hop, $Q = 8$): only $750$ temporal steps in 60 s and $7{,}500$ in 10 min (**$3.125\times$** text), yet naively flattening all 8 codebooks jumps to $6{,}000$ and $60{,}000$ tokens ($25\times$ text).
6. **12.5 Hz single-codebook speech tokens** (GLM-4-Voice, $Q = 1$): strictly $750$ tokens in 60 s and $7{,}500$ in 10 min ($3.125\times$ text).
7. **Natural spoken text baseline** ($f_{\mathrm{txt}} = 4\ \mathrm{tok/s}$): $240$ tokens in 60 s and $2{,}400$ in 10 min.

| Audio Representation Tier | Frame Rate $f_r$ (Hz) | Streams $Q$ | 60 s (Steps / Flattened) | 10 min (Steps / Flattened) | Flattened Multiple vs. Text |
|---|---:|---:|---:|---:|---:|
| **24 kHz Raw PCM** | 24,000 | 1 | 1,440,000 / 1,440,000 | 14,400,000 / 14,400,000 | $6{,}000.0\times$ |
| **100 Hz Log-Mel** | 100 | 1 | 6,000 / 6,000 | 60,000 / 60,000 | $25.0\times$ |
| **50 Hz SSL Encoder** | 50 | 1 | 3,000 / 3,000 | 30,000 / 30,000 | $12.5\times$ |
| **75 Hz × 8 EnCodec** | 75 | 8 | 4,500 / 36,000 | 45,000 / 360,000 | $150.0\times$ |
| **12.5 Hz × 8 Mimi** | 12.5 | 8 | 750 / 6,000 | 7,500 / 60,000 | $25.0\times$ (steps $3.125\times$) |
| **12.5 Hz × 1 Single Codebook** | 12.5 | 1 | 750 / 750 | 7,500 / 7,500 | $3.125\times$ |
| **Spoken Text Baseline** | 4 | 1 | 240 / 240 | 2,400 / 2,400 | $1.0\times$ |

Figure 6 puts both halves of this trade-off side by side—how steep the compression ladder is, and why frame rate cannot be pushed arbitrarily low:

![Figure 6: Nine-tier audio-to-text rate ladder and frame-rate vs. single-frame latency hyperbola](../figures_en/fig06_ch01_rate_mismatch_ladder.png)

Read Figure 6 in three steps to connect the ladder with the physical latency hyperbola:

1. **Panel (a) 9-tier log-scale rate ladder ($6{,}000\times$ span)**: Each major tick marks a $10\times$ drop from $24\ \mathrm{kHz}$ raw PCM (`24000 /s`) down to spoken BPE text (`4 /s`). Notice the second purple bar: naively flattening 8-RVQ $75\ \mathrm{Hz}$ EnCodec rebounds to `600 /s`—$6\times$ denser than $100\ \mathrm{Hz}$ Mel!
2. **Panel (b) shows the frame period $T_{\mathrm{frame}} = 1 / f_r$**. A system that buffers a full hop of new audio before each output waits $1 / f_r$ seconds, a whole second at $1\ \mathrm{Hz}$. At `U-Codec (5 Hz)` this takes $200\ \mathrm{ms}$, matching the red dotted **reference gap between conversational turns ($\approx 200\ \mathrm{ms}$)**. At `ZipCodec (6.25 Hz)` it takes $160\ \mathrm{ms}$.
3. **Green shaded `10–15 Hz Sweet spot`**: Mainstream **$12.5\ \mathrm{Hz}$** codecs (`Mimi / Qwen3-Omni`) sit right at the hyperbolic knee, pairing an $80\ \mathrm{ms}$ frame buffer with compact $3.125\times$ sequence length.

<a name="sec-1-2-2"></a>

### 1.2.2 Discrete Bitrate Formula and 1-Minute / 10-Minute / 1-Hour Expansion

For a discrete codec at frame rate $f_r\ \mathrm{Hz}$ with $Q$ codebooks of sizes $V_q > 1$, total bitrate (decimal `bps`/`kbps`) and compression ratio against $f_s\ \mathrm{Hz}$, $B_{\mathrm{bit}}$-bit raw PCM are:

$$R = f_r \sum_{q=1}^{Q} \log_2 V_q \quad [\mathrm{bps}], \tag{1-4}$$

$$\rho_{\mathrm{comp}} = \frac{f_s \cdot B_{\mathrm{bit}}}{R}. \tag{1-5}$$

Applying Eqs. (1-4) and (1-5) verifies six representative tokenizers (detailed in Chapter 3; see `E01-05` for three 2025–2026 transfer cases):

- **GLM-4-Voice** (`arXiv:2412.02612`): $12.5\ \mathrm{Hz}, Q = 1, V_1 = 16{,}384 = 2^{14}$ gives $R = 12.5 \times 14 = \mathbf{175.0\ \mathrm{bps}}$—a **$1{,}462.86\times$** compression against 16 kHz 16-bit PCM ($256{,}000\ \mathrm{bps}$).
- **Single-Codec** (see [Chapter 3](03_neural-codecs-tokenizers.md)): $24{,}000 / 1{,}024 = 23.4375\ \mathrm{Hz}, Q = 1, V_1 = 8{,}192 = 2^{13}$ gives $R = \mathbf{304.6875\ \mathrm{bps}}$.
- **NeuCodec** (see [Chapter 3](03_neural-codecs-tokenizers.md)): fixed $16\ \mathrm{kHz}$ input ($24\ \mathrm{kHz}$ decode), $50\ \mathrm{Hz}, Q = 1, V_1 = 65{,}536 = 2^{16}$ (8D FSQ `[4]*8`, little-endian basis) gives $R = \mathbf{800.0\ \mathrm{bps}}$—a **$320.0\times$** compression against 16 kHz 16-bit PCM.
- **Mimi** (`arXiv:2410.00037`): $12.5\ \mathrm{Hz}, Q = 8, V_q = 2{,}048 = 2^{11}$ gives $R = 12.5 \times 8 \times 11 = \mathbf{1{,}100.0\ \mathrm{bps}}$—a **$349.09\times$** compression against 24 kHz 16-bit PCM ($384{,}000\ \mathrm{bps}$).
- **EnCodec 24 kHz** (see [Chapter 3](03_neural-codecs-tokenizers.md)): $75\ \mathrm{Hz}, Q = 8, V_q = 1{,}024 = 2^{10}$ gives $R = 75 \times 8 \times 10 = \mathbf{6{,}000.0\ \mathrm{bps}}$—a **$64.0\times$** compression against 24 kHz PCM.
- **Step-Audio dual stream** (`arXiv:2502.11946`): a 16.7 Hz ($\approx 50/3\ \mathrm{Hz}$) linguistic stream ($V = 1{,}024$, 10 bits) interleaved 2:3 with a 25 Hz semantic stream ($V = 4{,}096$, 12 bits) yields $41.7\ \mathrm{tok/s}$ and $167 + 300 = \mathbf{467.0\ \mathrm{bps}}$.

Across 1-minute, 10-minute, and 1-hour clips, multi-codebook flattening quickly overflows a standard $128\mathrm{k} = 131{,}072$-token context window (Exercise `E01-03`):

| Codec & Scheduling Layout | 1 min (60 s) | 10 min (600 s) | 1 hour (3,600 s) | Max Duration in 128k Context |
|---|---:|---:|---:|---:|
| **EnCodec 75 Hz × 8 (Flattened)** | 36,000 | **360,000 (overflow)** | **2,160,000 (overflow)** | **3.64 min** |
| **EnCodec 75 Hz × 8 (Delay)** | 4,507 | 45,007 | **270,007 (overflow)** | **29.13 min** |
| **Mimi 12.5 Hz × 8 (Flattened)** | 6,000 | 60,000 | **360,000 (overflow)** | **21.85 min** |
| **Mimi 12.5 Hz × 8 (Temporal Steps)** | 750 | 7,500 | 45,000 | **174.76 min** ($\approx 2.91$ hours) |

Switching from flattened 75 Hz streams to parallel 12.5 Hz temporal steps boosts the audio capacity of an identical 128k window by $48\times$—from 3.64 minutes to nearly 3 hours.

<a name="sec-1-2-3"></a>

### 1.2.3 Quadratic Attention Compute and KV-Cache Memory Scaling

> **`[Forward Preview]` Two Scaling Laws Accessible with Gate 1A Arithmetic**: First, dense global self-attention compares all $N \times N$ pairs via length-$d_{\mathrm{model}}$ dot products ($2 N^2 d_{\mathrm{model}}$ FLOPs) and then sums $N$ weighted length-$d_{\mathrm{model}}$ value vectors (another $2 N^2 d_{\mathrm{model}}$ FLOPs), totaling **$4 N^2 d_{\mathrm{model}}$ FLOPs**—so halving frame rate cuts compute $4\times$. Second, streaming decoding saves **two fixed-size sticky notes** (Key and Value vectors) per past step per layer, making total VRAM a linear product of $2 \times$ layers $\times$ batch $\times$ heads $\times$ steps $\times$ head dim $\times$ precision bytes; full proofs appear in [Ch. 0 §0.2](00_math-foundations.md#sec-0-2) and [Ch. 14 §14.1](14_streaming-serving-edge.md#sec-14-1).

Under this black-box scaling law, per-layer attention floating-point operations (FLOPs, corresponding to $2 N^2 d_{\mathrm{model}}$ multiply-accumulates, MACs) scale as $4 N^2 d_{\mathrm{model}}$, so cutting frame rate from $f_{r,1}$ to $f_{r,2}$ reduces compute quadratically:

$$\frac{N_1^2}{N_2^2} = \left(\frac{f_{r,1} D}{f_{r,2} D}\right)^2 = \left(\frac{f_{r,1}}{f_{r,2}}\right)^2. \tag{1-6}$$

For 10 minutes of audio with $d_{\mathrm{model}} = 4{,}096$ (`E01-04`), 100 Hz Mel (60,000 frames) generates $3.6 \times 10^9$ pairs and $4 \times 60{,}000^2 \times 4{,}096 = 5.89824\times 10^{13}\ \mathrm{FLOPs} = \mathbf{58{,}982.4\ \mathrm{GFLOPs}}$ per layer. Dropping to 50 Hz cuts compute by $4\times$, and dropping to 12.5 Hz (7,500 steps) cuts it by **$64\times$** to $921.6\ \mathrm{GFLOPs}$; compared against 4 tok/s text, 100 Hz Mel remains **$625\times$** costlier.

Linear projections and FFN layers cost roughly $24 N d_{\mathrm{model}}^2$, crossing $4 N^2 d_{\mathrm{model}}$ near $N \sim 6 d_{\mathrm{model}} \approx 24{,}576$: 10-minute 100 Hz Mel (60,000 steps) is attention-bound while 12.5 Hz (7,500 steps) stays below that wall. Causal half-matrix FlashAttention halves prefill FLOPs to $2 N^2 d_{\mathrm{model}}$ yet leaves Eq. (1-6)'s ratio $(f_{r,1}/f_{r,2})^2$ unchanged.

Likewise, for a Grouped-Query Attention (GQA) backbone with $L_{\mathrm{lyr}}$ layers, batch size $B$, $H_{\mathrm{kv}}$ KV heads, head dimension $d_h$ (identical to Ch. 0's $d_k$), and $b_{\mathrm{elem}}$ bytes per element, historical KV-cache memory scales linearly with $N$ (the factor of $2$ accounts for both Key and Value sticky notes):

$$M_{\mathrm{KV}} = 2 L_{\mathrm{lyr}} B H_{\mathrm{kv}} N d_h b_{\mathrm{elem}} \quad [\mathrm{bytes}]. \tag{1-7}$$

Using strict binary units ($1\ \mathrm{KiB} = 1{,}024\ \mathrm{B}$, $1\ \mathrm{MiB} = 1{,}024^2\ \mathrm{B}$, $1\ \mathrm{GiB} = 1{,}024^3\ \mathrm{B}$) on a representative 7B–8B FP16 backbone ($L_{\mathrm{lyr}} = 32, B = 1, H_{\mathrm{kv}} = 8, d_h = 128, b_{\mathrm{elem}} = 2$), each token occupies $2 \times 32 \times 1 \times 8 \times 128 \times 2 = 131{,}072\ \mathrm{B} = \mathbf{128\ \mathrm{KiB}}$.

Evaluating Eq. (1-7) across frame rates (Exercise `E01-06`; see [Ch. 0 Figure 4(b)](00_math-foundations.md#sec-0-2-5) for the KV curves) shows the memory pressure sharply:

- **4 tok/s text**, 10 min (2,400 tokens): $\mathbf{300.0\ \mathrm{MiB}}$.
- **12.5 Hz temporal steps**, 10 min (7,500 tokens): $\mathbf{937.5\ \mathrm{MiB}}$; 1 hour (45,000 tokens): $\mathbf{5.49\ \mathrm{GiB}}$ (scaling to $\mathbf{87.89\ \mathrm{GiB}}$ at $B=16$ concurrent users, exceeding an 80 GiB GPU).
- **50 Hz SSL**, 10 min (30,000 tokens): $\mathbf{3.66\ \mathrm{GiB}}$.
- **600 tok/s flattened EnCodec**, 10 min (360,000 tokens): $\mathbf{43.95\ \mathrm{GiB}}$—the KV cache alone breaks a 24 GiB GPU. Within a 24 GiB KV budget, 600 tok/s flattened streams survive just **5.46 minutes**, whereas 12.5 Hz streams reach **262.14 minutes**.

Figure 7 quantifies both **context-window token explosion** and **quadratic self-attention compute multipliers** side by side:

![Figure 7: Context token explosion curves across audio representations and quadratic attention compute multipliers](../figures_en/fig07_ch01_context_token_explosion.png)

Read Figure 7 in three steps to verify both scaling constraints:

1. **Panel (a) the 10-minute vertical dashed line and `32k` / `128k` horizontal caps**: At $10\ \mathrm{min}$, solid red (`EnCodec 8-RVQ Flatten, 600 tok/s`) rockets to **$360\mathrm{k}$ tokens**, breaking the `128k` cap in under $4$ minutes; dark green diamonds (`Qwen3 AuT / Mimi, 12.5 tok/s`) stay at **$7{,}500$ steps** and remain comfortably inside `128k` even at $60\ \mathrm{min}$ ($45{,}000$ steps).
2. **Panel (b) log-scale quadratic compute multiplier bars**: Relative to spoken BPE text (`4.0 Hz = 1.0×`), `ZipCodec (6.25 Hz)` costs only `2.4×`, `AuT / Mimi (12.5 Hz)` `9.8×`, `S3Tok (25 Hz)` `39.1×`, and `Whisper (50 Hz)` `156×`, whereas flattened `EnCodec (600 Hz)` explodes by **`22,500×`**—exactly $(600/4)^2$!
3. **Core architectural rule**: Raising frame rate $10\times$ shrinks context capacity $10\times$ and inflates dense self-attention compute $100\times$—low frame rates without flattening are mandatory for long audio.

> **Failure Boundary**: Eqs. (1-6) and (1-7) assume global dense self-attention. Sliding-window attention, hybrid linear attention (e.g., Qwen3.5-Omni), or fixed-query cross-attention reduce long-sequence complexity to linear, yet front-ends must still compress raw waveforms to low frame rates first.

---

<a name="sec-1-3"></a>

## 1.3 Landscape of Six Architectural Paradigms (Paradigms A–F) & Historical Evolution

Driven by these modality boundaries and rate constraints, audio and omni-modal language models evolved rapidly between 2021 and 2026. Below we map five historical eras first, then dissect all six architectural paradigms under unified black-box I/O contracts.

<a name="sec-1-3-1"></a>

### 1.3.1 Five Evolutionary Eras (2021–2026)

The table below organizes milestone models chronologically by core architectural advance and remaining bottleneck, leaving internal tensor mechanics to each dedicated chapter:

| Evolutionary Era | Timeframe | Milestone Models (Curated Primary Landmarks) | Core Architectural Advance | Remaining Bottleneck |
|---|---|---|---|---|
| **Era 0: Cascaded Industrial Baseline** | Pre-2021–present | Whisper / Conformer + text LLM + VITS / HiFi-GAN | Clean modular decoupling, zero text-intelligence loss, easy hot-swapping and audit trails | Text bottleneck erases prosody and emotion; serial latency often exceeds 1 s |
| **Era 1: Textless Speech & Codec LMs** | 2021–2023 | GSLM (`2102.01192`), dGSLM (`2203.16502`), AudioLM (`2209.03143`), TWIST (`2305.13009`), MusicGen (`2306.05284`), AudioPaLM (`2306.12925`) | Proved discrete acoustic tokens support LM modeling; introduced hierarchical acoustic prediction, text warm-start, and delay patterns | Speech-only training lacks world knowledge; multi-stage cascades hinder live interaction |
| **Era 2: Encoder–Adapter & Long-Context Multimodal** | 2023–mid-2024 | Spirit-LM (`2402.05755`), Google Gemini 1.5 (`2403.05530`), Qwen2-Audio (`2407.10759`); plus LTU, SALMONN | Connected continuous audio encoders to LLMs; introduced word-level interleaving and million-token native audiovisual understanding | Understanding-only paths cannot speak natively; ASR bias weakens ambient audio perception |
| **Era 3: Native End-to-End & Full-Duplex Inflection** | May 2024–early 2025 | OpenAI GPT-4o (`2410.21276`), SyncLLM (`2409.15594`), Moshi (`2410.00037`), GLM-4-Voice (`2412.02612`); plus LLaMA-Omni, Freeze-Omni | Closed and open systems crossed sub-300 ms native speech dialogue and L1/L2 full-duplex; 12.5 Hz tokenizers and Inner Monologue matured | Overlapping full-duplex data scarce; complex reasoning drops sharply under lockstep clocks |
| **Era 4: MoE Omni, Frontier Reasoning & Diffusion** | 2025–late 2026 | Step-Audio (`2502.11946`), Google Gemini 2.5 (`2507.06261`), Qwen3/3.5-Omni (`2509.17765` / `2604.15804`), MiniCPM-o 4.5 (`2604.27393`) | Thinker–Talker MoE decoupling curbing forgetting; frontier closed-source native audio reasoning, open Audio RL, and continuous/discrete diffusion | Dual-backbone KV memory and batch scheduling complexity; tension between non-AR diffusion and streaming |

Closed-source milestones (GPT-4o, Gemini 1.5 and 2.5) alongside open landmarks (AudioLM, AudioPaLM, Moshi, Qwen3/3.5-Omni, MiniCPM-o 4.5) trace one clear arc from cascades to native four-modality duplex interaction. Detailed model parameters, tokenizer-depth splits (e.g., Qwen3-Omni and MiMo-Audio), and late-2026 quantitative tables live in [Chapters 3–4](03_neural-codecs-tokenizers.md), [Chapter 15](15_evaluation-benchmarks-selection.md), and Layer-2 Handbook [`HB-06`](../codes/chapters/ch00/research_en/06_benchmarks_errata_and_licenses.md).

<a name="sec-1-3-2"></a>

### 1.3.2 Six Architectural Paradigms (Paradigms A–F): Pain-Point Evolution & I/O Contracts

Rather than memorizing six isolated museum cases, **follow our 3-second sarcastic flight-rebooking clip through every bottleneck**—each paradigm was forced into existence by the exact flaw of the one before it:

- **A (Cascade)** handles the rebooking first, yet suffers two structural bottlenecks: over $1\ \mathrm{s}$ of serial waiting and a text choke point that wipes out the sarcastic sigh.
- **B (Continuous Encoder + Adapter)** removes the transcription wall so the LLM hears tone and cafe noise directly—yet B can only listen and output text, **never speak**.
- **C (Interleaved Discrete AR)** tokenizes speech and interleaves it with text (`T A A T A A`) inside one standard LLM so it speaks natively—yet ultra-low single-codebook bitrates drop rich timbre and ambience.
- **D (Multi-Stream / Depth Sub-Net)** adds $8$ parallel codebooks plus a fast depth relay to hit high fidelity and $\approx 200\ \mathrm{ms}$ full-duplex—yet lockstep ticking causes steep "Voice Tax" on hard reasoning.
- **E (Thinker–Talker Dual-Brain)** splits a calm reasoning brain (`Thinker`) from a streaming voice head (`Talker`), pairing near-zero Voice Tax with sub-$250\ \mathrm{ms}$ audio output.
- **F (Continuous Latent / Diffusion)** drops discrete codebooks altogether to pursue quantization-free fidelity and bidirectional local audio editing.

With that causal chain in mind, examine each paradigm's black-box I/O contract and failure boundary (internal tensor mechanics live in each owning chapter):

**Paradigm A: Cascaded Pipeline (ASR → Text LLM → TTS) and Semi-Cascaded Variants**

Paradigm A inserts two discrete text bottlenecks—input transcript $\hat{\mathbf{w}}_{\mathrm{in}}$ and reply text $\hat{\mathbf{w}}_{\mathrm{out}}$—between input speech $\mathbf{x}_{\mathrm{aud}}$ and output speech $\mathbf{y}_{\mathrm{aud}}$, typically decoded as point estimates:

$$\hat{\mathbf{w}}_{\mathrm{in}} = \arg\max_{\mathbf{w}} P_{\mathrm{ASR}}(\mathbf{w} \mid \mathbf{x}_{\mathrm{aud}}), \quad
\hat{\mathbf{w}}_{\mathrm{out}} \sim P_{\mathrm{LLM}}(\cdot \mid \hat{\mathbf{w}}_{\mathrm{in}}), \quad
\mathbf{y}_{\mathrm{aud}} \sim P_{\mathrm{TTS}}(\cdot \mid \hat{\mathbf{w}}_{\mathrm{out}}). \tag{1-8}$$

- **Contract & strengths**: Lowest LLM token rate ($\approx 4\ \mathrm{tok/s}$), zero weight contamination of the text backbone, easiest hot-swapping of frontier LLMs, and complete text audit trails. Semi-cascaded variants pass side-channel emotion tags or prosody vectors to soften information loss.
- **Failure boundary**: Whenever intent hinges on sarcasm, hesitation, or ambient acoustics, the text bottleneck causes irreversible information collapse; five serial waits typically yield 700–1,500 ms TTFA (see Chapter 10).

**Paradigm B: Continuous Audio Encoder + Cross-Modal Adapter → Text LLM**

Paradigm B eliminates transcription, feeding 100 Hz Mel spectrograms through a continuous encoder and downsampling projector (MLP, strided convolution, windowed Q-Former, or gated cross-attention; see Chapter 2) at 3–25 Hz directly into a text LLM to emit text (Qwen2-Audio, SALMONN, Audio Flamingo 3, Voxtral).

- **Contract & strengths**: Zero input quantization loss; handles speech, music, and environmental audio jointly, taking just 7,500 steps for 10 minutes at 12.5 Hz.
- **Failure boundary**: Covers understanding ($\mathcal{A} \times \mathcal{T} \to \mathcal{T}$) only and cannot speak natively; encoders trained purely on ASR tend to discard non-speech and speaker cues (Chapters 2 & 7).

**Paradigm C: Single-Stream & Interleaved Discrete-Token Autoregressive LM**

Paradigm C appends discrete audio tokens to the text vocabulary under one unified autoregressive objective. Beyond speech-only streams (GSLM, TWIST) and turn-level text-then-speech switching (SpeechGPT), streaming interleaving is representative: GLM-4-Voice strictly alternates **13 text : 26 speech (1:2)** tokens over a 12.5 Hz single codebook; Step-Audio interleaves 16.7 Hz and 25 Hz dual codebooks 2:3 (41.7 tok/s); Kimi-Audio fuses discrete and continuous inputs with parallel text/audio heads (Chapters 3 & 4).

- **Contract & strengths**: Reuses standard Transformer architectures and serving stacks with minimal modification, supporting 300–800 ms streaming speech synthesis.
- **Failure boundary**: Ultra-low single-codebook bitrates (e.g., 175 bps) struggle with rich timbre and complex backgrounds, and full-parameter joint training risks text-reasoning degradation without massive text replay.

**Paradigm D: Multi-Stream, Hierarchical & Temporal–Depth Autoregressive Models**

When high-fidelity speech, music, or full-duplex audio requires $Q \in \{4, 8, 16\}$ parallel codebooks per frame, Paradigm D avoids flattening by using multi-stage cascades (AudioLM, VALL-E), diagonal delay patterns (MusicGen, Mini-Omni, adding only $Q - 1$ steps), or Temporal–Depth hierarchies. Moshi's temporal backbone, for instance, merges 8 user codebooks, 8 system codebooks, and 1 Inner Monologue text token (17 streams) every 80 ms before a lightweight depth network decodes layers sequentially (Chapters 6 & 11).

- **Contract & strengths**: Locks backbone length to 12.5 Hz while retaining multi-codebook fidelity, enabling native L2 synchronous full-duplex dialogue at 160–250 ms latency.
- **Failure boundary**: Rigid frame-synchronous ticking executes forward passes and consumes KV cache even during silence, and lockstep speaking leaves little room for extended chain-of-thought reasoning.

**Paradigm E: Decoupled Thinker–Talker Dual-System Architecture**

Paradigm E has become the dominant industrial omni-modal design, represented by Qwen2.5/3/3.5-Omni, Freeze-Omni, LLaMA-Omni 2, MinMo, and the on-device 9B full-duplex MiniCPM-o 4.5. It decouples a multimodal reasoning backbone (**Thinker**) from a streaming acoustic backbone (**Talker**), bridging them via continuous hidden states for semantic and prosodic context (Chapters 6, 11 & 13).

- **Contract & strengths**: Decoupling or freezing the text backbone (as in Freeze-Omni) nearly eliminates Voice Tax; paired with a causal vocoder (such as Qwen3-Omni's Code2Wav), it delivers 210–250 ms cold-start streaming and supports L1 sidecar or L2 time-division-multiplexed full-duplex control.
- **Failure boundary**: Serving must manage dual KV caches and cross-module scheduling, complicating memory and batching; if interrupted speech progress from Talker is not written back to Thinker, dialogue state drifts.

**Paradigm F: Tokenizer-Free Continuous Latent & Non-AR / Discrete Diffusion Models**

Paradigm F breaks either discrete quantization or strict left-to-right frame autoregression. Continuous approaches predict Mel spectrograms or continuous autoencoder patches either autoregressively or via whole-utterance or local flow matching (MELLE, SALAD, DiTAR, F5-TTS, Kyutai CALM, VibeVoice, VoxCPM2; Chapters 5 & 16), while discrete diffusion LMs recover audio or text via few-step parallel denoising (MaskGCT, DIFFA-2, Whisper-LLaDA, LLaDA-TTS; Chapter 17).

- **Contract & strengths**: Continuous models eliminate quantization distortion and shrink sequence lengths through patching; bidirectional diffusion leverages both past and future context natively for seamless local audio editing and parallel decoding.
- **Failure boundary**: Whole-utterance non-AR and global diffusion typically require specifying total length upfront, complicating open-ended streaming dialogue (mitigated via chunked flow matching or block diffusion); iterative denoising also raises per-chunk compute latency.

Figure 94 lays out all six distinct signal topologies side by side. Treat unfamiliar acronyms as black-box labels for now: `AuT` and `ViT` are audio and vision encoders, `VAE` is a continuous autoencoder, and `Code2Wav` is a streaming vocoder (Chapters 2–6):

![Figure 94: Six distinct architectural topologies (Paradigms A-F) and rate contracts](../figures_en/fig94_concept_six_paradigms_io.png)

Read Figure 94 in three steps to see the structural split between top and bottom rows:

1. **Top row (`① A → ② B → ③ C`, tearing down the text bottleneck)**: `① A` puts a dashed red `Text` funnel ("No prosody", "Serial latency stacks") between ASR and TTS; `② B` routes Mel spectrograms through `AuT + Adapt` into a frozen LLM to keep prosody yet stops at `Text Only`; `③ C` interleaves VQ speech tokens and BPE text (`T A A T A A`) in one `Causal AR` stream to speak natively.
2. **Bottom row (`④ D → ⑤ E → ⑥ F`, multi-stream, dual-brain & continuous)**: `④ D` (Moshi style) couples horizontal temporal states $h_1, h_2, h_3$ with vertical `Depth Relay` staircases to decode `Mimi 8-RVQ` directly ($\approx 200\ \mathrm{ms}$); `⑤ E` (Qwen3-Omni style) forks `Thinker` into dashed `Text w_i (0 speech tax)` plus hidden bridge $h_i \to$ `Talker → Code2Wav` ($\approx 234\ \mathrm{ms}$); `⑥ F` (VibeVoice style) drops discrete tokens completely, denoising continuous VAE latents $z_0 \to z_1$ in parallel.
3. **Bottom footer of each card**: No single topology dominates every axis—pushing toward native full-duplex and quantization-free fidelity increases scheduling and anti-forgetting complexity.

The comparison matrix below aligns all six paradigms across key engineering axes (matches `E01-07`):

| Comparison Dimension | Paradigm A: Cascade | Paradigm B: Encoder + Adapter | Paradigm C: Single-Stream AR | Paradigm D: Multi-Stream / Temporal–Depth | Paradigm E: Thinker–Talker | Paradigm F: Continuous / Diffusion Hybrid |
|---|---|---|---|---|---|---|
| **Typical I/O** | $\mathcal{S} \to \mathcal{S}$ | $\mathcal{A}, \mathcal{T} \to \mathcal{T}$ | $\mathcal{S}, \mathcal{T} \to \mathcal{S}, \mathcal{T}$ | $\mathcal{S}^{(\mathrm{usr})} \leftrightarrow \mathcal{S}^{(\mathrm{sys})}, \mathcal{T}$ | $\mathcal{T}, \mathcal{A}, \mathcal{I}, \mathcal{V} \to \mathcal{T}, \mathcal{S}$ | $\mathcal{A}, \mathcal{T} \to \mathcal{A}, \mathcal{T}$ |
| **Audio Representation** | Plain text transcript | Continuous encoder features | Single/dual discrete codebooks | Parallel multi-stage codebooks | Continuous input + multi-codebook output | Continuous patches or bidirectional diffusion |
| **10-Min Backbone Steps** | $\approx 2{,}400$ | $\approx 7{,}500$ | $\approx 7{,}500$ | $\approx 7{,}500$ | $\approx 7{,}500$ | Depends on patch size & steps |
| **Paralinguistic Fidelity** | Lost at text bottleneck | Preserved on input only | Limited by single-codebook capacity | High (multi-codebook dual track) | High (continuous input + 16 codebooks) | Very high (no quantization loss) |
| **Text Intelligence Retention** | **Near-zero loss** | Robust | Needs massive text replay | Constrained by lockstep clock | **Near-zero loss (decoupled/frozen)** | Depends on backbone freezing |
| **Cold-Start TTFA** | 700–1,500 ms | N/A | 300–800 ms | **160–250 ms** | **210–250 ms** | 150 ms (chunked) to >1 s |
| **Native Full-Duplex** | L0 external truncation only | No | Requires L2 time-slice interleaving | **Native L2** | **L1 or L2 TDM** | Active frontier |
| **Owning Chapters** | Chapters 4, 5, 10 | Chapters 2, 7 | Chapters 3, 6 | Chapters 6, 9 | Chapters 6, 9, 14 | Chapters 5, 17 |

---

<a name="sec-1-4"></a>

## 1.4 Real-Time Metrics (RTF, TTFA, V2V) and the "Voice Tax"

Bringing speech and omni-modal models into real interaction requires clearing two hard barriers: a **time wall** defined by real-time throughput and response latency, and an **intelligence wall** where models transcribe words accurately yet reason far worse than on text.

<a name="sec-1-4-1"></a>

### 1.4.1 Hop-Normalized RTF, RTFx & the "Window-Length Normalization Trap"

Assume one worker serving frames in arrival order, with a constant processing time and fixed spacing. If processing exceeds that spacing, each new frame adds work that the worker cannot clear before the next arrival. With variable processing times, a late frame can miss its deadline even if the queue later empties.

Let $T_{\mathrm{hop}} > 0$ be the new audio duration per streaming step (hop / chunk stride) and $T_{\mathrm{proc}} \ge 0$ be the processing time for that step. Under Red Line 3 of the book's audio evaluation rules, **Real-Time Factor (RTF)** and **Real-Time Speedup (RTFx)** are defined strictly as:

$$\mathrm{RTF} = \frac{T_{\mathrm{proc}}}{T_{\mathrm{hop}}}, \qquad \mathrm{RTFx} = \frac{1}{\mathrm{RTF}} = \frac{T_{\mathrm{hop}}}{T_{\mathrm{proc}}}. \tag{1-9}$$

Sustainable real-time operation requires $\mathrm{RTF} \le 1$ (equivalently $\mathrm{RTFx} \ge 1\times$); multi-tenant production services typically target $\mathrm{RTF} \le 0.5$ for headroom.

**Minimal example and the window-length normalization trap**: A pervasive reporting bug substitutes **analysis window length** $T_{\mathrm{win}}$ for **hop size** $T_{\mathrm{hop}}$ in the denominator. Consider a standard 16 kHz front-end with $T_{\mathrm{win}} = 25\ \mathrm{ms}$, $T_{\mathrm{hop}} = 10\ \mathrm{ms}$, and edge compute time $T_{\mathrm{proc}} = 12\ \mathrm{ms}$ (Exercise `E01-08`):

1. **True hop-normalized metric**: 100 frames arrive every second, requiring $1{,}200\ \mathrm{ms}$ of compute per second; thus $\mathrm{RTF}_{\mathrm{true}} = 12 / 10 = \mathbf{1.20} > 1$ ($\mathrm{RTFx} = 0.8333\times$), **not real-time**.
2. **Spurious window-normalized metric**: Dividing by $T_{\mathrm{win}} = 25\ \mathrm{ms}$ produces $\mathrm{RTF}_{\mathrm{fake}} = 12 / 25 = \mathbf{0.48} < 1$, fabricating an illusion of $>2\times$ real-time speed.
3. **Underestimation factor and backlog law**: Window normalization systematically understates load by the overlap factor $T_{\mathrm{win}} / T_{\mathrm{hop}}$, and over $D$ seconds of streaming an unrecoverable backlog $\Delta_{\mathrm{q}}(D)$ builds up:

$$\frac{\mathrm{RTF}_{\mathrm{true}}}{\mathrm{RTF}_{\mathrm{fake}}} = \frac{T_{\mathrm{win}}}{T_{\mathrm{hop}}}, \qquad
\Delta_{\mathrm{q}}(D) = D \cdot \max\!\left(0,\; \mathrm{RTF}_{\mathrm{true}} - 1\right). \tag{1-10}$$

Boundary check: without overlap ($T_{\mathrm{win}} = T_{\mathrm{hop}}$) both definitions coincide; with $2.5\times$ overlap ($25 / 10$), window normalization hides a severe overload. After 60 seconds of streaming, this system falls behind by $60 \times 0.20 = \mathbf{12.0\ \mathrm{s}}$.

Let $W_i$ be the wait before frame $i$ starts, $C_i$ its service time and $H$ the time between arrivals, all in ms. Start with $W_1=0$. At the next arrival the remaining work is $W_{i+1}=\max(0,W_i+C_i-H)$. Meeting every one-hop deadline requires $W_i+C_i\le H$ for every frame.

For $H=10$ and alternating service times of 15 and 4 ms, $W_2 = \max(0, 0 + 15 - 10) = 5\ \mathrm{ms}$ (frame 1 misses its 10 ms deadline by 5 ms) and $W_3 = \max(0, 5 + 4 - 10) = 0\ \mathrm{ms}$, repeating 0, 5, 0, 5 ms. Because mean $\overline{\mathrm{RTF}} = 9.5 / 10 = 0.95 \le 1$, the queue stays bounded, whereas constant 12 ms service adds 2 ms per step.

Likewise, always distinguish **`streaming` (chunked)** from **`strictly causal`**. If a streaming module requires $N_{\mathrm{look}} \ge 0$ future hops before emitting the current step, its algorithmic latency and Time-to-First-Audio (TTFA) lower bound are:

$$L_{\mathrm{alg}} = (1 + N_{\mathrm{look}})\, T_{\mathrm{hop}}, \qquad
L_{\mathrm{TTFA}} = L_{\mathrm{alg}} + T_{\mathrm{proc}} + L_{\mathrm{net}}. \tag{1-11}$$

Only $N_{\mathrm{look}} = 0$ is strictly causal, starting computation as soon as one hop arrives. With $T_{\mathrm{hop}} = 80\ \mathrm{ms}$, $T_{\mathrm{proc}} = 35\ \mathrm{ms}$, and $L_{\mathrm{net}} = 60\ \mathrm{ms}$ (Exercise `E01-09`), a strictly causal module achieves TTFA of $80 + 35 + 60 = \mathbf{175\ \mathrm{ms}}$.

By contrast, a "streaming" module using 3 lookahead frames pays an extra $3 \times 80 = 240\ \mathrm{ms}$ waiting on future audio, pushing total TTFA to **$415\ \mathrm{ms}$**. Note that Eq. (1-11) tracks steady-state hop cadence; without boundary zero-padding, cold-start frame 0 adds $T_{\mathrm{win}} - T_{\mathrm{hop}}$ to fill the first window (e.g., [Quickstart](00a_quickstart.md)'s `35 ms` first group vs. `20 ms` hop; see Ch. 2 Eq. 2-18).

> **Failure Boundary**: Any claim of $\mathrm{RTF} < 1$ that omits its hop denominator, lookahead frame count $N_{\mathrm{look}}$, hardware target, and batch concurrency is not engineering-reproducible.

<a name="sec-1-4-2"></a>

### 1.4.2 Human 200 ms Turn-Taking Gaps vs. Machine V2V Latency Waterfalls

Cross-linguistic empirical work by Stivers et al. (2009) across ten languages found that natural human turn-taking pauses cluster around **$200\ \mathrm{ms}$**. Levinson (2016) further showed that planning even a single spoken word in the human brain takes over $600\ \mathrm{ms}$—so how do humans answer in $200\ \mathrm{ms}$? Because the listener predicts turn completion about $400\ \mathrm{ms}$ early and starts preparing while still listening, whereas a cascaded pipeline waits until total silence plus a $300\ \mathrm{ms}$ confirmation delay before starting at all.

A Paradigm A cascade waits serially across five stages—Voice Activity / End-of-Turn detection (VAD/EOT), ASR, LLM, TTS, and network transport—yielding an end-to-end Voice-to-Voice (V2V) critical path of:

$$L_{\mathrm{V2V}}^{\mathrm{casc}} = L_{\mathrm{VAD/EOT}} + L_{\mathrm{ASR}} + L_{\mathrm{LLM}} + L_{\mathrm{TTS}} + L_{\mathrm{net}}. \tag{1-12}$$

Evaluating the book's unified three-scenario V2V latency baseline (reconciled across [Overview](00_overview.md), `E01-10`, and Chapter 10 `E10-01`):

- **Scenario 1 — Legacy Unoptimized Cascade (`1,150 ms`)**: The didactic 5-stage budget totals $300 + 200 + 350 + 220 + 80 = \mathbf{1{,}150\ \mathrm{ms}}$, overshooting human pacing by **$950\ \mathrm{ms}$** (rising to **$1{,}500\ \mathrm{ms}$** with $650\ \mathrm{ms}$ noisy-room VAD hangover, where endpointing takes $43.33\%$). A typical 8-hop production cascade sums to `785.0 ms` in stage medians (`P95 = 927.6 ms`, Ch. 10 `E10-01/02`).
- **Scenario 2 — Optimized Speculative Cascade (`370–410 ms`)**: Merging conversational semantic EOT with preemptive LLM generation and fast clause-streamed TTS drops the 7-hop sum of medians to **`370.0 ms`** in Ch. 10 `E10-01` (typical production window **`370–410 ms`**, `P95 = 421.4 ms` in `E10-02`).
- **Scenario 3 — Native Full-Duplex Speech-to-Speech (S2S, `240–295 ms`)**: The pure causal neural loop runs in `240 ms` ($80 + 100 + 60\ \mathrm{ms}$), giving a 4-hop median sum of **`295.0 ms`** (`P95 = 343.9 ms` in `E10-01/02`) or **`320 ms`** under `E01-10`'s $80\ \mathrm{ms}$ network buffer (**$3.59\times$** faster than the legacy cascade). Hear this gap in [Browser Lab 4](../assets/readme/lab/lab04_duplex_latency_bargein.html?lang=en).

<a name="sec-1-4-3"></a>

### 1.4.3 Data Processing Inequality Toy Proof: Why 0% WER Still Loses Tone

> **Information loss in a text bottleneck.** Let $Y$ denote intent, $X$ the audio, and $\hat W$ the transcript. If $\hat W$ depends only on $X$, the chain rule gives $I(Y;X) + I(Y;\hat W\mid X) = I(Y;X,\hat W) = I(Y;\hat W) + I(Y;X\mid\hat W)$. Since $I(Y;\hat W\mid X)=0$ and $I(Y;X\mid\hat W)\ge 0$, the data processing inequality guarantees $I(Y;\hat W)\le I(Y;X)$. A separate audio input into the downstream model changes this premise.

Construct a minimal binary model (Exercise `E01-11`): true intent $Y \in \{0, 1\}$ is the XOR of literal word polarity $W \in \{0, 1\}$ and independent sarcastic prosody $S \in \{0, 1\}$, i.e., $Y = W \oplus S$, with $P(W = 1) = 0.5$ and sarcasm rate $P(S = 1) = p_{\mathrm{irony}} = 0.25$. Four everyday replies turn that XOR into plain intuition:

| Literal Words $W$ | Sarcastic Prosody $S$ | True Intent $Y = W \oplus S$ | Everyday Dialogue Example |
|---|---|---|---|
| `1` (positive words) | `0` (sincere tone) | **`1` (genuine praise)** | "Great job!" (warm and upbeat) |
| `1` (positive words) | `1` (sarcastic drawl) | **`0` (real complaint)** | "Sure, great job..." (heavy sigh) |
| `0` (negative words) | `0` (sincere tone) | **`0` (real complaint)** | "That was awful." (flat frustration) |
| `0` (negative words) | `1` (playful teasing) | **`1` (playful praise)** | "You're so bad!" (laughing playfully) |

Let full speech observation be $X = (W, A)$, where acoustic channel $A$ reflects $S$ with error rate $\epsilon_a$, while cascaded transcript $\hat{W}$ reflects $W$ with word error rate (WER) $\epsilon_w$ and drops $A$ entirely. Because $Y \to X \to \hat{W}$ forms a Markov processing chain, discrete mutual information obeys:

$$H(Y) = -\sum_{y} P(y)\log_2 P(y), \qquad
I(Y; \hat{W}) = H(Y) - H(Y \mid \hat{W}) \le I(Y; X). \tag{1-13}$$

**Step-by-step calculation (noiseless ideal $\epsilon_a = 0, \epsilon_w = 0$)**:

1. $P(Y = 1) = 0.5 \times 0.75 + 0.5 \times 0.25 = 0.5$, giving intent entropy $H(Y) = 1.0000\ \mathrm{bit}$.
2. Given full speech $X = (W, S)$, $Y = W \oplus S$ is deterministic ($H(Y \mid X) = 0$), so $I(Y; X) = \mathbf{1.0000\ \mathrm{bit}}$ and Bayes-optimal accuracy is $100\%$.
3. Through a 0% WER text bottleneck observing only $\hat{W} = W$, intent still flips with probability $0.25$, so $H(Y \mid \hat{W}) = -(0.25\log_2 0.25 + 0.75\log_2 0.75) \approx \mathbf{0.811278\ \mathrm{bit}}$.
4. Therefore $I(Y; \hat{W}) = 1 - 0.811278 = \mathbf{0.188722\ \mathrm{bit}}$: even at zero transcription error, the text bottleneck permanently destroys **$81.13\%$** of intent information and caps text-only accuracy at $75\%$.

**Boundary checks & noisy Bayesian hand calculation**: With zero sarcasm ($p_{\mathrm{irony}} = 0$), text retains all $1.0\ \mathrm{bit}$ (lossless literal Q&A); at $p_{\mathrm{irony}} = 0.5$, $I(Y; \hat{W}) = \mathbf{0\ \mathrm{bit}}$ and text collapses completely. Now test realistic channel noise $\epsilon_a = 0.10, \epsilon_w = 0.05$ ($p_{\mathrm{irony}} = 0.25$) line by line:

- **Plain-text branch**: With transcription error indicator $E_w \sim \mathrm{Bernoulli}(\epsilon_w)$, the mismatch $Y \oplus \hat{W} = S \oplus E_w$ XORs two independent flips with probability $0.25 \times 0.95 + 0.75 \times 0.05 = \mathbf{0.275}$, giving $I(Y; \hat{W}) = 1 - H_2(0.275) \approx \mathbf{0.1515\ \mathrm{bit}}$.
- **Full-speech branch**: Since $X=(W,A)$ reveals $W$ noiselessly and $W \perp (S,A)$, we have $H(Y \mid X) = H(W \oplus S \mid W, A) = H(S \mid W, A) = H(S \mid A)$. Marginals $P(A=1)=0.30$ and $P(A=0)=0.70$ give Bayes posteriors $P(S=1\mid A=1)=0.75$ and $P(S=1\mid A=0)=1/28\approx 0.0357$, yielding $H(S\mid A)=0.30\,H_2(0.75)+0.70\,H_2(1/28)\approx \mathbf{0.3990\ \mathrm{bit}}$ and $I(Y;X)=\mathbf{0.6010\ \mathrm{bit}}$—nearly $4\times$ higher than text, upholding $I(Y;\hat{W})\le I(Y;X)$.

<a name="sec-1-4-4"></a>

### 1.4.4 The "Voice Tax": Why Models Hear Every Word Yet Reason Worse

If native speech models bypass the text bottleneck and slash latency, why do high-stakes applications still favor cascades? The core obstacle is the **"Voice Tax"**: given identical reasoning tasks in clean speech versus equivalent text, native speech models score far lower on speech even when internal word recognition is nearly flawless.

Let $A_{\mathrm{text}}$ and $A_{\mathrm{voice}}$ denote text and voice-native scores (in percentage points). Define absolute drop and relative Voice Tax as:

$$\Delta_{\mathrm{tax}} = A_{\mathrm{text}} - A_{\mathrm{voice}}, \qquad
\eta_{\mathrm{tax}} = \frac{A_{\mathrm{text}} - A_{\mathrm{voice}}}{A_{\mathrm{text}}}. \tag{1-14}$$

Four primary empirical findings establish both the magnitude and mechanistic origin of the Voice Tax:

1. **Empirical cliff (VERA, `arXiv:2509.26542`)**: Spanning five spoken-reasoning tracks—Math, Web, Science, Long-Context, and Factual QA—synthesized into natural voice prompts for matched text-versus-speech scoring (see Chapter 15 §15.2 for the 8-element reporting rubric), VERA evaluates 2,931 voice-native reasoning items. On competition math, frontier text models hit **$74.8\%$** while voice-native models plunge to **$6.1\%$**—an absolute drop $\Delta_{\mathrm{tax}} = \mathbf{68.7}$ points, intelligence retention of just **$8.16\%$**, and relative Voice Tax of **$91.84\%$**, with fast streaming models clustering near a **$10\%$** low-latency plateau.
2. **Stage-wise quantification (S2SBench, `arXiv:2505.14438`)**. For each speech or matched text prompt, S2SBench compares the perplexities of a plausible and an implausible text continuation ($\Delta\mathrm{PPL}$). A lower perplexity for the plausible continuation counts as correct. The study compares accuracy and losses across training stages.
3. **Direction and distance (`arXiv:2510.12116`) and limits of geometric alignment (Hsu et al., `arXiv:2603.01502`)**: Cosine similarity and Euclidean distance between speech and text states can rise together with depth, and Qwen2.5-Omni and MiniCPM-o align in middle layers yet differ in late-layer margins. In a **2D Softmax example** with $\mathbf{w}_1=[1,0]^\top, \mathbf{w}_2=[0,0]^\top$ (no bias), the logit margin $\Delta z = (\mathbf{w}_1-\mathbf{w}_2)^\top\mathbf{h} = \lVert\mathbf{h}\rVert_2\cos\theta$ scales with norm while cosine ignores norm: text $[10,0]^\top$ and speech $[1,0]^\top$ share **`1.00`** cosine yet have margins $10$ vs. $1$ (single-step probabilities $99.995\%$ vs. $73.1\%$), separating 5-step accuracy into $0.99995^5 \approx \mathbf{99.98\%}$ vs. $0.731^5 \approx \mathbf{20.9\%}$.
4. **Two-layer empirical gap (Big-Bench Audio & `arXiv:2512.23808`)**: Voice Tax hits twice—first on speech input (text $\to$ S2T), and again on speech output (S2T $\to$ S2S). On Big-Bench Audio, the 2024 GPT-4o baseline drops from **$92.0\%$** text to **$66.0\%$** speech (**$-26.0\ \mathrm{pp}$**), and even strong open 7B models lose an extra $0.6\text{–}12.7\ \mathrm{pp}$ when switching their reply from text (S2T) to speech (S2S).

Figure 8 places both layers of the Voice Tax—"text vs. native speech" and "S2T vs. S2S"—side by side:

![Figure 8: VERA and Big-Bench Audio classic Voice Tax cliffs and same-backbone S2T vs. S2S speech-output loss](../figures_en/fig08_ch01_voice_tax_gap.png)

Read Figure 8 in three steps to see how both layers compound on hard reasoning:

1. **Panel (a) two classic text-vs.-speech cliffs**: On **VERA Competition Math**, accuracy plunges from blue $74.8\%$ to hatched red $6.1\%$ (**$-68.7\ \mathrm{pp}$**), with the gold dotted line marking the **VERA low-latency streaming base ($\approx 10\%$)**; on **Big-Bench Audio**, GPT-4o (2024 baseline) still drops from $92.0\%$ to $66.0\%$ (**$-26.0\ \mathrm{pp}$**).
2. **Panel (b) isolating the second "speaking tax" (S2T → S2S)**: Switching only the output from text (green) to speech (hatched tan) on Big-Bench Audio drops `MiMo-Audio 7B` from `72.9%` to `60.2%` (`-12.7 pp`), `Kimi-Audio 7B` by `-8.4 pp`, `Step-Audio 2-mini-7B` by `-3.4 pp`, and `Gemini 2.5 Flash` by `-3.0 pp`, whereas decoupled Thinker–Talker `Qwen2.5 Omni-7B` (`54.2% → 53.6%`) loses only **`-0.6 pp`**!
3. **Connect §1.4.3 and Figure 8**: In the XOR example the transcript loses $81.13\%$ of the mutual information about intent. On a separate evaluation, voice models pay a $26\text{–}69\ \mathrm{pp}$ Voice Tax on deep logic—resolving this tension drives Chapters 6, 7, and 11–13.

Four mitigation strategies have emerged in response: decoupled or frozen Thinker–Talker backbones (Qwen3-Omni, Freeze-Omni), Inner Monologue and text-interleaved scaffolding (Moshi, GLM-4-Voice), representation- and behavior-level audio RL—such as TARS (`arXiv:2601.05543`), R1-AQA, and Audio-Reasoner (Chapters 7 & 10)—and fast/slow dual-speed asynchronous reasoning (fast conversational acknowledgment paired with background slow thinking; Chapter 10).

> **Failure Boundary**: Voice Tax surfaces mainly in multi-step symbolic reasoning and strict-constraint tasks. In empathetic dialogue, ambient sound recognition, and casual spoken chat, native speech models outperform text cascades in naturalness and paralinguistic understanding. Full eight-element benchmark reporting and the four audio evaluation red lines are detailed in Chapter 15.

<a name="sec-1-4-5"></a>

### 1.4.5 Book-Wide Evaluation Metrics & Four-Layer License Quick-Reference Card

Before diving into architecture design, data recipes, and benchmark experiments, keep two quick-reference rulers at hand. The first calibrates the 11 evaluation metrics that recur throughout the book alongside their statistical and protocol traps; full audit details live in [Chapter 15 §15.2–§15.3, §15.7](15_evaluation-benchmarks-selection.md#sec-15-2) and [Chapter 13 §13.3.1](13_audio-reinforcement-learning.md#sec-13-3-1). The second flags commercial licensing blockers early; see the full four-layer audit in [Chapter 11 §11.2](11_data-engineering-and-multimodal-pretraining.md#sec-11-2), [Chapter 15 §15.5](15_evaluation-benchmarks-selection.md#sec-15-5), and [HB-06 §3](../codes/chapters/ch00/research_en/06_benchmarks_errata_and_licenses.md).

#### Part 1: 11 High-Frequency Evaluation Metrics & Red-Line Traps

| Metric (Dir. / Range) | Definition & Physical Meaning | Typical Reference Scale | Protocol Trap & Red-Line Warning |
| :--- | :--- | :--- | :--- |
| **`WER`** ($\downarrow$, `%`, unbounded) | Word edit rate $(N_S + N_D + N_I)/N_{\mathrm{ref}}$ measuring word-level recognition errors | Clean English conversational `< 3%` (near human parity); noisy/far-field `5%–15%`; silence hallucination loops can exceed `100%` | Mismatched text normalizers shift standard English benchmarks by `2–4 pp` and one-sided abbreviation/number mismatches by `10–25+ pp` (see `E15-02`) |
| **`CER / MER`** ($\downarrow$, `%`) | Character Error Rate (CJK without word spaces) and Mixed Error Rate (CJK characters + English whole words for code-switching, Ch. 4 `§4.2.5`) | Clean Mandarin `< 2%–4%` | Applying space-delimited `WER` to Chinese or intra-sentence Mandarin–English code-switching distorts error accounting |
| **`RTF` (`RTF_hop`) & `RTFx`** (`RTF` $\downarrow$, `RTFx` $= 1/\mathrm{RTF}$ $\uparrow$) | Compute time divided by newly advanced hop duration $T_{\mathrm{proc}} / T_{\mathrm{hop}}$ (Eq. `1-9`) | Sustainable streaming requires `RTF <= 1.0` (production concurrency headroom `<= 0.5`) | Dividing by overlapping window length $T_{\mathrm{win}}$ (`RTF_win`) or hiding non-causal lookahead $N_{\mathrm{look}} > 0$ (Red Line 3) |
| **`PESQ` (`PESQ-WB`)** ($\uparrow$, MOS-LQO `1.02`–`4.64`; raw `-0.5`–`4.5`) | ITU-T P.862.2 wideband `16 kHz` full-reference perceptual waveform quality for codecs and speech enhancement | `>= 3.2` clean wideband; `~2.2–2.5` noticeable codec or telephony degradation | Invalid on generative or flow-matching TTS without time-aligned waveform phase, and blind to content above `8 kHz` |
| **`STOI` / `ESTOI`** ($\uparrow$, `0.0` to `1.0`) | Short-Time Objective Intelligibility measuring frame-envelope correlation against a clean reference | `>= 0.92` crisp intelligibility; `< 0.75` heavy masking or slurring | Requires a time-aligned ground-truth reference and measures intelligibility rather than naturalness or speaker timbre |
| **`MOS` & `CMOS`** ($\uparrow$, MOS `1–5` ACR; CMOS `-3` to `+3`) | Human listening naturalness rating (absolute category rating vs. side-by-side comparison) | Studio human recordings typically land around `4.2–4.6` within a panel | Red Line 1: never subtract or rank absolute `MOS` across different papers or listener panels (`0.5–0.8` pt anchor drift); require same-panel blind `CMOS`, `MUSHRA` (`0–100`), or Bradley–Terry Arena CIs (Ch. 15 `§15.7`) |
| **`UTMOS`** ($\uparrow$, `1–5`) | Neural MOS predictor for fast, zero-human-cost screening of gross vocoder artifacts | Useful for triaging low-scoring failures; unreliable near the ceiling | Red Line 2: saturates and can rank-invert above `~4.1`, rewarding over-smoothed flat prosody over expressive breath and pitch dynamics |
| **`SIM-o`** ($\uparrow$, `[-1, 1]`) | Speaker-embedding cosine similarity (WavLM-TDNN / ECAPA-TDNN) against the **original raw prompt** | `>= 0.70–0.75` strong speaker match; `< 0.55` audible timbre drift | Scores computed with different speaker verification backbones or prompt durations are not directly comparable |
| **`SIM-r`** ($\uparrow$, `[-1, 1]`) | Speaker-embedding cosine similarity against the **codec-resynthesized prompt** | Measures acoustic LM fidelity relative to its own codec ceiling | Shared codec coloration inflates `SIM-r` above `SIM-o` (e.g., `+0.117` in `E21-10`); cross-model voice-cloning leaderboards must report `SIM-o`, never `SIM-r` |
| **`FAD` & `FAD_∞`** ($\downarrow$, `>= 0`) | Fréchet Audio Distance between real and generated embedding Gaussians (`0` = identical moments) | Lower indicates closer distributional realism and diversity | Finite test sets suffer severe positive $1/n$ sample bias (use asymptotic `FAD_∞` extrapolation); legacy `16 kHz` VGGish ignores content above `8 kHz` (pair `44.1/48 kHz` music with CLAP or EnCodec latents) |
| **`FCDR` (with `TOR` $\downarrow$ / `BAR` $\uparrow$)** (`FCDR` $\uparrow$) | Factorized Conversational Dynamics Reward (Ch. 13 `§13.3.1`) scoring full-duplex turn-taking inside dynamics-critical windows across four orthogonal terms: turn-onset timing error $\lvert e \rvert$, barge-in tail latency $n_{\mathrm{tail}}$ (target `<= 150–200 ms`), backchannel restraint, and low extra chatter; paired with Pause Take-Over Rate (`TOR`) and Backchannel Resumption (`BAR`) | Apply inside dynamics-critical windows alongside semantic fidelity constraints | Optimizing turn speed globally without critical-window masking erodes semantic reasoning (`DuplexPO`, Ch. 13 `§13.3.1`) |

#### Part 2: Four-Layer Open-Source License Veto Model (`L1–L4`) & Four Trap Archetypes

A green `MIT` or `Apache-2.0` badge on a GitHub README does **not** clear a speech or omni system for commercial production. Under the **Four-Layer Weakest-Link Veto Model** (Ch. 15 Eq. `15-9`), $R_{\mathrm{sys}} = \max_m \max_{l \in \{\mathrm{L1, L2, L3, L4}\}} r_{m,l}$, where $m$ iterates over every model and dependency in the stack. The audit fails closed whenever any layer is unverified or restricted.

- **`L1` Code License**: source scripts, training frameworks, and inference kernels.
- **`L2` Weight License**: pretrained or fine-tuned checkpoint terms, verified **per size and per variant**.
- **`L3` Training-Data Inheritance**: non-commercial or unconsented corpora that taint derived acoustic weights.
- **`L4` Embedded Dependencies & Runtime Lock-In**: bundled third-party models, viral copyleft wrappers, or platform-locked runtimes.

The table below distills the four high-risk `L01–L25` license trap archetypes verified against Chapter 15 `§15.5.2` and HB-06 `§3`:

| Trap Archetype (Entries) | Mechanism & Risk Pattern | Verified Representative Examples & Clean Alternatives |
| :--- | :--- | :--- |
| **① Same-Repo Size/Variant Split & Research-Only Checkpoints** (`L01–L04, L06, L12, L20–L22`) | Permissive top-level code (`MIT`/`Apache-2.0`), or one model size is commercial while sibling weights remain `NC` or research-only | `Qwen2.5-Omni-7B` (`Apache-2.0`) vs. `Qwen2.5-Omni-3B` (research-only `NC`); `Voxtral-4B-TTS` non-commercial weight clause; `EnCodec / AudioCraft / MMAudio` (`CC-BY-NC-4.0` weights); `SongBloom` (`MIT-NC`) |
| **② Training-Corpus Non-Commercial Contamination** (`L05, L14, L19, L24`) | Permissive code trained on `CC-BY-NC` wild speech or broadcast SFX; missing root `LICENSE` defaults to All-Rights-Reserved under copyright law | `F5-TTS`, `Spark-TTS`, `X-Codec2` (original `Emilia` `CC-BY-NC-4.0`) vs. commercial rebuilds on `Emilia-YODAS` (`CC-BY-4.0`); `WavCaps` BBC `NC` subset |
| **③ Bundled Dependency, Platform Lock-In & Strong Copyleft** (`L07–L09, L11, L23`) | Permissive outer repo bundling restricted sub-weights, anti-compete clauses, or viral network copyleft | `livekit/turn-detector` restricted to LiveKit runtime; `TEN-VAD` no-edge/anti-compete clause; `LivePortrait` bundling `InsightFace` `NC` detector; `Seed-VC` (`GPL-3.0`) and `unsloth Studio` (`AGPL-3.0`) |
| **④ Revenue/ARR Caps, Geographic Exclusions & Custom AUPs** (`L10, L13, L15–L18, L25`) | Commercial use permitted only below strict revenue ceilings or outside excluded territories | `LTX-2` (`< USD 10M`) / `LFM2-Audio` (`<= USD 10M` ARR cap); `Stable Audio Open` (`< USD 1M` revenue cap); `HunyuanVideo-Foley` EU/UK/KR exclusions; `Gemma 3n` custom terms vs. clean `Apache-2.0` `Gemma 4` (native audio in `E2B/E4B/12B Unified` only) |

> **Deployment Check**
>
> - Before ranking audio or speech models across papers, verify four aligned denominators: text normalizer, embedding backbone, listening panel, and `RTF_hop` step size.
> - Before shipping any checkpoint to production, log all four license layers (`L1–L4`) with pinned snapshots; a single green `MIT` or `Apache-2.0` badge never clears the full stack.

---

<a name="sec-1-5"></a>

## 1.5 Chapter Summary, Selection Intuition & 12 Exercises (E01-01 to E01-12)

<a name="sec-1-5-1"></a>

### 1.5.1 Key Quantitative Takeaways & Preliminary Selection Intuition

This chapter rests on four testable anchors. First, modality domains in Eq. (1-1) and L0–L3 duplex tiers cleanly separate ALM, SLM, SDM, OLM, and Voice Agent.

Second, 24 kHz PCM is $6{,}000\times$ denser than 4 tok/s speech; lowering frame rate to 12.5 Hz without flattening codebooks controls $O(N^2)$ compute and KV-cache growth. Third, Paradigms A–F trade off latency, fidelity, and reasoning retention along distinct Pareto frontiers. Fourth, `RTF` must normalize by hop $T_{\mathrm{hop}}$ while separating lookahead $N_{\mathrm{look}}$, and architectures must balance DPI loss against Voice Tax.

Before Chapter 15's full selection decision tree, build preliminary intuition with the mapping below:

| Target Workload | Preferred Paradigm | Core Engineering Rationale | Falsifiable Launch Gate |
|---|---|---|---|
| **High-compliance finance/healthcare Q&A & complex toolchains** | Paradigm A (cascade) or Paradigm E (frozen backbone) | Zero Voice Tax, complete text audit log, instant frontier LLM upgrades | $< 2$-point drop vs. text; full intermediate transcript logs |
| **Long-recording QA & multi-event acoustic retrieval** | Paradigm B (continuous encoder + adapter) | Preserves music and ambient audio without quantization loss; 12.5 Hz fits long context | 10-min audio $\le 7{,}500$ steps; no forced transcription step |
| **Ultra-low-latency empathetic chat & barge-in companion** | Paradigm D (Temporal–Depth L2 full-duplex) | 160–250 ms response approaches human 200 ms cadence | Measured V2V $\le 350\ \mathrm{ms}$; backchannels do not falsely interrupt |
| **On-device real-time audiovisual assistant** | Paradigm E (edge Thinker–Talker TDM) | Audio–video–text sync, decoupled reasoning retention, bounded memory | Hop-normalized $\mathrm{RTF} \le 0.8$; zero dropped AV duplex frames |
| **Podcast-grade synthesis & seamless local audio editing** | Paradigm F (continuous patches / discrete diffusion) | Avoids low-bitrate codec artifacts; bidirectional context edits cleanly | Click-free boundaries; consistent speaker timbre and prosody |

> **26-Document & Handbook Roadmap**: Subsequent chapters unpack all six paradigms in zero-jump causal order—acoustic front-ends and codecs (Ch. 2–3), single-stream ASR/TTS, multi-stream omni backbones, and audio understanding/generation (Ch. 4–8), **[Chapters 9–10 (Full-Duplex 5-State Turn-Taking & Voice Agent Engineering)](09_full-duplex-dialogue.md)**, **[Chapter 11 (Data Engineering, 4-Layer License Gates & Multimodal Pretraining)](11_data-engineering-and-multimodal-pretraining.md)**, **[Chapters 12–13 (Anti-Forgetting SFT, Offline Preference & Online Audio RL)](12_multimodal-sft-and-preference.md)**, **[Chapters 14–16 (Streaming Quantized Serving, Evaluation Red Lines & Safety Governance)](14_streaming-serving-edge.md)**, four Frontier Extensions (Ch. 17–20), Appendices A–C (Ch. 21–23), and the **[HB-07 Capstone](../codes/chapters/ch00/research_en/07_capstone_voice_agent_and_omni_sft.md)**.

<a name="sec-1-5-2"></a>

### 1.5.2 12 Zero-GPU Exercises & Complete Solutions (E01-01 to E01-12)

Work every problem by hand first, then verify against the deterministic pure-NumPy runner:

```bash
.venv/bin/python -m codes.chapters.ch01.chapter01_experiments --lang en
```

The table below keeps every original `E01-01`–`E01-12` ID and anchor intact while organizing all 12 exercises into a **4-tier (T1–T4) progressive roadmap**. Both hints and full answers start collapsed to prevent spoilers—work each problem first before expanding:

| Tier | Recommended Exercises | Difficulty & Goal | Core Topics Covered |
|---|---|---|---|
| **T1 · Boundaries & Rate-Scale Warm-Up** | [E01-01](#e01-01), [E01-02](#e01-02), [E01-05](#e01-05) | Build intuition for taxonomy and rate/bitrate units | Five-class contracts, $6{,}000\times$ rate ladder, three 2025–2026 tokenizer bitrates & compression ratios |
| **T2 · Context Windows, Compute & VRAM** | [E01-03](#e01-03), [E01-04](#e01-04), [E01-06](#e01-06) | Quantify 128k caps, $O(N^2)$ compute & 24 GiB wall | Flattened vs. delay horizons, squared rate savings, GQA KV-cache endurance |
| **T3 · Real-Time Traps & Latency Budgets** | [E01-07](#e01-07), [E01-08](#e01-08), [E01-09](#e01-09), [E01-10](#e01-10) | Master streaming RTF and end-to-end latency | Six-paradigm TTFA, hop vs. window RTF trap, causal vs. lookahead, V2V sensitivity |
| **T4 · Information Bottleneck, Voice Tax & Selection** | [E01-11](#e01-11), [E01-12](#e01-12) | Balance fidelity, latency & reasoning retention | DPI sarcasm bit loss (noiseless & noisy Bayes), VERA Voice Tax & workload selection |

<a id="e01-01"></a>

#### E01-01: Formal Boundary Classification Across Five Audio and Omni Systems

**Problem**: Classify five systems using Eq. (1-1) and the L0–L3 duplex hierarchy. The systems are: (1) environmental sound plus text in, offline text out; (2) human speech waveform in, offline speech waveform out; (3) continuous bidirectional speech streams tracked synchronously on one fixed frame clock outputting text and speech; (4) text, audio, image, and video in with synchronized text and speech out plus an L1 duplex head; (5) bidirectional speech paired with external L0 VAD and a flight-rebooking API callback.

<details>
<summary>💡 Hint</summary>

Check three boundary tests in order: (1) does audio extend beyond speech $\mathcal{S}$ to general acoustics $\mathcal{A}$? (2) does the model add vision $\mathcal{I}/\mathcal{V}$ or a shared dual-stream clock? (3) does it close the loop with external tools $\mathcal{U}_{\mathrm{tool}}$? In this exercise, the rebooking service executes an external action as a system. Whether another voice agent needs tools depends on its task.

</details>

<details>
<summary>🔑 Key Step</summary>

Apply Eq. (1-1) and §1.1 across four boundaries: distinguish general audio $\mathcal{A}$ from human speech $\mathcal{S}$, check for vision $\mathcal{I}/\mathcal{V}$, identify L0–L3 duplex clock control, and verify closed-loop external tool execution $\mathcal{U}_{\mathrm{tool}}$.

</details>

<details>
<summary>✅ Final Answer</summary>

- **(1) Environmental sound + text offline QA**: Accepts general audio $\mathcal{A}$ without vision or bidirectional speech streaming and emits offline text $\mathcal{T}$, placing it in **ALM**.
- **(2) Pure speech continuation**: Confined to human speech $\mathcal{S} \to \mathcal{S}$ with offline generation, placing it in **SLM**.
- **(3) Synchronous dual-stream speech chat**: Processes continuous bidirectional speech on a shared fixed frame clock inside one backbone, placing it in **SDM (Full-Duplex L2)**.
- **(4) Four-modality audiovisual model**: Combines vision ($\mathcal{I}, \mathcal{V}$), audio ($\mathcal{A}$), and text ($\mathcal{T}$) with synchronized text-and-speech output, placing it in **OLM**.
- **(5) Speech system with flight-rebooking API**: Executes closed-loop external tool calls $\mathcal{U}_{\mathrm{tool}}$ to mutate external state, making it a system-level **Voice Agent**.

</details>

<a id="e01-02"></a>

#### E01-02: Modality Rate Mismatch Ladder Over 60 Seconds and 10 Minutes

**Problem**: Taking natural spoken text at $4\ \mathrm{tok/s}$ as baseline, apply Eq. (1-2) to compute unit counts over $D = 60\ \mathrm{s}$ and $D = 600\ \mathrm{s}$ ($10\ \mathrm{min}$) for six representations: $24\ \mathrm{kHz}$ PCM, $100\ \mathrm{Hz}$ Log-Mel, $50\ \mathrm{Hz}$ SSL, flattened $75\ \mathrm{Hz} \times 8$ EnCodec, $12.5\ \mathrm{Hz} \times 8$ Mimi (both temporal steps and flattened totals), and text. Then compute the multiples relative to text for $24\ \mathrm{kHz}$ PCM, flattened EnCodec, and Mimi temporal steps.

<details>
<summary>💡 Hint</summary>

Compute the $60\ \mathrm{s}$ counts first, then multiply every entry by $10$ for $600\ \mathrm{s}$; ratios relative to text depend only on per-second rates $f_r \cdot Q / 4$ (independent of $D$). Keep Mimi's temporal steps ($12.5\ \mathrm{Hz}$) strictly separate from its flattened token rate ($12.5 \times 8 = 100\ \mathrm{tok/s}$).

</details>

<details>
<summary>🔑 Key Step</summary>

Substitute frame rate $f_r$, duration $D$, and codebook count $Q$ into $T_{\mathrm{aud}} = \lfloor f_r D \rfloor$ and $N_{\mathrm{flat}} = T_{\mathrm{aud}} \cdot Q$ at $D = 60\ \mathrm{s}$, scale every entry by $10\times$ for $600\ \mathrm{s}$, and divide per-second rate $f_r Q$ by $4\ \mathrm{tok/s}$ for text multiples.

</details>

<details>
<summary>✅ Final Answer</summary>

- **Unit counts over $60\ \mathrm{s}$**: $24\ \mathrm{kHz}$ PCM yields $1{,}440{,}000$ samples; $100\ \mathrm{Hz}$ Log-Mel yields $6{,}000$ frames; $50\ \mathrm{Hz}$ SSL yields $3{,}000$ frames; flattened EnCodec yields $36{,}000$ tokens; Mimi yields $750$ temporal steps ($6{,}000$ flattened tokens); spoken text yields $240$ tokens.
- **Unit counts over $600\ \mathrm{s}$**: Every entry scales by $10\times$: $14{,}400{,}000$ PCM samples, $60{,}000$ Mel frames, $30{,}000$ SSL frames, $360{,}000$ flattened EnCodec tokens, $7{,}500$ Mimi temporal steps ($60{,}000$ flattened tokens), and $2{,}400$ text tokens.
- **Multiples relative to $4\ \mathrm{tok/s}$ text**: $24\ \mathrm{kHz}$ PCM is **$6{,}000.0\times$**, flattened EnCodec is **$150.0\times$**, and Mimi temporal steps compress down to **$3.125\times$**.

</details>

<a id="e01-03"></a>

#### E01-03: Multi-Codebook Sequence Expansion and the 128k Context Horizon

**Problem**: Consider two $Q = 8$ codecs: EnCodec ($f_r = 75\ \mathrm{Hz}$) and Mimi ($f_r = 12.5\ \mathrm{Hz}$). Using Eqs. (1-2) and (1-3), compute EnCodec flattened lengths and delay-pattern steps, plus Mimi flattened lengths and parallel temporal steps, at $60\ \mathrm{s}$, $600\ \mathrm{s}$, and $3{,}600\ \mathrm{s}$ ($1\ \mathrm{h}$). Then find the maximum continuous audio duration in minutes that fits inside a $128\mathrm{k}$ ($131{,}072$-token) window for flattened EnCodec versus Mimi temporal steps.

<details>
<summary>💡 Hint</summary>

Keep the three formulas distinct: flattening multiplies by $Q$, delay pattern adds $Q - 1$ ($+7$ here), and parallel stepping uses $f_r D$ directly. Remember that a $128\mathrm{k}$ context window means binary $128 \times 1{,}024 = 131{,}072$ tokens, not decimal $128{,}000$.

</details>

<details>
<summary>🔑 Key Step</summary>

Evaluate $N_{\mathrm{flat}} = f_r D Q$, $N_{\mathrm{delay}} = f_r D + Q - 1$ (with $Q - 1 = 7$), and $N_{\mathrm{par}} = f_r D$ at $D \in \{60, 600, 3600\}\ \mathrm{s}$. For the binary $128\mathrm{k} = 131{,}072$ ceiling, divide by per-minute consumption ($600 \times 60$ vs. $12.5 \times 60$).

</details>

<details>
<summary>✅ Final Answer</summary>

- **EnCodec ($75\ \mathrm{Hz}, Q = 8$)**: Flattened lengths are $36{,}000$, $360{,}000$, and $2{,}160{,}000$ tokens; delay-pattern steps are $4{,}507$, $45{,}007$, and $270{,}007$.
- **Mimi ($12.5\ \mathrm{Hz}, Q = 8$)**: Flattened lengths are $6{,}000$, $60{,}000$, and $360{,}000$ tokens; parallel temporal steps are $750$, $7{,}500$, and $45{,}000$.
- **Maximum duration in $128\mathrm{k}$**: Flattened EnCodec caps out at **$3.6409\ \mathrm{min}$**, whereas Mimi temporal steps span **$174.7627\ \mathrm{min}$** ($\approx 2.91\ \mathrm{h}$). Raster-flattening a high-rate codec exhausts $128\mathrm{k}$ in under four minutes.

</details>

<a id="e01-04"></a>

#### E01-04: Quadratic Self-Attention Compute and Squared Frame-Rate Savings

**Problem**: For $10\ \mathrm{min}$ ($600\ \mathrm{s}$) of audio processed by a Transformer with hidden size $d_{\mathrm{model}} = 4{,}096$, compute the sequence length $N$, attention pair count $N^2$, and single-layer core attention compute $4 N^2 d_{\mathrm{model}}$ (in $\mathrm{GFLOPs}$) at $100\ \mathrm{Hz}$, $50\ \mathrm{Hz}$, $12.5\ \mathrm{Hz}$, and $4\ \mathrm{tok/s}$. Verify the quadratic reduction ratios from $100\ \mathrm{Hz}$ via Eq. (1-6).

<details>
<summary>💡 Hint</summary>

Compute $N = 600 f_r$ for each rate and cross-check reduction factors via $(f_{r,1}/f_{r,2})^2$. Note that single-layer core attention sums two $2 N^2 d_{\mathrm{model}}$ matmuls ($\mathbf{Q}\mathbf{K}^\top$ and $\mathbf{A}\mathbf{V}$), so the prefactor is **`4`**, not `2`.

</details>

<details>
<summary>🔑 Key Step</summary>

Compute $N = 600 f_r$ for each rate, square to get pair counts $N^2$, evaluate single-layer core attention $4 N^2 d_{\mathrm{model}} / 10^9$ ($\mathrm{GFLOPs}$) with $d_{\mathrm{model}} = 4{,}096$, and verify squared savings via $(f_{r,1}/f_{r,2})^2$ in Eq. (1-6).

</details>

<details>
<summary>✅ Final Answer</summary>

- **$100\ \mathrm{Hz}$ Mel & $50\ \mathrm{Hz}$ SSL**: $100\ \mathrm{Hz}$ gives $N = 60{,}000$, $3.6 \times 10^9$ pairs, and **$58{,}982.4\ \mathrm{GFLOPs}$**; $50\ \mathrm{Hz}$ gives $N = 30{,}000$, $9.0 \times 10^8$ pairs, and **$14{,}745.6\ \mathrm{GFLOPs}$**.
- **$12.5\ \mathrm{Hz}$ Mimi & $4\ \mathrm{tok/s}$ text**: $12.5\ \mathrm{Hz}$ gives $N = 7{,}500$, $5.625 \times 10^7$ pairs, and **$921.6\ \mathrm{GFLOPs}$**; text gives $N = 2{,}400$, $5.76 \times 10^6$ pairs, and **$94.37\ \mathrm{GFLOPs}$**.
- **Squared savings from $100\ \mathrm{Hz}$**: Reducing to $50\ \mathrm{Hz}$, $12.5\ \mathrm{Hz}$, and $4\ \mathrm{tok/s}$ cuts attention compute by **$4.0\times$**, **$64.0\times$**, and **$625.0\times$**.

</details>

<a id="e01-05"></a>

#### E01-05: 2025–2026 Discrete Audio Tokenizer Bitrates and 24 kHz PCM Compression Ratios

**Problem**: Apply Eqs. `(1-4)` and `(1-5)` to calculate exact decimal bitrates ($\mathrm{bps}$) and compression ratios against $24\ \mathrm{kHz}$ 16-bit mono PCM ($384{,}000\ \mathrm{bps}$) for three 2025–2026 discrete audio tokenizers: (1) **MOSS-Audio-Tokenizer 16-codebook profile** ($f_r = 12.5\ \mathrm{Hz}$, $Q = 16$, $V_q = 1{,}024$); (2) **WavTokenizer single-codebook profile** ($f_r = 40\ \mathrm{Hz}$, $Q = 1$, $V_1 = 4{,}096$); and (3) **DualCodec 6-codebook profile** ($f_r = 12.5\ \mathrm{Hz}$, semantic codebook $V_1 = 16{,}384$, plus 5 acoustic residual codebooks $V_{2..6} = 1{,}024$). Finally, contrast the 60-second backbone step counts of WavTokenizer versus DualCodec.

<details>
<summary>💡 Hint</summary>

Express each codebook size as a power of $2$: $1{,}024 = 2^{10}$, $4{,}096 = 2^{12}$, $16{,}384 = 2^{14}$. Notice DualCodec uses asymmetric vocabulary sizes across codebooks ($14 + 5 \times 10 = 64\ \mathrm{bits/frame}$); do not broadcast $14\ \mathrm{bits}$ across all six codebooks.

</details>

<details>
<summary>🔑 Key Step</summary>

Sum per-frame bit depths $\sum_{q=1}^Q \log_2 V_q$ ($16 \times 10 = 160$, $12$, and $14 + 5 \times 10 = 64\ \mathrm{bits/frame}$), multiply each by $f_r$, divide into $384{,}000\ \mathrm{bps}$ for compression ratios, and compare 60-second step counts via $60 f_r$.

</details>

<details>
<summary>✅ Final Answer</summary>

- **MOSS-Audio-Tokenizer (16-codebook tier)**: **$2{,}000.0\ \mathrm{bps}$** ($2.0\ \mathrm{kbps}$), **$192.0\times$** compression vs. $24\ \mathrm{kHz}$ PCM.
- **WavTokenizer (40 Hz single-codebook tier)**: **$480.0\ \mathrm{bps}$**, **$800.0\times$** compression.
- **DualCodec (12.5 Hz 6-codebook asymmetric tier)**: **$800.0\ \mathrm{bps}$**, **$480.0\times$** compression.
- **60-second temporal-step trade-off**: WavTokenizer at $40\ \mathrm{Hz}$ requires $2{,}400$ backbone steps per minute, whereas DualCodec on a $12.5\ \mathrm{Hz}$ delay/depth schedule needs only $750$ steps, cutting quadratic attention by $(40 / 12.5)^2 = \mathbf{10.24\times}$.

</details>

<a id="e01-06"></a>

#### E01-06: Long-Context GQA KV-Cache Memory Budget in Binary Units

**Problem**: Consider a GQA backbone with $L_{\mathrm{lyr}} = 32$ layers, $H_{\mathrm{kv}} = 8$ KV heads, $d_h = 128$, batch size $B = 1$, and FP16 precision ($b_{\mathrm{elem}} = 2\ \mathrm{bytes}$). Using Eq. (1-7) and binary units ($\mathrm{KiB}, \mathrm{MiB}, \mathrm{GiB}$), find: (1) per-token KV footprint; (2) $10\ \mathrm{min}$ KV memory at $4\ \mathrm{tok/s}$, $12.5\ \mathrm{Hz}$, $50\ \mathrm{Hz}$, and $600\ \mathrm{tok/s}$, plus $1\ \mathrm{h}$ at $12.5\ \mathrm{Hz}$; (3) maximum audio minutes fitting inside a $24\ \mathrm{GiB}$ pure KV budget at $12.5\ \mathrm{Hz}$ vs. $600\ \mathrm{tok/s}$.

<details>
<summary>💡 Hint</summary>

Once you confirm each token takes exactly $128\ \mathrm{KiB} = \frac{1}{8}\ \mathrm{MiB}$, every later number reduces to mental arithmetic (every $8$ tokens = $1\ \mathrm{MiB}$). Do not drop the factor of $2$ for K+V, and convert $\mathrm{GiB} = 1{,}024\ \mathrm{MiB}$ strictly in base $1{,}024$.

</details>

<details>
<summary>🔑 Key Step</summary>

Evaluate Eq. (1-7) per token ($2 \times 32 \times 1 \times 8 \times 128 \times 2 = 131{,}072\ \mathrm{B} = 128\ \mathrm{KiB}$), multiply by $N = f_r D$ in base $1{,}024$, and divide total capacity $24 \times 1{,}024^3 / 131{,}072 = 196{,}608$ tokens by per-minute token rates.

</details>

<details>
<summary>✅ Final Answer</summary>

- **(1) Per-token footprint**: **$128.0\ \mathrm{KiB/token}$** ($131{,}072\ \mathrm{bytes}$).
- **(2) Duration footprints**: Over $10\ \mathrm{min}$, $4\ \mathrm{tok/s}$ uses **$300.0\ \mathrm{MiB}$**, $12.5\ \mathrm{Hz}$ uses **$937.5\ \mathrm{MiB}$**, $50\ \mathrm{Hz}$ uses **$3.6621\ \mathrm{GiB}$**, and $600\ \mathrm{tok/s}$ uses **$43.9453\ \mathrm{GiB}$**; one hour at $12.5\ \mathrm{Hz}$ uses **$5.4932\ \mathrm{GiB}$**.
- **(3) $24\ \mathrm{GiB}$ capacity limit**: Sustains **$262.14\ \mathrm{min}$** at $12.5\ \mathrm{Hz}$ versus only **$5.46\ \mathrm{min}$** at $600\ \mathrm{tok/s}$. Accounting for weights on a single $24\ \mathrm{GiB}$ GPU, unreduced flattened audio triggers OOM within minutes.

</details>

<a id="e01-07"></a>

#### E01-07: Six-Paradigm 10-Minute Step Budgets and Cold-Start TTFA Ranges

**Problem**: Compare $10\ \mathrm{min}$ ($600\ \mathrm{s}$) backbone input step counts and typical cold-start time-to-first-audio (TTFA) ranges across Paradigm A ($4\ \mathrm{tok/s}$ text entry) and Paradigms B–F ($12.5\ \mathrm{Hz}$ audio backbone clock). Identify the two paradigms that most consistently achieve sub-$250\ \mathrm{ms}$ TTFA and explain why.

<details>
<summary>💡 Hint</summary>

Do not equate "fewest backbone steps" with "lowest first-audio latency." Paradigm A feeds the fewest steps ($2{,}400$), yet serial silence waits, ASR, and TTS make its TTFA the slowest; check Figure 94 and §1.3.2's matrix for the two architectures that eliminate turn-end waiting.

</details>

<details>
<summary>🔑 Key Step</summary>

Compute 10-minute backbone steps via $N = 600 f_r$ ($2{,}400$ for Paradigm A vs. $7{,}500$ for Paradigms B–F), then separate step count from serial turn-end waiting using §1.3.2 to isolate sub-$250\ \mathrm{ms}$ architectures.

</details>

<details>
<summary>✅ Final Answer</summary>

- **Paradigm A (Cascaded)**: Enters the LLM at $2{,}400$ steps, yet serial VAD, ASR, LLM, and TTS buffering pushes TTFA to **$700\text{–}1{,}500\ \mathrm{ms}$**.
- **Paradigms B, C, and F**: All take $7{,}500$ temporal steps. Paradigm B emits text only (no speech TTFA), Paradigm C spans **$300\text{–}800\ \mathrm{ms}$**, and Paradigm F spans **$150\text{–}1{,}000\ \mathrm{ms}$** depending on chunked vs. offline decoding.
- **Two sub-$250\ \mathrm{ms}$ leaders**: **Paradigm D** (time-depth dual-stream, $7{,}500$ steps, **$160\text{–}250\ \mathrm{ms}$**) removes turn-end pauses via dual-track ticking, while **Paradigm E** (Thinker–Talker, $7{,}500$ steps, **$210\text{–}250\ \mathrm{ms}$**) pipelines small chunks into a lightweight Talker.

</details>

<a id="e01-08"></a>

#### E01-08: Hop-Normalized Real-Time Factor and the Window-Length Trap

**Problem**: A streaming audio front-end uses an analysis window of $T_{\mathrm{win}} = 25\ \mathrm{ms}$ with a frame hop of $T_{\mathrm{hop}} = 10\ \mathrm{ms}$, and takes $T_{\mathrm{proc}} = 12\ \mathrm{ms}$ to process each incoming frame. Using Eqs. (1-9) and (1-10), calculate: (1) true hop-normalized $\mathrm{RTF}_{\mathrm{true}}$ and throughput $\mathrm{RTFx}$; (2) spurious window-normalized $\mathrm{RTF}_{\mathrm{fake}}$ and its underestimation factor; (3) real queue backlog after $D = 60\ \mathrm{s}$ of continuous streaming.

<details>
<summary>💡 Hint</summary>

Picture a conveyor belt dropping a new parcel every $10\ \mathrm{ms}$ while a worker takes $12\ \mathrm{ms}$ to pack each one—no matter how wide the worker's grasp ($25\ \mathrm{ms}$ window), the belt falls behind by $2\ \mathrm{ms}$ every $10\ \mathrm{ms}$. True RTF always divides by the hop $T_{\mathrm{hop}}$.

</details>

<details>
<summary>🔑 Key Step</summary>

Apply Eq. (1-9) dividing $T_{\mathrm{proc}} = 12\ \mathrm{ms}$ by hop $T_{\mathrm{hop}} = 10\ \mathrm{ms}$ (true) versus window $T_{\mathrm{win}} = 25\ \mathrm{ms}$ (spurious), then compute overlap ratio $T_{\mathrm{win}}/T_{\mathrm{hop}}$ and backlog $\Delta_{\mathrm{q}}(60) = 60 \cdot (\mathrm{RTF}_{\mathrm{true}} - 1)$ via Eq. (1-10).

</details>

<details>
<summary>✅ Final Answer</summary>

- **(1) True hop-normalized load**: $\mathrm{RTF}_{\mathrm{true}} = \mathbf{1.20} > 1.0$, $\mathrm{RTFx} \approx \mathbf{0.8333\times}$; the system is **not real-time**.
- **(2) Window-length trap**: Spurious $\mathrm{RTF}_{\mathrm{fake}} = \mathbf{0.48} < 1.0$, understating true compute pressure by **$2.5\times$**.
- **(3) Queue backlog over $60\ \mathrm{s}$**: $\Delta_{\mathrm{q}}(60) = \mathbf{12.0\ \mathrm{s}}$. Whenever frames overlap, real-time audits must normalize by hop $T_{\mathrm{hop}}$ to prevent hidden queue growth.

</details>

<a id="e01-09"></a>

#### E01-09: Algorithmic Latency and TTFA for Strictly Causal vs. 3-Frame Lookahead

**Problem**: A $12.5\ \mathrm{Hz}$ streaming speech system operates with hop $T_{\mathrm{hop}} = 80\ \mathrm{ms}$, compute time $T_{\mathrm{proc}} = 35\ \mathrm{ms}$, and network/jitter overhead $L_{\mathrm{net}} = 60\ \mathrm{ms}$. Using Eq. (1-11) with $L_{\mathrm{alg}} = (1 + N_{\mathrm{look}}) T_{\mathrm{hop}}$, compare algorithmic latency and total TTFA between strict causality ($N_{\mathrm{look}} = 0$) and $3$-frame right lookahead ($N_{\mathrm{look}} = 3$), and isolate the pure lookahead penalty.

<details>
<summary>💡 Hint</summary>

Do not forget the **`1`** inside $(1 + N_{\mathrm{look}})$! Even under strict causality ($N_{\mathrm{look}} = 0$), the system must finish recording the current $80\ \mathrm{ms}$ frame before computing anything, so adding $3$ future lookahead frames means waiting $4$ full hops.

</details>

<details>
<summary>🔑 Key Step</summary>

Substitute $T_{\mathrm{hop}} = 80\ \mathrm{ms}$, $T_{\mathrm{proc}} = 35\ \mathrm{ms}$, and $L_{\mathrm{net}} = 60\ \mathrm{ms}$ into Eq. (1-11) for $N_{\mathrm{look}} = 0$ ($1$ hop) versus $N_{\mathrm{look}} = 3$ ($4$ hops); the difference $3 T_{\mathrm{hop}}$ isolates pure lookahead penalty.

</details>

<details>
<summary>✅ Final Answer</summary>

- **Strictly causal ($N_{\mathrm{look}} = 0$)**: Algorithmic latency **$80.0\ \mathrm{ms}$**, total TTFA **$175.0\ \mathrm{ms}$**.
- **Three-frame lookahead ($N_{\mathrm{look}} = 3$)**: Algorithmic latency **$320.0\ \mathrm{ms}$**, total TTFA **$415.0\ \mathrm{ms}$**.
- **Pure lookahead overhead**: Three future frames add **$240.0\ \mathrm{ms}$** on their own—exceeding the entire causal end-to-end budget.

</details>

<a id="e01-10"></a>

#### E01-10: Cascaded vs. Native Full-Duplex V2V Latency and VAD Sensitivity

**Problem**: Consider a cascaded pipeline whose VAD/EOT, ASR, LLM TTFT, TTS first-packet, and network latencies are $300$, $200$, $350$, $220$, and $80\ \mathrm{ms}$, versus a native full-duplex pipeline whose codec buffer, dual-stream inference, vocoder, and network stages take $80$, $100$, $60$, and $80\ \mathrm{ms}$. Relative to the $200\ \mathrm{ms}$ human turn-taking gap and Eq. (1-12), compute totals, speedup, and excess above human pacing; then recompute cascaded total and VAD share when VAD/EOT grows to $650\ \mathrm{ms}$.

<details>
<summary>💡 Hint</summary>

Sum serial stages directly, and subtract $200\ \mathrm{ms}$ for excess over human turn-taking cadence. Raising VAD/EOT from $300$ to $650\ \mathrm{ms}$ leaves all four downstream stages unchanged, adding exactly $+350\ \mathrm{ms}$ to the total.

</details>

<details>
<summary>🔑 Key Step</summary>

Sum the five cascaded stages ($300 + 200 + 350 + 220 + 80$) and four native stages ($80 + 100 + 60 + 80$) via Eq. (1-12), subtract $200\ \mathrm{ms}$ from each, take their ratio, then substitute $650\ \mathrm{ms}$ for VAD/EOT.

</details>

<details>
<summary>✅ Final Answer</summary>

- **Baseline comparison and speedup**: Cascaded latency totals **$1{,}150.0\ \mathrm{ms}$** (**$950.0\ \mathrm{ms}$** above human pacing), native full-duplex totals **$320.0\ \mathrm{ms}$** (**$120.0\ \mathrm{ms}$** above), yielding a **$3.5938\times$** speedup.
- **Sensitivity to conservative endpointing**: Raising VAD/EOT hangover to $650\ \mathrm{ms}$ lifts cascaded latency to **$1{,}500.0\ \mathrm{ms}$**, with endpoint waiting claiming **$43.33\%$** ($650 / 1{,}500$).

</details>

<a id="e01-11"></a>

#### E01-11: Data-Processing Inequality and Prosodic Information Loss in Plain Text

**Problem**: In §1.4.3's binary intent channel, literal polarity $W \sim \mathrm{Bernoulli}(0.5)$ combines with independent irony flag $S \sim \mathrm{Bernoulli}(p_{\mathrm{irony}})$ to produce true intent $Y = W \oplus S$ ($H(Y) = 1.0\ \mathrm{bit}$). Full audio $X = (W, A)$ flips $S$ with rate $\epsilon_a$, while ASR transcript $\hat{W}$ drops $A$ and flips $W$ with rate $\epsilon_w$. Using Eq. (1-13), verify: (1) $I(Y; X)$, $I(Y; \hat{W})$, and loss percentage at $p_{\mathrm{irony}} = 0.25$ with $0\%$ noise/WER; (2) $I(Y; \hat{W})$ at $p_{\mathrm{irony}} = 0.50$; (3) whether $I(Y; \hat{W}) \le I(Y; X)$ holds at $p_{\mathrm{irony}} = 0.25, \epsilon_a = 0.10, \epsilon_w = 0.05$.

<details>
<summary>💡 Hint</summary>

The trickiest trap is part (3): do **not** write $H(S \mid A) = H_2(\epsilon_a) = H_2(0.10)$! Because the irony prior $p_{\mathrm{irony}} = 0.25 \ne 0.5$ is asymmetric, first compute marginals $P(A=1)=0.30$ and $P(A=0)=0.70$, then average both Bayes posterior entropies.

</details>

<details>
<summary>🔑 Key Step</summary>

Use binary entropy $H_2(q) = -q\log_2 q - (1-q)\log_2(1-q)$ and $I(Y; \cdot) = 1 - H(Y \mid \cdot)$ along $Y \to X \to \hat{W}$. In part (3), combine flips ($0.25 \times 0.95 + 0.75 \times 0.05 = 0.275$) for text, and compute Bayes posteriors from $P(A=1)=0.30, P(A=0)=0.70$ for speech.

</details>

<details>
<summary>✅ Final Answer</summary>

- **(1) Noiseless $0\%$ WER ($p_{\mathrm{irony}} = 0.25$)**: $I(Y; X) = \mathbf{1.0\ \mathrm{bit}}$, $I(Y; \hat{W}) = 1 - H_2(0.25) \approx \mathbf{0.188722\ \mathrm{bit}}$—an irreversible loss of **$0.811278\ \mathrm{bit}$** (**$81.13\%$**).
- **(2) Maximal irony ambiguity ($p_{\mathrm{irony}} = 0.50$)**: $\hat{W}$ is independent of $Y$, giving $I(Y; \hat{W}) = \mathbf{0.0\ \mathrm{bit}}$ even at $0\%$ WER.
- **(3) Noisy channel ($\epsilon_a = 0.10, \epsilon_w = 0.05$)**: $I(Y; \hat{W}) = 1 - H_2(0.275) \approx \mathbf{0.151452\ \mathrm{bit}}$, while $H(S \mid A) \approx 0.398983\ \mathrm{bit}$ gives $I(Y; X) \approx \mathbf{0.601017\ \mathrm{bit}}$. DPI holds strictly across all three regimes.

</details>

<a id="e01-12"></a>

#### E01-12: Quantifying the "Voice Tax" and Matching Paradigms to Workloads

**Problem**: On VERA (`arXiv:2509.26542`) competition math, text accuracy reaches $74.8\%$ while end-to-end voice-native accuracy falls to $6.1\%$ (with low-latency voice models plateauing near $10.0\%$). Using Eq. (1-14), compute absolute drop, retention ratio, and relative Voice Tax; then recommend an architectural paradigm for (a) regulated banking Q&A, (b) ultra-low-latency empathetic companionship, and (c) an on-device live audiovisual assistant.

<details>
<summary>💡 Hint</summary>

Keep the three denominators crisp: absolute drop is plain subtraction (report in percentage points `pp`, not `%`), retention is $A_{\mathrm{voice}} / A_{\mathrm{text}}$, and relative Voice Tax is $1 - \text{retention}$. For selection, lock onto each workload's single non-negotiable constraint (audit/zero Voice Tax vs. 200 ms rhythm vs. edge AV memory).

</details>

<details>
<summary>🔑 Key Step</summary>

Substitute $A_{\mathrm{text}} = 74.8\%$ and $A_{\mathrm{voice}} = 6.1\%$ (plus the $10.0\%$ plateau) into Eq. (1-14) for absolute drop, retention $A_{\mathrm{voice}}/A_{\mathrm{text}}$, and relative tax $\eta_{\mathrm{tax}}$, then match each workload's primary constraint to §1.5.1.

</details>

<details>
<summary>✅ Final Answer</summary>

- **Voice Tax quantification**: Absolute drop **$68.7\ \mathrm{pp}$**, retention **$8.16\%$** ($6.1 / 74.8$), and relative Voice Tax **$91.84\%$**; against the $10.0\%$ low-latency plateau, the absolute drop remains **$64.8\ \mathrm{pp}$**.
- **Workload recommendations**: (a) **Regulated banking Q&A** favors **Paradigm A (Cascaded) or frozen/decoupled Paradigm E (Thinker–Talker)** for factual reasoning and auditability; (b) **Ultra-low-latency empathetic companionship** favors **Paradigm D (Moshi-class full-duplex time-depth)** for natural barge-in and $200\ \mathrm{ms}$ pacing; (c) **On-device live audiovisual assistant** favors **Paradigm E (MiniCPM-o 4.5-class edge TDM Thinker–Talker)** for synchronized AV perception, reasoning, and bounded memory.

</details>

---

## References & Further Reading

1. **Arora, S., Chang, K.-W., Chien, C.-M., et al.** (2025). *On The Landscape of Spoken Language Models: A Comprehensive Survey*. `arXiv:2504.08528`.
2. **Cui, W., Yu, D., Jiao, X., et al.** (2024). *Recent Advances in Speech Language Models: A Survey*. `arXiv:2410.03751`.
3. **Lu, J., Wang, Y., Luo, J., et al.** (2026). *A Survey of Full-Duplex Spoken Dialogue Systems: Architectural Hierarchy, Interaction Ontology, and Decision State Machine*. `arXiv:2606.19453`.
4. **Negi, S., Rawat, A., & Jain, R.** (2026). *Evaluating Real-Time Voice Agents: A Survey from Component Quality to Grounded Outcomes*. `arXiv:2609.30798`.
5. **Lakhotia, K., Kharitonov, E., Hsu, W.-N., et al.** (2021). *Generative Spoken Language Modeling from Raw Audio* (GSLM). `arXiv:2102.01192`.
6. **Nguyen, T. A., Kharitonov, E., Copet, J., et al.** (2022). *Generative Spoken Dialogue Language Modeling* (dGSLM). `arXiv:2203.16502`.
7. **Borsos, Z., Marinier, R., Vincent, D., et al.** (2022). *AudioLM: a Language Modeling Approach to Audio Generation*. `arXiv:2209.03143`.
8. **Hassid, M., Remez, T., Nguyen, T. A., et al.** (2023). *Textually Pretrained Speech Language Models* (TWIST). `arXiv:2305.13009`.
9. **Copet, J., Kreuk, F., Gat, I., et al.** (2023). *Simple and Controllable Music Generation* (MusicGen). `arXiv:2306.05284`.
10. **Rubenstein, P. K., Asawaroengchai, C., Nguyen, D. D., et al.** (2023). *AudioPaLM: A Large Language Model That Can Speak and Listen*. `arXiv:2306.12925`.
11. **Nguyen, T. A., Muller, B., Yu, B., et al.** (2024). *Spirit LM: Interleaved Spoken and Written Language Model*. `arXiv:2402.05755`.
12. **Gemini Team, Georgiev, P., Lei, V. I., et al.** (2024). *Gemini 1.5: Unlocking multimodal understanding across millions of tokens of context*. `arXiv:2403.05530`.
13. **Chu, Y., Xu, J., Yang, Q., et al.** (2024). *Qwen2-Audio Technical Report*. `arXiv:2407.10759`.
14. **OpenAI: Hurst, A., et al.** (2024). *GPT-4o System Card*. `arXiv:2410.21276`.
15. **Veluri, B., Peloquin, B. N., Yu, B., et al.** (2024). *Beyond Turn-Based Interfaces: Synchronous LLMs as Full-Duplex Dialogue Agents* (SyncLLM). `arXiv:2409.15594`.
16. **Défossez, A., Mazaré, L., Orsini, M., et al.** (2024). *Moshi: a speech-text foundation model for real-time dialogue*. `arXiv:2410.00037`.
17. **Zeng, A., Du, Z., Liu, M., et al.** (2024). *GLM-4-Voice: Towards Intelligent and Human-Like End-to-End Spoken Chatbot*. `arXiv:2412.02612`.
18. **Huang, A., Wu, B., Wang, B., et al. (StepFun)** (2025). *Step-Audio: Unified Understanding and Generation in Intelligent Speech Interaction*. `arXiv:2502.11946`.
19. **Comanici, G., Bieber, E., Schaekermann, M., et al. (Gemini Team)** (2025). *Gemini 2.5: Pushing the Frontier with Advanced Reasoning, Multimodality, Long Context, and Next Generation Agentic Capabilities*. `arXiv:2507.06261`.
20. **Xu, J., Guo, Z., Hu, H., et al. (Alibaba Qwen)** (2025). *Qwen3-Omni Technical Report*. `arXiv:2509.17765`; **Qwen Team** (2026), *Qwen3.5-Omni Technical Report*, `arXiv:2604.15804`.
21. **Cui, J., Xu, B., Wang, C., et al. (OpenBMB)** (2026). *MiniCPM-o 4.5: Towards Real-Time Full-Duplex Omni-Modal Interaction*. `arXiv:2604.27393`.
22. **Lin, Y., Hu, Z., Wang, Q., et al.** (2025). *Voice Evaluation of Reasoning Ability: Diagnosing the Modality-Induced Performance Gap* (VERA). `arXiv:2509.26542`.
23. **Fang, Y., Sun, H., Liu, J., et al.** (2025). *S2SBench: A Benchmark for Quantifying Intelligence Degradation in Speech-to-Speech Large Language Models*. `arXiv:2505.14438`.
24. **Xiang, B., Zhao, S., Guo, T., et al.** (2025). *Understanding the Modality Gap: An Empirical Study on the Speech-Text Alignment Mechanism of Large Speech Language Models*. `arXiv:2510.12116`.
25. **Hsu, M.-H., Tian, X., Zhang, J., et al.** (2026). *Geometric Alignment without Functional Equivalence: A Layer-wise Analysis of the Speech-Text Modality Gap*. `arXiv:2603.01502`.
26. **Wang, C., Lu, H., Zhang, X., et al.** (2026). *Closing the Modality Reasoning Gap for Speech Large Language Models* (TARS). `arXiv:2601.05543`.
27. **Stivers, T., Enfield, N. J., Brown, P., et al.** (2009). *Universals and cultural variation in turn-taking in conversation*. PNAS, 106(26), 10587–10592; **Levinson, S. C.** (2016). *Turn-taking in human communication*. Trends in Cognitive Sciences, 20(1), 6–14.
28. **Xiaomi MiMo Core Team, Zhang, D., Wang, G., et al.** (2025). *MiMo-Audio: Audio Language Models are Few-Shot Learners*. `arXiv:2512.23808`.
