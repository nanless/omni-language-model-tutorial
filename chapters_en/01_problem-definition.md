# Chapter 1 · From Waveforms to Omni-Modal Intelligence: Rate Mismatch, Cascade Bottlenecks, and Six Paradigms

🌐 [简体中文](../chapters/01_problem-definition.md) ｜ **English**

> **Prerequisites & Reading Guide**: This chapter only requires basic real arithmetic, logarithms and decibels, and discrete information entropy from [Chapter 0, Gate 1A (§0.1)](00_math-foundations.md#sec-0-1). It does not unpack internal proofs for quantizers, attention matrices, or reinforcement learning. Multi-stream layouts, neural codecs, serving deployment, and advanced proofs are deferred to [Chapter 0, Gate 1B](00_math-foundations.md#sec-0-2), [Chapter 3](03_neural-codecs-tokenizers.md), [Chapter 6](06_multistream-omni-architectures.md), [Chapter 14](14_streaming-serving-edge.md), and [Appendix C](23_appendix-advanced-math.md). This chapter also serves as the book's sole primary home for two core formulas: the **KV-cache memory ledger** and **hop-normalized RTF**. Every worked calculation is reproduced by the pure-NumPy core [`rate_mismatch.py`](../codes/chapters/ch01/core/rate_mismatch.py) and 12 offline exercises in [`chapter01_experiments.py`](../codes/chapters/ch01/chapter01_experiments.py).

When you say to your phone, "Push my flight to Shanghai tomorrow morning back by two hours," the microphone does not receive a dozen words. It captures a continuous air-pressure wave fluctuating tens of thousands of times per second. The central question of speech and omni-modal foundation models is direct: how can a language model built for discrete text understand words, tone, and ambient sound directly from acoustic waves—and speak back naturally within a few hundred milliseconds?

Guided by one running example—a 3-second flight-rebooking request delivered with an audible sigh and sarcastic tone—this chapter lays four foundations for the entire book. First, we draw strict boundaries across five system classes and the L0–L3 full-duplex hierarchy. Second, we use hand-verifiable rate-mismatch math and the primary **KV-cache memory ledger** to show why raw waveforms cannot enter a language model directly. Third, we trace the causal evolution of six architectural paradigms (Paradigms A–F) driven by real engineering bottlenecks. Fourth, we use the primary **hop-normalized RTF ledger**, the end-to-end `V2V` latency waterfall, the Data Processing Inequality, and the "Voice Tax" to expose the core tension of real-time spoken dialogue.

### Chapter Core Symbol Quick Reference

| Symbol | Meaning and Role | Typical Dimension / Unit | Common Confusion Boundary |
|---|---|---|---|
| $D,\; f_r,\; Q$ | Audio duration, representation frame rate, and parallel discrete codebook streams | `s`, `Hz`, positive integer | Frame rate $f_r$ is not raw sampling rate $f_s$ |
| $T_{\mathrm{aud}},\; N_{\mathrm{flat}},\; N_{\mathrm{delay}}$ | Temporal step count, flattened total tokens, and delay-pattern backbone steps | Positive integer (steps / tokens) | Equal when $Q=1$; flattening multiplies by $Q$ |
| $R,\; V_q,\; \rho_{\mathrm{comp}}$ | Decimal total bitrate, codebook-$q$ vocabulary size, and PCM compression ratio | `bps / kbps`, integer, dimensionless | Bitrate uses decimal $1{,}000$; never mix with VRAM |
| $L_{\mathrm{lyr}},\; B,\; H_{\mathrm{kv}},\; d_h,\; M_{\mathrm{KV}}$ | Layer count, batch concurrency, KV heads, head dimension, and KV-cache bytes | Integer, binary `KiB / MiB / GiB` | VRAM scales by $1{,}024$ and requires the K+V factor $2$ |
| $T_{\mathrm{hop}},\; T_{\mathrm{win}},\; T_{\mathrm{proc}}$ | Frame hop (new audio advance), analysis window, and per-step compute time | `ms` | True `RTF` divides by $T_{\mathrm{hop}}$, never $T_{\mathrm{win}}$ |
| $N_{\mathrm{look}},\; L_{\mathrm{alg}},\; L_{\mathrm{TTFA}},\; L_{\mathrm{V2V}}$ | Lookahead frames, algorithmic latency, first-audio latency, and voice-to-voice latency | Frames, `ms` | Only $N_{\mathrm{look}}=0$ is strictly causal |
| $H(Y),\; I(Y; X),\; I(Y; \hat{W})$ | True intent entropy, full-speech mutual information, and transcript mutual information | `bit` ($\log_2$) | $Y \to X \to \hat{W}$ always obeys $I(Y;\hat{W}) \le I(Y;X)$ |

---

<a name="sec-1-1"></a>

## 1.1 Strict Boundaries Among Five Core Concepts (ALM, SLM, SDM, OLM, and Voice Agent)

Papers and product briefs routinely blur audio models, speech models, dialogue models, omni-modal models, and voice agents together. Rather than memorizing abstract labels, dissect **one 3-second real utterance** that runs through this entire chapter: inside a noisy cafe, you let out a soft sigh and say with a sarcastic drawl, *"Sure, great job—and push my flight to Shanghai tomorrow morning back by two hours."*

At a `16 kHz` sampling rate, those 3 seconds form **`48,000` continuous real samples** carrying four distinct layers of information simultaneously:

| Information Layer | Concrete Carrier Inside the 3-Second Sarcastic Utterance | Approx. Info Rate | Preserved by Plain-Text Transcription? |
|---|---|---|---|
| **① Literal wording** | "Sure... push my flight to Shanghai tomorrow morning back two hours" | About `40 bps` | Preserved (roughly `12–25` words) |
| **② Tone and prosody** | Drawn-out stress and falling sarcastic pitch contour | About `50–100 bps` | **Lost** (reads like praise, means complaint) |
| **③ Speaker paralinguistics** | Audible sigh, speaker timbre, urgency, and pausing rhythm | About `100–300 bps` | **Lost** (hides who spoke and how urgent it is) |
| **④ Acoustic scene cues** | Cafe chatter, clinking cups, or a boarding announcement behind you | Hundreds to thousands of `bps` | **Completely lost** (filtered out by ASR) |

Different applications need different subsets of these four layers and different interaction loops—offline Q&A, live barge-in, or external booking APIs. That is why research and engineering separate systems into five cleanly bounded classes.

<a name="sec-1-1-1"></a>

### 1.1.1 Modality-Domain Contracts and Distinguishing Five System Classes

Throughout this book, we define six signal and action domains: text sequences $\mathcal{T}$ (any finite string over a text vocabulary), human spoken waveforms $\mathcal{S}$, general acoustic waveforms $\mathcal{A} = \mathcal{S} \cup \mathcal{M} \cup \mathcal{E}$ (speech plus music $\mathcal{M}$ and environmental sound $\mathcal{E}$), still images $\mathcal{I}$, timestamped video streams $\mathcal{V}$, and external tool or state-mutation actions $\mathcal{U}_{\mathrm{tool}}$. In the contracts below, $\times$ means paired simultaneous input (e.g., audio and text fed together), whereas $\cup$ means either-or or mixed interleaved input. These six domains specify the input-output contracts of five system classes (internal architectures are unpacked in Chapters 2–10):

- **Audio Language Model (ALM / LALM)**: Operates over the general acoustic domain $\mathcal{A}$ for understanding ($\mathcal{A} \times \mathcal{T} \to \mathcal{T}$, such as SALMONN, Qwen2-Audio, Audio Flamingo 3) or generation ($\mathcal{A} \cup \mathcal{T} \to \mathcal{A} \cup \mathcal{T}$, such as AudioLM, MusicGen). Its acoustic coverage is strictly broader than human speech alone, and understanding LALMs typically run offline in turn-based mode.
- **Speech Language Model (SLM / SpeechLM)**: Focuses on spoken language $\mathcal{S}$, bypassing an explicit transcribe-then-synthesize text bottleneck. Following Arora et al. (`arXiv:2504.08528`) and Cui et al. (`arXiv:2410.03751`), SLMs span pure-speech models $\mathcal{S} \to \mathcal{S}$ (GSLM, TWIST) and joint speech-text models $\mathcal{S} \cup \mathcal{T} \to \mathcal{S} \cup \mathcal{T}$ (Spirit-LM, GLM-4-Voice, MiMo-Audio).
- **Spoken Dialogue Model (SDM)**: Targets live multi-turn human-machine spoken conversation, explicitly modeling turn-taking, pauses, backchannels, and barge-in. **Half-duplex SDMs** alternate listening and speaking (LLaMA-Omni), whereas **full-duplex SDMs** simultaneously process user stream $\mathbf{x}^{(\mathrm{usr})}(t)$ and system stream $\mathbf{y}^{(\mathrm{sys})}(t)$ on a shared clock (dGSLM, Moshi, Freeze-Omni, PersonaPlex; see [Chapter 9](09_full-duplex-dialogue.md)).
- **Omni-Modal Language Model (OLM / Omni-MLLM)**: A single unified architecture natively ingesting at least three heterogeneous modalities (such as $\mathcal{T} \cup \mathcal{A} \cup \mathcal{I} \cup \mathcal{V}$) and natively emitting at least two (typically streaming text and speech). Representatives include GPT-4o, Gemini Live, Qwen3/3.5-Omni, and MiniCPM-o 4.5, adding visual perception and audiovisual time synchronization (see [Chapter 6](06_multistream-omni-architectures.md)).
- **Voice Agent**: A system-level engineering loop. Negi et al. (`arXiv:2609.30798`) highlight turn timing, interruption recovery, and verifiable task outcomes. Whether built on cascaded orchestration (LiveKit, Pipecat) or native speech APIs (OpenAI / Gemini Live API), production deployment combines real-time transport, acoustic echo cancellation, an interruption state machine, external tools $\mathcal{U}_{\mathrm{tool}}$, and persistent state as required by the task (see [Chapter 10](10_voice-agent-engineering.md)).

| Class | Input Modality Domain | Output Modality Domain | Temporal Mode | External Tools $\mathcal{U}_{\mathrm{tool}}$ | Representative Systems |
|---|---|---|---|---|---|
| **ALM / LALM** | $\mathcal{A}$ + $\mathcal{T}$ | $\mathcal{T}$ or $\mathcal{A} \cup \mathcal{T}$ | Offline / turn-based | Optional | SALMONN, Qwen2-Audio, Audio Flamingo 3 |
| **SLM / SpeechLM** | $\mathcal{S}$ + $\mathcal{T}$ | $\mathcal{S}$ + $\mathcal{T}$ | Offline / streaming | Optional | GSLM, AudioLM, Spirit-LM, GLM-4-Voice, MiMo-Audio |
| **SDM (Half-Duplex)** | $\mathcal{S}$ + $\mathcal{T}$ | $\mathcal{S}$ + $\mathcal{T}$ | Streaming alternating turns | Optional | LLaMA-Omni, LLaMA-Omni 2, GLM-4-Voice |
| **SDM (Full-Duplex)** | Continuous $\mathcal{S}^{(\mathrm{usr})}(t)$ | Continuous $\mathcal{S}^{(\mathrm{sys})}(t)$ + $\mathcal{T}$ | Synchronous duplex L0–L3 | Optional | dGSLM, Moshi, SyncLLM, Freeze-Omni, PersonaPlex |
| **OLM / Omni** | $\mathcal{T} \cup \mathcal{A} \cup \mathcal{I} \cup \mathcal{V}$ | $\mathcal{T} \cup \mathcal{S}$ or with images | Turn-based / full-duplex | Native or API | GPT-4o, Gemini Live, Qwen3/3.5-Omni, MiniCPM-o 4.5 |
| **Voice Agent** | Live speech and optional observations | Speech, calling tools as needed | Live interaction and state management | **Task-dependent** | LiveKit/Pipecat cascades, OpenAI/Gemini Live API |

<a name="sec-1-1-2"></a>

### 1.1.2 The L0–L3 Full-Duplex Hierarchy and Containment Relationships

Lu et al. (`arXiv:2606.19453`) divide full-duplex spoken dialogue into **four tiers (L0–L3)** based on where the idle, listen, speak, wait, and overlap decision state machine lives:

- **L0 (External module control)**: Voice activity detection (VAD), endpointing, or orchestration logic outside the LM decides when to cut off or play audio (such as LiveKit/Pipecat cascades). Components swap cleanly, but acoustic thresholds often mistake polite backchannels for interruptions.
- **L1 (Hidden-state sidecar prediction)**: After reading each audio chunk, the backbone updates an internal feature vector (hidden state), and a lightweight sidecar classifier watches it to decide whether to keep speaking, yield, or wait (Freeze-Omni, MinMo).
- **L2 (Token-level synchronous dual stream)**: One model tracks user and system streams on a fixed frame clock—either via parallel dual tracks (Moshi) or **time-division multiplexing (TDM)**, alternating short user and assistant slices on a single timeline like a rapid-switching walkie-talkie (MiniCPM-o 4.5)—learning barge-in and backchannels natively:

```text
TDM interleaved timeline:  [User 1 | System 1 | User 2 | System 2 | User 3 | System 3]
```
- **L3 (Shared continuous latent state)**: Incoming and outgoing audio causally update one shared continuous latent state without discrete chunk borders. As of mid-2026, L3 remains an open research frontier with no production system yet.

Testing interactive ability also requires checking whether a model keeps listening and watching after it acts. For example, [DuplexWorld-Omni](https://arxiv.org/html/2612.14354v1) unfolds tasks across three stages while mixing valid cues with distractions; getting one turn right does not guarantee the next action will adapt to a changed scene.

![Figure 93: Concept boundaries across five model classes and the L0-L3 full-duplex hierarchy](../figures_en/fig93_concept_five_model_boundaries.png)

**Three questions to read Figure 93**: ① **What does the outermost red dashed box (⑤ Voice Agent) enclose?** Whether the core uses an L0 cascade or a native foundation model, the engineering loop must handle transport, echo cancellation, and barge-in control, adding $\mathcal{U}_{\mathrm{tool}}$ and guardrails for tool-use tasks. ② **How do the nested left-side boxes relate?** Pure-speech **② SLM** expands into dual-stream **③ SDM**; both sit inside general-audio **① ALM**, while **④ OLM** layers images and video ($\mathcal{I}/\mathcal{V}$) on top. ③ **What axis drives the right-side L0 → L3 ladder?** Control moves top-to-bottom from external scripts (L0), hidden-state sidecars (L1), and synchronous dual streams or TDM (L2) down to frontier continuous shared latent states (L3).

> **Failure Boundary**: If a system outputs only text with no external tool loop, it belongs to ALM rather than SDM or Voice Agent—even with strong music and ambient-sound reasoning. If a model discards microphone input while playing audio, it is at most a half-duplex SDM and does not satisfy the L0–L3 full-duplex definition.

---

<a name="sec-1-2"></a>

## 1.2 Audio-to-Text Rate Mismatch, Context Explosion, and the KV-Cache Memory Ledger

Why can we not feed raw microphone samples directly into a language model? Because raw waveforms and natural spoken text differ in temporal density by nearly four orders of magnitude. Once quadratic self-attention and KV-cache memory magnify that gap, long audio rapidly hits both the context-window ceiling and the single-GPU VRAM wall.

<a name="sec-1-2-1"></a>

### 1.2.1 Rate Mismatch and Multi-Stream Layouts: 3-Second, 60-Second, and 10-Minute Hand Calculations

The simplest way to account for turning continuous sound into a discrete sequence is to ask two questions: how many frames arrive per second, and how many codebook layers hang off each frame? Why does one audio frame often carry multiple discrete codebooks ($Q > 1$)? Think of describing a jacket: layer 1 records the broad garment type, while layers 2 through 8 fill in color, fabric, and stitching details. A neural codec therefore emits $Q$ integer indices in parallel at every time step. If you flatten all $Q$ streams end-to-end into one list, the sequence length multiplies by $Q$:

$$
\begin{aligned}
T_{\mathrm{aud}} &= \lfloor f_r D \rfloor, \\
N_{\mathrm{flat}} &= T_{\mathrm{aud}} \cdot Q = \lfloor f_r D \rfloor \cdot Q
\end{aligned}
\tag{1-1}
$$

| Symbol | Role | Plain-English Meaning | Dimension, Unit, and Range |
|---|---|---|---|
| $D$ | Input | Total duration of continuous mono audio | Real scalar, unit `s`, $D > 0$ |
| $f_r$ | Control | Temporal frame rate emitted per second by the representation | Real scalar, unit `Hz` ($4\text{–}24{,}000\ \mathrm{Hz}$) |
| $Q$ | Control | Number of parallel discrete codebook streams per time step | Positive integer ($1$ for single-stream; often $4\text{–}16$ for multi-codebook) |
| $T_{\mathrm{aud}}$ | State | Number of audio temporal steps (floored) | Non-negative integer, unit steps |
| $N_{\mathrm{flat}}$ | Output / Target | Total backbone tokens after flattening all $Q$ streams end-to-end | Non-negative integer, unit tokens |

> **30-Second Numerical Check**: Start with the **$3$-second rebooking utterance**. At `16 kHz`, it holds $16{,}000 \times 3 = \mathbf{48{,}000}$ samples; a `10 ms` hop turns it into **`300` frames** of `100 Hz` Mel spectrogram; a `12.5 Hz` neural codec compresses it to $\lfloor 12.5 \times 3 \rfloor = \mathbf{37}$ steps; natural spoken text at `4 tok/s` needs only **$12$ tokens**. Now scale to **60 seconds** and **600 seconds (10 minutes)** against the `4 tok/s` text baseline (`240` / `2,400` tokens): `24 kHz` PCM (`1,440,000` / `14,400,000` samples) is **`6,000×`** denser, flattened `75 Hz × 8` EnCodec (`600 tok/s`) hits `36,000` / `360,000` tokens (**`150×`**), while `12.5 Hz` temporal stepping requires just `750` / `7,500` steps (**`3.125×`**).

> **Failure Boundary**: Eq. `(1-1)` applies to fixed-frame-rate representations. When using silence skipping, variable-frame-rate merging (VFR), or acoustic BPE, sequence length fluctuates dynamically with speaking rate and silence ratio rather than scaling strictly as $f_r D$.

To keep multi-codebook flattening from blowing up the backbone, multi-stream models adopt either a **diagonal delay pattern**—staggering adjacent codebooks by 1 step like voices in a musical canon, paying only $Q - 1$ warm-up steps (see [Chapter 6 §6.1](06_multistream-omni-architectures.md#sec-6-1))—or a **temporal-parallel** architecture that locks backbone steps to $T_{\mathrm{aud}}$:

$$
\begin{aligned}
N_{\mathrm{delay}} &= T_{\mathrm{aud}} + Q - 1, \\
N_{\mathrm{par}} &= T_{\mathrm{aud}}
\end{aligned}
\tag{1-2}
$$

Take a minimal example with $T_{\mathrm{aud}}=4$ temporal steps and $Q=3$ codebook layers ($c_{q,t}$ marks layer $q$ at step $t$). Staggering each layer by 1 step takes 2 warm-up steps and 2 flush steps, totaling $4 + 3 - 1 = 6$ backbone steps instead of $4 \times 3 = 12$ flattened tokens:

```text
Backbone step:  Step1  Step2  Step3  Step4  Step5  Step6
Codebook q=1:   c1,1   c1,2   c1,3   c1,4     -      -
Codebook q=2:     -    c2,1   c2,2   c2,3   c2,4     -
Codebook q=3:     -      -    c3,1   c3,2   c3,3   c3,4
                |<- warm-up ->|              |<- flush ->|
```

| Symbol | Role | Plain-English Meaning | Dimension, Unit, and Range |
|---|---|---|---|
| $T_{\mathrm{aud}}$ | Input | Audio temporal step count from Eq. `(1-1)` | Non-negative integer, unit steps |
| $Q$ | Control | Number of parallel discrete codebook layers | Positive integer, $Q \ge 1$ |
| $N_{\mathrm{delay}}$ | Output / Target | Total backbone steps under the diagonal delay pattern | Non-negative integer, only $Q - 1$ steps above $T_{\mathrm{aud}}$ |
| $N_{\mathrm{par}}$ | Output / Target | Backbone steps under temporal-parallel decoding (with a depth subnet) | Non-negative integer, independent of $Q$ |

> **30-Second Numerical Check**: First run the degenerate boundary check: when $Q = 1$, $N_{\mathrm{flat}} = N_{\mathrm{delay}} = N_{\mathrm{par}} = T_{\mathrm{aud}}$ coincide. Using binary kilotokens, a `128k` context window holds $128 \times 1{,}024 = \mathbf{131{,}072}$ steps. Comparing `75 Hz × 8` EnCodec (4,500 temporal steps per 60 s) and `12.5 Hz × 8` Mimi across four layouts shows a **`48×`** endurance jump:

| Codec & Layout | Backbone Rate | 60 s / 10 min Steps | Max Audio in `128k` (131,072 steps) |
|---|---:|---:|---:|
| EnCodec flattened ($75\ \mathrm{Hz}\times 8$) | `600 tok/s` | `36,000` / `360,000` | **`3.64` min** |
| EnCodec diagonal delay ($+7$ steps) | `~75 steps/s` | `4,507` / `45,007` (1 h `270,007`) | **`29.13` min** |
| Mimi flattened ($12.5\ \mathrm{Hz}\times 8$) | `100 tok/s` | `6,000` / `60,000` | **`21.85` min** |
| Mimi temporal-parallel | `12.5 steps/s` | `750` / `7,500` | **`174.76` min (`~2.91 h`, `48×`)** |

> **Failure Boundary**: Although temporal-parallel layouts hold the main backbone to $T_{\mathrm{aud}}$ steps, each step still runs a lightweight depth sub-network or parallel heads to decode all $Q$ codebooks, so per-step compute grows with $Q$ rather than vanishing.

The table below summarizes seven audio representation tiers across 60 seconds and 10 minutes (matching `E01-02`):

| Audio Representation Tier | Frame Rate $f_r$ (Hz) | Streams $Q$ | 60 s (Temporal / Flattened) | 10 min (Temporal / Flattened) | Flattened Ratio vs. Text |
|---|---:|---:|---:|---:|---:|
| **24 kHz Raw PCM** | 24,000 | 1 | 1,440,000 / 1,440,000 | 14,400,000 / 14,400,000 | `6,000.0×` |
| **100 Hz Log-Mel** | 100 | 1 | 6,000 / 6,000 | 60,000 / 60,000 | `25.0×` |
| **50 Hz SSL Features** | 50 | 1 | 3,000 / 3,000 | 30,000 / 30,000 | `12.5×` |
| **75 Hz × 8 EnCodec** | 75 | 8 | 4,500 / 36,000 | 45,000 / 360,000 | `150.0×` |
| **12.5 Hz × 8 Mimi** | 12.5 | 8 | 750 / 6,000 | 7,500 / 60,000 | `25.0×` (steps `3.125×`) |
| **12.5 Hz × 1 Single Codebook** | 12.5 | 1 | 750 / 750 | 7,500 / 7,500 | `3.125×` |
| **Spoken Text Baseline** | 4 | 1 | 240 / 240 | 2,400 / 2,400 | `1.0×` |

![Figure 6: Nine-tier audio-to-text rate mismatch ladder and frame-rate vs. single-frame latency hyperbola](../figures_en/fig06_ch01_rate_mismatch_ladder.png)

**Three questions to read Figure 6**: ① **How much does each major tick span on panel (a)'s horizontal axis?** On the log scale, each major gridline is `10×`: `24 kHz` PCM (`24,000 /s`) to spoken text (`4 /s`) spans `6,000×`, and flattened `75 Hz × 8` EnCodec (`600 /s`) is still `6×` longer than a `100 Hz` Mel spectrogram. ② **Why can real-time frame rate not be pushed arbitrarily low in panel (b)?** Physical frame buffering $T_{\mathrm{frame}} = 1 / f_r$ climbs along a hyperbola: `U-Codec 5 Hz` waits `200 ms` per frame (hitting the red dotted human pause benchmark), and `ZipCodec 6.25 Hz` waits `160 ms`. ③ **Why is the green `10–15 Hz` band the streaming sweet spot?** At `12.5 Hz` (`Mimi / Qwen3-Omni`), buffering stays at `80 ms` while step count shrinks to just `3.125×` spoken text.

<a name="sec-1-2-2"></a>

### 1.2.2 Discrete Audio Bitrate and Compression Ratio Relative to PCM

Comparing speech tokenizers by frame rate or vocabulary size alone is misleading. The fair yardstick is how many binary bits flow per second—the **decimal bitrate $R$** ($1\ \mathrm{kbps} = 1{,}000\ \mathrm{bps}$)—and its compression ratio relative to uncompressed PCM. Why does layer $q$ cost $\log_2 V_q$ bits per frame? Assigning a fixed-length binary ID to $V_q$ choices takes exactly $\log_2 V_q$ bits of `0/1` (for example, $2{,}048 = 2^{11}$ entries require `11 bit` each):

$$
\begin{aligned}
R &= f_r \sum_{q=1}^{Q} \log_2 V_q \quad [\mathrm{bps}], \\
\rho_{\mathrm{comp}} &= \frac{f_s \cdot B_{\mathrm{bit}}}{R}
\end{aligned}
\tag{1-3}
$$

| Symbol | Role | Plain-English Meaning | Dimension, Unit, and Range |
|---|---|---|---|
| $f_r,\; Q$ | Control | Discrete encoding frame rate and total codebook layers | `Hz`, positive integer |
| $q,\; V_q$ | Control | Codebook index and vocabulary size of layer $q$ (may vary across layers) | $q \in \{1,\dots,Q\}$, integer $V_q > 1$ |
| $f_s,\; B_{\mathrm{bit}}$ | Input | Raw mono PCM sampling rate and bit depth | `Hz` (e.g., `16/24 kHz`), `bit` (typically `16`) |
| $R$ | Output / Target | Decimal payload bitrate of the discrete audio stream | Real scalar, unit `bps` (divide by $1{,}000$ for `kbps`) |
| $\rho_{\mathrm{comp}}$ | Output / Target | Dimensionless compression factor relative to raw PCM | Real scalar, $\rho_{\mathrm{comp}} > 1$ (higher means tighter compression) |

> **30-Second Numerical Check**: Verify six representative tokenizers (internal architectures appear in [Chapter 3](03_neural-codecs-tokenizers.md), and three 2025–2026 models are calculated in `E01-05`):
>
> - **GLM-4-Voice** (`arXiv:2412.02612`): $12.5\ \mathrm{Hz}, Q=1, V_1=16{,}384=2^{14}$ → $R = 12.5 \times 14 = \mathbf{175.0\ \mathrm{bps}}$, compressing `16 kHz / 16-bit` PCM (`256,000 bps`) by **`1,462.86×`**.
> - **Single-Codec**: $24{,}000 / 1{,}024 = 23.4375\ \mathrm{Hz}, Q=1, V_1=8{,}192=2^{13}$ → $R = \mathbf{304.6875\ \mathrm{bps}}$.
> - **Step-Audio Dual-Stream** (`arXiv:2502.11946`): `16.7 Hz` linguistic stream ($V=1{,}024$, `10 bit`) and `25 Hz` semantic stream ($V=4{,}096$, `12 bit`) interleaved `2:3`, totaling `41.7 tok/s` and $167 + 300 = \mathbf{467.0\ \mathrm{bps}}$.
> - **NeuCodec**: `16 kHz` input, `50 Hz` single stream with $V_1=65{,}536=2^{16}$ (8D FSQ `[4]*8`, a codebook-free quantizer splitting 8 coordinates into 4 levels each for $4^8=65{,}536$ codes; see [Chapter 3](03_neural-codecs-tokenizers.md)) → $R = \mathbf{800.0\ \mathrm{bps}}$ (`320.0×` compression).
> - **Mimi** (`arXiv:2410.00037`): $12.5\ \mathrm{Hz}, Q=8, V_q=2{,}048=2^{11}$ → $R = 12.5 \times 8 \times 11 = \mathbf{1{,}100.0\ \mathrm{bps}}$, compressing `24 kHz / 16-bit` PCM (`384,000 bps`) by **`349.09×`**.
> - **EnCodec 24 kHz**: $75\ \mathrm{Hz}, Q=8, V_q=1{,}024=2^{10}$ → $R = 75 \times 8 \times 10 = \mathbf{6{,}000.0\ \mathrm{bps}}$ (`64.0×` compression).

> **Failure Boundary**: Eq. `(1-3)` measures theoretical fixed-width index payload without container headers or entropy-coding gains. When $V_q$ is not a power of $2$, fixed-bit packing stores slightly more bits per frame than $\log_2 V_q$.

<a name="sec-1-2-3"></a>

### 1.2.3 Quadratic Attention Compute Scaling and the Primary KV-Cache Memory Ledger

> **Prerequisite Note**: This section treats self-attention as a black box and counts only multiply-adds and memory bytes; see [Chapter 0 §0.2.4](00_math-foundations.md#sec-0-2-4) for the internal query/key/value matrices and GQA mechanics.

Lowering the frame rate directly trims two hardware bills: **compute** (quadratic self-attention FLOPs) and **memory** (KV-cache VRAM footprint).

Global self-attention compares every pair of steps in a length-$N$ sequence, and hardware accounting counts each multiply-add (one multiply plus one add) as **`2 FLOPs`**. Computing $N \times N$ dot products of length-$d_{\mathrm{model}}$ vectors costs $2 N^2 d_{\mathrm{model}}$ FLOPs, and applying those $N \times N$ weights to sum $N$ length-$d_{\mathrm{model}}$ value vectors costs another $2 N^2 d_{\mathrm{model}}$ FLOPs, totaling $4 N^2 d_{\mathrm{model}}$ core FLOPs per layer. Compressing the frame rate from $f_{r,1}$ to $f_{r,2}$ therefore shrinks attention compute quadratically:

$$
\begin{aligned}
C_{\mathrm{attn}} &= 4 N^2 d_{\mathrm{model}}, \\
\frac{C_{\mathrm{attn}}(f_{r,1})}{C_{\mathrm{attn}}(f_{r,2})}
&= \frac{N_1^2}{N_2^2}
 = \left(\frac{f_{r,1} D}{f_{r,2} D}\right)^2
 = \left(\frac{f_{r,1}}{f_{r,2}}\right)^2
\end{aligned}
\tag{1-4}
$$

| Symbol | Role | Plain-English Meaning | Dimension, Unit, and Range |
|---|---|---|---|
| $N,\; N_1,\; N_2$ | Input | Sequence step counts entering global self-attention ($N = f_r D$) | Positive integer, unit steps |
| $D$ | Input | Continuous audio duration (cancels in the frame-rate ratio) | Real scalar, unit `s`, $D > 0$ |
| $d_{\mathrm{model}}$ | Control | Transformer backbone hidden feature dimension | Positive integer (typically $4{,}096$ at 7B–8B scale) |
| $f_{r,1},\; f_{r,2}$ | Control | Audio frame rates before and after compression | Positive real scalar, unit `Hz` |
| $C_{\mathrm{attn}}$ | Output / Target | Single-layer core floating-point operations for global self-attention | Real scalar, unit `FLOPs` (divide by $10^9$ for `GFLOPs`) |

> **30-Second Numerical Check**: Take 10 minutes of audio ($D = 600\ \mathrm{s}$) with $d_{\mathrm{model}} = 4{,}096$ (`E01-04`). A `100 Hz` Mel spectrogram produces $N = 60{,}000$ frames and $N^2 = 3.6 \times 10^9$ pairs, costing $4 \times 3.6 \times 10^9 \times 4{,}096 = \mathbf{58{,}982.4\ \mathrm{GFLOPs}}$ per layer. Dropping to `50 Hz` ($30{,}000$ frames) cuts compute **$4\times$** to `14,745.6 GFLOPs`, and dropping to `12.5 Hz` ($7{,}500$ steps) cuts it **$64\times$** to **`921.6 GFLOPs`**. Against `4 tok/s` text ($2{,}400$ steps, `94.37 GFLOPs`), 100 Hz Mel is **`625×`** heavier.
>
> *Rule-of-thumb note*: Each Transformer layer also runs a feed-forward block (FFN) scaling linearly at $\approx 24 N d_{\mathrm{model}}^2$. Setting $4 N^2 d_{\mathrm{model}} = 24 N d_{\mathrm{model}}^2$ puts the crossover at $N \sim 6 d_{\mathrm{model}} \approx 24{,}576$ steps: `100 Hz` (`60,000`) sits deep in the attention-dominated regime, while `12.5 Hz` (`7,500`) stays safely below it. Causal lower-triangular FlashAttention halves prefill FLOPs to $2 N^2 d_{\mathrm{model}}$, yet the squared ratio $(f_{r,1}/f_{r,2})^2$ remains unchanged.

> **Failure Boundary**: Eq. `(1-4)` assumes dense global self-attention. Sliding-window or hybrid linear-attention backbones (such as Qwen3.5-Omni) reduce long-sequence scaling to linear, yet front-ends still compress raw waveforms to low-rate representations first.

**Core Book Ledger 1: Streaming KV-Cache Memory Formula (Sole Primary Home)**

During autoregressive generation, recomputing tens of thousands of past steps on every frame would instantly stall live conversation. Instead, inference engines pin two fixed-size notes—the Key and Value vectors—into GPU VRAM for every past step and every layer, so each new query simply reads stored history. For a backbone using **Grouped-Query Attention (GQA)** (detailed in [Chapter 0 §0.2.4](00_math-foundations.md#sec-0-2-4) and [Chapter 14 §14.1](14_streaming-serving-edge.md#sec-14-1)), total KV-cache bytes equal the direct product of seven factors:

$$
M_{\mathrm{KV}} = 2 L_{\mathrm{lyr}} B H_{\mathrm{kv}} N d_h b_{\mathrm{elem}} \quad [\mathrm{bytes}]
\tag{1-5}
$$

| Symbol | Role | Plain-English Meaning | Dimension, Unit, and Range |
|---|---|---|---|
| $2$ | Control | Separate storage for Key and Value tensors | Fixed integer constant $2$ |
| $L_{\mathrm{lyr}}$ | Control | Total number of Transformer decoder layers | Positive integer (typically $32$ at 7B–8B scale) |
| $B$ | Control | Concurrent user dialogue streams (batch size) | Positive integer, $B \ge 1$ |
| $H_{\mathrm{kv}}$ | Control | Number of stored KV heads per layer under GQA (fewer than query heads) | Positive integer (typically $8$ at 7B–8B scale) |
| $N$ | Input | Accumulated context steps (audio temporal steps plus text tokens) | Positive integer, grows linearly with duration |
| $d_h$ | Control | Feature dimension per attention head (same as $d_k$ in Chapter 0) | Positive integer (typically $128$) |
| $b_{\mathrm{elem}}$ | Control | Storage bytes per scalar element | Positive real (`2 B` for FP16/BF16, `1 B` for INT8) |
| $M_{\mathrm{KV}}$ | Output / Target | Total KV-cache VRAM occupied by conversation history | Bytes; strictly convert in base $1{,}024$ (`KiB / MiB / GiB`) |

> **30-Second Numerical Check**: Take a typical 7B–8B FP16 backbone: $L_{\mathrm{lyr}}=32,\ B=1,\ H_{\mathrm{kv}}=8,\ d_h=128,\ b_{\mathrm{elem}}=2\ \mathrm{B}$ (`E01-06`).
>
> - **Step 1 — Per-token unit cost**: $2 \times 32 \times 1 \times 8 \times 128 \times 2 = 131{,}072\ \mathrm{B} = \mathbf{128.0\ \mathrm{KiB/token}}$ (exactly `1 MiB` per 8 steps, ideal for mental math).
> - **Step 2 — 10-minute (600 s) footprint**: `4 tok/s` text (2,400 steps) uses $2400/8 = \mathbf{300.0\ \mathrm{MiB}}$; `12.5 Hz` steps (7,500 steps) use $7500/8 = \mathbf{937.5\ \mathrm{MiB}}$; `50 Hz` SSL (30,000 steps) uses $3750\ \mathrm{MiB} = \mathbf{3.6621\ \mathrm{GiB}}$; flattened `600 tok/s` EnCodec (360,000 steps) explodes to **`43.9453 GiB`**, blowing past a `24 GiB` GPU on KV cache alone.
> - **Step 3 — 1 hour and concurrency**: One hour at `12.5 Hz` (45,000 steps) takes **`5.4932 GiB`** for $B = 1$, jumping to **`87.89 GiB`** at $B = 16$ concurrent calls and breaching an `80 GiB` data-center GPU.
> - **Step 4 — Pure 24 GiB KV ceiling**: `24 GiB` holds at most $24 \times 1{,}024 \times 8 = 196{,}608$ steps—just **`5.46` minutes** for flattened `600 tok/s`, versus **`262.14` minutes** (over 4 hours) at `12.5 Hz`.

> **Failure Boundary**: Eq. `(1-5)` assumes full uncompressed history stays in VRAM. Real deployments must first subtract model weights and forward activations from total GPU VRAM to find available KV headroom. Sliding windows, INT4/INT8 KV quantization, or hybrid linear attention (such as Gated DeltaNet in Chapter 6) grow slower than Eq. `(1-5)`.

![Figure 7: Context token explosion curves across audio representations and quadratic attention compute multipliers](../figures_en/fig07_ch01_context_token_explosion.png)

**Three questions to read Figure 7**: ① **What do the 10-minute vertical dashed line and `32k / 128k` limits show in panel (a)?** The solid red line (`EnCodec 8-RVQ flattened, 600 tok/s`) breaches `128k` in under 4 minutes and reaches `360,000` tokens by 10 minutes, whereas the dark-green diamond line (`Qwen3 AuT / Mimi, 12.5 tok/s`) stays at `7,500` steps at 10 minutes and remains safe even at 1 hour (`45,000` steps). ② **How steep is the log-scale quadratic compute jump in panel (b)?** Relative to spoken text (`4.0 Hz = 1.0×`), `ZipCodec (6.25 Hz)` is `2.4×`, `AuT / Mimi (12.5 Hz)` is `9.8×`, `S3Tok (25 Hz)` is `39.1×`, `Whisper (50 Hz)` hits `156×`, and flattened `EnCodec (600 Hz)` surges to **`22,500×`** (i.e., $(600/4)^2$). ③ **What is the architectural rule?** Multiplying frame rate by $10\times$ cuts window horizon by $10\times$ and multiplies attention FLOPs by $100\times$—compressing frame rate and avoiding multi-codebook flattening are prerequisites for practical long-audio serving.

---

<a name="sec-1-3"></a>

## 1.3 Panorama of the Six Architectural Paradigms (Paradigms A–F) and Their Causal Evolution

Between 2021 and 2026, audio and omni-modal language models evolved rapidly along one main spine: from cascades to native full-duplex, from speech-only to four-modality unification, and from discrete codebooks to continuous and diffusion frontiers. For the complete 268-repository catalog and timeline, see the [Ecosystem Dashboard](../site_en/ecosystem.html) and [`HB-06`](../codes/chapters/ch00/research_en/06_benchmarks_errata_and_licenses.md).

<details><summary>Further Reading: Chronological Milestones Across Five Eras (2021-2026)</summary>

| Evolution Era | Time Span | Milestone Models (Selected Primary Landmarks) | Core Architectural Breakthrough | Remaining Key Bottleneck |
|---|---|---|---|---|
| **Era 0: Cascaded Industrial Baseline** | Pre-2021 to present | Whisper / Conformer + text LLM + VITS / HiFi-GAN | Clean modular decoupling, zero text-reasoning loss, easy hot-swapping and audit | Plain-text bottleneck strips prosody/emotion; serial latency often exceeds 1 s |
| **Era 1: Textless Speech & Codec LMs** | 2021–2023 | GSLM (`2102.01192`), dGSLM (`2203.16502`), AudioLM (`2209.03143`), TWIST (`2305.13009`), MusicGen (`2306.05284`), AudioPaLM (`2306.12925`) | Proved discrete audio tokens support LM training; introduced hierarchy, text init, and delay patterns | Weak world knowledge from speech-only training; multi-stage hierarchy resists streaming |
| **Era 2: Encoder-Adapters & Long-Context Multimodal** | 2023–mid-2024 | Spirit-LM (`2402.05755`), Gemini 1.5 (`2403.05530`), Qwen2-Audio (`2407.10759`); plus LTU, SALMONN | Continuous audio features projected into LLMs; word-level interleaving and million-token AV context | Understanding-only designs cannot speak natively; ASR bias weakens ambient perception |
| **Era 3: Native End-to-End & Full-Duplex Inflection** | 2024.05–early 2025 | GPT-4o (`2410.21276`), SyncLLM (`2409.15594`), Moshi (`2410.00037`), GLM-4-Voice (`2412.02612`); plus LLaMA-Omni, Freeze-Omni | Closed and open systems reached sub-300 ms native voice and L1/L2 duplex; 12.5 Hz tokenizers and Inner Monologue matured | Overlapping duplex data is scarce; complex reasoning drops under locked frame clocks |
| **Era 4: MoE Omni, Closed Reasoning & Diffusion Frontiers** | 2025–late 2026 | Step-Audio (`2502.11946`), Gemini 2.5 (`2507.06261`), Qwen3/3.5-Omni (`2509.17765` / `2604.15804`), MiniCPM-o 4.5 (`2604.27393`) | Thinker–Talker MoE decoupling prevents forgetting; frontier audio reasoning, audio RL, and continuous/discrete diffusion emerged | Dual-backbone VRAM and batch scheduling grow complex; non-AR diffusion clashes with streaming |

</details>

<a name="sec-1-3-1"></a>

### 1.3.1 One 3-Second Sarcastic Utterance Driving the Causal Evolution of All Six Paradigms

The six architectural paradigms are not six isolated museum displays. Follow that opening 3-second sarcastic flight-rebooking clip through each bottleneck, and every paradigm emerges as a direct engineering answer to its predecessor's failure:

- **Paradigm A (Cascaded Pipeline)**: Audio moves serially through $\mathbf{x}_{\mathrm{aud}} \xrightarrow{\mathrm{ASR}} \hat{\mathbf{w}}_{\mathrm{in}} \xrightarrow{\mathrm{LLM}} \hat{\mathbf{w}}_{\mathrm{out}} \xrightarrow{\mathrm{TTS}} \mathbf{y}_{\mathrm{aud}}$. It solved flight rebooking first, enters the LLM at only `4 tok/s`, preserves full text reasoning, and leaves clean audit logs. Yet two plain-text bottlenecks erase the sigh and sarcasm, and five serial stages push time-to-first-audio to `700–1,500 ms`. Semi-cascaded variants pass sidecar emotion tags to soften the loss (see Chapters 4, 5, and 10).
- **Paradigm B (Continuous Audio Encoder + Adapter → Text LLM)**: Remove the transcription wall by passing `100 Hz` Mel features through a continuous encoder (Whisper or `12.5 Hz` AuT) and adapter directly into the LLM at `3–25 Hz` (Qwen2-Audio, SALMONN, Audio Flamingo 3, Voxtral). Input-side quantization loss drops to zero, letting the model hear cafe noise and sarcasm—but it stops at text output and cannot speak natively (see Chapters 2 and 7).
- **Paradigm C (Single-Stream / Interleaved Discrete AR)**: Merge discrete audio tokens into the text vocabulary so one causal backbone alternates text and speech. GLM-4-Voice emits `12.5 Hz` single-codebook speech at a strict `13 text : 26 audio` (`1:2`) ratio; Step-Audio interleaves `16.7 / 25 Hz` dual streams at `2:3`; Kimi-Audio combines discrete and continuous inputs with parallel heads. Native speech arrives in `300–800 ms` with minimal Transformer changes, yet ultra-low-bitrate single codebooks (e.g., `175 bps`) struggle with fine timbre and rich backgrounds, and joint fine-tuning without heavy text replay (mixing pure-text data to curb forgetting) erodes reasoning (see Chapters 3 and 6).
- **Paradigm D (Multi-Stream / Hierarchical & Temporal-Depth AR)**: Refuse to flatten multiple codebooks. Instead, use diagonal delay patterns (MusicGen, Mini-Omni) or a two-level temporal-depth backbone (Moshi aggregates 8 user codebooks, 8 system codebooks, and 1 synchronous text draft called "Inner Monologue"—17 streams total—every `80 ms`, then decodes `Mimi 8-RVQ` via a lightweight depth module). The main backbone stays at `12.5 Hz` with native L2 full-duplex and `160–250 ms` first audio, yet a rigid frame clock burns KV cache during silence and speaking on every tick (lockstep emission) makes long-chain reasoning hard (see Chapters 6 and 9).
- **Paradigm E (Thinker–Talker Dual-Brain Decoupling)**: The 2025–2026 industrial mainstay (Qwen2.5/3/3.5-Omni, Freeze-Omni, LLaMA-Omni 2, MinMo, and on-device 9B full-duplex MiniCPM-o 4.5). One plain phrase sums up its dual-path logic: **"brain thinks words, mouth hears tone."** A calm reasoning brain (`Thinker`) focuses purely on choosing the right words without losing logic, while the streaming vocal tract (`Talker`) not only reads `Thinker`'s semantics but also opens a direct acoustic bypass around `Thinker` to hear raw prosody and match emotion. In Qwen3-Omni (using a sparse Mixture-of-Experts, MoE, backbone activating only part of its parameters per step), `Thinker`'s upper blue dashed branch emits `text w_i (zero Voice Tax)` and its lower solid green bridge feeds `w_i / h_i` to `Talker`, while a separate brown dashed bypass routes `direct front-end features Z_mm` from `Multimodal Front-End (AuT · ViT · T)` straight into `Talker` and strictly causal `Code2Wav` at `210–250 ms` TTFA with L1/L2-TDM duplex. The trade-off is dual-backbone KV scheduling and syncing truncated playback back to `Thinker` upon barge-in (see Chapters 6, 9, and 14).
- **Paradigm F (Tokenizer-Free Continuous Latent / Diffusion Flow)**: Skip discrete codebooks or left-to-right frame AR altogether. Continuous approaches predict compressed continuous latent chunks (VAE patches) or Mel spectrograms via flow matching that smoothly transports noise into clean speech (MELLE, F5-TTS, Kyutai CALM, VibeVoice, VoxCPM2), while discrete diffusion recovers audio in a few bidirectional parallel denoising passes (MaskGCT, DIFFA-2, LLaDA-TTS). Both eliminate quantization artifacts and excel at seamless local editing, but full-utterance non-AR decoding often needs target duration, live dialogue requires chunked compromises, and multi-step denoising raises per-chunk compute latency (see Chapters 5 and 17).

<a name="sec-1-3-2"></a>

### 1.3.2 Topology Diagrams and Side-by-Side Contract Comparison of Paradigms A–F

Treat unfamiliar module acronyms as black boxes for now: `AuT` and `ViT` are audio and vision encoders, `VAE` is a continuous compression autoencoder, and `Code2Wav` is a causal streaming vocoder. Each is unpacked in its dedicated chapter.

![Figure 94: Signal topology and rate contract comparison across the six architectural paradigms (Paradigms A-F)](../figures_en/fig94_concept_six_paradigms_io.png)

**Three questions to read Figure 94**: ① **How does the top row (A → B → C) dismantle the text bottleneck?** Paradigm A's red dashed text funnel drops prosody and stacks latency; B routes `Whisper / AuT + Adapter` directly into the LLM without transcription, yet emits only text; C interleaves `T A A T A A` into one causal AR model for minimalist speech output. ② **How does the bottom row (D → E → F) break the remaining walls?** D pairs temporal states $h_1, h_2, h_3$ with a `Depth` ladder decoding `Mimi 8-RVQ` for L2 full-duplex (TTFA $\approx 200\ \mathrm{ms}$); E (Qwen3-Omni) runs two independent paths—`Thinker`'s upper blue dashed `text w_i (zero Voice Tax)` branch and lower green `w_i / h_i` semantic bridge, plus a separate brown dashed bypass carrying `direct front-end features Z_mm` from `Multimodal Front-End (AuT · ViT · T)` around `Thinker` into `Talker` and `Code2Wav` (TTFA $\approx 234\ \mathrm{ms}$); F (VibeVoice) denoises $z_0$ to $z_1$ in continuous VAE space before decoding. ③ **What is the bottom-bar trade-off?** Moving toward native full-duplex and zero-quantization fidelity raises scheduling and anti-forgetting complexity.

The table below gives a unified side-by-side contract comparison across all six paradigms (matching `E01-07`):

| Comparison Dimension | Paradigm A: Cascade | Paradigm B: Encoder + Adapter | Paradigm C: Single-Stream AR | Paradigm D: Multi-Stream / Temporal-Depth | Paradigm E: Thinker–Talker | Paradigm F: Continuous / Diffusion Hybrid |
|---|---|---|---|---|---|---|
| **Typical I/O** | $\mathcal{S} \to \mathcal{S}$ | $\mathcal{A}, \mathcal{T} \to \mathcal{T}$ | $\mathcal{S}, \mathcal{T} \to \mathcal{S}, \mathcal{T}$ | $\mathcal{S}^{(\mathrm{usr})} \leftrightarrow \mathcal{S}^{(\mathrm{sys})}, \mathcal{T}$ | $\mathcal{T}, \mathcal{A}, \mathcal{I}, \mathcal{V} \to \mathcal{T}, \mathcal{S}$ | $\mathcal{A}, \mathcal{T} \to \mathcal{A}, \mathcal{T}$ |
| **Audio Representation** | Plain-text transcript | Continuous encoder features | Single/dual discrete codebooks | Parallel multi-layer codebooks | Continuous input + multi-codebook out | Continuous latent patches or diffusion |
| **10-min Backbone Steps** | About `2,400` steps | About `7,500` steps | About `7,500` steps | About `7,500` steps | About `7,500` steps | Depends on chunk size and steps |
| **Paralinguistic Fidelity** | Lost at transcript funnel | Preserved on input only | Limited by single-codebook rate | High (multi-codebook dual track) | High (continuous in + 16 codebooks) | Very high (no quantization loss) |
| **Text Reasoning Retention** | **Near-zero loss** | Fairly robust | Needs heavy text replay | Constrained by lockstep clock | **Near-zero loss (decoupled/frozen)** | Depends on backbone freezing |
| **Cold-Start TTFA** | `700–1,500 ms` | N/A | `300–800 ms` | **`160–250 ms`** | **`210–250 ms`** | `150 ms` (chunked) to `>1 s` |
| **Native Full-Duplex** | L0 external cutoff only | No | Requires time-sliced L2 | **Native L2** | **L1 or L2-TDM** | Frontier exploration |
| **Owning Chapters** | Ch. 4, 5, 10 | Ch. 2, 7 | Ch. 3, 6 | Ch. 6, 9 | Ch. 6, 9, 14 | Ch. 5, 17 |

---

<a name="sec-1-4"></a>

## 1.4 Real-Time Metrics (Primary RTF Ledger, TTFA, V2V) and the "Voice Tax"

Deploying speech and omni-modal models into live conversation requires clearing two hard barriers: the **time wall** of real-time throughput and response latency, and the **intelligence wall** where models hear every word yet stumble on reasoning.

<a name="sec-1-4-1"></a>

### 1.4.1 Primary Hop-Normalized RTF Ledger, the Window-Length Trap, and Causal TTFA

**Core Book Ledger 2: Hop-Normalized Real-Time Factor RTF (Sole Primary Home)**

Picture a steady conveyor belt delivering a fresh slice of audio every hop interval $T_{\mathrm{hop}}$, while a processor spends $T_{\mathrm{proc}}$ wall-clock time computing that step. Whenever processing is slower than arrival, unfinished audio piles up behind incoming chunks. The true denominator for sustainable real-time throughput is therefore strictly the newly advanced audio duration $T_{\mathrm{hop}}$—corresponding to the book's third audio evaluation red line:

$$
\begin{aligned}
\mathrm{RTF} &= \frac{T_{\mathrm{proc}}}{T_{\mathrm{hop}}}, \\
\mathrm{RTFx} &= \frac{1}{\mathrm{RTF}} = \frac{T_{\mathrm{hop}}}{T_{\mathrm{proc}}}
\end{aligned}
\tag{1-6}
$$

| Symbol | Role | Plain-English Meaning | Dimension, Unit, and Range |
|---|---|---|---|
| $T_{\mathrm{hop}}$ | Input | New audio duration advanced per streaming step (frame hop / stride) | Real scalar, unit `ms`, $T_{\mathrm{hop}} > 0$ |
| $T_{\mathrm{proc}}$ | State | Wall-clock compute time per step (including pre/post-processing) | Real scalar, unit `ms`, $T_{\mathrm{proc}} \ge 0$ |
| $\mathrm{RTF}$ | Output / Target | Real-Time Factor (smaller is faster) | Dimensionless $\ge 0$; real-time requires $\le 1$, production headroom often $\le 0.5$ |
| $\mathrm{RTFx}$ | Output / Target | Real-time speedup multiple (audio seconds processed per wall-clock second) | Dimensionless $> 0$; real-time requires $\ge 1\times$ |

The sneakiest reporting error—or benchmark sleight of hand—is dividing compute time by the overlapping **analysis window** $T_{\mathrm{win}}$ to report a fake $\mathrm{RTF}_{\mathrm{fake}} = T_{\mathrm{proc}} / T_{\mathrm{win}}$. Whenever windows overlap ($T_{\mathrm{win}} > T_{\mathrm{hop}}$), window normalization systematically understates compute load. The backlog formula follows in one line: over $D$ seconds, $D / T_{\mathrm{hop}}$ frames arrive, requiring $(D / T_{\mathrm{hop}}) T_{\mathrm{proc}} = D \cdot \mathrm{RTF}_{\mathrm{true}}$ seconds of compute; subtracting the $D$ seconds of elapsed wall time leaves $D(\mathrm{RTF}_{\mathrm{true}} - 1)$ of net lag:

$$
\begin{aligned}
\frac{\mathrm{RTF}_{\mathrm{true}}}{\mathrm{RTF}_{\mathrm{fake}}} &= \frac{T_{\mathrm{win}}}{T_{\mathrm{hop}}}, \\
\Delta_{\mathrm{q}}(D) &= D \cdot \max\!\left(0,\; \mathrm{RTF}_{\mathrm{true}} - 1\right)
\end{aligned}
\tag{1-7}
$$

| Symbol | Role | Plain-English Meaning | Dimension, Unit, and Range |
|---|---|---|---|
| $T_{\mathrm{win}}$ | Control | Analysis window span per frame ($T_{\mathrm{win}} > T_{\mathrm{hop}}$ when overlapping) | Real scalar, unit `ms` (often `25 ms`) |
| $T_{\mathrm{hop}}$ | Input | New audio duration advanced per streaming step (frame hop) | Real scalar, unit `ms`, $T_{\mathrm{hop}} > 0$ (often `10 ms`) |
| $\mathrm{RTF}_{\mathrm{true}},\; \mathrm{RTF}_{\mathrm{fake}}$ | State | True hop-normalized RTF versus spurious window-normalized RTF | Dimensionless non-negative reals |
| $D$ | Input | Total duration of continuous incoming audio stream | Real scalar, unit `s`, $D > 0$ |
| $\Delta_{\mathrm{q}}(D)$ | Output / Target | Irreversible queue lag accumulated after $D$ seconds of continuous streaming | Real scalar, unit `s`; equals `0` whenever $\mathrm{RTF}_{\mathrm{true}} \le 1$ |

> **30-Second Numerical Check**: Take a standard `16 kHz` front-end with $T_{\mathrm{win}} = 25\ \mathrm{ms}$, $T_{\mathrm{hop}} = 10\ \mathrm{ms}$, and measured on-device compute $T_{\mathrm{proc}} = 12\ \mathrm{ms}$ (`E01-08`).
>
> - **True hop-normalized metric**: 100 frames arrive every second, requiring `1,200 ms` of compute, so $\mathrm{RTF}_{\mathrm{true}} = 12 / 10 = \mathbf{1.20} > 1$ ($\mathrm{RTFx} = \mathbf{0.8333\times}$)—**not real-time**.
> - **Spurious window-normalized metric**: Dividing by `25 ms` yields $\mathrm{RTF}_{\mathrm{fake}} = 12 / 25 = \mathbf{0.48} < 1$, understating load by $25 / 10 = \mathbf{2.5\times}$.
> - **60-second queue backlog**: After 60 seconds of continuous streaming, real lag accumulates to $\Delta_{\mathrm{q}}(60) = 60 \times (1.20 - 1) = \mathbf{12.0\ \mathrm{s}}$ (both metrics coincide only when $T_{\mathrm{win}} = T_{\mathrm{hop}}$).
> - **Non-diverging jitter counterexample (6-row schedule)**: With $T_{\mathrm{hop}} = 10\ \mathrm{ms}$ and step times alternating between `15 ms` and `4 ms`, iterating $Q_{i+1} = \max(0, Q_i + T_{\mathrm{proc},i} - 10)$ yields:

| Frame $i$ | Arrival | Queue Wait $Q_i$ | Compute $T_{\mathrm{proc},i}$ | Finish | Next Wait $Q_{i+1}$ |
|---:|---:|---:|---:|---:|---:|
| $1$ | `0 ms` | `0 ms` | `15 ms` | `15 ms` | `5 ms` |
| $2$ | `10 ms` | `5 ms` | `4 ms` | `19 ms` | `0 ms` |
| $3$ | `20 ms` | `0 ms` | `15 ms` | `35 ms` | `5 ms` |
| $4$ | `30 ms` | `5 ms` | `4 ms` | `39 ms` | `0 ms` |
| $5$ | `40 ms` | `0 ms` | `15 ms` | `55 ms` | `5 ms` |
| $6$ | `50 ms` | `5 ms` | `4 ms` | `59 ms` | `0 ms` |

Odd frames overshoot the `10 ms` slot by `5 ms`, yet even frames take just `4 ms` and clear the backlog immediately ($\overline{\mathrm{RTF}} = 9.5 / 10 = 0.95 \le 1$), cycling over `0, 5, 0, 5, 0, 5 ms` without diverging—unlike constant `12 ms`, which drifts `+2 ms` every step.

> **Failure Boundary**: Any claim of $\mathrm{RTF} < 1$ without disclosing hop size, lookahead frames $N_{\mathrm{look}}$, hardware SKU, and concurrency is irreproducible. Moreover, steady-state $\overline{\mathrm{RTF}} \le 1$ prevents queue divergence without guaranteeing zero per-frame jitter, and active frame dropping alters Eq. `(1-7)`'s linear backlog.

Beyond throughput, streaming modules must strictly distinguish **`streaming` (chunked)** from **`strictly causal`**. Even with zero lookahead ($N_{\mathrm{look}} = 0$), the system must wait to finish recording the **current 1 frame**—that is the `1` inside $(1 + N_{\mathrm{look}})$—before computing it. Adding $N_{\mathrm{look}} > 0$ future hops yields the steady-state algorithmic latency and time-to-first-audio (TTFA) lower bounds:

$$
\begin{aligned}
L_{\mathrm{alg}} &= (1 + N_{\mathrm{look}})\, T_{\mathrm{hop}}, \\
L_{\mathrm{TTFA}} &= L_{\mathrm{alg}} + T_{\mathrm{proc}} + L_{\mathrm{net}}
\end{aligned}
\tag{1-8}
$$

| Symbol | Role | Plain-English Meaning | Dimension, Unit, and Range |
|---|---|---|---|
| $N_{\mathrm{look}}$ | Control | Number of future lookahead frames required before outputting the current step | Non-negative integer; only $N_{\mathrm{look}} = 0$ is strictly causal |
| $T_{\mathrm{hop}}$ | Control | Steady-state audio hop interval between consecutive output steps | Positive real scalar, unit `ms` |
| $T_{\mathrm{proc}},\; L_{\mathrm{net}}$ | State | Single-step compute time and round-trip network plus jitter-buffer delay | Non-negative real scalar, unit `ms` |
| $L_{\mathrm{alg}},\; L_{\mathrm{TTFA}}$ | Output / Target | Pure algorithmic buffering/lookahead lower bound and end-to-end TTFA | Real scalar, unit `ms` |

> **30-Second Numerical Check**: Take a `12.5 Hz` streaming system with $T_{\mathrm{hop}} = 80\ \mathrm{ms}$, $T_{\mathrm{proc}} = 35\ \mathrm{ms}$, and $L_{\mathrm{net}} = 60\ \mathrm{ms}$ (`E01-09`). Under strict causality ($N_{\mathrm{look}} = 0$), buffering only the current frame gives $L_{\mathrm{alg}} = \mathbf{80.0\ \mathrm{ms}}$ and total TTFA $80 + 35 + 60 = \mathbf{175.0\ \mathrm{ms}}$. Switching to `3` frames of right lookahead adds $3 \times 80 = \mathbf{240.0\ \mathrm{ms}}$ of wait time alone, jumping $L_{\mathrm{alg}}$ to **`320.0 ms`** and total TTFA to **`415.0 ms`**.

> **Failure Boundary**: Eq. `(1-8)` measures steady-state hop stepping. Without left zero-padding, cold-start frame 0 must fill the full analysis window first, adding $\Delta L_0 = T_{\mathrm{win}} - T_{\mathrm{hop}}$. For a `25 ms` window and `10 ms` hop with $2\times$ pooling, steady-state steps advance every `20 ms`, yet the first pair overlaps as shown below and finishes only at `35 ms`, matching the [Quickstart](00a_quickstart.md) (see [Chapter 0 §0.2.3](00_math-foundations.md#sec-0-2-3) and [Chapter 2](02_acoustic-frontends-ssl.md) for multi-layer receptive fields):
>
> ```text
> Frame 0 (25 ms win): |--------- 0..25 ms ---------|
> Frame 1 (+10 ms):        |--------- 10..35 ms ---------|  -> 1st pair ready at 35 ms
> ```

<a name="sec-1-4-2"></a>

### 1.4.2 Human 200 ms Conversational Gaps and the Machine V2V Latency Waterfall

Cross-linguistic measurements across ten languages by Stivers et al. (2009) show that natural human turn-taking pauses cluster tightly around **`200 ms`**. Levinson (2016) notes that planning a spoken word in the human brain takes over `600 ms`; people still answer in `200 ms` because they predict the end of their partner's turn and start preparing roughly `400 ms` early. By contrast, a Paradigm A cascade forces five stages to wait serially, so total voice-to-voice latency (V2V) sums all five critical-path hops:

$$
L_{\mathrm{V2V}}^{\mathrm{casc}} = L_{\mathrm{VAD/EOT}} + L_{\mathrm{ASR}} + L_{\mathrm{LLM}} + L_{\mathrm{TTS}} + L_{\mathrm{net}}
\tag{1-9}
$$

| Symbol | Role | Plain-English Meaning | Dimension, Unit, and Range |
|---|---|---|---|
| $L_{\mathrm{VAD/EOT}}$ | State | Silence hangover wait for voice activity and end-of-turn detection | Non-negative real scalar, unit `ms` (`~300` quiet, up to `650` noisy) |
| $L_{\mathrm{ASR}},\; L_{\mathrm{LLM}}$ | State | Speech recognition finalization time and text LLM time-to-first-token (TTFT) | Non-negative real scalar, unit `ms` |
| $L_{\mathrm{TTS}},\; L_{\mathrm{net}}$ | State | TTS first-audio packet time and two-way network plus jitter buffer | Non-negative real scalar, unit `ms` |
| $L_{\mathrm{V2V}}^{\mathrm{casc}}$ | Output / Target | End-to-end cascaded latency from user finish to first heard system sound | Real scalar, unit `ms` |

> **30-Second Numerical Check**: Benchmark three unified 5-stage textbook V2V tiers against the **human natural conversation reference (`200 ms` baseline)**, aligned digit-for-digit with the [Book Overview](00_overview.md), `E01-10`, and Chapter 10's `E10-01`:
>
> - **① Classic Unoptimized Cascade (`1,150 ms`)**: $300 + 200 + 350 + 220 + 80 = \mathbf{1{,}150.0\ \mathrm{ms}}$ exceeds the `200 ms` human baseline by **`950.0 ms`**. If noise pushes VAD/EOT to `650 ms`, total latency jumps to **`1,500.0 ms`**, with endpointing alone taking **`43.33%`**.
> - **② Streaming Optimized Cascade (`550 ms`, `2.09×` faster)**: Semantic EOT `150` + streaming ASR `100` + first-word LLM `140` + streaming TTS `100` + network `60` = **`550.0 ms`**. Adding speculative LLM pre-generation and fast clause-level streaming TTS pushes this further to **`370–410 ms`**.
> - **③ Native Full-Duplex S2S (`320 ms`, `3.59×` faster)**: The pure causal dual-stream core takes just `240 ms` (encode `80` + dual-stream backbone `100` + decode `60`), totaling **`320.0 ms`** with `80 ms` network buffering—an exact **`3.5938×`** speedup, only `120.0 ms` above human cadence.
>
> *Production-telemetry note*: The 5-stage textbook budgets above are designed for clean hand addition. Live production telemetry breaks capture, codec, and playback into finer hops (8, 7, and 4 hops) and tracks **P95** (the ceiling met by 95% of turns, measuring the slowest 5% tail). Corresponding production medians / P95 values for these three tiers are `785.0 / 927.6 ms` (8-hop), `370.0 / 421.4 ms` (7-hop), and `295.0 / 343.9 ms` (4-hop).

> **Failure Boundary**: Eq. `(1-9)` describes a non-overlapping serial critical path. When semantic early endpointing, streaming clause chunking, or speculative decoding overlap stages, true latency falls below the direct sum and must be measured along the real critical path including P95 tail latency.

![Figure 1-SVG: Cascaded vs. full-duplex V2V latency waterfall comparison](../figures_en/svg/svg_ch01_v2v_waterfall.svg)

**Three questions to read Figure 1-SVG**: ① **Which four rows share the horizontal timeline?** Top to bottom: human natural conversation reference (`200 ms` baseline and vertical dashed reference line); ① classic unoptimized cascade (`1,150 ms`); ② streaming optimized cascade (`550 ms`, `2.09×` — semantic EOT `150` + streaming ASR `100` + first-word LLM `140` + streaming TTS `100` + network `60 ms`), with a right-side note showing `370–410 ms` under speculative pre-generation; and ③ native full-duplex S2S (`320 ms`, `3.59×` — `240 ms` on-server core + `80 ms` network). ② **Where is the classic cascade's biggest bottleneck?** Five serial modules stack end-to-end, starting with dead waiting for VAD/EOT silence confirmation (`300 ms`, up to `650 ms` in noise), pushing total latency past 1 second. ③ **How does native full-duplex cut the waterfall by `3.59×`?** Streaming cascades trim wait time to `550 ms` yet keep text mediation; native full-duplex removes silence endpointing and transcription altogether, handing audio straight across encode, dual-stream inference, and streaming decode back into human conversational feel. You can audition this delay contrast directly in offline [Browser Lab 4](../assets/readme/lab/lab04_duplex_latency_bargein.html?lang=en).

<a name="sec-1-4-3"></a>

### 1.4.3 Data Processing Inequality: Why 0% WER Still Destroys Tone

This section introduces three information-theory ideas in plain English just in time. Let $Y$ be the speaker's true intent, $X$ the complete speech signal, and $\hat{W}$ the plain-text transcript. First, a **Markov chain $Y \to X \to \hat{W}$** works like a game of telephone: the transcriber $\hat{W}$ can only inspect the audio $X$ and cannot peek directly inside the speaker's mind $Y$. Second, **conditional entropy $H(Y \mid \hat{W})$** measures how much uncertainty about $Y$ still remains *after* you read $\hat{W}$ (in `bit`, i.e., yes/no questions left). Third, **mutual information $I(Y; \hat{W}) = H(Y) - H(Y \mid \hat{W})$** is the amount of uncertainty removed by reading $\hat{W}$ (original uncertainty minus remaining uncertainty). The **Data Processing Inequality (DPI)** guarantees that passing through a narrower funnel can never increase mutual information:

$$
\begin{aligned}
H(Y) &= -\sum_{y} P(y)\log_2 P(y), \\
I(Y; \hat{W}) &= H(Y) - H(Y \mid \hat{W}) \le I(Y; X)
\end{aligned}
\tag{1-10}
$$

| Symbol | Role | Plain-English Meaning | Dimension, Unit, and Range |
|---|---|---|---|
| $Y$ | Target | Random variable representing the speaker's true intent | Discrete random variable (binary $\{0,1\}$ here) |
| $X,\; \hat{W}$ | Input / State | Complete acoustic observation (words plus prosody) and plain-text transcript | Random variables forming the chain $Y \to X \to \hat{W}$ |
| $H(Y)$ | State | Original uncertainty about true intent (Shannon entropy) | Non-negative real scalar, unit `bit` |
| $H(Y \mid \hat{W})$ | State | Residual uncertainty about true intent after reading the transcript | Non-negative real scalar, unit `bit` |
| $I(Y; X),\; I(Y; \hat{W})$ | Output / Target | Uncertainty removed by full speech versus plain text (mutual information) | Non-negative real scalar, unit `bit`; always $I(Y;\hat{W}) \le I(Y;X)$ |

Return to our sarcastic utterance for a minimal binary example (`E01-11`). Here $\mathrm{Bernoulli}(p)$ simply means flipping a biased coin that lands on `1` with probability $p$ and `0` with probability $1-p$, while XOR ($\oplus$) outputs `0` when two bits match and `1` when they differ. Setting literal polarity $W \sim \mathrm{Bernoulli}(0.5)$ and independent sarcasm flag $S \sim \mathrm{Bernoulli}(p_{\mathrm{irony}})$, the rule $Y = W \oplus S$ captures sarcasm directly: whenever $S=1$, literal meaning flips:

| Literal Words $W$ | Sarcastic Flag $S$ | True Intent $Y = W \oplus S$ | Everyday Dialogue Example |
|---|---|---|---|
| `1` (positive words) | `0` (sincere tone) | **`1` (genuine praise)** | "Great job!" (warm and upbeat) |
| `1` (positive words) | `1` (sarcastic drawl) | **`0` (real complaint)** | "Sure, great job..." (heavy sigh) |
| `0` (negative words) | `0` (sincere tone) | **`0` (real complaint)** | "That was awful." (flat frustration) |
| `0` (negative words) | `1` (playful teasing) | **`1` (playful praise)** | "You're so bad!" (laughing playfully) |

> **30-Second Numerical Check (Noiseless `0% WER` & Noisy Channel)**: Set sarcasm rate $p_{\mathrm{irony}} = 0.25$.
>
> - **(1) Ideal noiseless case ($\epsilon_a = 0, \epsilon_w = 0$)**: True intent is split 50/50, so $H(Y) = \mathbf{1.0\ \mathrm{bit}}$. Full speech $X=(W,S)$ determines $Y$ uniquely from the table above, giving $I(Y;X) = \mathbf{1.0\ \mathrm{bit}}$ (`100%` accuracy). Reading `0% WER` text $\hat{W}=W$ still leaves a `0.25` chance of sarcastic inversion, so $H(Y\mid \hat{W}) = -(0.25\log_2 0.25 + 0.75\log_2 0.75) \approx \mathbf{0.811278\ \mathrm{bit}}$ and $I(Y;\hat{W}) = 1 - 0.811278 = \mathbf{0.188722\ \mathrm{bit}}$—zero transcription error still wipes out **`81.13%`** of intent information and caps accuracy at **`75%`**! (Boundary checks: $p_{\mathrm{irony}} = 0$ keeps `1.0 bit`; $p_{\mathrm{irony}} = 0.50$ gives $I(Y;\hat{W}) = \mathbf{0.0\ \mathrm{bit}}$, leaving plain text completely blind.)
> - **(2) Noisy channel 2×2 joint-probability table ($\epsilon_a = 0.10, \epsilon_w = 0.05$)**: Suppose acoustic sarcasm detector $A$ gets $S$ right with probability `0.90` and flips it with probability `0.10`. Filling all four $(S, A)$ outcomes into a 2×2 grid makes Bayes' rule immediate:

| True Sarcasm $S$ \ Acoustic Reading $A$ | Reads Sarcastic $A = 1$ | Reads Sincere $A = 0$ | Row Total (Prior) |
|---|---:|---:|---:|
| **Truly sarcastic $S = 1$** | $0.25 \times 0.90 = \mathbf{0.225}$ | $0.25 \times 0.10 = 0.025$ | $0.25$ |
| **Truly sincere $S = 0$** | $0.75 \times 0.10 = 0.075$ | $0.75 \times 0.90 = 0.675$ | $0.75$ |
| **Column Total (Marginal)** | $P(A=1) = \mathbf{0.300}$ | $P(A=0) = \mathbf{0.700}$ | $1.000$ |

Divide cell by column total to read Bayes posteriors straight off the table: $P(S=1 \mid A=1) = 0.225 / 0.300 = \mathbf{0.75}$ and $P(S=1 \mid A=0) = 0.025 / 0.700 = 1/28 \approx \mathbf{0.0357}$. Averaging both columns' residual uncertainty gives $H(Y \mid X) \approx 0.398983\ \mathrm{bit}$, so full speech keeps $I(Y; X) \approx \mathbf{0.601017\ \mathrm{bit}}$. Meanwhile, combining sarcasm and `5%` WER gives a `0.275` net flip rate for plain text, leaving only $I(Y; \hat{W}) \approx \mathbf{0.151452\ \mathrm{bit}}$ (nearly `4×` lower; full derivation below).

<details data-pdf-mode="open-compact"><summary>Derivation Proof: DPI Chain-Rule Expansion and Noisy-Channel Bayesian Check (ε_a = 0.10, ε_w = 0.05)</summary>

**(1) Chain-rule proof of DPI**: Expand joint mutual information $I(Y; X, \hat{W})$ in both orders: $I(Y; X) + I(Y; \hat{W} \mid X) = I(Y; \hat{W}) + I(Y; X \mid \hat{W})$. Because the Markov chain $Y \to X \to \hat{W}$ makes $Y$ and $\hat{W}$ conditionally independent given $X$, we have $I(Y; \hat{W} \mid X) = 0$. Since conditional mutual information is non-negative ($I(Y; X \mid \hat{W}) \ge 0$), it follows that $I(Y; \hat{W}) \le I(Y; X)$.

**(2) Noisy-channel binary-entropy expansion ($p_{\mathrm{irony}} = 0.25,\ \epsilon_a = 0.10,\ \epsilon_w = 0.05$)**: Define binary coin entropy as $H_2(p) = -p\log_2 p - (1-p)\log_2(1-p)$.

- **Plain-text branch**: With transcription error indicator $E_w \sim \mathrm{Bernoulli}(\epsilon_w)$, the combined flip $Y \oplus \hat{W} = S \oplus E_w$ occurs when exactly one flips, with probability $0.25 \times 0.95 + 0.75 \times 0.05 = \mathbf{0.275}$. Thus $I(Y; \hat{W}) = 1 - H_2(0.275) \approx \mathbf{0.151452\ \mathrm{bit}}$.
- **Full-speech branch**: Since $W$ is independent of $(S, A)$, observing $(W, A)$ leaves only $H(S \mid A)$. Plugging the two column totals and posteriors from the 2×2 table gives $H(S \mid A) = 0.30\,H_2(0.75) + 0.70\,H_2(1/28) \approx \mathbf{0.398983\ \mathrm{bit}}$, so $I(Y; X) = 1 - 0.398983 = \mathbf{0.601017\ \mathrm{bit}}$, strictly upholding $I(Y; \hat{W}) \le I(Y; X)$.

</details>

> **Failure Boundary**: The DPI bound assumes downstream models see only plain text $\hat{W}$. If a semi-cascaded pipeline passes sidecar prosody or emotion embeddings alongside text, the single plain-text channel premise no longer holds.

<a name="sec-1-4-4"></a>

### 1.4.4 The "Voice Tax": Why Models Hear Every Word Yet Reason Worse

If native speech models bypass the text funnel and slash latency, why do high-stakes reasoning workloads still lean on cascades? The obstacle is the **"Voice Tax"**, systematically quantified across 2024–2026: on identical reasoning problems, clean spoken prompts often score far lower on native speech models than equivalent text prompts. Let $A_{\mathrm{text}}$ be the text score and $A_{\mathrm{voice}}$ be the voice-native score (in percent). We measure the absolute drop $\Delta_{\mathrm{tax}} = A_{\mathrm{text}} - A_{\mathrm{voice}}$ (in percentage points `pp`), reasoning retention $A_{\mathrm{voice}} / A_{\mathrm{text}}$, and relative Voice Tax $\eta_{\mathrm{tax}} = \Delta_{\mathrm{tax}} / A_{\mathrm{text}}$.

Four primary studies expose both the size and internal mechanism of the Voice Tax:

- **Empirical cliff (VERA, `arXiv:2509.26542`)**: Covering `2,931` tasks across five tracks—Math, Web, Science, Long-Context, and Factual QA—with matched natural voice prompts (see Chapter 15 for the 8-element reporting rubric), frontier text models hit **`74.8%`** on competition math while native voice models plunge to **`6.1%`**. That is an absolute drop of **`68.7 pp`**, retention of just **`8.16%`**, and relative Voice Tax of **`91.84%`**; mainstream low-latency streaming voice models also stall near a **`10.0%`** plateau (down `64.8 pp`).
- **Stage-wise diagnosis (S2SBench, `arXiv:2505.14438`)**: Compares the perplexity gap $\Delta\mathrm{PPL}$ between plausible and implausible continuations across matched speech and text prompts, pinpointing where intelligence degrades across training stages.
- **Directional alignment is not margin equivalence (`arXiv:2510.12116`; Hsu et al., `arXiv:2603.01502`)**: Cosine similarity and Euclidean distance between speech and text states can rise together with depth; even when middle layers align in direction, late-layer logit margins still diverge. Three steps on a 2D binary Softmax expose the mechanism: (1) with heads $\mathbf{w}_1 = [1,0]^\top,\ \mathbf{w}_2 = [0,0]^\top$, the difference vector has unit norm $\|\mathbf{w}_1 - \mathbf{w}_2\|_2 = 1$, so margin $\Delta z = (\mathbf{w}_1 - \mathbf{w}_2)^\top \mathbf{h} = \|\mathbf{h}\|_2 \cos\theta$ scales with norm while cosine ignores norm; (2) binary Softmax probability is $p = e^{z_1}/(e^{z_1}+e^{z_2}) = 1/(1 + e^{-\Delta z})$; (3) chained 5-step accuracy equals $p^5$. Comparing directionally identical text and speech vectors makes the gap stark:

| Input Vector $\mathbf{h}$ | Cosine | Margin $\Delta z$ | Single-Step $1/(1+e^{-\Delta z})$ | 5-Step Chain $p^5$ |
|---|---:|---:|---:|---:|
| **Text $[10, 0]^\top$** | `1.00` | `10.0` | `99.995%` | $0.99995^5 \approx$ **`99.98%`** |
| **Speech $[1, 0]^\top$** | `1.00` | `1.0` | `73.1%` | $0.731^5 \approx$ **`20.9%`** |
- **Two-layer drop (Big-Bench Audio & `arXiv:2512.23808`)**: Voice Tax strikes twice—first when listening (text → S2T) and again when speaking (S2T → S2S). On Big-Bench Audio, the 2024 GPT-4o baseline falls from `92.0%` text to `66.0%` speech (`-26.0 pp`), and open 7B models lose another `0.6–12.7 pp` simply by switching their answer from text to speech.

![Figure 8: VERA and Big-Bench Audio classic Voice Tax cliffs and same-backbone S2T vs. S2S speech-output loss](../figures_en/fig08_ch01_voice_tax_gap.png)

**Three questions to read Figure 8**: ① **How steep are the two cliffs in panel (a)?** On VERA Competition Math, accuracy drops from the blue `74.8%` bar to the red hatched `6.1%` bar (`-68.7 pp`, with the gold dotted line marking the `~10%` streaming plateau); on Big-Bench Audio, GPT-4o (2024 baseline) falls from `92.0%` to `66.0%` (`-26.0 pp`). ② **What extra loss does panel (b) isolate?** Switching only the output from text (green) to speech (hatched brown) drops `MiMo-Audio 7B` by `-12.7 pp`, `Kimi-Audio 7B` by `-8.4 pp`, `Step-Audio 2-mini-7B` by `-3.4 pp`, and `Gemini 2.5 Flash` by `-3.0 pp`, whereas decoupled Thinker–Talker `Qwen2.5 Omni-7B` (`54.2% → 53.6%`) dips just **`-0.6 pp`**. ③ **What book-wide tension links §1.4.3 and Figure 8?** Plain-text cascades evaporate `81.13%` of intent mutual information in our sarcasm test, yet native speech models pay a `26–69 pp` Voice Tax on deep logic. Resolving this dilemma via dual-brain decoupling, Inner Monologue, audio RL (TARS `arXiv:2601.05543`, Chapters 7 and 13), and dual-speed async thinking (Chapter 10) drives the rest of the book.

> **Failure Boundary**: Voice Tax shows up mainly on multi-step symbolic math and strict-constraint reasoning. In empathetic chat, ambient sound perception, and casual spoken conversation, native speech models clearly outperform cascades in paralinguistic awareness and naturalness.

<a name="sec-1-4-5"></a>

### 1.4.5 Core Evaluation Rulers and the Four-Layer Open-Source License Gate

Before comparing leaderboards or picking open weights, keep two compact rulers handy: **metric protocols** and **four-layer licensing**. Full coverage of all 11 advanced metrics, statistical protocols, and the four audio evaluation red lines lives in the offline [Plain-Language Glossary (glossary.html)](../site_en/glossary.html) and [Chapter 15 §15.2–§15.3](15_evaluation-benchmarks-selection.md#sec-15-2); the full 268-repo matrix and `L01–L29` license ledger live in the [Ecosystem Dashboard (ecosystem.html)](../site_en/ecosystem.html), [Chapter 15 §15.5](15_evaluation-benchmarks-selection.md#sec-15-5), and [`HB-06 §3`](../codes/chapters/ch00/research_en/06_benchmarks_errata_and_licenses.md). The table below distills the four highest-frequency red-line rulers so offline and PDF readers stay self-contained:

| Core Ruler (Direction) | Physical Meaning and Typical Reference Scale | Cross-Paper Red-Line Trap to Guard Against |
|---|---|---|
| **`WER / CER / MER`** ($\downarrow$, `%`) | Word, character, or mixed-language error rate; clean speech `< 2%–4%`, far-field noise `5%–15%` | Mismatched text normalizers shift scores by `2–4 pp` (abbreviation/number mismatches `10–25+ pp`); never apply space-split `WER` to Chinese |
| **`RTF` (`RTF_hop`) & `RTFx`** ($\downarrow$ / $\uparrow$) | Hop-normalized Real-Time Factor $T_{\mathrm{proc}} / T_{\mathrm{hop}}$ (Eq. `1-6`); sustainable `<= 1.0`, production headroom `<= 0.5` | Dividing by analysis window $T_{\mathrm{win}}$ hides queue backlog, or omitting non-causal lookahead $N_{\mathrm{look}} > 0$ (Red Line 3) |
| **`MOS / CMOS` vs. `UTMOS`** ($\uparrow$) | Blind human listening naturalness (`1–5` / `-3 to +3`) versus neural proxy `UTMOS` | Never subtract absolute `MOS` across separate panels (Red Line 1); `UTMOS` saturates above `4.1` and does not replace blind human tests (Red Line 2) |
| **`SIM-o` vs. `SIM-r`** ($\uparrow$, `[-1, 1]`) | Speaker embedding cosine against raw prompt (`SIM-o`) or codec-resynthesized prompt (`SIM-r`); `>= 0.70–0.75` is strong | Shared codec coloration inflates `SIM-r`; cross-model zero-shot voice-cloning leaderboards must standardize on `SIM-o` |

Commercial open-source gating follows the **Four-Layer Weakest-Link Veto Principle**: let $r_{m,l}$ be the license risk level of component $m$ at layer $l$, so overall stack risk is $R_{\mathrm{sys}} = \max_{m,\, l \in \{\mathrm{L1, L2, L3, L4}\}} r_{m,l}$. The four layers are **`L1` code license**, **`L2` weight license** (sibling sizes in one repo often split between Apache-2.0 and non-commercial research), **`L3` training-data inheritance** (weights tainted by non-commercial wild corpora), and **`L4` bundled dependencies and runtime lock-in** (viral GPL/AGPL wrappers or platform-bound runtimes). One green `MIT` or `Apache-2.0` badge on a README never clears an entire stack; audit all four layers before launch against [Chapter 11 §11.2](11_data-engineering-and-multimodal-pretraining.md#sec-11-2) and the [Ecosystem Dashboard](../site_en/ecosystem.html).

---

<a name="sec-1-5"></a>

## 1.5 Chapter Summary, Selection Intuition, and Tiered Exercises (E01-01 to E01-12)

<a name="sec-1-5-1"></a>

### 1.5.1 Core Quantitative Anchors and Workload Selection Starting Points

This chapter distills into four verifiable quantitative anchors. First, six modality domains and L0–L3 duplex tiers draw clean lines across five system classes. Second, the `6,000×` rate ladder, $O(N^2)$ attention scaling, and the `128 KiB/token` KV-cache ledger lock in `12.5 Hz` as the streaming sweet spot. Third, our 3-second sarcastic utterance traces the causal trade-offs across Paradigms A–F. Fourth, hop-normalized `RTF`, the `V2V` waterfall, `81.13%` DPI information loss, and the `68.7 pp` VERA Voice Tax define the fidelity-latency-reasoning trilemma. Before [Chapter 15](15_evaluation-benchmarks-selection.md)'s full selection tree, start with this working map:

| Target Workload | Preferred Paradigm | Core Engineering Rationale | Falsifiable Launch Gate |
|---|---|---|---|
| **High-compliance finance/healthcare Q&A & complex toolchains** | Paradigm A (cascade) or Paradigm E (frozen backbone) | Zero Voice Tax, complete text audit trail, easy upgrades to frontier LLMs | `< 2 pp` drop vs. text; full intermediate transcript logs |
| **Long-recording QA & multi-event acoustic retrieval** | Paradigm B (continuous encoder + adapter) | Keeps music and ambient sound without quantization loss; `12.5 Hz` fits long context | 10-min audio `<= 7,500` steps; no forced transcription step |
| **Low-latency empathetic chat & barge-in companion** | Paradigm D (Temporal-Depth L2 full-duplex) | `160–250 ms` cadence approaches the `200 ms` human pause rhythm | Measured V2V `<= 350 ms`; backchannels do not falsely interrupt |
| **On-device live audiovisual assistant** | Paradigm E (edge Thinker–Talker TDM) | Audio-video-text sync, decoupled reasoning retention, bounded VRAM budget | Hop-normalized `RTF <= 0.8`; zero dropped AV duplex frames |
| **Podcast-grade synthesis & seamless local audio editing** | Paradigm F (continuous patches / discrete diffusion) | Avoids low-bitrate codec artifacts; bidirectional context edits cleanly | Click-free boundaries; consistent speaker timbre and prosody |

Subsequent chapters unfold in zero-jump causal order: acoustic front-ends and codecs (Chapters 2–3), single-stream ASR/TTS and multi-stream omni backbones (Chapters 4–8), [Chapters 9–10 (Full-Duplex and Voice Agent Engineering)](09_full-duplex-dialogue.md), [Chapters 11–13 (Data Engineering, Multimodal SFT, and Audio RL)](11_data-engineering-and-multimodal-pretraining.md), [Chapters 14–16 (Streaming Serving, Evaluation Red Lines, and Safety/Watermarking)](14_streaming-serving-edge.md), four Frontier Extensions (Chapters 17–20), and the [`HB-07` Capstone](../codes/chapters/ch00/research_en/07_capstone_voice_agent_and_omni_sft.md).

<a name="sec-1-5-2"></a>

### 1.5.2 12 Zero-GPU Exercises: 5 Core Must-Do + 7 Tiered Extensions (E01-01 to E01-12)

Work every problem on paper first, then cross-check with the zero-GPU deterministic runner below (append `--exercise E01-08 --trace` to inspect step-by-step arithmetic for any problem):

```bash
.venv/bin/python -m codes.chapters.ch01.chapter01_experiments --lang en
```

The main text lists the **5 core skeleton exercises** to complete on a first pass—covering the rate ladder, the primary KV-cache ledger, the primary RTF window-length trap, the V2V waterfall, and the DPI sarcasm bottleneck. All 7 remaining consolidation and selection exercises live inside the collapsible drawer immediately below, preserving all 12 anchors `E01-01` through `E01-12`.

<a id="e01-02"></a>

#### E01-02 (Core 1): Audio-to-Text Modality Rate Ladder (60 Seconds and 10 Minutes)

**Problem**: Taking natural spoken text at `4 tok/s` as baseline, apply Eq. `(1-1)` to compute unit counts over $D = 60\ \mathrm{s}$ and $D = 600\ \mathrm{s}$ (10 minutes) across six representations: `24 kHz` raw PCM, `100 Hz` Log-Mel, `50 Hz` self-supervised features, flattened `75 Hz × 8` EnCodec, `12.5 Hz × 8` Mimi (distinguishing temporal steps from flattened totals), and text tokens. Then compute the multiples relative to text for `24 kHz` PCM, flattened EnCodec, and Mimi temporal steps.

<details><summary>Hint</summary>

Compute all `60 s` entries first, then multiply by `10` for `600 s`. Multiples relative to text depend only on per-second rates $f_r Q / 4$ (independent of $D$); keep Mimi's temporal steps (`12.5 Hz`) separate from its flattened token count (`100 tok/s`).

</details>
<details><summary>Key Step</summary>

Substitute into $T_{\mathrm{aud}} = \lfloor f_r D \rfloor$ and $N_{\mathrm{flat}} = T_{\mathrm{aud}} \cdot Q$ for `60 s` and `600 s`, then divide each per-second rate by `4`.

</details>
<details><summary>Final Answer</summary>

- **`60 s` unit counts**: `24 kHz` PCM = `1,440,000` samples; `100 Hz` Mel = `6,000` frames; `50 Hz` SSL = `3,000` frames; flattened EnCodec = `36,000` tokens; Mimi = `750` temporal steps (`6,000` flattened tokens); text = `240` tokens.
- **`600 s` unit counts**: Multiply every entry by 10 to obtain `14,400,000`, `60,000`, `30,000`, `360,000`, `7,500` (`60,000` flattened), and `2,400`.
- **Multiples relative to text**: `24 kHz` PCM is **`6,000.0×`**, flattened EnCodec is **`150.0×`**, and Mimi backbone temporal steps shrink to **`3.125×`**.

</details>

<a id="e01-06"></a>

#### E01-06 (Core 2): Long-Context GQA Model KV-Cache Memory Budget

**Problem**: Given a GQA backbone with $L_{\mathrm{lyr}} = 32$ layers, $H_{\mathrm{kv}} = 8$ KV heads, head dimension $d_h = 128$, concurrency $B = 1$, and FP16 precision ($b_{\mathrm{elem}} = 2\ \mathrm{B}$), use binary units (`KiB / MiB / GiB`, base `1,024`) and Eq. `(1-5)` to find: (1) per-token KV footprint; (2) 10-minute VRAM at `4 tok/s`, `12.5 Hz`, `50 Hz`, and `600 tok/s`, plus 1 hour at `12.5 Hz`; (3) maximum continuous audio minutes fitting inside a pure `24 GiB` KV budget at `12.5 Hz` versus `600 tok/s`.

<details><summary>Hint</summary>

Confirm first that one step takes exactly `128 KiB = 1/8 MiB` (`1 MiB` every 8 steps). Remember the K+V factor of `2` and convert strictly in base `1,024` for `GiB`.

</details>
<details><summary>Key Step</summary>

Per-step bytes equal $2 \times 32 \times 1 \times 8 \times 128 \times 2 = 131{,}072\ \mathrm{B} = 128\ \mathrm{KiB}$. A pure `24 GiB` KV budget holds $24 \times 1{,}024^3 / 131{,}072 = 196{,}608$ steps; divide by per-minute steps to get duration in minutes.

</details>
<details><summary>Final Answer</summary>

- **(1) Per-token footprint**: **`128.0 KiB/token`** (`131,072 bytes`).
- **(2) VRAM across durations and rates**: For 10 minutes, `4 tok/s` takes **`300.0 MiB`**, `12.5 Hz` takes **`937.5 MiB`**, `50 Hz` takes **`3.6621 GiB`**, and `600 tok/s` takes **`43.9453 GiB`**; 1 hour at `12.5 Hz` takes **`5.4932 GiB`**.
- **(3) 24 GiB budget endurance**: `12.5 Hz` lasts **`262.14` minutes**, while `600 tok/s` lasts only **`5.46` minutes**.

</details>

<a id="e01-08"></a>

#### E01-08 (Core 3): Hop-Normalized RTF and the Analysis-Window Trap

**Problem**: A streaming acoustic front-end uses analysis window $T_{\mathrm{win}} = 25\ \mathrm{ms}$, frame hop $T_{\mathrm{hop}} = 10\ \mathrm{ms}$, and measured per-step compute $T_{\mathrm{proc}} = 12\ \mathrm{ms}$. Using Eqs. `(1-6)` and `(1-7)`, calculate: (1) true hop-normalized $\mathrm{RTF}_{\mathrm{true}}$ and $\mathrm{RTFx}$; (2) spurious window-normalized $\mathrm{RTF}_{\mathrm{fake}}$ and its underestimation multiple; (3) queue backlog after `60 s` of continuous streaming. Finally, verify the first 6 queueing waits if per-frame compute alternates between `15 ms` and `4 ms` at `10 ms` arrival spacing.

<details><summary>Hint</summary>

The conveyor belt drops a new frame every `10 ms` regardless of window overlap, so the denominator is always $T_{\mathrm{hop}}$. For alternating compute times, iterate $Q_{i+1} = \max(0, Q_i + T_{\mathrm{proc},i} - 10)$.

</details>
<details><summary>Key Step</summary>

Divide `12 ms` by `10 ms` and `25 ms` for true and spurious RTF, evaluate the ratio $25/10$, and compute the 60-second backlog $60 \times (1.20 - 1)$.

</details>
<details><summary>Final Answer</summary>

- **(1) True hop-normalized metric**: $\mathrm{RTF}_{\mathrm{true}} = \mathbf{1.20} > 1.0$, $\mathrm{RTFx} \approx \mathbf{0.8333\times}$; **not real-time**.
- **(2) Window-length trap**: Spurious $\mathrm{RTF}_{\mathrm{fake}} = \mathbf{0.48} < 1.0$, systematically understating true load by **`2.5×`**.
- **(3) 60-second backlog and alternating queue**: 60 seconds of streaming builds **`12.0 s`** of lag; alternating `15 / 4 ms` step times produce wait sequence **`[0.0, 5.0, 0.0, 5.0, 0.0, 5.0] ms`** (mean load `0.95 <= 1`, non-divergent).

</details>

<a id="e01-10"></a>

#### E01-10 (Core 4): Cascaded vs. Native Full-Duplex V2V Latency and Endpoint Sensitivity

**Problem**: Given typical end-to-end stage budgets—cascaded VAD/EOT, ASR, LLM TTFT, TTS first packet, and network at `300 / 200 / 350 / 220 / 80 ms`, versus native full-duplex codec buffering, dual-stream inference, vocoder, and network at `80 / 100 / 60 / 80 ms`—use the `200 ms` human turn gap and Eq. `(1-9)` to compute both V2V totals, speedup ratio, and excess over human pacing. Then recalculate the cascaded total and endpoint share when VAD/EOT increases conservatively to `650 ms`.

<details><summary>Hint</summary>

Sum serial stages directly and subtract `200 ms` for excess over human pacing. Raising VAD/EOT from `300` to `650 ms` adds exactly `+350 ms` to the cascaded total.

</details>
<details><summary>Key Step</summary>

Sum the 5 cascaded stages and 4 native stages, take their ratio, then replace VAD/EOT with `650 ms` and evaluate $650 / 1{,}500$.

</details>
<details><summary>Final Answer</summary>

- **Baseline totals and speedup**: Cascade totals **`1,150.0 ms`** (`950.0 ms` above human cadence), native full-duplex totals **`320.0 ms`** (only `120.0 ms` above), achieving a **`3.5938×`** end-to-end speedup.
- **Endpoint wait sensitivity**: Raising VAD/EOT to `650 ms` pushes the cascade to **`1,500.0 ms`**, with endpointing alone consuming **`43.33%`**.

</details>

<a id="e01-11"></a>

#### E01-11 (Core 5): Data Processing Inequality and Sarcastic Information Loss in Plain Text

**Problem**: In §1.4.3's intent channel, $W \sim \mathrm{Bernoulli}(0.5)$, independent sarcasm flag $S \sim \mathrm{Bernoulli}(p_{\mathrm{irony}})$, and true intent $Y = W \oplus S$ ($H(Y) = 1.0\ \mathrm{bit}$). Full speech $X = (W, A)$ flips $S$ with probability $\epsilon_a$, whereas cascaded transcript $\hat{W}$ drops $A$ and flips $W$ with WER $\epsilon_w$. Using Eq. `(1-10)`, verify: (1) $I(Y;X)$, $I(Y;\hat{W})$, and loss ratio at $p_{\mathrm{irony}} = 0.25$ with noiseless `0% WER`; (2) $I(Y;\hat{W})$ at $p_{\mathrm{irony}} = 0.50$; (3) whether $I(Y;\hat{W}) \le I(Y;X)$ still holds at $\epsilon_a = 0.10,\ \epsilon_w = 0.05$ ($p_{\mathrm{irony}} = 0.25$).

<details><summary>Hint</summary>

In part (3), because the prior $p_{\mathrm{irony}} = 0.25$ is asymmetric, acoustic conditional entropy is not $H_2(0.10)$. First compute marginals $P(A=1)=0.30$ and $P(A=0)=0.70$, then average the two Bayes posterior entropies for $H(S \mid A)$.

</details>
<details><summary>Key Step</summary>

Apply binary entropy $H_2(q) = -q\log_2 q - (1-q)\log_2(1-q)$ and $I(Y;\cdot) = 1 - H(Y \mid \cdot)$: in part (3), the plain-text combined flip rate is `0.275`, and acoustic posteriors are `0.75` and `1/28`.

</details>
<details><summary>Final Answer</summary>

- **(1) Noiseless `0% WER` ($p_{\mathrm{irony}}=0.25$)**: $I(Y;X) = \mathbf{1.0\ \mathrm{bit}}$ and $I(Y;\hat{W}) \approx \mathbf{0.188722\ \mathrm{bit}}$, an irreversible loss of **`0.811278 bit`** (**`81.13%`**).
- **(2) Maximal sarcasm ambiguity ($p_{\mathrm{irony}}=0.50$)**: $I(Y;\hat{W}) = \mathbf{0.0\ \mathrm{bit}}$; perfect transcription yields zero intent signal.
- **(3) Noisy channel check**: $I(Y;\hat{W}) \approx \mathbf{0.151452\ \mathrm{bit}}$ and $I(Y;X) \approx \mathbf{0.601017\ \mathrm{bit}}$; all three regimes strictly obey $I(Y;\hat{W}) \le I(Y;X)$.

</details>

<details><summary>Extended Exercises: 7 Tiered Consolidation and Selection Problems (E01-01, 03, 04, 05, 07, 09, 12)</summary>

<a id="e01-01"></a>

#### E01-01: Strict Boundary Classification Across Five Speech and Omni Systems

**Problem**: Using §1.1's input-output domain contracts and L0–L3 duplex tiers, classify five systems: (1) environmental sound plus text in, offline text QA out; (2) pure spoken waveform in, offline spoken continuation out; (3) continuous bidirectional speech tracked on one fixed frame clock inside a single model outputting text and speech; (4) text, audio, image, and video in with synchronized text and speech out plus an L1 duplex head; (5) bidirectional speech paired with external L0 VAD and a flight-rebooking API callback.

<details><summary>Hint and Key Step</summary>

Check three tests in sequence: whether acoustics extend beyond speech $\mathcal{S}$ to general audio $\mathcal{A}$, whether vision $\mathcal{I}/\mathcal{V}$ or L0–L3 synchronous dual-stream control is present, and whether closed-loop external tools $\mathcal{U}_{\mathrm{tool}}$ mutate state.

</details>
<details><summary>Final Answer</summary>

(1) **ALM**; (2) **SLM**; (3) **SDM (Full-Duplex L2)**; (4) **OLM**; (5) **Voice Agent**.

</details>

<a id="e01-03"></a>

#### E01-03: Multi-Codebook Sequence Expansion and the 128k Context Horizon

**Problem**: Consider EnCodec ($f_r = 75\ \mathrm{Hz}, Q = 8$) and Mimi ($f_r = 12.5\ \mathrm{Hz}, Q = 8$). Using Eqs. `(1-1)` and `(1-2)`, compute EnCodec flattened lengths and delay-pattern steps, plus Mimi flattened lengths and parallel temporal steps, at `60 s`, `600 s`, and `3,600 s` (1 hour). Then find the maximum continuous audio minutes fitting inside a binary `128k` (`131,072`-token) window for flattened EnCodec versus Mimi temporal steps.

<details><summary>Hint and Key Step</summary>

Multiply by $Q$ for flattening, add $Q - 1 = 7$ for delay pattern, and take $f_r D$ for parallel temporal steps. Divide `131,072` by per-minute steps (`36,000` vs. `750`) for horizon minutes.

</details>
<details><summary>Final Answer</summary>

- **EnCodec**: Flattened totals are `36,000`, `360,000`, and `2,160,000` tokens; delay steps are `4,507`, `45,007`, and `270,007`.
- **Mimi**: Flattened totals are `6,000`, `60,000`, and `360,000` tokens; parallel temporal steps are `750`, `7,500`, and `45,000`.
- **128k horizon**: Flattened EnCodec caps at **`3.6409` minutes**, whereas Mimi temporal steps reach **`174.7627` minutes** (about `2.91` hours).

</details>

<a id="e01-04"></a>

#### E01-04: Quadratic Self-Attention Compute Explosion and Squared Rate Reduction

**Problem**: For 10 minutes ($D = 600\ \mathrm{s}$) of audio with $d_{\mathrm{model}} = 4{,}096$, apply Eq. `(1-4)` to compute sequence length $N$, pair count $N^2$, and single-layer core attention compute $4 N^2 d_{\mathrm{model}}$ (in `GFLOPs`) for `100 Hz` Mel, `50 Hz` SSL, `12.5 Hz` Mimi, and `4 tok/s` text, and verify the squared reduction ratios from `100 Hz`.

<details><summary>Hint and Key Step</summary>

First compute $N = 600 f_r$. Remember the single-layer attention prefactor is `4` ($2 N^2 d_{\mathrm{model}}$ for scoring plus $2 N^2 d_{\mathrm{model}}$ for value weighting), and check reduction factors via $(f_{r,1}/f_{r,2})^2$.

</details>
<details><summary>Final Answer</summary>

- **`100 Hz` and `50 Hz`**: `100 Hz` gives $N=60{,}000$, $N^2=3.6\times 10^9$, and **`58,982.4 GFLOPs`**; `50 Hz` gives $N=30{,}000$, $N^2=9.0\times 10^8$, and **`14,745.6 GFLOPs`**.
- **`12.5 Hz` and `4 tok/s`**: `12.5 Hz` gives $N=7{,}500$, $N^2=5.625 \times 10^7$, and **`921.6 GFLOPs`**; text gives $N=2{,}400$, $N^2=5.76 \times 10^6$, and **`94.37 GFLOPs`**.
- **Squared reduction ratios**: Compressing from `100 Hz` Mel to `50 / 12.5 / 4 Hz` cuts attention compute by **`4.0×`**, **`64.0×`**, and **`625.0×`**.

</details>

<a id="e01-05"></a>

#### E01-05: 2025–2026 Discrete Audio Tokenizer Bitrates and 24 kHz PCM Compression Ratios

**Problem**: Using Eq. `(1-3)`, calculate exact decimal bitrates (`bps`) and compression ratios relative to `24 kHz / 16-bit` mono PCM (`384,000 bps`) for three 2025–2026 discrete tokenizers: (1) **MOSS-Audio-Tokenizer 16-codebook tier** ($f_r = 12.5\ \mathrm{Hz}, Q = 16, V_q = 1{,}024$); (2) **WavTokenizer single-codebook tier** ($f_r = 40\ \mathrm{Hz}, Q = 1, V_1 = 4{,}096$); (3) **DualCodec 6-codebook asymmetric tier** ($f_r = 12.5\ \mathrm{Hz}, V_1 = 16{,}384$, layers `2..6` with $V_q = 1{,}024$). Then compare 60-second temporal step counts between WavTokenizer and DualCodec.

<details><summary>Hint and Key Step</summary>

Convert codebook sizes to bit widths: $1{,}024 = 2^{10}$, $4{,}096 = 2^{12}$, and $16{,}384 = 2^{14}$. Per-frame bit depths are `160`, `12`, and `14 + 5×10 = 64 bit`; multiply by $f_r$ and divide into `384,000`.

</details>
<details><summary>Final Answer</summary>

- **MOSS-Audio-Tokenizer (16-cb)**: **`2,000.0 bps`** (`2.0 kbps`), compression ratio **`192.0×`**.
- **WavTokenizer (40 Hz single-cb)**: **`480.0 bps`**, compression ratio **`800.0×`**.
- **DualCodec (12.5 Hz 6-cb)**: **`800.0 bps`**, compression ratio **`480.0×`**.
- **60-second step trade-off**: WavTokenizer needs `2,400` steps versus `750` for DualCodec, cutting quadratic attention by $(40/12.5)^2 = \mathbf{10.24\times}$.

</details>

<a id="e01-07"></a>

#### E01-07: Six-Paradigm 10-Minute Step Budgets and First-Audio Latency Comparison

**Problem**: For 10 minutes ($600\ \mathrm{s}$) of continuous audio, compare backbone step counts and typical cold-start TTFA ranges across Paradigm A (`4 tok/s` text entry) and Paradigms B–F (`12.5 Hz` backbone step clock). Identify the two paradigms that most reliably stay under `250 ms` and explain why.

<details><summary>Hint and Key Step</summary>

Compute backbone steps (`2,400` vs. `7,500`), without confusing fewest steps with fastest first audio. Check §1.3.2 for the two paradigms that eliminate end-of-utterance silence pauses.

</details>
<details><summary>Final Answer</summary>

- **Paradigm A**: Enters the backbone at only `2,400` steps, yet serial waiting puts TTFA at **`700–1,500 ms`**.
- **Paradigms B, C, and F**: All take `7,500` steps; Paradigm B emits text only, Paradigm C spans **`300–800 ms`**, and Paradigm F spans **`150–1,000 ms`**.
- **Two reliable sub-`250 ms` paradigms**: **Paradigm D** (`160–250 ms`, fixed-clock dual tracks eliminate VAD pauses) and **Paradigm E** (`210–250 ms`, small-chunk streaming encoding paired with a lightweight Talker).

</details>

<a id="e01-09"></a>

#### E01-09: Algorithmic Latency and TTFA for Strictly Causal vs. 3-Frame Lookahead

**Problem**: A `12.5 Hz` streaming system has hop $T_{\mathrm{hop}} = 80\ \mathrm{ms}$, per-step compute $T_{\mathrm{proc}} = 35\ \mathrm{ms}$, and network plus jitter buffer $L_{\mathrm{net}} = 60\ \mathrm{ms}$. Using Eq. `(1-8)`, compare algorithmic latency, total TTFA, and pure lookahead overhead between strict causality ($N_{\mathrm{look}} = 0$) and 3-frame lookahead ($N_{\mathrm{look}} = 3$).

<details><summary>Hint and Key Step</summary>

Even strict causality waits for the current 1 frame ($1 \times 80\ \mathrm{ms}$); 3-frame lookahead waits 4 frames in total, with pure overhead equal to $3 T_{\mathrm{hop}}$.

</details>
<details><summary>Final Answer</summary>

- **Strictly causal ($N_{\mathrm{look}} = 0$)**: Algorithmic latency **`80.0 ms`**, total TTFA **`175.0 ms`**.
- **3-frame right lookahead ($N_{\mathrm{look}} = 3$)**: Algorithmic latency **`320.0 ms`**, total TTFA **`415.0 ms`**.
- **Pure lookahead penalty**: Three lookahead frames add **`240.0 ms`** alone—more than the entire strictly causal end-to-end latency.

</details>

<a id="e01-12"></a>

#### E01-12: Quantifying the "Voice Tax" and Paradigm Selection for Three Workloads

**Problem**: On VERA (`arXiv:2509.26542`) competition math, plain-text accuracy reaches `74.8%`, native voice falls to `6.1%`, and the low-latency streaming plateau sits near `10.0%`. Using §1.4.4's metrics, calculate absolute drop, reasoning retention, and relative Voice Tax; then recommend a paradigm and justification for (a) regulated banking Q&A, (b) ultra-low-latency empathetic companionship, and (c) an on-device live audiovisual assistant.

<details><summary>Hint and Key Step</summary>

Keep absolute drop (`pp`), retention $A_{\mathrm{voice}}/A_{\mathrm{text}}$, and relative Voice Tax $1 - A_{\mathrm{voice}}/A_{\mathrm{text}}$ distinct. For workload selection, anchor on each scenario's single non-negotiable constraint.

</details>
<details><summary>Final Answer</summary>

- **Voice Tax metrics**: Absolute drop **`68.7 pp`**, reasoning retention **`8.16%`** (`6.1 / 74.8`), and relative Voice Tax **`91.84%`**; against the `10.0%` plateau, the absolute drop remains **`64.8 pp`**.
- **Three workload recommendations**: (a) **Regulated banking Q&A** selects **Paradigm A (cascade) or frozen-backbone Paradigm E** (zero Voice Tax and full text audit trail); (b) **Ultra-low-latency empathetic chat** selects **Paradigm D (Moshi-class temporal-depth full-duplex)** (`200 ms`-class pacing and natural barge-in); (c) **On-device live audiovisual assistant** selects **Paradigm E (MiniCPM-o 4.5-class edge TDM Thinker–Talker)** (audiovisual sync and reasoning retention within tight VRAM).

</details>

</details>

---

## References and Further Reading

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
