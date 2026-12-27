# Chapter 1 · From Waveforms to Omni-Modal Intelligence: Rate Mismatch, Cascade Bottlenecks & Six Paradigms

🌐 [简体中文](../chapters/01_problem-definition.md) ｜ **English**

> **Reading Pace**: 35 min close reading · 3 min listening · 10 min micro-toys
>
> **Skip-to-Audio-Delta (for LLM Engineers)**: Already comfortable with Transformer attention complexity and KV-cache formulas? Skim §1.2.3 and focus on the **`6,000×` rate gap (§1.2), the causal evolution of Paradigms A–F (§1.3), the hop-normalized RTF window trap (§1.4.1), and the `68.7 pp` voice tax (§1.4.4)**. Fifteen minutes is enough to lock in omni-modal systems intuition.

Start by listening to two recordings of the exact same six English words: **"Oh great, you really nailed it!"** Feed both clips into the strongest speech recognizer on earth, and both produce the exact same transcript—**`0%` word error rate**. Yet put on headphones for a single second and your brain immediately hears two opposite meanings:

> **Auditory Contrasts** (lower your playback volume first; both clips use the same voice and matched group gain):
>
> - **Sincere praise (`1.24 s`, median pitch `245 Hz`, bright and brisk)**: [sarcasm_en_sincere.wav](../assets/audio/v2/scenes/sarcasm_en_sincere.wav)
> - **Deadpan sarcastic sigh (`3.40 s`, median pitch `109 Hz`, leading sigh and `380 ms` pause)**: [sarcasm_en_ironic.wav](../assets/audio/v2/scenes/sarcasm_en_ironic.wav)

That pair exposes the central tension of this entire book. **In everyday conversation with a `25%` irony rate, collapsing speech into an error-free text transcript permanently destroys `81.13%` of speaker intent** ([§1.4.3](#sec-1-4-3) derives the exact number in four lines of arithmetic). Remove the text bottleneck and feed raw sound directly to a language model, however, and tens of thousands of samples per second blow up context windows and GPU memory—and even cause sharp reasoning models to lose intelligence the moment they listen or speak.

This chapter needs only real arithmetic and discrete entropy from [Chapter 0 Gate 1A (§0.1)](00_math-foundations.md#sec-0-1). First, we draw strict boundaries across five system classes and the L0–L3 full-duplex ladder, then lock down rate-mismatch and KV-cache memory ledgers. Next, we trace how our sarcastic utterance drives six architectural paradigms (Paradigms A–F), and dissect hop-normalized `RTF`, `V2V` waterfalls, the Data Processing Inequality, and the "Voice Tax." Every number is reproduced offline by the pure-NumPy kernel [`rate_mismatch.py`](../codes/chapters/ch01/core/rate_mismatch.py).

---

<a name="sec-1-1"></a>

## 1.1 Strict Boundaries Across Five System Classes (ALM, SLM, SDM, OLM & Voice Agent)

Papers and product briefs frequently blur audio models, speech models, dialogue models, omni-modal models, and voice agents together. Return to our opening sarcastic remark. Imagine saying in a noisy cafe: *"Oh great, you really nailed it—now push my morning flight to Shanghai back by two hours."* At `16 kHz`, three seconds of sound equals **`48,000` continuous samples** carrying four distinct layers of information simultaneously:

| Information Layer | Carrier Inside the 3-Second Sarcastic Utterance | Approx. Rate | Kept by Plain-Text ASR? |
|---|---|---|---|
| **1. Literal wording** | *"Oh great... push my morning flight to Shanghai back two hours"* | `~40 bps` | Preserved (`~12–20` words) |
| **2. Tone & prosody** | Drawn-out cadence and low `109 Hz` deadpan pitch drop | `~50–100 bps` | **Lost** (reads like praise, means complaint) |
| **3. Speaker paralinguistics** | Leading sigh, timbre, urgency, and `380 ms` pause rhythm | `~100–300 bps` | **Lost** (hides who spoke and how stressed they are) |
| **4. Acoustic scene cues** | Cafe chatter, clinking cups, or a boarding call overhead | Hundreds–thousands `bps` | **Completely lost** (filtered out by ASR) |

Different products need different subsets of those four layers—and different interaction loops, from offline analysis to live barge-in and API booking. That is why the field divides systems into five crisp categories.

<a name="sec-1-1-1"></a>

### 1.1.1 Modality-Domain Contracts & Five System Classes

One cafe sentence separates all five roles cleanly. A model that **hears your words plus clinking cups and replies in text** is an **ALM**. One that **specializes in human speech and speaks directly without a text handoff** is an **SLM**. One that **lets you interrupt mid-sentence while it talks** is an **SDM**. One that **also watches a live camera feed while listening and speaking** is an **OLM**. And the complete engineering system that **catches your rebooking request and actually calls an airline API** is a **Voice Agent**.

Let us formalize the input–output contracts with compact set notation: text sequences $\mathcal{T}$, human speech waveforms $\mathcal{S}$, general acoustic waveforms $\mathcal{A} = \mathcal{S} \cup \mathcal{M} \cup \mathcal{E}$ (speech plus music $\mathcal{M}$ and environmental sound $\mathcal{E}$), still images $\mathcal{I}$, video streams $\mathcal{V}$, and external tool actions $\mathcal{U}_{\mathrm{tool}}$ (where `×` denotes paired simultaneous inputs and `∪` denotes alternating or mixed modalities):

- **Audio Language Model (`ALM / LALM`)**: Covers the broad acoustic domain $\mathcal{A}$ for understanding ($\mathcal{A} \times \mathcal{T} \to \mathcal{T}$, e.g., Qwen2-Audio, Audio Flamingo 3; → see [Chapter 7](07_audio-understanding-reasoning.md)) or generation ($\mathcal{A} \cup \mathcal{T} \to \mathcal{A} \cup \mathcal{T}$, e.g., AudioLM, MusicGen; → see [Chapter 8](08_music-sfx-av-generation.md)). Coverage extends well beyond speech, and understanding models typically operate offline turn by turn.
- **Speech Language Model (`SLM / SpeechLM`)**: Targets human spoken language $\mathcal{S}$, bypassing explicit transcribe-then-synthesize text bottlenecks. Following Arora et al. (`arXiv:2504.08528`) and Cui et al. (`arXiv:2410.03751`), SLMs include pure-speech models $\mathcal{S} \to \mathcal{S}$ (GSLM, TWIST) and joint speech–text models $\mathcal{S} \cup \mathcal{T} \to \mathcal{S} \cup \mathcal{T}$ (Spirit-LM, GLM-4-Voice; → see [Chapter 6](06_multistream-omni-architectures.md)).
- **Spoken Dialogue Model (`SDM`)**: Built for live multi-turn conversation, explicitly handling pauses, backchannels, and barge-in. **Half-duplex SDMs** alternate listening and speaking (LLaMA-Omni); **full-duplex SDMs** process user stream $\mathbf{x}^{(\mathrm{usr})}(t)$ and system stream $\mathbf{y}^{(\mathrm{sys})}(t)$ concurrently on a shared clock (Moshi, PersonaPlex; → see [Chapter 9](09_full-duplex-dialogue.md)).
- **Omni-Modal Language Model (`OLM / Omni-MLLM`)**: A single unified architecture natively ingesting at least three modalities (e.g., $\mathcal{T} \cup \mathcal{A} \cup \mathcal{I} \cup \mathcal{V}$) and natively emitting at least two (typically streaming text and speech). Open-weight examples include Qwen3/3.5-Omni and MiniCPM-o 4.5 (→ see [Chapter 6](06_multistream-omni-architectures.md)), while closed-API black-box contracts include GPT-4o and Gemini Live (I/O contracts and serving baselines live in [`HB-04 §1`](../codes/chapters/ch00/research_en/04_serving_edge_and_voice_agents.md#sec-1)).
- **Voice Agent**: A production system loop (Negi et al., `arXiv:2609.30798`). Whether powered by a cascaded orchestrator (LiveKit, Pipecat) or native realtime APIs, it wires live transport, echo cancellation, barge-in state machines, external tools $\mathcal{U}_{\mathrm{tool}}$, and history rollback together (→ see [Chapter 10](10_voice-agent-engineering.md)).

| Class | Input Domain | Output Domain | Interaction Mode | External Tools $\mathcal{U}_{\mathrm{tool}}$ | Representative Systems |
|---|---|---|---|---|---|
| **ALM / LALM** | $\mathcal{A}$ + $\mathcal{T}$ | $\mathcal{T}$ or $\mathcal{A} \cup \mathcal{T}$ | Offline / turn-based | Optional | SALMONN, Qwen2-Audio, Audio Flamingo 3 |
| **SLM / SpeechLM** | $\mathcal{S}$ + $\mathcal{T}$ | $\mathcal{S}$ + $\mathcal{T}$ | Offline / streaming | Optional | GSLM, AudioLM, Spirit-LM, GLM-4-Voice |
| **SDM (Half-Duplex)** | $\mathcal{S}$ + $\mathcal{T}$ | $\mathcal{S}$ + $\mathcal{T}$ | Streaming alternating turns | Optional | LLaMA-Omni, LLaMA-Omni 2 |
| **SDM (Full-Duplex)** | Continuous $\mathcal{S}^{(\mathrm{usr})}(t)$ | Continuous $\mathcal{S}^{(\mathrm{sys})}(t)$ + $\mathcal{T}$ | Synchronous duplex L0–L3 | Optional | dGSLM, Moshi, Freeze-Omni, PersonaPlex |
| **OLM / Omni** | $\mathcal{T} \cup \mathcal{A} \cup \mathcal{I} \cup \mathcal{V}$ | $\mathcal{T} \cup \mathcal{S}$ (or images) | Turn-based / full-duplex | Native or API | GPT-4o, Gemini Live, Qwen3/3.5-Omni, MiniCPM-o 4.5 |
| **Voice Agent** | Live speech (optional vision) | Speech + tool calls | Live state & task loop | **Task-configured** | LiveKit/Pipecat, OpenAI / Gemini Live API |

<a name="sec-1-1-2"></a>

### 1.1.2 The L0–L3 Full-Duplex Hierarchy & Containment Boundaries

Lu et al. (`arXiv:2606.19453`) classify full-duplex spoken dialogue into **four tiers (L0–L3)** according to where the *"keep talking vs. yield the floor"* decision state machine lives:

- **L0 (External module control)**: External voice activity detection (`VAD`) and orchestration scripts cut off or start playback outside the model (e.g., LiveKit/Pipecat cascades). Modules swap easily, yet acoustic energy thresholds routinely mistake polite backchannels (*"uh-huh"*) for interruptions.
- **L1 (Hidden-state sidecar prediction)**: After each incoming audio chunk, the backbone updates its internal hidden state and a lightweight classifier head predicts whether to keep speaking or yield (Freeze-Omni, MinMo).
- **L2 (Token-level synchronous dual stream)**: One model tracks both user and assistant streams on a fixed frame clock—either along parallel tracks (Moshi) or via **time-division multiplexing (`TDM`)**, interleaving short user and system slices along one timeline (MiniCPM-o 4.5)—learning backchannel hold and barge-in yield natively:

```text
TDM interleaved timeline:  [User 1 | System 1 | User 2 | System 2 | User 3 | System 3]
```

- **L3 (Shared continuous latent state)**: Incoming and outgoing waveforms causally update one continuous latent state without discrete chunk borders. As of 2026-12-25, L3 remains an open research frontier with no shipped production system. Evaluating interactive agents also requires multi-stage tracking after an action fires—for example, [DuplexWorld-Omni](https://arxiv.org/html/2612.14354v1) advances tasks in stages mixed with distractor prompts.

![Figure 93: Concept boundaries across five model classes and the L0-L3 full-duplex hierarchy](../figures_en/fig93_concept_five_model_boundaries.png)

Figure 93 lays out both maps side by side. On the left, side-by-side progressive cards separate the five model classes: text-only models without tools are ALMs, direct speech-output models are SLMs, and mute-while-playing systems are at most half-duplex SDMs. Native multimodal models form OLMs/Omni, while Voice Agents wrap transport, echo cancellation, and tool loops. On the right, turn-taking control descends from external scripts (L0) into synchronous token streams (L2) and continuous latent states (L3).

---

<a name="sec-1-2"></a>

## 1.2 Modality Rate Mismatch, Context Explosion & the KV-Cache Memory Ledger

Why can't we feed raw microphone samples straight into an LLM? Because raw waveforms and spoken text differ in temporal density by nearly four orders of magnitude. Once quadratic self-attention and KV caching amplify that gap, long recordings immediately break both context limits and single-GPU VRAM.

<a name="sec-1-2-1"></a>

### 1.2.1 Rate Mismatch & Multi-Stream Layouts: 3-Second, 60-Second & 10-Minute Ledgers

Accounting for discrete audio starts with two numbers: how many frames arrive per second, and how many codebook layers hang off each frame. Multi-stage codebooks ($Q > 1$) work like layered sketches: Stage 1 captures words and coarse contour, while Stages 2–8 refine timbre and acoustic texture. Flattening all $Q$ streams end-to-end into one sequence multiplies length directly by $Q$:

$$
\begin{aligned}
T_{\mathrm{aud}} &= \lfloor f_r D \rfloor, \\
N_{\mathrm{flat}} &= T_{\mathrm{aud}} \cdot Q = \lfloor f_r D \rfloor \cdot Q
\end{aligned}
\tag{1-1}
$$

Here $D$ is mono audio duration (`s`), $f_r$ is the representation frame rate (`Hz`, distinct from raw sample rate $f_s$), $Q$ is the number of parallel codebook streams, $T_{\mathrm{aud}}$ is the temporal step count, and $N_{\mathrm{flat}}$ is the total flattened token count. This formula assumes fixed-rate framing; silence skipping or variable-rate codecs vary with speaking speed.

> **Quick Ledger Check**: For our **3-second** sarcastic clip, `16 kHz` raw audio takes `48,000` samples, `100 Hz` log-Mel drops to `300` frames, `12.5 Hz` codec steps drop to `37`, and `4 tok/s` text takes just `12` tokens. Stretch to a **10-minute (`600 s`)** call: text takes `2,400` tokens, `24 kHz` raw audio explodes to `14.4 million` samples (**`6,000×`**), flattened `75 Hz × 8` EnCodec hits `360,000` tokens (**`150×`**), while `12.5 Hz` temporal steps take just `7,500` (**`3.125×`**).

To avoid paying the $Q\times$ flattening tax, multi-stream backbones adopt either a **diagonal Delay Pattern** (staggering adjacent codebooks by one step like a musical round, costing only $Q - 1$ warmup steps; see [Chapter 6 §6.1](06_multistream-omni-architectures.md#sec-6-1)) or **step-parallel decoding** (solving all $Q$ layers inside each time step with a lightweight depth sub-network):

$$
\begin{aligned}
N_{\mathrm{delay}} &= T_{\mathrm{aud}} + Q - 1, \\
N_{\mathrm{par}} &= T_{\mathrm{aud}}
\end{aligned}
\tag{1-2}
$$

Here $T_{\mathrm{aud}}$ is the temporal step count, $Q$ is codebook depth, $N_{\mathrm{delay}}$ is the Delay Pattern backbone length, and $N_{\mathrm{par}}$ is the step-parallel backbone length (all three coincide when $Q = 1$; note that step-parallel decoding still pays depth-head compute per step). On a tiny example ($T_{\mathrm{aud}} = 4, Q = 3$), flattening takes `12` steps while a diagonal delay needs just `4 + 3 - 1 = 6`:

```text
Backbone step:  Step 1  Step 2  Step 3  Step 4  Step 5  Step 6
Codebook q=1:   c1,1    c1,2    c1,3    c1,4     -       -
Codebook q=2:    -      c2,1    c2,2    c2,3    c2,4     -
Codebook q=3:    -       -      c3,1    c3,2    c3,3    c3,4
```

Measure endurance against a `128k` context window ($128 \times 1{,}024 = 131{,}072$ steps). Flattened `75 Hz × 8` EnCodec (`600 tok/s`) runs dry in **`3.6 minutes`**; switching to a Delay Pattern extends it to **`29.1 minutes`**; switching to step-parallel `12.5 Hz × 8` Mimi multiplies endurance `48×` to **`174.8 minutes`** (nearly three hours):

| Audio Representation | Frame Rate $f_r$ (`Hz`) | Streams $Q$ | 60 s (Steps / Flattened) | 10 min (Steps / Flattened) | Flattened vs. Text |
|---|---:|---:|---:|---:|---:|
| **24 kHz Raw PCM** | 24,000 | 1 | 1,440,000 / 1,440,000 | 14,400,000 / 14,400,000 | `6,000×` |
| **100 Hz Log-Mel** | 100 | 1 | 6,000 / 6,000 | 60,000 / 60,000 | `25×` |
| **50 Hz SSL Features** | 50 | 1 | 3,000 / 3,000 | 30,000 / 30,000 | `12.5×` |
| **75 Hz × 8 EnCodec** | 75 | 8 | 4,500 / 36,000 | 45,000 / 360,000 | `150×` |
| **12.5 Hz × 8 Mimi** | 12.5 | 8 | 750 / 6,000 | 7,500 / 60,000 | `25×` (`3.125×` steps) |
| **12.5 Hz × 1 Single Codebook** | 12.5 | 1 | 750 / 750 | 7,500 / 7,500 | `3.125×` |
| **Spoken Text Baseline** | 4 | 1 | 240 / 240 | 2,400 / 2,400 | `1.0×` |

![Figure 6: Nine-tier audio-to-text rate ladder and the frame-rate vs. single-frame latency hyperbola](../figures_en/fig06_ch01_rate_mismatch_ladder.png)

Figure 6 puts both constraints on one canvas. The log axis on the left exposes the `6,000×` cliff, while the hyperbola on the right explains why we cannot push frame rate toward zero: waiting for one frame takes $T_{\mathrm{frame}} = 1 / f_r$, so dropping to `5 Hz` burns `200 ms` on framing alone—right on the human conversational pause line. That makes **`12.5 Hz`** (`80 ms` frame buffer, `3.125×` text step count) the streaming sweet spot.

<a name="sec-1-2-2"></a>

### 1.2.2 Discrete Audio Bitrate & PCM Compression Ratio

To compare speech tokenizers fairly, convert every scheme into decimal **bitrate $R$** ($1\ \mathrm{kbps} = 1{,}000\ \mathrm{bps}$) and compression ratio against raw PCM. Addressing $V_q$ entries takes $\log_2 V_q$ bits per token (e.g., $2{,}048 = 2^{11}$ uses `11 bits`):

$$
\begin{aligned}
R &= f_r \sum_{q=1}^{Q} \log_2 V_q \quad [\mathrm{bps}], \\
\rho_{\mathrm{comp}} &= \frac{f_s \cdot B_{\mathrm{bit}}}{R}
\end{aligned}
\tag{1-3}
$$

Here $f_r$ is frame rate, $Q$ is codebook depth, $V_q$ is stage-$q$ vocabulary size, $f_s$ and $B_{\mathrm{bit}}$ are raw PCM sample rate and bit depth, $R$ is fixed-length payload bitrate (excluding headers or entropy coding), and $\rho_{\mathrm{comp}}$ is the compression ratio over raw PCM.

> **Quick Six-Tokenizer Comparison**:
>
> - **GLM-4-Voice** (`arXiv:2412.02612`): $12.5\ \mathrm{Hz} \times 1 \times 14\ \mathrm{bit} = \mathbf{175\ \mathrm{bps}}$, a **`1,463×`** reduction from `16 kHz / 16-bit` PCM (`256 kbps`).
> - **Single-Codec**: $23.44\ \mathrm{Hz} \times 1 \times 13\ \mathrm{bit} \approx \mathbf{305\ \mathrm{bps}}$.
> - **Step-Audio dual-stream** (`arXiv:2502.11946`): interleaved `16.7 Hz × 10 bit` and `25 Hz × 12 bit` totaling **`467 bps`**.
> - **NeuCodec**: single-stream `50 Hz` with $V_1 = 65{,}536$ (`16 bit`, 8D FSQ grid; see [Chapter 3](03_neural-codecs-tokenizers.md)) → **`800 bps`** (`320×` compression).
> - **Mimi** (`arXiv:2410.00037`): $12.5\ \mathrm{Hz} \times 8 \times 11\ \mathrm{bit} = \mathbf{1.1\ \mathrm{kbps}}$, **`349×`** below `24 kHz / 16-bit` PCM (`384 kbps`).
> - **EnCodec 24 kHz**: $75\ \mathrm{Hz} \times 8 \times 10\ \mathrm{bit} = \mathbf{6.0\ \mathrm{kbps}}$ (`64×` compression).

<a name="sec-1-2-3"></a>

### 1.2.3 Quadratic Attention Compute & the KV-Cache Memory Ledger

Lowering frame rate rewrites two hard hardware budgets at once: **compute (`FLOPs`)** and **memory (`KV cache`)**.

Full dense self-attention over $N$ steps spends $2 N^2 d_{\mathrm{model}}$ operations on query–key dot products and another $2 N^2 d_{\mathrm{model}}$ on weighted value sums (counting one multiply-add as `2 FLOPs`), totaling $4 N^2 d_{\mathrm{model}}$ per layer. Compressing frame rate from $f_{r,1}$ to $f_{r,2}$ cuts attention compute quadratically:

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

Here $N = f_r D$ is attention sequence length, $d_{\mathrm{model}}$ is hidden width (typically `4,096` for 7B–8B models), and $C_{\mathrm{attn}}$ is per-layer dense attention FLOPs (sliding windows or linear attention reduce scaling to linear). For 10 minutes of audio ($d_{\mathrm{model}} = 4{,}096$), `100 Hz` Mel (`60,000` frames) burns `58,982 GFLOPs` per layer. Dropping to `50 Hz` cuts that **`4×`**; dropping to `12.5 Hz` (`7,500` steps) cuts it **`64×`** to `922 GFLOPs`—safely below the FFN crossover $N \sim 6 d_{\mathrm{model}} \approx 24{,}576$ steps where quadratic attention begins dominating total FLOPs.

Next comes **streaming KV-cache memory**. Picture a 32-layer backbone as a 32-floor filing archive: to avoid recomputing past tokens at every step, each layer caches a fixed-size **Key** index card and **Value** payload for every past step. Under GQA (four query heads sharing one KV head; [Chapter 0 §0.2.4](00_math-foundations.md#sec-0-2-4)), total cache bytes multiply seven integers:

$$
M_{\mathrm{KV}} = 2 L_{\mathrm{lyr}} B H_{\mathrm{kv}} N d_h b_{\mathrm{elem}} \quad [\mathrm{bytes}]
\tag{1-5}
$$

Here `2` counts K and V, $L_{\mathrm{lyr}}$ is decoder layer count, $B$ is concurrent call batch size, $H_{\mathrm{kv}}$ is KV heads per layer, $N$ is cached sequence steps, $d_h$ is head dimension, $b_{\mathrm{elem}}$ is bytes per element (`2 B` for FP16/BF16, `1 B` for INT8), and $M_{\mathrm{KV}}$ converts in binary powers of `1,024` (`KiB / MiB / GiB`).

> **Quick Ledger Check (Memorize `128 KiB/token`)**: For a 7B–8B FP16 backbone ($L_{\mathrm{lyr}} = 32, B = 1, H_{\mathrm{kv}} = 8, d_h = 128, b_{\mathrm{elem}} = 2\ \mathrm{B}$):
>
> - **Unit cost**: $2 \times 32 \times 8 \times 128 \times 2 = 131{,}072\ \mathrm{B} = \mathbf{128\ \mathrm{KiB/token}}$ (exactly **`1 MiB` per 8 steps**).
> - **10-minute call**: `4 tok/s` text (`2,400` steps) uses `300 MiB`; `12.5 Hz` steps (`7,500`) use **`937.5 MiB`**; `50 Hz` SSL (`30,000`) uses **`3.66 GiB`**; flattened `600 tok/s` EnCodec (`360,000`) balloons to **`43.95 GiB`**, blowing out a `24 GiB` GPU on cache alone.
> - **1-hour call & concurrency**: One `12.5 Hz` stream (`45,000` steps) takes **`5.49 GiB`**, so $B = 16$ concurrent calls hit **`87.89 GiB`**, overflowing an `80 GiB` server GPU before even counting weights or activations (requiring KV quantization or sliding windows).

![Figure 7: Context token explosion curves and quadratic attention multipliers across audio representations](../figures_en/fig07_ch01_context_token_explosion.png)

Figure 7 nails the iron law of long-audio scaling: multiply frame rate by `10×`, and context endurance shrinks `10×` while quadratic attention explodes `100×` (flattened `600 Hz` EnCodec costs **`22,500×`** the attention FLOPs of text). Low frame rates and non-flattened multi-stream layouts are mandatory before long speech becomes practical.

---

<a name="sec-1-3"></a>

## 1.3 Six Architectural Paradigms (A–F) & Their Causal Evolution

Modern speech and omni-modal architectures are not six unrelated museum pieces. Follow our opening sarcastic flight-rebooking sentence across each generation, and they form a tight causal chain: every new paradigm fixes the previous one's sharpest bottleneck and introduces one new trade-off. For the full 2021–2026 timeline and 268-repo catalog, see the [Ecosystem Dashboard](../site_en/ecosystem.html#tab-sota) and [`HB-06 §2.3`](../codes/chapters/ch00/research_en/06_benchmarks_errata_and_licenses.md#sec-2-3); closed-API black-box contracts and load baselines live in [`HB-04 §1`](../codes/chapters/ch00/research_en/04_serving_edge_and_voice_agents.md#sec-1).

<a name="sec-1-3-1"></a>

### 1.3.1 One Sarcastic Sentence Drives Six Generations of Architecture

- **Paradigm A (Cascaded Pipeline)**: Chains $\mathbf{x}_{\mathrm{aud}} \xrightarrow{\mathrm{ASR}} \hat{\mathbf{w}}_{\mathrm{in}} \xrightarrow{\mathrm{LLM}} \hat{\mathbf{w}}_{\mathrm{out}} \xrightarrow{\mathrm{TTS}} \mathbf{y}_{\mathrm{aud}}$ to handle rebooking with zero loss in text intelligence and clean audit logs. The price is two plain-text bottlenecks that wipe out the sigh and sarcasm, plus `700–1,500 ms` of serial dead air (Ch. 4, 5, 10).
- **Paradigm B (Continuous Encoder + Adapter → Text LLM)**: Fixes Paradigm A's lost prosody by removing transcription and projecting continuous acoustic encoder features (Whisper or `12.5 Hz` AuT) straight into an LLM (Qwen2-Audio, SALMONN, Audio Flamingo 3). It hears cafe noise and sarcasm with zero quantization loss—but can only write text, never speak back (Ch. 2, 7).
- **Paradigm C (Single-Stream / Interleaved Discrete AR)**: Fixes Paradigm B's muteness by merging discrete audio tokens into the LLM vocabulary and interleaving text with speech in one causal backbone (e.g., GLM-4-Voice `1:2` interleaving with a `12.5 Hz` single codebook; Step-Audio `2:3` dual-stream). Native speech arrives in `300–800 ms` with minimal architecture changes—but ultra-low-bitrate single codebooks lose vocal richness, and full fine-tuning demands heavy text replay to prevent reasoning decay (Ch. 3, 6).
- **Paradigm D (Multi-Stream / Temporal–Depth Hierarchical AR)**: Fixes both thin single-codebook timbre and flattened sequence bloat via Delay Patterns (MusicGen) or temporal–depth hierarchy (Moshi packs 16 user/system audio streams plus an inner-monologue text draft every `80 ms`, then decodes `Mimi 8-RVQ` with a lightweight depth head). Backbone length stays locked at `12.5 Hz`, unlocking native L2 full-duplex and `160–250 ms` first audio—at the cost of burning KV cache during silence and struggling to pause for deep reasoning on a rigid frame clock (Ch. 6, 9).
- **Paradigm E (Thinker–Talker Dual-Brain Decoupling)**: Fixes Paradigm D's clock-locked reasoning drop by splitting **"brain thinks words, mouth hears tone"** (Qwen2.5/3/3.5-Omni, Freeze-Omni, LLaMA-Omni 2, on-device MiniCPM-o 4.5). The Thinker (often an MoE backbone) handles deep reasoning with near-zero voice tax, while the Talker combines Thinker semantics with a direct acoustic bypass and streams waveform output via causal `Code2Wav` in `210–250 ms` with L1 or L2-TDM duplexing. The trade-off is dual-cache coordination and exact `played_ms` history rollback on barge-in (Ch. 6, 9, 14).
- **Paradigm F (Tokenizer-Free Continuous Latent / Diffusion Streams)**: Fixes discrete quantization loss and rigid left-to-right editing by generating continuous `VAE` latents or Mel frames via flow matching (MELLE, F5-TTS, VibeVoice, VoxCPM2) or parallel discrete masked diffusion (MaskGCT, DIFFA-2). The trade-off is predicting utterance duration for non-autoregressive synthesis and paying multi-step denoising latency per streaming block (Ch. 5, 17).

<a name="sec-1-3-2"></a>

### 1.3.2 Topology Map & Side-by-Side Contract Comparison

![Figure 94: Signal topologies and rate contracts across all six architectural paradigms (A–F)](../figures_en/fig94_concept_six_paradigms_io.png)

Figure 94 traces the full progression visually. The top row tears down Paradigm A's red text bottlenecks step by step—first via Paradigm B's continuous hearing, then Paradigm C's interleaved speaking. The bottom row contrasts the three frontier families: Paradigm D's temporal–depth hierarchy, Paradigm E's Thinker–Talker split with its acoustic bypass, and Paradigm F's continuous latent denoising. Each leap toward native duplexing and lossless fidelity raises scheduling and anti-forgetting complexity.

| Dimension | A: Cascade | B: Encoder + Adapter | C: Single-Stream AR | D: Multi-Stream / Hier. | E: Thinker–Talker | F: Continuous / Diffusion |
|---|---|---|---|---|---|---|
| **Typical I/O** | $\mathcal{S} \to \mathcal{S}$ | $\mathcal{A}, \mathcal{T} \to \mathcal{T}$ | $\mathcal{S}, \mathcal{T} \to \mathcal{S}, \mathcal{T}$ | $\mathcal{S}^{(\mathrm{usr})} \leftrightarrow \mathcal{S}^{(\mathrm{sys})}, \mathcal{T}$ | $\mathcal{T}, \mathcal{A}, \mathcal{I}, \mathcal{V} \to \mathcal{T}, \mathcal{S}$ | $\mathcal{A}, \mathcal{T} \to \mathcal{A}, \mathcal{T}$ |
| **10-min Steps** | `~2,400` | `~7,500` | `~7,500` | `~7,500` | `~7,500` | Chunk & step dependent |
| **Prosody Fidelity** | Lost at ASR | Input-side only | Capped by single code | High (multi-code dual) | High (continuous + multi-code) | Very high (no quantization) |
| **Text Intelligence** | **Near-zero loss** | Robust | Needs heavy text replay | Constrained by rigid clock | **Near-zero loss (decoupled)** | Depends on backbone freeze |
| **Cold-Start TTFA** | `700–1,500 ms` | N/A | `300–800 ms` | **`160–250 ms`** | **`210–250 ms`** | `150 ms` (chunked) – `>1 s` |
| **Native Full-Duplex** | L0 external only | No | Needs TDM interleaving | **Native L2** | **L1 or L2-TDM** | Active frontier |
| **Home Chapters** | Ch. 4, 5, 10 | Ch. 2, 7 | Ch. 3, 6 | Ch. 6, 9 | Ch. 6, 9, 14 | Ch. 5, 17 |

<a name="sec-1-3-3"></a>

### 1.3.3 Case-01: Cross-Cutting Walkthrough of Six Paradigms on Matched Real Audio

Comparing block diagrams on paper is never as clear as sending the same real recordings down all six pipelines. Lower your volume first and audition three matched audio sets. First, compare the same-sentence sarcasm pair [sarcasm_en_ironic.wav](../assets/audio/v2/scenes/sarcasm_en_ironic.wav) (`3.40 s`, median $f_0 = 109\ \mathrm{Hz}$, leading sigh plus `380 ms` pause) against [sarcasm_en_sincere.wav](../assets/audio/v2/scenes/sarcasm_en_sincere.wav) (`1.24 s`, median $f_0 = 245\ \mathrm{Hz}$). Second, compare the same-sentence emotion pair [emo_same_text_neutral.wav](../assets/audio/v2/scenes/emo_same_text_neutral.wav) (`3.24 s`, calm neutral) against [emo_same_text_angry.wav](../assets/audio/v2/scenes/emo_same_text_angry.wav) (`2.09 s`, clipped urgent stress). Third, trace progressive cafe noise on [hero_en_cafe_clean_3200ms.wav](../assets/audio/v2/hero/hero_en_cafe_clean_3200ms.wav) (`3.20 s` clean), [hero_cafe_mix_snr10db.wav](../assets/audio/v2/hero/hero_cafe_mix_snr10db.wav) (`+10 dB` light chatter), and [hero_cafe_mix_snr5db.wav](../assets/audio/v2/hero/hero_cafe_mix_snr5db.wav) (`+5 dB` heavy noise):

| Paradigm | Signal Entering Backbone | Handling Sarcasm (*"Oh great, you really nailed it!"*) & Anger | Handling `+5 dB` Noisy Cafe Self-Correction | Output Behavior & Core Trade-Off |
|---|---|---|---|---|
| **A (Cascade)** | Plain transcript (`~12 tok`) | Text slit erases the `109 Hz` pitch drop, sigh, and `380 ms` pause, replying to literal praise (**misread intent**) | Heavy babble inflates ASR errors and silence wait, often cutting off mid-sentence *"wait, actually..."* | Zero text-reasoning tax, but all prosody vanishes and TTFA hits `700–1,500 ms` |
| **B (Continuous Encoder + Adapter)** | `12.5 Hz` continuous features (`~40` steps) | Zero quantization loss preserves $f_0$ fall, breathy sigh, and angry emphasis to classify sarcasm accurately | Hears primary speech alongside clinking cups and cafe chatter without relying on brittle text | Text-only output; cannot speak back to soothe the user directly |
| **C (Single-Stream Discrete AR)** | `12.5 Hz` single discrete stream | Keeps broad intonation and speaks back empathetically, though ultra-low single codebooks coarsen subtle sighs | Coarse discrete tokens are vulnerable to `+5 dB` chatter unless trained with noisy data | Native speech in `300–800 ms`; needs text replay to stop reasoning decay |
| **D (Multi-Stream / Temporal–Depth)** | Dual `12.5 Hz × 8` codebooks | Eight codebooks preserve $f_0$ contour and pause rhythm, responding seamlessly in `~200 ms` | Adapts natively to mid-sentence *"actually send it to the third-floor cafe"* without silence timeouts | Best full-duplex feel, but rigid frame-clock speech limits deep multi-step logic |
| **E (Thinker–Talker)** | Continuous front-end + causal multi-codebook output | Thinker reads lossless $f_0$ and anger for zero-tax tool calls; Talker hears raw tone to reply naturally | Balances noise robustness and mid-sentence pivots while keeping complex booking checks intact | Most balanced overall; pays dual-KV coordination and barge-in rollback complexity |
| **F (Continuous Latent / Diffusion)** | Continuous VAE latents / Mel flow matching | Skips discrete quantization to preserve the finest breathiness, tremor, and emotional gradients | Multi-step denoising restores high-dynamic acoustics cleanly, though real-time chunk compute is tight | Studio-grade fidelity and local editing benchmark; steeper ultra-low-latency bar |

<a name="sec-1-3-4"></a>

### 1.3.4 Founding Prototypes Compact Cards: AudioLM & Spirit-LM

Paradigms C and D in Figure 94 did not appear out of thin air. They grew directly out of two foundational discrete speech language models:

- **AudioLM (`arXiv:2209.03143`, hierarchical pure-speech pioneer)**: Runs two parallel encoders—a frozen self-supervised encoder extracting `25 Hz` semantic tokens for long-range coherence, and SoundStream RVQ extracting `50 Hz` coarse-to-fine acoustic tokens for timbre and ambience. Generation cascades three autoregressive stages (semantic continuation → coarse acoustic completion → fine acoustic refinement), proving for the first time that a model can continue coherent English speech in the original speaker's voice without text transcripts. **Failure boundary**: three serial stages incur high latency, and without text alignment the model lacks factual QA and logical reasoning (acoustic codebook anatomy lives in [`HB-01 §2`](../codes/chapters/ch00/research_en/01_codecs_and_tokenizers.md#sec-2)).
- **Spirit-LM (`arXiv:2402.05755`, word-level interleaved speech–text pioneer)**: Expands a Llama 2 text backbone with discrete speech units and continues pretraining on sequences interleaved at word boundaries—mixing text words and `25 Hz` semantic speech tokens inside shared weights. Its Expressive variant adds discrete pitch ($f_0$) and style tokens, letting the model carry sarcastic or emotional prosody across speech and text turns. **Failure boundary**: offline interleaved generation remains turn-based and non-synchronous; native full-duplex listening and millisecond barge-in require the Chapter 9 architectures (live serving baselines live in [`HB-04 §1`](../codes/chapters/ch00/research_en/04_serving_edge_and_voice_agents.md#sec-1)).

---

<a name="sec-1-4"></a>

## 1.4 Real-Time Metrics (RTF, TTFA, V2V) & the "Voice Tax"

Shipping a spoken foundation model into live calls means clearing two hard walls at once: the **time wall** of real-time throughput and turn latency, and the **intelligence wall** where models hear every word yet suddenly fail basic reasoning.

<a name="sec-1-4-1"></a>

### 1.4.1 Hop-Normalized RTF, the Window Trap & Causal First-Packet Latency

Picture streaming inference as a steady conveyor belt delivering one fresh audio hop $T_{\mathrm{hop}}$ every tick while your model spends $T_{\mathrm{proc}}$ wall-clock milliseconds computing that step. Whenever processing runs slower than arrival, unprocessed audio queues up without bound. True sustainability therefore **always divides by the new audio advance $T_{\mathrm{hop}}$**:

$$
\begin{aligned}
\mathrm{RTF} &= \frac{T_{\mathrm{proc}}}{T_{\mathrm{hop}}}, \\
\mathrm{RTFx} &= \frac{1}{\mathrm{RTF}} = \frac{T_{\mathrm{hop}}}{T_{\mathrm{proc}}}
\end{aligned}
\tag{1-6}
$$

Here $T_{\mathrm{hop}} > 0$ is the hop stride of newly ingested audio (`ms`), $T_{\mathrm{proc}}$ is per-step wall-clock compute time (`ms`), $\mathrm{RTF}$ is the real-time factor (must stay $\le 1$ to keep up, typically $\le 0.5$ under production concurrency), and $\mathrm{RTFx}$ is the real-time speed multiplier (must stay $\ge 1\times$).

The most common hidden bug in published benchmarks is dividing by the overlapping **analysis window** $T_{\mathrm{win}}$ instead, producing a fake $\mathrm{RTF}_{\mathrm{fake}} = T_{\mathrm{proc}} / T_{\mathrm{win}}$. Whenever windows overlap ($T_{\mathrm{win}} > T_{\mathrm{hop}}$), that error understates true load and masks unbounded queue growth:

$$
\begin{aligned}
\frac{\mathrm{RTF}_{\mathrm{true}}}{\mathrm{RTF}_{\mathrm{fake}}} &= \frac{T_{\mathrm{win}}}{T_{\mathrm{hop}}}, \\
\Delta_{\mathrm{q}}(D) &= D \cdot \max\!\left(0,\; \mathrm{RTF}_{\mathrm{true}} - 1\right)
\end{aligned}
\tag{1-7}
$$

Here $T_{\mathrm{win}}$ is analysis window duration, $D$ is continuous streaming duration (`s`), and $\Delta_{\mathrm{q}}(D)$ is the unrecoverable queue lag accumulated after $D$ seconds.

> **Quick Check (The Window Trap vs. Alternating Load)**: Suppose a standard `16 kHz` front-end uses $T_{\mathrm{win}} = 25\ \mathrm{ms}$ and $T_{\mathrm{hop}} = 10\ \mathrm{ms}$, and each step takes $T_{\mathrm{proc}} = 12\ \mathrm{ms}$. Dividing by hop gives $\mathrm{RTF}_{\mathrm{true}} = 12 / 10 = \mathbf{1.20} > 1$ (cannot keep up), piling up $60 \times 0.20 = \mathbf{12.0\ \mathrm{s}}$ of lag over a one-minute call. Dividing by the `25 ms` window reports a bogus $\mathrm{RTF}_{\mathrm{fake}} = 12 / 25 = \mathbf{0.48} < 1$, understating load by `2.5×`! By contrast, if step times alternate `15 ms` and `4 ms`, mean load is $\overline{\mathrm{RTF}} = 9.5 / 10 = 0.95 \le 1$: even frames clear the `5 ms` debt from odd frames, so the queue stays bounded between `0` and `5 ms`. Never trust a reported $\mathrm{RTF} < 1$ that omits hop stride, lookahead frames, hardware, and batch size.

Streaming systems must also distinguish **`streaming`** (chunked) from **`strictly causal`**. Even with zero future peeking ($N_{\mathrm{look}} = 0$), a model must wait for the current frame to finish arriving; peeking ahead $N_{\mathrm{look}}$ frames adds directly to the steady-state algorithmic delay and first-audio latency (`TTFA`):

$$
\begin{aligned}
L_{\mathrm{alg}} &= (1 + N_{\mathrm{look}})\, T_{\mathrm{hop}}, \\
L_{\mathrm{TTFA}} &= L_{\mathrm{alg}} + T_{\mathrm{proc}} + L_{\mathrm{net}}
\end{aligned}
\tag{1-8}
$$

Here $N_{\mathrm{look}} \ge 0$ is future lookahead in frames (`0` only for strict causality), $T_{\mathrm{hop}}$ is steady-state hop stride, $L_{\mathrm{net}}$ is network plus jitter-buffer delay, $L_{\mathrm{alg}}$ is the pure algorithmic latency floor, and $L_{\mathrm{TTFA}}$ is end-to-end time-to-first-audio. At `12.5 Hz` ($T_{\mathrm{hop}} = 80\ \mathrm{ms}$, $T_{\mathrm{proc}} = 35\ \mathrm{ms}$, $L_{\mathrm{net}} = 60\ \mathrm{ms}$), strict causality hits **`175 ms`** TTFA; adding just `3` lookahead frames adds `240 ms`, pushing TTFA to **`415 ms`**. Note also that unpadded cold-start frame 0 waits an extra $\Delta L_0 = T_{\mathrm{win}} - T_{\mathrm{hop}}$ to fill its first analysis window (e.g., `25 ms` window, `10 ms` hop, `2×` pooling emits every `20 ms` in steady state but needs `35 ms` for the first group).

<a name="sec-1-4-2"></a>

### 1.4.2 Human 200 ms Turn-Taking & Machine V2V Latency Waterfalls

Across ten languages, Stivers et al. (2009) measured natural human turn-taking gaps clustering near **`200 ms`**. Levinson (2016) showed that human speech planning actually takes over `600 ms`—we hit `200 ms` only because our brains start formulating a reply roughly `400 ms` before the other speaker finishes. A classic Paradigm A cascade cannot overlap stages, so its end-to-end Voice-to-Voice (`V2V`) latency is a flat serial sum:

$$
L_{\mathrm{V2V}}^{\mathrm{casc}} = L_{\mathrm{VAD/EOT}} + L_{\mathrm{ASR}} + L_{\mathrm{LLM}} + L_{\mathrm{TTS}} + L_{\mathrm{net}}
\tag{1-9}
$$

Here the five terms are silence endpointing, ASR finalization, LLM time-to-first-token (`TTFT`), TTS first packet, and round-trip network buffering (speculative pre-generation and clause streaming overlap parts of this sum). Compare the book's three canonical tiers:

- **Classic unoptimized cascade (`1,150 ms`)**: $300 + 200 + 350 + 220 + 80 = \mathbf{1{,}150\ \mathrm{ms}}$. In noisy rooms where silence hangover stretches to `650 ms`, total delay climbs to **`1,500 ms`** (`43.3%` spent just waiting for silence).
- **Streaming optimized cascade (`550 ms`, `2.09×` faster)**: Semantic EOT `150` + streaming ASR `100` + fast LLM `140` + streaming TTS `100` + network `60` = **`550 ms`**, and speculative pre-generation trims it further to **`370–410 ms`**.
- **Native full-duplex S2S (`320 ms`, `3.59×` faster)**: On-server causal dual streams run in `240 ms` (`80` encode + `100` backbone + `60` decode), reaching **`320 ms`** with an `80 ms` network buffer (production 8/7/4-hop breakdowns and P95 tails live in [Chapter 10 §10.1](10_voice-agent-engineering.md#sec-10-1)).

![Figure 1-SVG-1: Cascaded vs. full-duplex V2V latency waterfall comparison](../figures_en/svg/svg_ch01_v2v_waterfall.svg)

Figure 1-SVG-1 aligns all four timelines on one millisecond ruler. Serial waits push the classic cascade past one second, while native full-duplex strips out silence hangover and text handoffs to bring replies back near natural human timing (audition the difference directly in [Lab 4](../assets/readme/lab/lab04_duplex_latency_bargein.html?lang=en)).

<a name="sec-1-4-3"></a>

### 1.4.3 Data Processing Inequality: Why 0% WER Still Loses 81% of Intent

Now return to our two identical recordings of *"Oh great, you really nailed it!"* and compute the exact information loss. Let $Y$ be true speaker intent, $X$ the full acoustic waveform, and $\hat{W}$ the plain-text transcript. They form a Markov chain $Y \to X \to \hat{W}$: the ASR reads only the sound wave and cannot peek inside the speaker's head. Conditional entropy $H(Y \mid \hat{W})$ measures remaining uncertainty after reading text, while mutual information $I(Y; \hat{W})$ measures uncertainty resolved. Information theory's **Data Processing Inequality (`DPI`)** proves that passing a signal through any bottleneck can never create information:

$$
\begin{aligned}
H(Y) &= -\sum_{y} P(y)\log_2 P(y), \\
I(Y; \hat{W}) &= H(Y) - H(Y \mid \hat{W}) \le I(Y; X)
\end{aligned}
\tag{1-10}
$$

Here $H(Y)$ is the Shannon entropy of true intent (`bits`), $H(Y \mid \hat{W})$ is residual uncertainty given text alone, and $I(Y; X)$ and $I(Y; \hat{W})$ are the mutual information retained by full speech versus plain text.

Let literal wording $W \in \{0, 1\}$ be balanced 50/50 and let irony flag $S \in \{0, 1\}$ flip intent with probability $p_{\mathrm{irony}} = 0.25$, so $Y = W \oplus S$ (XOR: `0` when equal, `1` when different):

> **Quick Check (Error-Free `0% WER` vs. Noisy Channels)**:
>
> - **Ideal noiseless channel**: Balanced intent has $H(Y) = \mathbf{1.0\ \mathrm{bit}}$. Full speech $X = (W, S)$ reveals tone instantly, preserving $I(Y; X) = \mathbf{1.0\ \mathrm{bit}}$ (`100%` accuracy). Error-free text $\hat{W} = W$ still faces a `0.25` flip rate, leaving residual entropy $H_2(0.25) = -(0.25\log_2 0.25 + 0.75\log_2 0.75) \approx \mathbf{0.81\ \mathrm{bit}}$. Text retains only $I(Y; \hat{W}) \approx \mathbf{0.19\ \mathrm{bit}}$—**permanently erasing `81.13%` of speaker intent** and capping accuracy at **`75%`**! (At `50%` irony, text mutual information hits `0 bit`.)
> - **Noisy real channel**: Even with a `10%` acoustic sarcasm error rate ($\epsilon_a = 0.10$) and `5%` ASR error rate ($\epsilon_w = 0.05$), dividing rows in the $2 \times 2$ table below shows full speech still keeps **`0.60 bit`**, while text drops to **`0.15 bit`**—a nearly **`4×`** advantage for audio. Only passing a parallel acoustic prosody side-channel breaks this plain-text ceiling.

| True Irony $S$ \ Acoustic Detector $A$ | Predicted Ironic $A = 1$ | Predicted Sincere $A = 0$ | Row Prior |
|---|---:|---:|---:|
| **Truly Ironic $S = 1$** | $0.25 \times 0.90 = \mathbf{0.225}$ | $0.25 \times 0.10 = 0.025$ | $0.25$ |
| **Truly Sincere $S = 0$** | $0.75 \times 0.10 = 0.075$ | $0.75 \times 0.90 = 0.675$ | $0.75$ |
| **Column Marginal** | $P(A=1) = \mathbf{0.300}$ | $P(A=0) = \mathbf{0.700}$ | $1.000$ |

<details>
<summary>Optional Derivation: DPI Chain-Rule Proof & Noisy-Channel Bayes Check (ε_a = 0.10, ε_w = 0.05)</summary>

Expanding $I(Y; X, \hat{W})$ two ways gives $I(Y; X) + I(Y; \hat{W}\mid X) = I(Y; \hat{W}) + I(Y; X\mid \hat{W})$. The Markov chain yields $I(Y; \hat{W}\mid X) = 0$, and non-negativity of conditional mutual information gives $I(Y; \hat{W}) \le I(Y; X)$. Under noisy channels, text's net flip probability is $0.25 \times 0.95 + 0.75 \times 0.05 = 0.275$, so $I(Y; \hat{W}) = 1 - H_2(0.275) \approx 0.15\ \mathrm{bit}$. For full audio, posteriors $0.225/0.300 = 0.75$ and $0.025/0.700 = 1/28$ yield $H(S\mid A) = 0.30\,H_2(0.75) + 0.70\,H_2(1/28) \approx 0.40\ \mathrm{bit}$, leaving $I(Y; X) \approx 0.60\ \mathrm{bit}$.

</details>

![Figure 1-SVG-2: Data Processing Inequality and prosody information funnel showing 81.13% intent loss through the ASR text slit](../figures_en/svg/svg_ch01_dpi_prosody_funnel.svg)

Figure 1-SVG-2 visualizes the bottleneck as a literal funnel: full audio carries the complete `1.00 bit` on the left, while the red ASR text slit strips away prosody and leaves less than one quarter of the intent information in both noiseless and noisy channels.

<a name="sec-1-4-4"></a>

### 1.4.4 The "Voice Tax": Why Models Hear Every Word Yet Lose Reasoning Power

If native speech models preserve tone and respond in `320 ms`, why do finance, healthcare, and heavy reasoning apps still reach for cascades? The reason is the **"Voice Tax"** quantified across 2024–2026 benchmarks: ask the exact same reasoning question by clear voice rather than typed text, and native speech models often plunge in accuracy. Writing text accuracy as $A_{\mathrm{text}}$ and voice accuracy as $A_{\mathrm{voice}}$, the absolute drop is $\Delta_{\mathrm{tax}} = A_{\mathrm{text}} - A_{\mathrm{voice}}$ (percentage points, `pp`) and the relative voice tax is $\eta_{\mathrm{tax}} = \Delta_{\mathrm{tax}} / A_{\mathrm{text}}$.

Four empirical studies pin down both the scale and the root mechanism:

- **The empirical cliff (VERA, `arXiv:2509.26542`)**: Across `2,931` tasks spanning math, science, and retrieval under matched protocols, frontier text models hit **`74.8%`** on competition math while native voice models crashed to **`6.1%`**—a **`68.7 pp`** drop (`91.8%` relative tax), with low-latency streaming models plateauing near `10%`.
- **Stage localization (S2SBench, `arXiv:2505.14438`)**: Contrasting perplexity gaps $\Delta\mathrm{PPL}$ between plausible and implausible continuations across matched speech and text isolates exactly which training stage degrades reasoning.
- **Aligned direction does not guarantee equal confidence (`arXiv:2510.12116`; Hsu et al., `arXiv:2603.01502`)**: Even when speech and text hidden states point in the exact same direction (cosine similarity `1.0`), shrinking vector norm collapses classification confidence. Check two integers: compare a `10`-unit text arrow $[10, 0]^\top$ against a `1`-unit speech arrow $[1, 0]^\top$ scored by $[1, 0]^\top$. Single-step accuracy $1/(1 + e^{-\Delta z})$ is `99.995%` versus `73.1%`; across `5` chained reasoning steps, text holds **`99.98%`** while speech compounds down to **`20.9%`**!
- **Double taxation on listening and speaking (Big-Bench Audio & `arXiv:2512.23808`)**: Voice tax hits input perception first (GPT-4o 2024 fell from `92.0%` text to `66.0%` speech, `-26.0 pp`), then charges a second tax on spoken output—switching the same 7B open model from text replies to spoken replies drops another `0.6–12.7 pp`.

![Figure 8: Voice tax drops on VERA and Big-Bench Audio plus matched S2T vs. S2S output degradation](../figures_en/fig08_ch01_voice_tax_gap.png)

Figure 8 (right) points straight to the engineering cure. Switching from text output to speech output cost `MiMo-Audio 7B` `-12.7 pp` and `Kimi-Audio 7B` `-8.4 pp`, whereas Thinker–Talker `Qwen2.5 Omni-7B` dipped just **`-0.6 pp`**. Combining dual-brain decoupling, inner-monologue text drafts, and audio RL (such as TARS, `arXiv:2601.05543`; Chapters 7 and 13) to resolve the fidelity–latency–reasoning trilemma is a central thread of this book. Meanwhile, on empathetic chat and prosodic banter, native speech models clearly win.

<a name="sec-1-4-5"></a>

### 1.4.5 Core Evaluation Rulers & the Four-Layer License Gate

Before trusting any leaderboard or adopting an open-weight checkpoint, keep four red-line rulers close (full protocols and 11 metrics live in [Chapter 15 §15.2–§15.3](15_evaluation-benchmarks-selection.md#sec-15-2) and the [Interactive Glossary](../site_en/glossary.html)):

| Metric & Direction | Physical Meaning & Typical Range | Cross-Paper Pitfall to Catch |
|---|---|---|
| **`WER / CER / MER`** ($\downarrow$, `%`) | Word, character, or mixed error rate; clean `< 2%–4%`, noisy far-field `5%–15%` | Text normalization shifts scores `2–4 pp` (`10+ pp` on numbers/acronyms); never apply space-split `WER` to Chinese |
| **`RTF` (hop-based) & `RTFx`** ($\downarrow$ / $\uparrow$) | Real-time factor $T_{\mathrm{proc}} / T_{\mathrm{hop}}$; sustainable `<= 1.0`, production `<= 0.5` | Dividing by window $T_{\mathrm{win}}$ hides queue lag; omitting lookahead $N_{\mathrm{look}} > 0$ hides latency |
| **`MOS / CMOS` vs. `UTMOS`** ($\uparrow$) | Human blind listening score vs. neural proxy `UTMOS` | Never subtract absolute `MOS` across different listener panels; `UTMOS` saturates above `4.1` and never replaces blind human tests |
| **`SIM-o` vs. `SIM-r`** ($\uparrow$, `[-1, 1]`) | Speaker similarity to original reference (`SIM-o`) vs. reconstructed audio (`SIM-r`); `>= 0.70` strong | Shared codec coloration inflates `SIM-r`; zero-shot voice cloning must report `SIM-o` |

Commercial compliance obeys a **four-layer weakest-link rule**: deployment eligibility is bounded by the strictest link across **`L1` code license, `L2` weight license, `L3` training-data terms, and `L4` runtime dependencies**. A green `MIT` or `Apache-2.0` repo badge alone never clears a full stack. Check the 268-repo matrix, per-layer audits, and benchmark snapshots in the [Ecosystem Dashboard](../site_en/ecosystem.html#tab-license), [Chapter 15 §15.5](15_evaluation-benchmarks-selection.md#sec-15-5), and [`HB-06 §3`](../codes/chapters/ch00/research_en/06_benchmarks_errata_and_licenses.md#sec-3).

---

<a name="sec-1-5"></a>

## 1.5 Chapter Summary, Starting-Point Selector & Hand-Off

<a name="sec-1-5-1"></a>

### 1.5.1 Core Takeaways & Architecture Starting Points

This chapter boils down to four hard ledgers. Six modality domains plus L0–L3 separate five system classes, while the `6,000×` rate cliff, $O(N^2)$ compute scaling, and `128 KiB/token` KV cost lock in `12.5 Hz` as the streaming sweet spot. Meanwhile, our sarcastic utterance drives the causal evolution of Paradigms A–F, and hop-normalized `RTF`, `V2V` waterfalls, `81.13%` DPI intent loss, and VERA's `68.7 pp` voice tax map the fidelity–latency–intelligence trilemma. Use this table to pick a starting paradigm before consulting the full decision tree in [Chapter 15](15_evaluation-benchmarks-selection.md):

| Production Scenario | First-Choice Paradigm | Key Engineering Rationale | Acceptance Gate |
|---|---|---|---|
| **High-compliance finance/medical Q&A & tools** | Paradigm A (Cascade) or E (frozen Thinker) | Zero voice tax, auditable text trace, hot-swappable frontier LLMs | Voice drop `< 2 pp` vs. text; full audit log |
| **Long-recording QA & multi-event audio search** | Paradigm B (Continuous Encoder + Adapter) | Lossless ambient & music cues; `12.5 Hz` scales cleanly to long audio | 10-min input `<= 7,500` steps; no ASR bottleneck |
| **Low-latency human-like chat & live barge-in** | Paradigm D (Temporal–Depth Full-Duplex L2) | `160–250 ms` responses approach the `200 ms` human cadence | Measured V2V `<= 350 ms`; backchannels hold stream |
| **On-device live see-and-hear omni assistant** | Paradigm E (Thinker–Talker TDM) | Synchronized audio–video–text, decoupled reasoning, bounded VRAM | Hop-based `RTF <= 0.8`; zero A/V drift |
| **Podcast-grade synthesis & local word editing** | Paradigm F (Continuous / Discrete Diffusion) | Avoids low-bitrate quantization loss; bidirectional context edits cleanly | Click-free seams; consistent timbre and prosody |

We now know two non-negotiable constraints: we must compress tens of thousands of raw samples per second down to `12.5–50 Hz`, yet we cannot strip tone through a text slit. That raises our first hands-on engineering question: how do acoustic front-ends turn raw pressure waves into compact vectors that keep both speaker emotion and phonetic clarity? In [Chapter 2 (Acoustic Front-Ends & Self-Supervised Speech Encoders)](02_acoustic-frontends-ssl.md) next, we walk from hand-crafted Mel filterbanks through Whisper, HuBERT, and `12.5 Hz` AuT encoders—and listen directly to how overly coarse bands or aggressive downsampling erase crisp consonants.

### Hands-On Micro-Toys & Standalone Workbook (E01-01–E01-12, 12 Exercises)

> To keep the core chapter focused on intuition and principles without spoiling solutions inline, all **12 zero-GPU exercises (`E01-01–E01-12`)** live in Volume III.

- **10-second audible failure micro-toy (`toy 01`)**: Run `.venv/bin/python scripts/omni_lab.py toy 01` to audition sampling rate and acoustic front-end collapse firsthand (supports `--in your_voice.wav` and `--student` check mode).
- **Open full workbook & solutions**: [Chapter 1: Problem Definition, Rate Mismatch & Six Paradigms Workbook (12 exercises)](../exercises_en/ex01_problem-definition.md)
- **Verify student implementation**: `.venv/bin/python scripts/omni_lab.py check E01-01` or `check ch01`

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
