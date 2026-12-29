# Chapter 1 · Problem Definition, Rate Mismatch, Cascade Bottlenecks, and Six Omni-Modal Paradigms

🌐 [简体中文](../chapters/01_problem-definition.md) ｜ **English**

> **Reading Pace**: 35 min close reading · 4 min listening · 10 min micro-simulator and micro-toy
>
> **Skip-to-Audio-Delta (for LLM Engineers)**: Already fluent in Transformer self-attention complexity and KV-cache formulas? Skim §1.2.3 and focus on the **`6,000×` rate gap (§1.2), the causal chain across Paradigms A–F and Case-01 (§1.3), the hop-normalized RTF window trap (§1.4.1), the DPI funnel (§1.4.3), and the dual VoiceBench/VERA Voice Tax (§1.4.4)**. Roughly 15 minutes is enough to build solid omni-modal systems intuition.

Put on headphones and listen to two Mandarin recordings that contain the exact same eight characters—meaning **"Sure, you really did a great job!"** Feed both clips into a high-accuracy speech recognizer and the transcripts come back character-for-character identical, with **`0%` character error rate**. Yet press play for a single second and your ear hears opposite intentions: the first delivery is bright and brisk, genuine praise; the second opens with a sigh, drops pitch, and stretches the pause into textbook sarcasm.

> **Auditory Contrast** (lower your playback volume first; both clips use the same speaker and one shared export gain):
>
> - **Sincere praise (`1.22 s`, median pitch `303 Hz`, bright rising cadence)**: [sarcasm_zh_sincere.wav](../assets/audio/v2/scenes/sarcasm_zh_sincere.wav)
> - **Sighing sarcasm (`3.14 s`, median pitch `139 Hz`, leading sigh and stretched pause)**: [sarcasm_zh_ironic.wav](../assets/audio/v2/scenes/sarcasm_zh_ironic.wav)

Those two recordings expose the central tension of this entire book. **In a `[Teaching Synthetic Example · 25% Irony Binary Symmetric Channel]`, collapsing speech into an error-free text transcript permanently destroys `81.13%` of speaker intent** ([§1.4.3](#sec-1-4-3) derives the exact figure step by step). Remove the text bottleneck and feed raw waveforms straight into a language model, however, and tens of thousands of samples per second immediately overwhelm context windows and GPU memory—and can even degrade reasoning accuracy during voice interaction.

This chapter requires only real arithmetic, logarithms, and discrete entropy. We build four foundational pillars for the rest of the book: strict boundaries across five system classes and the L0–L3 full-duplex hierarchy, exact rate-mismatch and `128 KiB/token` KV-cache memory ledgers, and the causal evolution of Paradigms A–F traced through our sarcastic rebooking utterance and real audio. Finally, we establish rigorous engineering yardsticks spanning hop-normalized `RTF`, `V2V` latency waterfalls, the Data Processing Inequality, dual `VoiceBench` and `VERA` Voice Tax benchmarks, four audio evaluation red lines, and the eight-element reporting contract. Every worked number is reproduced offline by the pure-NumPy kernel [`rate_mismatch.py`](../codes/chapters/ch01/core/rate_mismatch.py).

---

<a name="sec-1-1"></a>

## 1.1 Strict Boundaries Across Five System Classes (ALM, SLM, SDM, OLM, and Voice Agent)

Papers and product briefs routinely blur audio models, speech models, dialogue models, omni-modal models, and voice agents together. Place our opening sighing remark inside a realistic cafe request. You say "Sure, you really did a great job!" Right afterward, you add, "While you're at it, push my morning flight to Shanghai back by two hours." At a `16 kHz` sample rate, three seconds of sound comprise **`48,000` continuous samples**, packing four distinct layers of information onto one pressure waveform.

| Information Layer | Carrier in the 3-Second Sarcastic Clip | Approx. Bitrate | Preserved by Plain-Text ASR? |
|---|---|---|---|
| **1. Literal wording** | *"Sure... push my morning flight to Shanghai back two hours"* | `~40 bps` | Preserved (`12–25` Chinese characters) |
| **2. Tone and prosody** | Stretched stress and deadpan pitch dropped to `139 Hz` | `~50–100 bps` | **Lost** (reads like praise, means complaint) |
| **3. Speaker paralinguistics** | Leading sigh, vocal timbre, emotion, and `360 ms` pause rhythm | `~100–300 bps` | **Lost** (erases speaker identity and urgency) |
| **4. Acoustic scene cues** | Cafe chatter, clinking cups, or overhead boarding announcements | Hundreds to thousands of `bps` | **Completely lost** (filtered out by recognizer front-ends) |

Different products require different subsets of these four layers and different conversational cadences. Consequently, the field separates systems into five well-defined classes according to modality domains, duplex clocks, and external tool execution.

<a name="sec-1-1-1"></a>

### 1.1.1 Modality-Domain Contracts and Five System Classes

That single cafe sentence cleanly distinguishes all five roles. A model that hears both speech and clinking dishes and replies in text is an **ALM**. One focused on human speech that listens and speaks without a text handoff is an **SLM**. One that can handle mid-sentence interruptions and floor-yielding is an **SDM**. A unified backbone that also watches live video while listening and speaking is an **OLM**. Finally, the complete production application that detects sarcastic rebooking intent and invokes an airline API to change the ticket is a **Voice Agent**.

We can state these interface contracts concisely with set notation: text sequences $\mathcal{T}$, human speech waveforms $\mathcal{S}$, general acoustic waveforms $\mathcal{A} = \mathcal{S} \cup \mathcal{M} \cup \mathcal{E}$ (speech plus music $\mathcal{M}$ and environmental sounds $\mathcal{E}$), still images $\mathcal{I}$, video streams $\mathcal{V}$, and external tool actions $\mathcal{U}_{\mathrm{tool}}$ ($\times$ denotes simultaneous inputs and $\cup$ denotes optional or mixed inputs):

- **Audio Language Model (ALM / LALM)**: Covers general acoustics $\mathcal{A}$ for understanding ($\mathcal{A} \times \mathcal{T} \to \mathcal{T}$, such as Qwen2-Audio and Audio Flamingo 3; see Vol.2 Ch.10–11) or generation ($\mathcal{A} \cup \mathcal{T} \to \mathcal{A} \cup \mathcal{T}$, such as AudioLM and MusicGen; see Vol.6 Ch.36). Understanding ALMs typically run offline turn by turn.
- **Speech Language Model (SLM / SpeechLM)**: Focuses on human speech $\mathcal{S}$ while bypassing explicit plain-text relays. Following Arora et al. (`arXiv:2504.08528`) and Cui et al. (`arXiv:2410.03751`), this class covers pure-speech models $\mathcal{S} \to \mathcal{S}$ (GSLM, TWIST) and joint speech–text models $\mathcal{S} \cup \mathcal{T} \to \mathcal{S} \cup \mathcal{T}$ (Spirit-LM, GLM-4-Voice; see Vol.2 Ch.12).
- **Spoken Dialogue Model (SDM)**: Targets live multi-turn interaction, explicitly modeling pauses, backchannels, and barge-in. **Half-duplex SDMs** alternate listening and speaking (LLaMA-Omni), whereas **full-duplex SDMs** process the user stream $\mathbf{x}^{(\mathrm{usr})}(t)$ and system stream $\mathbf{y}^{(\mathrm{sys})}(t)$ simultaneously on one clock (Moshi, PersonaPlex; see Vol.3 Ch.18).
- **Omni-Modal Language Model (OLM / Omni-MLLM)**: A single architecture that natively ingests at least three modalities (such as $\mathcal{T} \cup \mathcal{A} \cup \mathcal{I} \cup \mathcal{V}$) and natively emits at least two (typically streaming text and speech). Open-weight examples include Qwen3/3.5-Omni and MiniCPM-o 4.5 (see Vol.2 Ch.12–14), while closed-API contracts and serving baselines appear in [`HB-04 §1`](../codes/chapters/ch00/research_en/04_serving_edge_and_voice_agents.md#sec-1).
- **Voice Agent**: A task-completing production system (Negi et al., `arXiv:2609.30798`). Whether driven by cascaded orchestration (LiveKit, Pipecat) or native speech APIs, deployment requires live media transport, echo cancellation, barge-in state machines, external tools $\mathcal{U}_{\mathrm{tool}}$, and history rollback (see Vol.3 Ch.21).

| System Class | Input Domain | Output Domain | Interaction Mode | External Tools $\mathcal{U}_{\mathrm{tool}}$ | Representative Systems |
|---|---|---|---|---|---|
| **ALM / LALM** | $\mathcal{A}$ and $\mathcal{T}$ | $\mathcal{T}$ or $\mathcal{A} \cup \mathcal{T}$ | Offline / turn-based | Optional | SALMONN, Qwen2-Audio, Audio Flamingo 3 |
| **SLM / SpeechLM** | $\mathcal{S}$ and $\mathcal{T}$ | $\mathcal{S}$ and $\mathcal{T}$ | Offline / streaming | Optional | GSLM, AudioLM, Spirit-LM, GLM-4-Voice |
| **SDM (Half-Duplex)** | $\mathcal{S}$ and $\mathcal{T}$ | $\mathcal{S}$ and $\mathcal{T}$ | Streaming alternating turns | Optional | LLaMA-Omni, LLaMA-Omni 2 |
| **SDM (Full-Duplex)** | Continuous $\mathcal{S}^{(\mathrm{usr})}(t)$ | Continuous $\mathcal{S}^{(\mathrm{sys})}(t)$ and $\mathcal{T}$ | Synchronous duplex L0–L3 | Optional | dGSLM, Moshi, Freeze-Omni, PersonaPlex |
| **OLM / Omni** | $\mathcal{T} \cup \mathcal{A} \cup \mathcal{I} \cup \mathcal{V}$ | $\mathcal{T} \cup \mathcal{S}$ (or images) | Turn-based / full-duplex | Native or API | GPT-4o, Gemini Live, Qwen3/3.5-Omni, MiniCPM-o 4.5 |
| **Voice Agent** | Live speech, optional vision | Speech, on-demand tools | Live state and task loop | **Task-configured** | LiveKit/Pipecat, OpenAI/Gemini Live API |

![Figure 93: Concept boundaries across five model classes and L0 to L3 full-duplex containment](../figures_en/fig93_concept_five_model_boundaries.png)

The left half of Figure 93 separates the five classes using progressive capability cards: text-only models without tools are ALMs, direct speech-continuation models are SLMs, and systems that mute while speaking are at most half-duplex SDMs. Native audio–visual backbones form OLMs/Omni, while Voice Agents wrap transport, echo cancellation, and tool loops around the outside. The right half shows turn-taking control descending from external scripts (L0) into synchronous dual streams (L2) and shared continuous latents (L3).

<a name="sec-1-1-2"></a>

### 1.1.2 The L0–L3 Full-Duplex Hierarchy and Containment Relations

Lu et al. (`arXiv:2606.19453`) classify full-duplex spoken dialogue into **four tiers (L0–L3)** based on where the *"keep speaking versus yield the floor"* decision state machine resides:

- **L0 (External module control)**: External voice activity detection (VAD) and orchestration scripts cut off playback outside the model (LiveKit/Pipecat cascades). Components hot-swap cleanly, yet pure acoustic thresholds routinely mistake polite backchannels (*"mm-hmm"*) for interruptions.
- **L1 (Hidden-state sidecar prediction)**: After reading a short incoming audio chunk, the backbone updates its internal hidden state and a lightweight classifier head predicts whether to continue speaking or yield (Freeze-Omni, MinMo). Semantic context helps separate backchannels from genuine barge-in.
- **L2 (Token-level synchronous dual stream)**: One model tracks both user and system tracks on a fixed frame clock—either along parallel streams (Moshi) or via **time-division multiplexing (TDM)** that interleaves short slices from both sides on a single timeline (MiniCPM-o 4.5)—learning backchannel hold and millisecond floor-yielding natively:

```text
TDM interleaved timeline:  [User 1 | System 1 | User 2 | System 2 | User 3 | System 3]
```

- **L3 (Shared continuous latent state)**: Incoming and outgoing audio causally co-update a continuous latent state with no discrete chunk borders. L3 remains an open research frontier with no shipped production deployment. Evaluating sustained awareness in interactive agents also demands multi-stage post-action tracking, as in DuplexWorld-Omni (`arXiv:2612.14354`), which injects distractor prompts across evolving task stages.

---

<a name="sec-1-2"></a>

## 1.2 Modality Rate Mismatch, Context Explosion, and the KV-Cache Memory Ledger

If plain-text transcription strips away prosody and paralinguistics, why not feed raw microphone samples directly into a large language model? The obstacle is a physical and hardware chasm spanning nearly four orders of magnitude. Raw waveforms arrive far denser in time than spoken text; once quadratic self-attention and incremental KV caching multiply that density, long audio immediately shatters both context limits and single-GPU VRAM.

<a name="sec-1-2-1"></a>

### 1.2.1 Rate Mismatch and Multi-Stream Layouts: 3-Second, 60-Second, and 10-Minute Ledgers

Compressing a continuous waveform into discrete units starts with two numbers: how many temporal frames arrive per second, and how many codebook layers hang off each frame. Multi-layer discrete codebooks ($Q > 1$) work like a layered sketch: layer 1 outlines words and pitch contour, while layers 2–8 progressively fill in speaker timbre, breathiness, and high-frequency frication. Flattening all $Q$ layers end to end into a single 1D sequence multiplies backbone length immediately by $Q$:

$$
\begin{aligned}
T_{\mathrm{aud}} &= \lfloor f_r D \rfloor, \\
N_{\mathrm{flat}} &= T_{\mathrm{aud}} \cdot Q = \lfloor f_r D \rfloor \cdot Q
\end{aligned}
\tag{1-1}
$$

Here $D$ is mono audio duration in seconds (`s`), $f_r$ is the representation frame rate (`Hz`, distinct from raw sample rate $f_s$), $Q$ is the number of parallel codebook layers per step, $T_{\mathrm{aud}}$ is the temporal step count, and $N_{\mathrm{flat}}$ is the total backbone token count after flattening all $Q$ streams. Equation `(1-1)` assumes fixed-rate framing; silence skipping or variable-rate compression makes sequence length fluctuate with speaking rate.

> **Quick Hand Arithmetic (3-Second, 60-Second, and 10-Minute Ladder)**: Return to our **`3 s`** sarcastic rebooking clip. At `16 kHz`, the raw waveform consumes `48,000` samples; `100 Hz` log-Mel shrinks to `300` frames; a `12.5 Hz` codec takes just `37` temporal steps; and spoken text at `4 tok/s` needs only `12` tokens. Scale to **`60 s`** of dialogue: `24 kHz` raw audio reaches `1,440,000` samples, flattened `75 Hz × 8` EnCodec takes `36,000` tokens, `12.5 Hz` steps take `750`, and text takes `240`. Stretch to a **`10 min` (`600 s`)** meeting call: text needs only `2,400` tokens, `24 kHz` raw audio explodes to `14.4 million` samples (**`6,000×`** text), flattened EnCodec hits `360,000` tokens (**`150×`**), while `12.5 Hz` single-step timing stays at `7,500` steps (only **`3.125×`**).

To retain multi-codebook audio fidelity without letting flattening exhaust backbone context, multi-stream audio models rely on two structured layouts. A **diagonal delay pattern** staggers adjacent codebook layers by one step like a musical round, costing only $Q - 1$ warmup steps (see Vol.2 Ch.12). Alternatively, **step-parallel decoding** attaches a lightweight depth sub-network to each backbone step to predict all $Q$ layers inside one tick. Both layouts pull backbone length back to the temporal-step scale:

$$
\begin{aligned}
N_{\mathrm{delay}} &= T_{\mathrm{aud}} + Q - 1, \\
N_{\mathrm{par}} &= T_{\mathrm{aud}}
\end{aligned}
\tag{1-2}
$$

Here $T_{\mathrm{aud}}$ is the audio temporal step count, $Q$ is the number of parallel codebook layers, $N_{\mathrm{delay}}$ is total backbone steps under diagonal delay scheduling, and $N_{\mathrm{par}}$ is backbone steps under step-parallel decoding. When $Q = 1$, Equations `(1-1)` and `(1-2)` coincide; under step-parallel decoding, backbone length no longer scales with $Q$, yet each tick still pays the depth sub-network's intra-step compute. Check a tiny worked case with $T_{\mathrm{aud}} = 4$ and $Q = 3$: flattening takes `12` steps, whereas diagonal delay takes only `4 + 3 - 1 = 6` steps:

```text
Backbone step:  Step 1  Step 2  Step 3  Step 4  Step 5  Step 6
Codebook q=1:   c1,1    c1,2    c1,3    c1,4     -       -
Codebook q=2:    -      c2,1    c2,2    c2,3    c2,4     -
Codebook q=3:    -       -      c3,1    c3,2    c3,3    c3,4
```

Convert a standard `128k` context window ($128 \times 1{,}024 = 131{,}072$ steps) into continuous conversation endurance. Flattened `75 Hz × 8` EnCodec (`600 tok/s`) lasts just **`3.6 minutes`**. Switching to a diagonal delay pattern immediately stretches endurance to **`29.1 minutes`**. Moving to step-parallel `12.5 Hz × 8` Mimi amplifies endurance `48×` to **`174.8 minutes`** (nearly three hours). The table below summarizes seven common representations over 60 seconds and 10 minutes:

| Audio Representation Tier | Frame Rate $f_r$ (Hz) | Streams $Q$ | 60 s (Steps / Flattened) | 10 min (Steps / Flattened) | Flattened Multiple vs. Text |
|---|---:|---:|---:|---:|---:|
| **24 kHz Raw PCM** | 24,000 | 1 | 1,440,000 / 1,440,000 | 14,400,000 / 14,400,000 | `6,000×` |
| **100 Hz Log-Mel** | 100 | 1 | 6,000 / 6,000 | 60,000 / 60,000 | `25×` |
| **50 Hz SSL Features** | 50 | 1 | 3,000 / 3,000 | 30,000 / 30,000 | `12.5×` |
| **75 Hz × 8 EnCodec** | 75 | 8 | 4,500 / 36,000 | 45,000 / 360,000 | `150×` |
| **12.5 Hz × 8 Mimi** | 12.5 | 8 | 750 / 6,000 | 7,500 / 60,000 | `25×` (steps `3.125×`) |
| **12.5 Hz × 1 Single Codebook** | 12.5 | 1 | 750 / 750 | 7,500 / 7,500 | `3.125×` |
| **Spoken Text Baseline** | 4 | 1 | 240 / 240 | 2,400 / 2,400 | `1.0×` |

![Figure 6: Nine-tier audio-to-text rate mismatch ladder and frame-rate versus frame-latency hyperbola](../figures_en/fig06_ch01_rate_mismatch_ladder.png)

The logarithmic scale on the left of Figure 6 reveals the four-order-of-magnitude rate cliff, while the right panel explains why frame rates cannot be pushed down indefinitely. Every streaming codec at rate $f_r$ obeys the framing accumulation hyperbola $T_{\mathrm{frame}} = 1 / f_r$. Push the rate down to `5 Hz`, and merely waiting to collect a single input frame burns `200 ms`—colliding straight into the natural human turn-taking gap. Consequently, **`12.5 Hz`** (`80 ms` frame buffer and only `3.125×` text temporal steps) serves as the engineering sweet spot for live speech systems.

<a name="sec-1-2-2"></a>

### 1.2.2 Discrete Audio Bitrate and Compression Ratio Relative to PCM

Alongside sequence length, a second universal yardstick for speech tokenizers is payload bits per second—**decimal bitrate $R$** (using telecom convention $1\ \mathrm{kbps} = 1{,}000\ \mathrm{bps}$)—and its compression ratio relative to raw PCM. Indexing $V_q$ discrete codewords with fixed-width binary codes requires $\log_2 V_q$ bits (for instance, $2{,}048 = 2^{11}$ takes `11 bit`):

$$
\begin{aligned}
R &= f_r \sum_{q=1}^{Q} \log_2 V_q \quad [\mathrm{bps}], \\
\rho_{\mathrm{comp}} &= \frac{f_s \cdot B_{\mathrm{bit}}}{R}
\end{aligned}
\tag{1-3}
$$

Here $f_r$ is frame rate ($\mathrm{Hz}$), $Q$ is the number of codebook layers, $V_q$ is the vocabulary size of layer $q$, $f_s$ and $B_{\mathrm{bit}}$ are the raw PCM sample rate and bit depth, $R$ is the theoretical fixed-length payload bitrate (excluding container headers and entropy-coding gains), and $\rho_{\mathrm{comp}}$ is the compression ratio relative to raw PCM.

> **Quick Hand Arithmetic (Six Representative Speech Tokenizers)**:
>
> - **GLM-4-Voice** (`arXiv:2412.02612`): $12.5\ \mathrm{Hz} \times 1 \times 14\ \mathrm{bit} = \mathbf{175\ \mathrm{bps}}$, compressing `16 kHz / 16-bit` PCM (`256 kbps`) by **`1,463×`**;
> - **Single-Codec**: $23.44\ \mathrm{Hz} \times 1 \times 13\ \mathrm{bit} \approx \mathbf{305\ \mathrm{bps}}$;
> - **Step-Audio Dual-Stream** (`arXiv:2502.11946`): interleaves `16.7 Hz × 10 bit` and `25 Hz × 12 bit` streams for **`467 bps`** total;
> - **NeuCodec**: `50 Hz` single stream with $V_1 = 65{,}536$ (`16 bit`, 8D FSQ implicit grid; see Vol.2 Ch.12 and Vol.3 Ch.17) at **`800 bps`**, a **`320×`** reduction over `16 kHz` PCM;
> - **Mimi** (`arXiv:2410.00037`): $12.5\ \mathrm{Hz} \times 8 \times 11\ \mathrm{bit} = \mathbf{1.1\ \mathrm{kbps}}$, a **`349×`** reduction over `24 kHz / 16-bit` PCM (`384 kbps`);
> - **EnCodec 24 kHz**: $75\ \mathrm{Hz} \times 8 \times 10\ \mathrm{bit} = \mathbf{6.0\ \mathrm{kbps}}$, a **`64×`** reduction over `24 kHz` PCM.

<a name="sec-1-2-3"></a>

### 1.2.3 Quadratic Attention Compute Scaling and the KV-Cache Memory Ledger

Compressing the front-end frame rate simultaneously rewrites two hard hardware budgets: **compute** (dense self-attention FLOPs) and **memory** (incremental KV-cache VRAM).

Standard global dense self-attention compares every pair of positions across length $N$. Computing score dot products $\mathbf{Q}\mathbf{K}^\top$ and weighted value sums $\mathbf{A}\mathbf{V}$ each takes $2 N^2 d_{\mathrm{model}}$ floating-point operations (counting one multiply–accumulate as `2 FLOPs`), totaling $4 N^2 d_{\mathrm{model}}$ per layer. Reducing front-end frame rate from $f_{r,1}$ to $f_{r,2}$ therefore scales per-layer self-attention compute quadratically:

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

Here $N = f_r D$ is the sequence length entering self-attention, $d_{\mathrm{model}}$ is backbone hidden width (commonly `4,096` for 7B–8B models), and $C_{\mathrm{attn}}$ is per-layer dense self-attention FLOPs. Local sliding windows or hybrid linear attention can lower long-sequence complexity from quadratic to linear. Check `10 min` of audio at $d_{\mathrm{model}} = 4{,}096$: `100 Hz` log-Mel (`60,000` frames) burns `58,982 GFLOPs` per layer; halving to `50 Hz` cuts cost to `1/4`; compressing to `12.5 Hz` (`7,500` steps) shrinks compute by **`64×`** down to `922 GFLOPs`, dropping below the FFN–attention crossover $N \sim 6 d_{\mathrm{model}} \approx 24{,}576$ steps so quadratic attention no longer dominates.

Next, audit **streaming KV-cache VRAM**. Picture a 32-layer causal Transformer as a 32-story filing cabinet: to avoid recomputing past features at every new step, each floor stores a fixed-size index card pair for every past token—a **Key** for retrieval and a **Value** carrying content. With grouped-query attention (GQA), where multiple query heads share fewer KV heads, total KV-cache bytes equal the product of seven factors:

$$
\mathrm{VRAM}_{\mathrm{KV}} = 2 L_{\mathrm{lyr}} B n_{\mathrm{kv}} N d_k b_{\mathrm{elem}} \quad [\mathrm{bytes}]
\tag{1-5}
$$

Here the factor `2` accounts for storing both Key and Value, $L_{\mathrm{lyr}}$ is decoder layer count, $B$ is concurrent dialogue batch size, $n_{\mathrm{kv}}$ is cached KV heads per layer, $N$ is accumulated context steps, $d_k$ is per-head dimension, and $b_{\mathrm{elem}}$ is bytes per element (`2 B` for FP16/BF16, `1 B` for INT8). Memory $\mathrm{VRAM}_{\mathrm{KV}}$ converts strictly in binary powers of `1,024` (`KiB`, `MiB`, `GiB`).

> **Quick Hand Arithmetic (Remember the `128 KiB/token` Rule of Thumb)**: Take a standard 7B–8B FP16 backbone with $L_{\mathrm{lyr}} = 32$, $B = 1$, $n_{\mathrm{kv}} = 8$, $d_k = 128$, and $b_{\mathrm{elem}} = 2\ \mathrm{B}$.
>
> - **Per-step unit cost**: $2 \times 32 \times 8 \times 128 \times 2 = 131{,}072\ \mathrm{B} = \mathbf{128\ \mathrm{KiB/token}}$ (equivalently, **every 8 tokens cost exactly `1 MiB`**, effortless to multiply mentally);
> - **10-minute dialogue ledger**: `4 tok/s` text (`2,400` steps) uses only `300.0 MiB`; `12.5 Hz` speech steps (`7,500` steps) use **`937.5 MiB`**; `50 Hz` SSL features (`30,000` steps) use **`3.66 GiB`**; whereas flattened `600 tok/s` EnCodec (`360,000` steps) surges to **`43.95 GiB`**, blowing past a `24 GiB` consumer GPU on KV cache alone;
> - **1-hour call and multi-stream serving**: one `12.5 Hz` stream over an hour (`45,000` steps) consumes **`5.49 GiB`**; scale concurrency to $B = 16$ live sessions and pure KV cache hits **`87.89 GiB`**, exceeding an `80 GiB` datacenter GPU (production serving must also budget model weights and activations, paired with KV quantization or sliding-window eviction).

![Figure 7: Context token explosion curves and quadratic attention compute multiples across audio representations](../figures_en/fig07_ch01_context_token_explosion.png)

Figure 7 distills both hardware ledgers into one engineering law. Multiplying front-end frame rate by 10 slashes duration endurance by 10 and multiplies dense attention compute by 100—flattened `EnCodec 600 Hz` costs **`22,500×`** the attention compute of spoken text. Compressing temporal rate into the `12.5–25 Hz` band without naive codebook flattening is therefore a prerequisite for production long-form audio.

---

<a name="sec-1-3"></a>

## 1.3 Six Architectural Paradigms (Paradigms A–F) and Their Causal Evolution

Modern speech and omni-modal architectures are not six unrelated museum pieces. Push our opening utterance—the sighing sarcastic flight-rebooking request—through each generation, and Paradigms A–F unfold along one clear causal chain: *previous bottleneck → architectural breakthrough → newly introduced trade-off*. The complete 268-repo chronology lives in the [Ecosystem Dashboard](../site_en/ecosystem.html#tab-sota) and [`HB-06 §2.3`](../codes/chapters/ch00/research_en/06_benchmarks_errata_and_licenses.md#sec-2-3), while closed-API live serving baselines are cataloged in [`HB-04 §1`](../codes/chapters/ch00/research_en/04_serving_edge_and_voice_agents.md#sec-1).

![Figure 1-1: Information funnel and causal evolution across six omni-modal architectural paradigms](../figures_en/svg/svg_v3_v1_00_funnel_paradigms.svg)

Figure 1-1 places the information bottleneck funnel and all six paradigms on one unified canvas. The upper zone highlights how a plain-text cascade strips prosody and scene cues at the entrance, while the lower zone traces how successive topologies remove the text choke point, compress first-audio delay, and renegotiate the triangle of acoustic fidelity, full-duplex responsiveness, and text reasoning.

<a name="sec-1-3-1"></a>

### 1.3.1 Tracing Six Paradigms Through One Sarcastic Utterance

- **Paradigm A (Cascaded Pipeline)**: Executes flight rebooking via three serial stages: $\mathbf{x}_{\mathrm{aud}} \xrightarrow{\mathrm{ASR}} \hat{\mathbf{w}}_{\mathrm{in}} \xrightarrow{\mathrm{LLM}} \hat{\mathbf{w}}_{\mathrm{out}} \xrightarrow{\mathrm{TTS}} \mathbf{y}_{\mathrm{aud}}$. Its strengths are near-zero loss in text reasoning, full audit logs of intermediate transcripts and tool calls, and modular hot-swapping. Its hard flaws are two plain-text choke points that wipe out sighs and sarcasm, plus five serial waits that stretch cold-start first audio to `700–1,500 ms` (see [Vol.1 Ch.6–8](06_streaming-asr-core-algorithms.md) and Vol.3 Ch.17, 19–20).
- **Paradigm B (Continuous Encoder + Adapter into Text LLM)**: To fix Paradigm A's acoustic blindness, remove transcription and project continuous encoder frames (such as Whisper or `12.5 Hz` AuT) straight into the LLM (Qwen2-Audio, SALMONN, Audio Flamingo 3). Continuous features avoid discrete quantization distortion and catch both clinking cups and low-pitched sarcasm; the trade-off is text-only output with no direct speech generation (see [Vol.1 Ch.4](04_continuous-audio-encoders-alignment.md) and Vol.2 Ch.10–11).
- **Paradigm C (Single-Stream or Interleaved Discrete AR)**: To give Paradigm B a voice, expand the LLM vocabulary with discrete speech tokens and alternate text and speech prediction inside one causal backbone (e.g., GLM-4-Voice interleaves text and `12.5 Hz` single-codebook speech at `1:2`; Step-Audio interleaves dual streams at `2:3`). Native speech arrives in `300–800 ms` without rebuilding the backbone, yet ultra-low-bitrate single codebooks lose subtle breathiness and timbre, and joint training demands heavy text replay to prevent reasoning decay (see Vol.2 Ch.12 and Vol.4 Ch.25).
- **Paradigm D (Multi-Stream and Temporal–Depth Hierarchical AR)**: To resolve the tension between flat-sounding single codebooks and context-breaking flattened multi-codebooks, models adopt diagonal delay scheduling (MusicGen) or a two-level temporal–depth hierarchy. Moshi summarizes 16 dual-track audio channels plus an inner-monologue text track every `80 ms`, then decodes `Mimi 8-RVQ` layers inside each step via a lightweight depth head. Locking the backbone clock at `12.5 Hz` unlocks native L2 full-duplex and `160–250 ms` first audio; the trade-off is continuous KV consumption during silence and tighter thinking headroom for deep multi-step logic under lockstep speech emission (see Vol.2 Ch.12–13 and Vol.3 Ch.18).
- **Paradigm E (Thinker–Talker Dual-Brain Decoupling)**: To keep lockstep speaking from dragging down deep reasoning, decouple *"thinking in text"* from *"speaking with acoustic awareness"* (Qwen2.5/3/3.5-Omni, Freeze-Omni, LLaMA-Omni 2, and on-device full-duplex MiniCPM-o 4.5). The Thinker (typically a Mixture-of-Experts backbone) focuses on multimodal reasoning with near-zero Voice Tax; the Talker combines Thinker semantics with an acoustic bypass listening directly to raw vocal tone, then streams audio via a causal `Code2Wav` vocoder. This delivers `210–250 ms` first audio alongside L1 or L2-TDM duplex, at the cost of dual-backbone KV scheduling and precise played-audio rollback when users barge in (see Vol.2 Ch.12–13 and Vol.3 Ch.18, 21).
- **Paradigm F (Tokenizer-Free Continuous Latents and Diffusion/Flow)**: To overcome discrete quantization loss and autoregressive limits on local editing, models evolve continuous compressed latents (`VAE`) or Mel spectrograms via flow matching (MELLE, F5-TTS, VibeVoice, VoxCPM2) or iteratively unmask whole sequences via discrete diffusion (MaskGCT, DIFFA-2). Synthesis quality and local word editing reach podcast grade; the trade-off is upfront duration prediction for non-autoregressive utterances and higher per-chunk compute for multi-step streaming denoising (see Vol.3 Ch.17 and Vol.6 Ch.35).

<a name="sec-1-3-2"></a>

### 1.3.2 Signal Topologies and Side-by-Side Contract Comparison

![Figure 94: Signal topologies and rate contracts across all six architectural paradigms A to F](../figures_en/fig94_concept_six_paradigms_io.png)

The top row of Figure 94 progressively dismantles Paradigm A's dashed red text choke point, moving through Paradigm B's continuous auditory encoder into Paradigm C's single-stream interleaved speaking. The bottom row compares three advanced topologies side by side: Paradigm D's temporal–depth hierarchy, Paradigm E's (Qwen3-Omni) Thinker semantic pathway paired with a direct acoustic bypass into the Talker, and Paradigm F's continuous latent flow matching and diffusion denoising. Closer native full-duplex and quantization-free fidelity come with steeper state-scheduling and anti-forgetting costs.

| Dimension | Paradigm A: Cascade | Paradigm B: Encoder + Adapter | Paradigm C: Single-Stream AR | Paradigm D: Multi-Stream / Temporal–Depth | Paradigm E: Thinker–Talker | Paradigm F: Continuous / Diffusion |
|---|---|---|---|---|---|---|
| **Typical I/O** | $\mathcal{S} \to \mathcal{S}$ | $\mathcal{A}, \mathcal{T} \to \mathcal{T}$ | $\mathcal{S}, \mathcal{T} \to \mathcal{S}, \mathcal{T}$ | $\mathcal{S}^{(\mathrm{usr})} \leftrightarrow \mathcal{S}^{(\mathrm{sys})}, \mathcal{T}$ | $\mathcal{T}, \mathcal{A}, \mathcal{I}, \mathcal{V} \to \mathcal{T}, \mathcal{S}$ | $\mathcal{A}, \mathcal{T} \to \mathcal{A}, \mathcal{T}$ |
| **10-min Backbone Steps** | `~2,400` | `~7,500` | `~7,500` | `~7,500` | `~7,500` | Chunk- and step-dependent |
| **Paralinguistic Fidelity** | Lost at text gate | Input side only | Capped by single codebook | High (multi-codebook dual track) | High (continuous ear + multi-codebook) | Highest (no quantization loss) |
| **Text Reasoning Retention** | **Near-zero loss** | Robust | Requires heavy text replay | Constrained by lockstep clock | **Near-zero loss (decoupled)** | Depends on frozen backbone |
| **Cold-Start TTFA** | `700–1,500 ms` | N/A | `300–800 ms` | **`160–250 ms`** | **`210–250 ms`** | `150 ms` (chunked) to `> 1 s` |
| **Native Full-Duplex** | External L0 cut only | No | Needs TDM interleaving L2 | **Native L2** | **L1 or L2-TDM** | Active frontier |
| **Primary Deep-Dive Chapters** | [Vol.1 Ch.6–8](06_streaming-asr-core-algorithms.md), Vol.3 Ch.17, 19 | [Vol.1 Ch.4](04_continuous-audio-encoders-alignment.md), Vol.2 Ch.10–11 | Vol.2 Ch.12, Vol.4 Ch.25 | Vol.2 Ch.12–13, Vol.3 Ch.18 | Vol.2 Ch.12–13, Vol.3 Ch.18, 21 | Vol.3 Ch.17, Vol.6 Ch.35 |

<a name="sec-1-3-3"></a>

### 1.3.3 Case-01: Cross-Cutting Walkthrough of Real Speech Across All Six Paradigms

Sending one controlled set of real recordings through all six pipelines exposes their behavioral divergence immediately. Lower your playback volume and audition three matched pairs. First, compare same-text sarcasm [sarcasm_zh_ironic.wav](../assets/audio/v2/scenes/sarcasm_zh_ironic.wav) (`3.14 s`, $f_0 = 139\ \mathrm{Hz}$) against [sarcasm_zh_sincere.wav](../assets/audio/v2/scenes/sarcasm_zh_sincere.wav) (`1.22 s`, $f_0 = 303\ \mathrm{Hz}$). Second, compare same-text emotion [emo_same_text_neutral.wav](../assets/audio/v2/scenes/emo_same_text_neutral.wav) (`3.24 s`) against [emo_same_text_angry.wav](../assets/audio/v2/scenes/emo_same_text_angry.wav) (`2.09 s`). Third, compare progressive cafe noise across [hero_zh_cafe_clean_3200ms.wav](../assets/audio/v2/hero/hero_zh_cafe_clean_3200ms.wav) (clean), [hero_cafe_mix_snr10db.wav](../assets/audio/v2/hero/hero_cafe_mix_snr10db.wav) (`+10 dB`), and [hero_cafe_mix_snr5db.wav](../assets/audio/v2/hero/hero_cafe_mix_snr5db.wav) (`+5 dB`). You can also audition our two book-wide bilingual golden anchors (`golden_bundle`, shared export gain `0.961442`): Mandarin dual-speaker continuous reading [golden_zh_multi.ogg](../assets/audio/real_bench/part1/golden_bundle/golden_zh_multi.ogg) (`7.21 s`, Public Domain Mark 1.0) and English two-speaker meeting dialogue [golden_en_meeting.ogg](../assets/audio/real_bench/part1/golden_bundle/golden_en_meeting.ogg) (`7.21 s`, light reverberation and turn overlap), contrasting multi-talker pacing and paralinguistic fidelity across paradigms.

| Paradigm | Backbone Input | Same-Text Sarcasm and Anger | `+5 dB` Cafe Noise Mid-Sentence Self-Correction | Output and Core Trade-Off |
|---|---|---|---|---|
| **Paradigm A (Cascade)** | Plain text (`~12 tok`) | Text gate strips `139 Hz` pitch drop, sigh, and `360 ms` pause, misreading sarcasm as praise | Heavy noise raises errors and silence wait, risking premature cut during a hesitation pause | Zero text Voice Tax, but paralinguistics lost and `700–1,500 ms` delay |
| **Paradigm B (Encoder + Adapter)** | `12.5 Hz` continuous features | Preserves $f_0$ drop and breathy sigh cleanly, catching sarcasm and anger | Hears primary speech alongside clinking dishes and background voices | Text output only; cannot speak an empathetic reply directly |
| **Paradigm C (Single-Stream AR)** | `12.5 Hz` single-stream tokens | Retains broad intonation and replies aloud, but low-bitrate single codebook coarsens soft sighs | Coarse discrete quantization is vulnerable to `+5 dB` background chatter | Native voice in `300–800 ms`; needs text replay to prevent decay |
| **Paradigm D (Multi-Stream / Temporal–Depth)** | Dual-track `12.5 Hz × 8` | 8 codebook layers preserve $f_0$ contour and pause cadence, responding within `~200 ms` | Pivots natively mid-sentence without waiting for a silence timeout | Best full-duplex feel, but lockstep timing limits long reasoning |
| **Paradigm E (Thinker–Talker)** | Continuous ear + multi-codebook mouth | Thinker reads sarcasm cleanly for near-zero-tax tool calls; Talker responds empathetically | Balances noise robustness, mid-utterance pivots, and strict validation | Strongest overall balance; dual KV and barge-in rollback add complexity |
| **Paradigm F (Continuous / Diffusion)** | Continuous VAE or Mel flow | Skips codebooks to keep breathiness and vibrato; top naturalness for local word edits | Multi-step denoising restores fine detail, though per-chunk compute and duration control tighten | Podcast-grade quality benchmark; steeper ultra-low-latency streaming bar |

<a name="sec-1-3-4"></a>

### 1.3.4 Compact Foundation Prototype Cards: AudioLM and Spirit-LM

- **AudioLM (`arXiv:2209.03143`, Hierarchical Semantic–Acoustic Speech Pioneer)**: Combines frozen self-supervised `25 Hz` coarse semantic tokens with SoundStream `50 Hz` RVQ acoustic tokens, generating speech in three cascaded stages—semantic AR → coarse acoustics → fine acoustic refinement. It first demonstrated coherent, speaker-consistent speech continuation without text transcripts. **Falsifiable failure boundary**: three-stage serial latency is high and lacking text-vocabulary alignment leaves almost no open-domain factual QA or logical reasoning capability (see [`HB-01 §2`](../codes/chapters/ch00/research_en/01_codecs_and_tokenizers.md#sec-2)).
- **Spirit-LM (`arXiv:2402.05755`, Word-Level Interleaved Speech–Text Representative)**: Expands a Llama 2 text backbone with discrete speech units and continues pretraining on word-aligned interleavings of text words and `25 Hz` speech tokens; the Expressive variant additionally inserts discrete $f_0$ and style tokens to preserve sarcastic intonation. **Falsifiable failure boundary**: offline interleaved sequences remain asynchronous and turn-based; native full-duplex and live barge-in require Vol.3 Ch.18 dual-stream architectures (see [`HB-04 §1`](../codes/chapters/ch00/research_en/04_serving_edge_and_voice_agents.md#sec-1)).

---

<a name="sec-1-4"></a>

## 1.4 Real-Time Metrics, Cascade Information Bottlenecks, and the "Voice Tax"

Shipping a speech foundation model onto live calls requires clearing three hard walls simultaneously: the **time wall** of real-time throughput and latency, the **information funnel** imposed by plain-text narrow gates, and the **Voice Tax wall** where models hear every word cleanly yet suffer steep reasoning drops.

<a name="sec-1-4-1"></a>

### 1.4.1 Hop-Normalized RTF, the Window-Length Trap, and Causal TTFA

Picture streaming inference as a steady conveyor belt: one new audio chunk arrives every hop interval $D_{\mathrm{hop}}$, and each processing step takes wall-clock time $T_{\mathrm{proc}}$. Whenever processing runs slower than arrival, unfinished frames pile up in the queue without bound. Therefore, the **only valid denominator** for sustainable real-time throughput is the **newly added hop duration $D_{\mathrm{hop}}$**:

$$
\begin{aligned}
\mathrm{RTF} &= \frac{T_{\mathrm{proc}}}{D_{\mathrm{hop}}}, \\
\mathrm{RTFx} &= \frac{1}{\mathrm{RTF}} = \frac{D_{\mathrm{hop}}}{T_{\mathrm{proc}}}
\end{aligned}
\tag{1-6}
$$

Here $D_{\mathrm{hop}} > 0$ is the incremental hop advance between consecutive steps (`ms`), $T_{\mathrm{proc}}$ is wall-clock compute per step (`ms`), $\mathrm{RTF}$ is the Real-Time Factor (sustainable requires $\le 1$, and production multi-stream serving typically targets $\le 0.5$), and $\mathrm{RTFx}$ is real-time throughput speed (must be $\ge 1\times$).

The most insidious accounting bug in engineering reports is dividing by the overlapping **analysis window length** $D_{\mathrm{win}}$ to report a bogus $\mathrm{RTF}_{\mathrm{fake}} = T_{\mathrm{proc}} / D_{\mathrm{win}}$. Whenever windows overlap ($D_{\mathrm{win}} > D_{\mathrm{hop}}$), that error systematically understates load and hides unbounded queue backlog:

$$
\begin{aligned}
\frac{\mathrm{RTF}_{\mathrm{true}}}{\mathrm{RTF}_{\mathrm{fake}}} &= \frac{D_{\mathrm{win}}}{D_{\mathrm{hop}}}, \\
\Delta_{\mathrm{q}}(D) &= D \cdot \max\!\left(0,\; \mathrm{RTF}_{\mathrm{true}} - 1\right)
\end{aligned}
\tag{1-7}
$$

Here $D_{\mathrm{win}}$ is the analysis window duration, $D$ is continuous streaming duration (`s`), and $\Delta_{\mathrm{q}}(D)$ is the irreducible queue lag accumulated after $D$ seconds of streaming.

> **Quick Hand Arithmetic (Window Trap vs. Alternating Step Times)**: Consider a `16 kHz` front-end with $D_{\mathrm{win}} = 25\ \mathrm{ms}$, $D_{\mathrm{hop}} = 10\ \mathrm{ms}$, and measured $T_{\mathrm{proc}} = 12\ \mathrm{ms}$. Normalized by hop, $\mathrm{RTF}_{\mathrm{true}} = 12 / 10 = \mathbf{1.20} > 1$ (cannot keep up), accumulating $60 \times 0.20 = \mathbf{12.0\ \mathrm{s}}$ of lag over `60 s`. Dividing by the `25 ms` window reports a deceptive $\mathrm{RTF}_{\mathrm{fake}} = \mathbf{0.48} < 1$, understating load by **`2.5×`**. Conversely, if step compute alternates between `15 ms` and `4 ms`, average load is $\overline{\mathrm{RTF}} = 0.95 \le 1$, so the queue cycles bounded between `0` and `5 ms` without diverging.

Streaming claims must also distinguish **`streaming`** from **`strictly causal`** (only zero future lookahead, $N_{\mathrm{look}} = 0$, qualifies as strictly causal). Steady-state algorithmic latency and end-to-end Time-to-First-Audio lower bounds are:

$$
\begin{aligned}
L_{\mathrm{alg}} &= (1 + N_{\mathrm{look}})\, D_{\mathrm{hop}}, \\
L_{\mathrm{TTFA}} &= L_{\mathrm{alg}} + T_{\mathrm{proc}} + L_{\mathrm{net}}
\end{aligned}
\tag{1-8}
$$

Here $N_{\mathrm{look}} \ge 0$ is future lookahead frames, $D_{\mathrm{hop}}$ is steady-state hop size, $L_{\mathrm{net}}$ is round-trip network plus jitter buffer, and $L_{\mathrm{alg}}$ and $L_{\mathrm{TTFA}}$ are the algorithmic and end-to-end first-audio latency lower bounds. For a `12.5 Hz` system ($D_{\mathrm{hop}} = 80\ \mathrm{ms}$, $T_{\mathrm{proc}} = 35\ \mathrm{ms}$, $L_{\mathrm{net}} = 60\ \mathrm{ms}$), strictly causal TTFA is **`175 ms`**; adding `3` lookahead frames adds `240 ms` and jumps total TTFA to **`415 ms`** (cold-starting frame 0 without zero-padding adds $D_{\mathrm{win}} - D_{\mathrm{hop}}$).

<a name="sec-1-4-2"></a>

### 1.4.2 Human 200 ms Turn Gaps and the Machine V2V Latency Waterfall

Stivers et al. (2009) showed across ten languages that natural human turn gaps cluster tightly around **`200 ms`**. Levinson (2016) noted that planning an utterance in the human brain takes over `600 ms`, so speakers hit `200 ms` only by starting speech planning roughly `400 ms` early while still listening. By contrast, a Paradigm A cascade stacks five delays serially:

$$
L_{\mathrm{V2V}}^{\mathrm{casc}} = L_{\mathrm{VAD/EOT}} + L_{\mathrm{ASR}} + L_{\mathrm{LLM}} + L_{\mathrm{TTS}} + L_{\mathrm{net}}
\tag{1-9}
$$

Here the five terms denote silence endpointing, ASR finalization, LLM first-token delay, TTS first-chunk synthesis, and round-trip network buffering. Compare three standard budgets: a classic cascade totals $300 + 200 + 350 + 220 + 80 = \mathbf{1{,}150\ \mathrm{ms}}$ (widening endpointing to `650 ms` in noise pushes total latency to **`1,500 ms`**, with endpointing alone claiming **`43.33%`**); a streaming optimized cascade totals `150 + 100 + 140 + 100 + 60 = 550 ms` (`2.09×` faster, or `370–410 ms` with speculative pre-generation); and native full-duplex S2S takes `80 + 100 + 60 = 240 ms` on-server plus `80 ms` network for **`320 ms`** total (**`3.59×`** speedup; see Vol.3 Ch.19).

![Figure 1-SVG: Voice-to-Voice latency waterfall comparing cascade and full-duplex routes](../figures_en/svg/svg_ch01_v2v_waterfall.svg)

Figure 1-SVG aligns all four timelines on one millisecond ruler: removing silence wait and text handoffs brings native full-duplex back into the natural human conversational zone. You can also audition the contrast directly in [Browser Lab 4](../assets/readme/lab/lab04_duplex_latency_bargein.html?lang=en).

<a name="sec-1-4-3"></a>

### 1.4.3 Data Processing Inequality: Why 0% WER Still Erases 81.13% of Intent Information

Return now to our two character-for-character identical Mandarin clips and compute plain-text information loss to two decimal places. State the scope boundary upfront: the exact **`81.13%`** loss below comes from a **`[Teaching Synthetic Example · 25% Irony Binary Symmetric Channel]`** designed as a minimal hand-calculable ceiling model for cascaded text bottlenecks, not a claim that every real-world corpus has an exact `25%` irony rate.

Let $Y$ be the speaker's true intent, $X$ be the full acoustic waveform, and $\hat{W}$ be the plain-text ASR transcript. Because the recognizer operates solely on sound and cannot read the speaker's mind directly, they form a Markov chain $Y \to X \to \hat{W}$. Shannon entropy $H(Y)$ measures total uncertainty about intent before listening, conditional entropy $H(Y \mid \hat{W})$ measures remaining uncertainty after reading the transcript, and their difference is the preserved mutual information $I(Y; \hat{W})$. The **Data Processing Inequality (DPI)** guarantees that no deterministic or randomized bottleneck can ever create mutual information:

$$
\begin{aligned}
H(Y) &= -\sum_{y} P(y)\log_2 P(y), \\
I(Y; \hat{W}) &= H(Y) - H(Y \mid \hat{W}) \le I(Y; X)
\end{aligned}
\tag{1-10}
$$

Here $H(Y)$ is the Shannon entropy of true intent (`bit`), $H(Y \mid \hat{W})$ is conditional entropy given the text transcript, and $I(Y; X)$ and $I(Y; \hat{W})$ are the mutual information retained by full audio versus plain text.

In our `[Teaching Synthetic Example · 25% Irony Binary Symmetric Channel]`, let literal polarity be balanced $W \in \{0, 1\}$, and let an independent irony indicator $S \in \{0, 1\}$ flip literal polarity with probability $p_{\mathrm{irony}} = 0.25$, so true intent obeys XOR: $Y = W \oplus S$ (`0` when literal and irony match, `1` when they differ).

> **Quick Hand Arithmetic (Noiseless `0% WER` vs. Realistic Noisy Channel)**:
>
> - **Ideal noiseless case (`[Teaching Synthetic Example · 25% Irony Binary Symmetric Channel]`)**: Positive and negative true intents are balanced, so prior entropy is $H(Y) = \mathbf{1.0\ \mathrm{bit}}$. Hearing full audio $X = (W, S)$ separates sincere praise from sighing sarcasm immediately, preserving full mutual information $I(Y; X) = \mathbf{1.0\ \mathrm{bit}}$ (`100%` theoretical accuracy). Once compressed to error-free text $\hat{W} = W$, however, polarity still flips with probability `0.25`, leaving conditional entropy $H_2(0.25) = -(0.25\log_2 0.25 + 0.75\log_2 0.75) \approx \mathbf{0.811278\ \mathrm{bit}}$. Plain text retains only $I(Y; \hat{W}) \approx \mathbf{0.188722\ \mathrm{bit}}$—**permanently erasing `81.13%` of intent information** and hard-capping any text-only LLM at **`75%`** accuracy. At `50%` irony, text mutual information drops all the way to `0.0 bit`.
> - **Realistic noisy channel ($\epsilon_a = 0.10,\ \epsilon_w = 0.05$)**: Even with a `10%` acoustic sarcasm error rate and a `5%` ASR error rate, computing posteriors from the 2×2 joint table below shows the full-audio channel still retains **`0.601 bit`**, while plain text drops further to **`0.151 bit`**—full audio retains nearly **`4×`** more intent information. Only a semi-cascade with a dedicated prosody/acoustic bypass can break the single-channel text ceiling.

| True Irony $S$ vs. Acoustic Detector $A$ | Predicted Ironic $A = 1$ | Predicted Sincere $A = 0$ | Row Total (Prior) |
|---|---:|---:|---:|
| **True Ironic $S = 1$** | $0.25 \times 0.90 = \mathbf{0.225}$ | $0.25 \times 0.10 = 0.025$ | $0.250$ |
| **True Sincere $S = 0$** | $0.75 \times 0.10 = 0.075$ | $0.75 \times 0.90 = 0.675$ | $0.750$ |
| **Column Total (Marginal)** | $P(A=1) = \mathbf{0.300}$ | $P(A=0) = \mathbf{0.700}$ | $1.000$ |

<details>
<summary>Full Derivation: DPI Chain-Rule Proof and Noisy-Channel Bayesian Verification (ε_a = 0.10, ε_w = 0.05)</summary>

Applying the mutual-information chain rule to $I(Y; X, \hat{W})$ in both orders yields the identity:

$$
I(Y; X) + I(Y; \hat{W} \mid X) = I(Y; \hat{W}) + I(Y; X \mid \hat{W})
$$

By the Markov chain $Y \to X \to \hat{W}$, $Y$ and $\hat{W}$ are conditionally independent given $X$, so $I(Y; \hat{W} \mid X) = 0$. Since conditional mutual information is always non-negative ($I(Y; X \mid \hat{W}) \ge 0$), it follows directly that $I(Y; \hat{W}) = I(Y; X) - I(Y; X \mid \hat{W}) \le I(Y; X)$.

For the noisy channel: the net flip probability of the plain-text channel is the XOR of two independent flips, $p_{\mathrm{eff}} = 0.25 \times 0.95 + 0.75 \times 0.05 = 0.275$, giving $I(Y; \hat{W}) = 1 - H_2(0.275) \approx 0.151452\ \mathrm{bit}$. In the acoustic channel, the table marginals yield posteriors $P(S=1 \mid A=1) = 0.225 / 0.300 = 0.75$ and $P(S=1 \mid A=0) = 0.025 / 0.700 = 1/28$, weighted conditional entropy $H(S \mid A) = 0.30\,H_2(0.75) + 0.70\,H_2(1/28) \approx 0.398983\ \mathrm{bit}$, and retained mutual information $I(Y; X) = 1 - H(S \mid A) \approx 0.601017\ \mathrm{bit}$.

</details>

![Figure 1-SVG-2: Data Processing Inequality and sarcasm prosody information funnel](../figures_en/svg/svg_ch01_dpi_prosody_funnel.svg)

Figure 1-SVG-2 turns this information-theoretic ledger into a visual funnel: full audio enters on the left carrying `1.00 bit` of true intent, collides with the red ASR text slit in the middle, and loses prosody and paralinguistics outside the slit—leaving less than a quarter of usable intent information on the far side in both noiseless and noisy regimes.

Use the embedded micro-simulator below to sweep irony prior $p_{\mathrm{irony}}$, acoustic detector error, and ASR word error rate, watching mutual information curves and the "Audio-Blind" text-only cutoff update live:

<div class="sim-embed-card" data-sim-src="../assets/readme/lab/sim17_audio_reasoning_sarcasm.html?embed=1&amp;tab=sarcasm&amp;lang=en" data-sim-title="Sim-17 Audio Sarcasm Reasoning and Audio-CoT / SARSteer Simulator">
  <div class="sim-embed-bar">
    <div class="sim-embed-info">
      Micro-Simulator: Sim-17 Audio Sarcasm Reasoning and Audio-Blind Truncation Lab
      <span class="sim-embed-sub">Load on demand · Adjust irony prior and acoustic/text error rates to compare sincere praise vs. sighing sarcasm pitch contours, mutual information decay, and reasoning divergence</span>
    </div>
    <div class="sim-embed-actions">
      <button type="button" class="sim-activate-btn" aria-expanded="false">Expand Interactive Micro-Simulator</button>
      <a href="../assets/readme/lab/sim17_audio_reasoning_sarcasm.html?tab=sarcasm&amp;lang=en" target="_blank" rel="noopener">Open in New Window</a>
    </div>
  </div>
  <div class="sim-embed-stage"></div>
</div>

<a name="sec-1-4-4"></a>

### 1.4.4 The "Voice Tax" Phenomenon: Dual VoiceBench and VERA Evidence and Mechanism

If native speech models both preserve sarcastic tone and compress latency to `320 ms`, why do financial compliance desks, medical triage, and complex multi-step reasoning still lean on cascades or dual-brain decoupling? The culprit is the **"Voice Tax"**: ask a native voice model the exact same instruction or reasoning problem in clear speech instead of equivalent text, and task accuracy and safety guardrails frequently drop sharply. Denoting text-input score as $A_{\mathrm{text}}$ and equivalent voice-input score as $A_{\mathrm{voice}}$, the absolute drop and relative Voice Tax are:

$$
\begin{aligned}
\Delta_{\mathrm{tax}} &= A_{\mathrm{text}} - A_{\mathrm{voice}} \quad [\mathrm{pp}], \\
\eta_{\mathrm{tax}} &= \frac{\Delta_{\mathrm{tax}}}{A_{\mathrm{text}}}
\end{aligned}
\tag{1-11}
$$

Here $A_{\mathrm{text}} > 0$ and $A_{\mathrm{voice}}$ are accuracy or pass rates measured under identical tasks and graders for plain-text versus native-speech prompts, $\Delta_{\mathrm{tax}}$ is the absolute drop in percentage points (`pp`), and $\eta_{\mathrm{tax}}$ is the relative degradation fraction. When comparing published Voice Tax figures, **always keep instruction-following and safety protocols separate from multi-step academic reasoning protocols**:

| Benchmark and Primary Source | Protocol Focus and Scope | Representative Controlled Results | Core Diagnostic Finding |
|---|---|---|---|
| **VoiceBench** (`arXiv:2410.17196`) | Open instruction following, general QA, and safety refusal | `LLaMA-Omni`: IFEval **`-54.66 pp`**, AdvBench **`-86.73 pp`** | Lightweight voice alignment severely erodes format constraints and refusal guardrails |
| **VERA** (`arXiv:2509.26542`) | `2,931` complex reasoning items across 5 tracks (math, science, retrieval, etc.) | Competition math **`-68.7 pp`** (`74.8% → 6.1%`, relative tax `91.8%`); macro average **`54.0% → 11.3%`** (`-42.7 pp`) | Short spoken responses and acoustic representation drift break multi-step logic chains |
| **S2SBench** (`arXiv:2505.14438`) | Plausible vs. implausible continuation perplexity gap $\Delta\mathrm{PPL}$ for speech vs. text | Stage-by-stage attribution across pretraining, alignment, and SFT | Pinpoints whether intelligence degrades during acoustic projection or speech SFT |
| **Big-Bench Audio and S2S** (`arXiv:2512.23808`) | Two-stage split of listening-input loss plus speaking-output loss | GPT-4o listening input drops `-26.0 pp` (`92.0% → 66.0%`); 7B models lose another `0.6–12.7 pp` when switching to speech output | Voice Tax compounds across both the listening and speaking interfaces |

Why does speaking the exact same question trigger such a dramatic drop? Beyond short-turn spoken training data diluting long-chain logic, mechanistic studies (`arXiv:2510.12116`; Hsu et al., `arXiv:2603.01502`) expose a crisp geometric root cause: **directional alignment does not imply functional equivalence**. Even when projected audio vectors point in the exact same direction as text embeddings (cosine similarity `1.0`), shrinking the hidden-state norm relative to text shrinks classifier logits and causes multi-step confidence to collapse multiplicatively.

> **Quick Hand Arithmetic (How Norm Shrinkage Collapses 5-Step Reasoning)**: Let the classifier weight difference between the right and wrong choice be $[1, 0]^\top$. Suppose the text hidden state is a length-`10` vector $[10, 0]^\top$, while the speech hidden state points in the identical direction with `10×` smaller norm, $[1, 0]^\top$—exact cosine similarity **`1.0`**. Under binary logistic probability $1 / (1 + e^{-\Delta z})$, single-step accuracy is **`99.995%`** for text versus **`73.1%`** for speech. Across **`5`** consecutive reasoning steps, text holds steady at $0.99995^5 \approx \mathbf{99.98\%}$, while speech plunges to $0.731^5 \approx \mathbf{20.9\%}$!

![Figure 8: Voice Tax gaps on VERA and Big-Bench Audio plus S2T versus S2S speech-output degradation](../figures_en/fig08_ch01_voice_tax_gap.png)

The right panel of Figure 8 reveals the engineering way out: switching output from text to speech drops tightly coupled single-stream `MiMo-Audio 7B` by `-12.7 pp` and `Kimi-Audio 7B` by `-8.4 pp`, whereas Thinker–Talker decoupled `Qwen2.5-Omni 7B` dips by only **`-0.6 pp`**. Combining dual-brain decoupling, inner-monologue text drafts, and audio reinforcement learning (such as TARS, `arXiv:2601.05543`; see Vol.2 Ch.14 and Vol.4 Ch.25–26) to hold low latency, rich prosody, and sharp reasoning simultaneously forms the central arc of the book's second half. Notably, Voice Tax does not make native speech inferior everywhere—in emotional companionship, sarcasm detection, and fast-paced casual chat, native audio channels surpass text cascades cleanly.

<a name="sec-1-4-5"></a>

### 1.4.5 Four Audio Evaluation Red Lines, the Eight-Element Contract, and Four-Layer Licensing

Every quantitative claim in this book adheres to an **eight-element reporting contract**: dataset and split, acoustic condition, algorithm with causal/lookahead setup, metric definition and direction, matched baseline, aggregation and seeds, compute/concurrency latency context, and primary citation. On top of that contract, four audio evaluation red lines apply unconditionally:

1. **Never compare raw absolute MOS across different listening panels**: Panelist calibration and playback gear shift absolute MOS by `0.3–0.6` points; compare only within matched blind tests, CMOS, or MUSHRA with confidence intervals.
2. **Proxy metrics never replace human blind listening**: `UTMOS`, `FAD`, and `Whisper` or audio-LLM judges serve only as screening aids; always distinguish `SIM-o` from `SIM-r` and lock text normalization across systems.
3. **Separate `streaming`, `strictly causal`, and measured real-time strictly**: Always disclose lookahead frames $N_{\mathrm{look}}$, hardware SKU, concurrent stream count, and **hop-normalized** `RTF` using $D_{\mathrm{hop}}$.
4. **Run artifact probes unconditionally**: Denoising, quantization, and low-bitrate codecs must be audited for sigh erasure, tonal $f_0$ distortion, and high-frequency fricative smearing.

| Core Metric and Direction | Physical Meaning and Typical Range | Mandatory Cross-Paper Pitfalls |
|---|---|---|
| **`WER / CER / MER`** ($\downarrow$, `%`) | Word / character / code-switched error rate; clean `< 2%–4%`, far-field `5%–15%` | Normalizer drift shifts `2–4 pp` (`10+ pp` on numbers/abbreviations); never use space-split `WER` on Chinese |
| **Hop-Normalized `RTF` / `RTFx`** ($\downarrow$ / $\uparrow$) | $T_{\mathrm{proc}} / D_{\mathrm{hop}}$; sustainable `<= 1.0`, production `<= 0.5` | Dividing by window $D_{\mathrm{win}}$ hides backlog, or omitting $N_{\mathrm{look}} > 0$ |
| **`MOS / CMOS` vs. `UTMOS`** ($\uparrow$) | Human blind naturalness vs. neural proxy `UTMOS` | Never subtract raw `MOS` across panels; `UTMOS > 4.1` saturates easily |
| **`SIM-o` vs. `SIM-r`** ($\uparrow$, `[-1, 1]`) | Similarity to original reference (`SIM-o`) vs. vocoded reference (`SIM-r`); `>= 0.70` strong | Codec coloration inflates `SIM-r`; zero-shot cloning must report `SIM-o` |

Open-source selection must also clear **four-layer weakest-link license screening** (`L1` code, `L2` weights, `L3` dataset inheritance, and `L4` runtime dependencies); full ledgers live in the [Ecosystem Dashboard](../site_en/ecosystem.html#tab-license), Vol.5 Ch.31, and [`HB-06 §3`](../codes/chapters/ch00/research_en/06_benchmarks_errata_and_licenses.md#sec-3).

---

<a name="sec-1-5"></a>

## 1.5 Chapter Summary, Architecture Selection Starting Points, and Practice

<a name="sec-1-5-1"></a>

### 1.5.1 Core Anchors and Production Baseline Selection

This chapter established four quantitative pillars. First, modality domains and L0–L3 tiers separate five system classes cleanly. Second, the `6,000×` rate gap, quadratic $O(N^2)$ attention scaling, and `128 KiB/token` KV-cache unit cost lock `12.5 Hz` as the streaming inflection point. Third, Paradigms A–F and the `Case-01` real-audio walkthrough trace the causal evolution of modern architectures. Finally, hop-normalized `RTF`, `V2V` waterfalls, the `81.13%` intent loss in `[Teaching Synthetic Example · 25% Irony Binary Symmetric Channel]`, and dual `VoiceBench`/`VERA` Voice Tax measurements frame the fidelity–latency–intelligence trilemma. Use the table below to pick an initial production baseline (the complete decision tree appears in Vol.5 Ch.31):

| Production Scenario | Recommended Starting Paradigm | Core Engineering Rationale | Acceptance Gate |
|---|---|---|---|
| **High-compliance finance/medical QA and tool chains** | Paradigm A (Cascade) or Paradigm E (frozen Thinker) | Near-zero Voice Tax, full text audit trail, fast frontier-LLM swaps | Drop vs. text `< 2 pp`, end-to-end auditable |
| **Long-recording QA and multi-event audio search** | Paradigm B (Continuous encoder + adapter) | Preserves environmental cues and music without quantization loss; `12.5 Hz` fits long calls | 10 min input `<= 7,500` steps, no text-first bottleneck |
| **Low-latency companion chat with natural barge-in** | Paradigm D (Temporal–depth L2 full-duplex) | `160–250 ms` first audio approaches the `200 ms` human turn gap | Measured V2V `<= 350 ms`, backchannels do not trigger false cutoffs |
| **On-device live audio–visual multimodal assistant** | Paradigm E (Thinker–Talker TDM) | Synchronizes audio, video, and text while decoupling reasoning and memory bandwidth | Hop-normalized `RTF <= 0.8`, zero A/V drift |
| **Podcast-grade high-fidelity synthesis and local editing** | Paradigm F (Continuous latents and diffusion) | Eliminates low-bitrate quantization artifacts; bidirectional context supports seamless edits | Zero splice clicks, consistent speaker timbre and prosody |

We now understand why raw waveforms must be compressed out of the tens-of-kilohertz range without discarding paralinguistics through plain text. That brings the first practical obstacle in real code into focus: how are raw digital audio files packaged and resampled, how do dual-oscillator clock drift and hard clipping silently wreck accuracy, and what hidden traps lurk inside STFT squared-COLA and 128-Mel filterbanks? In [Chapter 2 (Digital Audio Containers, Hardware Clock Drift, and Classical Acoustic Features)](02_audio-io-physics-classical-features.md), we walk through every physical checkpoint from microphone voltage to neural tensor with hand-calculable, code-verified tools.

<a name="sec-1-5-2"></a>

### 1.5.2 Companion Micro-Toy and Core Exercises (Quick Problem Overview)

- **10-Second Audible Sarcasm Micro-Toy (`toy13`)**: From the repo root, run `.venv/bin/python scripts/omni_lab.py toy 13` to compare full-audio detection against Audio-Blind plain-text truncation on the chapter's two opening recordings (supports `--in your_voice.wav` and `--student` fill-in verification).
- **Offline Kernel Verification**: Run `.venv/bin/python scripts/omni_lab.py run ch01 --list` or invoke `codes/chapters/ch01/core/rate_mismatch.py` directly to reproduce every rate, VRAM, latency, and mutual-information example; check student solutions with `.venv/bin/python scripts/omni_lab.py check ch01`.
- **Full Step-by-Step Solutions and All 12 Exercises**: See the standalone workbook [Chapter 1 Exercise Workbook (E01-01 – E01-12)](../exercises_en/ex01_problem-definition.md#e01-01). Work through the five core prompts below with pen and paper first, then verify against the workbook hints and answers.

<a id="q-e01-01"></a>

1. **Core Problem 1 (maps to `E01-02` · Rate Ladder)**: Using `4 tok/s` spoken text as baseline, apply Equation `(1-1)` to compute sequence lengths for `60 s` and `600 s` of audio across six tiers—`24 kHz` raw PCM, `100 Hz` log-Mel, `50 Hz` SSL, flattened `75 Hz × 8` EnCodec, `12.5 Hz × 8` Mimi (both temporal steps and flattened total), and text—and compute each tier's multiple relative to text.

<a id="q-e01-02"></a>

2. **Core Problem 2 (maps to `E01-06` · GQA KV-Cache Budget)**: For a single-stream FP16 (`2 B`) backbone with `32` layers, $n_{\mathrm{kv}} = 8$, and $d_k = 128$, use Equation `(1-5)` and binary units to compute the per-token KV cost, `10 min` memory footprint at `4 tok/s`, `12.5 Hz`, `50 Hz`, and `600 tok/s`, and maximum continuous minutes fitting inside a `24 GiB` pure-KV budget at `12.5 Hz` versus `600 tok/s`.

<a id="q-e01-03"></a>

3. **Core Problem 3 (maps to `E01-08` · Hop-Normalized RTF and Window Trap)**: A streaming front-end uses window $D_{\mathrm{win}} = 25\ \mathrm{ms}$, hop $D_{\mathrm{hop}} = 10\ \mathrm{ms}$, and measured step time $T_{\mathrm{proc}} = 12\ \mathrm{ms}$. Using Equations `(1-6)` and `(1-7)`, compute true $\mathrm{RTF}_{\mathrm{true}}$, erroneous window-divided $\mathrm{RTF}_{\mathrm{fake}}$, the understatement ratio, and `60 s` accumulated backlog; then check whether alternating step times of `15 ms` and `4 ms` diverge.

<a id="q-e01-04"></a>

4. **Core Problem 4 (maps to `E01-10` · V2V Waterfall and Endpoint Sensitivity)**: Given classic cascade stage delays of `300 / 200 / 350 / 220 / 80 ms` and native full-duplex delays of `80 / 100 / 60 / 80 ms`, use Equation `(1-9)` and the `200 ms` human gap reference to calculate total V2V latency, speedup factor, and total latency plus endpoint share when noise forces cascade silence wait up to `650 ms`.

<a id="q-e01-05"></a>

5. **Core Problem 5 (maps to `E01-11` · DPI Sarcasm Channel Check)**: Under `[Teaching Synthetic Example · 25% Irony Binary Symmetric Channel]`, apply Equation `(1-10)` to verify noiseless `0% WER` mutual information for full audio versus plain text and confirm the `81.13%` loss; then evaluate text mutual information at `50%` irony and compare both channels under acoustic error $\epsilon_a = 0.10$ and ASR error $\epsilon_w = 0.05$.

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
17. **Chen, Y., Yue, X., Zhang, C., et al.** (2024). *VoiceBench: Benchmarking LLM-Based Voice Assistants*. `arXiv:2410.17196`.
18. **Zeng, A., Du, Z., Liu, M., et al.** (2024). *GLM-4-Voice: Towards Intelligent and Human-Like End-to-End Spoken Chatbot*. `arXiv:2412.02612`.
19. **Huang, A., Wu, B., Wang, B., et al. (StepFun)** (2025). *Step-Audio: Unified Understanding and Generation in Intelligent Speech Interaction*. `arXiv:2502.11946`.
20. **Comanici, G., Bieber, E., Schaekermann, M., et al. (Gemini Team)** (2025). *Gemini 2.5: Pushing the Frontier with Advanced Reasoning, Multimodality, Long Context, and Next Generation Agentic Capabilities*. `arXiv:2507.06261`.
21. **Xu, J., Guo, Z., Hu, H., et al. (Alibaba Qwen)** (2025). *Qwen3-Omni Technical Report*. `arXiv:2509.17765`; **Qwen Team** (2026), *Qwen3.5-Omni Technical Report*, `arXiv:2604.15804`.
22. **Cui, J., Xu, B., Wang, C., et al. (OpenBMB)** (2026). *MiniCPM-o 4.5: Towards Real-Time Full-Duplex Omni-Modal Interaction*. `arXiv:2604.27393`.
23. **Lin, Y., Hu, Z., Wang, Q., et al.** (2025). *Voice Evaluation of Reasoning Ability: Diagnosing the Modality-Induced Performance Gap* (VERA). `arXiv:2509.26542`.
24. **Fang, Y., Sun, H., Liu, J., et al.** (2025). *S2SBench: A Benchmark for Quantifying Intelligence Degradation in Speech-to-Speech Large Language Models*. `arXiv:2505.14438`.
25. **Xiang, B., Zhao, S., Guo, T., et al.** (2025). *Understanding the Modality Gap: An Empirical Study on the Speech-Text Alignment Mechanism of Large Speech Language Models*. `arXiv:2510.12116`.
26. **Hsu, M.-H., Tian, X., Zhang, J., et al.** (2026). *Geometric Alignment without Functional Equivalence: A Layer-wise Analysis of the Speech-Text Modality Gap*. `arXiv:2603.01502`.
27. **Wang, C., Lu, H., Zhang, X., et al.** (2026). *Closing the Modality Reasoning Gap for Speech Large Language Models* (TARS). `arXiv:2601.05543`.
28. **Xiaomi MiMo Core Team, Zhang, D., Wang, G., et al.** (2025). *MiMo-Audio: Audio Language Models are Few-Shot Learners*. `arXiv:2512.23808`.
29. **DuplexWorld-Omni Authors** (2026). *DuplexWorld-Omni: Multi-Stage Interactive Tracking Under Full-Duplex Interference*. `arXiv:2612.14354`.
30. **Stivers, T., Enfield, N. J., Brown, P., et al.** (2009). *Universals and cultural variation in turn-taking in conversation*. PNAS, 106(26), 10587–10592; **Levinson, S. C.** (2016). *Turn-taking in human communication*. Trends in Cognitive Sciences, 20(1), 6–14.
