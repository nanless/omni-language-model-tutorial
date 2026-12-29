# Chapter 19 · Full-Duplex Dialogue Architectures (Part I): Parallel Dual-Stream, Time-Division Multiplexing, and Codec-Free Continuous Streams

🌐 [简体中文](../chapters/19_full-duplex-parallel-tdm-continuous.md) ｜ **English**

> **Estimated Reading Budget**: Quick scan of the 7 native full-duplex routes `25 min` | Complete derivations and 3-beat grid hand calculation `65–75 min` | Running the `G28` pure-NumPy dual-stream kernel, listening to stereo samples, and inspecting the interactive timeline micro-simulator `25 min`.
>
> **Dual-Track Reading Path (`Skip-to-Delta`)**:
>
> - *Algorithm engineers with real-time audio-video or spoken-dialogue experience*: Jump directly to §19.1.4 for the five-stage training causality and `100:1` loss weighting, then inspect the `PersonaPlex-7B` `440 Hz` sentinel in §19.2.1, the `MiniCPM-o 4.5` Specimen `#05` configuration ledger in §19.3, and the codec-free continuous stream of `SALMONN-omni` in §19.5.
> - *Systems engineers familiar with text LLMs seeking full-duplex operation without rewriting the backbone*: Read §19.1 first to grasp the latency floor and text-intelligence tax of native parallel dual-stream models, then focus on the `1 Hz` time-division multiplexing design in §19.3 and the single-stream flattening and wall-clock synchronization protocols in §19.4.
>
> **Prerequisites and Hands-On Entry Points**: Chapter 18 assembled acoustic echo cancellation, lossy-network transport, semantic endpoint detection, and the `2.40 s` four-track timeline, solving the external problem of capturing clean speech and detecting turn completion. This chapter opens the neural chassis to dissect **7 representative native full-duplex architectures** across parallel dual-stream (`Moshi`, `PersonaPlex-7B`, `dGSLM`), time-division multiplexing and single-stream flattening (`MiniCPM-o 4.5`, `OmniFlatten`, `SyncLLM`), and codec-free continuous dual-stream (`SALMONN-omni`). Companion assets include the zero-GPU NumPy kernel [`g28_moshi_dual_stream_step.py`](../codes/kernels/g28_moshi_dual_stream_step.py), official configuration specimens [`08_kyutai_mimi_config.json`](../assets/configs/specimens/08_kyutai_mimi_config.json) and [`05_minicpm_o_4_5_config.json`](../assets/configs/specimens/05_minicpm_o_4_5_config.json), and browser tools [Lab 2 Multi-Stream Delay Pattern Lab](../assets/readme/lab/lab02_delay_pattern_tmrope.html?lang=en), [Lab 4 Full-Duplex Five-State FSM](../assets/readme/lab/lab04_duplex_latency_bargein.html?lang=en), and [Sim 18 Full-Duplex Timeline Microscope](../assets/readme/lab/sim18_duplex_timeline_microscope.html?lang=en). Chapter 20 continues with frozen-backbone bypass and state-space routes, five native frontier breakthroughs, and audiovisual extensions.

Treating spoken conversation as turn-based text chat—where one speaker must finish completely before the other begins—is the root cause of sluggish voice assistants. Put on stereo headphones at a comfortable volume and listen to two bundled stereo comparison clips, with the user microphone on the left channel and system playback on the right. The first clip is a barge-in yield recording [`duplex_bargein_yield_stereo.wav`](../assets/audio/v2/scenes/duplex_bargein_yield_stereo.wav): the user breaks in urgently at `1.5 s`, and the assistant yields in **`170 ms`** to switch responses. The second clip is a backchannel hold recording [`duplex_backchannel_hold_stereo.wav`](../assets/audio/v2/scenes/duplex_backchannel_hold_stereo.wav): the user offers a brief "uh-huh" at `1.4 s`, yet the assistant smoothly finishes its order update without cutting off. In a classic cascaded pipeline, pause waiting, ASR transcription, text LLM decoding, and TTS synthesis stack turn-taking latency past **`1,000 ms`**, prompting callers to ask whether the line dropped.

Because external cascades incur too many serial hops, an immediate idea arises: convert both user speech and assistant speech into discrete tokens, concatenate them into a single sequence, and let a standard language model learn to listen while speaking. Running real numbers exposes a structural wall within the first minute. With an `8`-codebook neural codec at `12.5` frames per second, the user channel produces `100` audio tokens per second, the system channel produces another `100`, and an aligned text stream pushes the total to **`212.5` concurrent tokens per second**. A brief `10`-minute support call balloons to `127,500` tokens. Flattening all `17` concurrent per-step streams sequentially inside standard self-attention expands sequence length by `17×` and inflates quadratic attention area by $17^2 = \mathbf{289}\times$, overwhelming a single `80 GiB` accelerator on a single live call.

Resolving the structural clash between sub-`200 ms` simultaneous listening-and-speaking and runaway sequence growth has split the field into three native neural routes. The first is the **parallel dual-stream route**, pairing a temporal trunk with a lightweight per-step depth head locked to a fixed millisecond beat. The second is the **time-division multiplexing and single-stream flattening route**, interleaving audio-visual input and output into a standard 1D LLM via fixed time slices or wall-clock anchors to preserve ecosystem reuse. The third is the **codec-free continuous dual-stream route**, discarding discrete input codebooks so continuous acoustic features drive state transitions directly. To avoid turning 7 systems into a dry parameter catalog, this chapter applies a uniform **four-axis framework**: synchronization cadence, auditory representation interface, turn-taking and barge-in rollback mechanics, and multi-stage training causality. Each route's flagship receives a full dissection, while sibling architectures open with a compact skeleton card before zooming directly into their decisive surgical differences.

---

<a name="sec-19-1"></a>

## 19.1 Parallel Dual-Stream Flagship: `Moshi` `80 ms` Lockstep Four-Hand Play and `G28` Hand Calculation

Among open-source native full-duplex speech models, Kyutai's **`Moshi`** (`arXiv:2410.00037`) was the first to combine bidirectional lockstep modeling, a low-bitrate streaming neural codec, and a text "Inner Monologue" inside the `~200 ms` real-time band. Dissecting its internals unlocks the entire parallel dual-stream family.

![Figure 19-1 Moshi 3-beat dual-stream grid, Temporal + Depth architecture, and three-paradigm full-duplex comparison](../figures_en/svg/svg_v3_v3_05_moshi_3beat_parallel_tdm.svg)

*Figure 19-1 top panel (Zone A) opens the `Moshi` chassis: the left side lays out the 3-beat grid with zero-delay semantic codebook `q=1` and `+1`-beat delayed acoustic codebooks `q=2..8`; the right side sketches the `Temporal + Depth Transformer` pipeline trained from `Helium 7B` on `2.1T` text tokens plus `7M` hours of speech with no GRPO. Bottom panel (Zone B) contrasts parallel dual-stream, time-division multiplexing (TDM), and codec-free continuous dual-stream paradigms side by side.*

<a name="sec-19-1-1"></a>

### 19.1.1 Verifying Specimen `#08`: How `Mimi` Compresses `24 kHz` Waveforms into `80 ms` Beats

`Moshi` keeps its temporal sequence compact by running a single streaming causal neural codec, **`Mimi`**, on both the input ear and output mouth. Inspecting the official configuration specimen [`08_kyutai_mimi_config.json`](../assets/configs/specimens/08_kyutai_mimi_config.json) lets us verify every acoustic clock constant directly from source metadata.

| Official Config Field (Specimen `#08`) | Factory Value | Physical Meaning and Latency Calculation |
| :--- | :---: | :--- |
| `sampling_rate` / `audio_channels` | `24,000 Hz` / `1` | Mono wideband speech input preserving sibilants and breath harmonics up to `12 kHz` |
| `upsampling_ratios` and `compress` | `[8, 6, 5, 4]` and `2` | SEANet strides multiply to $8 \times 6 \times 5 \times 4 = 960$ at `25 Hz`, followed by a `2×` stride reduction from `25 Hz` to `frame_rate = 12.5` yielding **`1,920` samples/frame**; `compress = 2` sets the SEANet residual bottleneck ratio `hidden = dim // compress` |
| `frame_rate` | **`12.5 Hz`** | Exact ratio $24{,}000 / 1{,}920 = 12.5\ \mathrm{Hz}$, emitting one beat strictly every **`80 ms`** |
| `num_semantic_quantizers` / `codebook_size` | `1` / `2,048` | Split-RVQ design pairing `1` WavLM-distilled semantic quantizer with acoustic quantizers of `2,048` entries (`11 bit`) each |
| `num_hidden_layers` / `sliding_window` | `8` / `250` | `8`-layer `512`-dim causal Transformer on both encoder and decoder at the `25 Hz` stage before `2×` downsampling; `250` frames span **`250 / 25 = 10.0 s`** of local context |
| `use_causal_conv` / `trim_right_ratio` | `true` / `1.0` | Every 1D convolution is strictly causal with right-trim ratio `1.0`, enforcing zero lookahead frames for real-time streaming |

These verified constants immediately yield `Mimi`'s active bitrate inside `Moshi` when running `8` codebooks (`1` semantic plus `7` acoustic): $12.5\ \mathrm{Hz} \times 8 \times 11\ \mathrm{bit} = 1{,}100\ \mathrm{bps} = \mathbf{1.1\ \mathrm{kbps}}$. Instead of streaming `24,000` waveform samples every second, the microphone emits just `8` integers in `0..2,047` every `80 ms`, and the speaker decodes `8` integers straight back into `80 ms` of `24 kHz` wideband speech.

<a name="sec-19-1-2"></a>

### 19.1.2 Horizontal-Vertical Four-Hand Play: 17-Stream Orthogonal Addition, Delay Pattern, and Inner Monologue

Compressing one voice solves only half the problem. During live conversation, every `80 ms` beat carries `8` system audio codebooks, `8` user audio codebooks, and `1` text "Inner Monologue" stream that anchors semantic planning—**`17` concurrent streams** in total. To avoid the `289×` attention explosion caused by serial flattening, `Moshi` adopts a hierarchical **horizontal-vertical dual-Transformer architecture** belonging to the streaming RQ-Transformer family, shown in Figure 19-2.

![Figure 19-2 Original Moshi hierarchical dual-stream diagram: horizontal Temporal Transformer across time and vertical Depth Transformer across codebooks (PF-15)](../figures/papers/tier1/PF-15.png)

*Figure 19-2 from Défossez et al. (2024, `arXiv:2410.00037`, Fig. 4, CC BY-NC-SA 4.0, reproduced unmodified for non-commercial educational use, PF-15). The diagram shows how the horizontal 32-layer temporal trunk integrates dual-speaker audio and inner monologue at each 80 ms beat while the vertical 6-layer depth subnet autoregressively decodes multi-level audio codebooks within the step.*

The chassis operates like two pianists playing four hands. The horizontal trunk is the **Temporal Transformer** (`32` layers, residual width $d_{\mathrm{model}} = 4{,}096$, initialized from `Helium 7B`), advancing strictly **`1` step every `80 ms`** to track multi-minute dialogue state and emit the beat's Inner Monologue token $W_t$. The vertical head is the **Depth Transformer** (`6` layers, hidden width `1,024`, a tiny fraction of total parameters), confined strictly inside the current beat to unpack summary state $\mathbf{h}_t$ into `8` `Mimi` audio codebooks before resetting its internal state with no cross-beat cache.

How can the horizontal trunk advance only `1` step per beat without mashing `17` streams into an unreadable blur? The key is **high-dimensional orthogonal embedding addition**. Let $\mathbf{e}_t^{\mathrm{in}} \in \mathbb{R}^{d_{\mathrm{model}}}$ denote the aggregated input vector at beat $t$, formed by summing independent lookup embeddings from the previous beat's system monologue, previous beat's `8` shifted system audio codebooks, and current beat's `8` shifted live user codebooks:

$$
\mathbf{e}_t^{\mathrm{in}} = \mathbf{E}_{\mathrm{txt}}\!\left(W_{t-1}\right) + \sum_{q=1}^{8} \mathbf{E}_{q}^{(\mathrm{sys})}\!\left(\tilde{c}_{t-1,q}^{(\mathrm{sys})}\right) + \sum_{q=1}^{8} \mathbf{E}_{q}^{(\mathrm{usr})}\!\left(\tilde{c}_{t-1,q}^{(\mathrm{usr})}\right), \qquad \mathbf{h}_t = \mathrm{TemporalTF}\!\left(\mathbf{e}_{1:t}^{\mathrm{in}}\right) \tag{19-1}
$$

Here, $\mathbf{E}_{\mathrm{txt}}$, $\mathbf{E}_{q}^{(\mathrm{sys})}$, and $\mathbf{E}_{q}^{(\mathrm{usr})}$ represent `17` separate embedding matrices, $W_{t-1}$ denotes the previous beat's Inner Monologue token (`<PAD>` during assistant silence), $\tilde{c}_{t-1,q}^{(\mathrm{sys})}$ and $\tilde{c}_{t-1,q}^{(\mathrm{usr})}$ denote the delay-aligned system and user tokens at codebook level $q$, and $\mathbf{h}_t$ is the Temporal Transformer hidden state at beat $t$.

Readers encountering multi-stream fusion for the first time often wonder how a decoder unscrambles `17` summed vectors without confusing user speech for assistant speech. A **four-locker analogy** makes the geometry transparent: in a `4`-dimensional vector, if stream `1` writes only slot `1` as `[a, 0, 0, 0]`, stream `2` writes slot `2` as `[0, b, 0, 0]`, and streams `3` and `4` write the remaining slots, summing all four vectors yields `[a, b, c, d]`—addition on paper, lossless concatenation in geometry. Inside a `4,096`-dimensional space, `17` independent embedding tables naturally claim near-orthogonal subspaces averaging roughly `240` dimensions each. Sequence length stays pinned at **`12.5` steps/s**, saving $17^2 = \mathbf{289}\times$ in temporal self-attention area compared with serial flattening.

Even within a single beat, semantics and fine acoustics should not start on the exact same tick. Asking the network to predict `7` levels of fine acoustic timbre before deciding which word to say degrades speech clarity. `Moshi` therefore applies an **Acoustic Delay Pattern**: codebook `1` (semantic) aligns with Inner Monologue at zero delay, while acoustic codebooks `2..8` shift later by $\Delta_a$ beats ($\Delta_a = 2$ during pretraining, tightened to $\Delta_a = 1$ in fine-tuning):

$$
\tilde{c}_{t,1}^{(s)} = c_{t,1}^{(s)}, \qquad \tilde{c}_{t,q}^{(s)} = c_{t - \Delta_a,\, q}^{(s)} \qquad \big(s \in \{\mathrm{sys}, \mathrm{usr}\},\; q \in \{2,\dots,Q\}\big) \tag{19-2}
$$

Here, $s$ denotes the system or user stream, $Q$ represents total codebook depth (`8` in `Moshi`, simplified to `4` in our hand-worked grid below), $c_{t,q}^{(s)}$ denotes the raw codebook-$q$ token at physical beat $t$, $\tilde{c}_{t,q}^{(s)}$ denotes the delayed token placed into time slot $t$, and $\Delta_a \in \{1, 2\}$ is the acoustic delay in beats. Checking the degenerate limit $\Delta_a = 0$ confirms the trade-off: setting $\Delta_a = 0$ predicts all codebooks simultaneously for minimal algorithmic latency, yet starves fine acoustic levels of lexical and semantic conditioning, hurting intelligibility.

Once the horizontal trunk outputs $\mathbf{h}_t$, a linear language head first samples Inner Monologue token $W_t$. The pair $(\mathbf{h}_t, W_t)$ then drives the `6`-layer Depth Transformer to generate system audio codebooks sequentially across $q = 1 \dots Q$, defining an exact autoregressive factorization:

$$
P\!\left(W_t,\, \tilde{c}_{t,1:Q}^{(\mathrm{sys})} \mid \mathbf{x}_{<t}\right) = P\!\left(W_t \mid \mathbf{h}_t\right) \prod_{q=1}^{Q} P\!\left(\tilde{c}_{t,q}^{(\mathrm{sys})} \mid \mathbf{h}_t,\, W_t,\, \tilde{c}_{t,1:q-1}^{(\mathrm{sys})}\right) \tag{19-3}
$$

Here, $\mathbf{x}_{<t}$ denotes all prior dual-stream observations before beat $t$, $P(W_t \mid \mathbf{h}_t)$ represents the temporal trunk's text distribution, and the product term represents sequential per-codebook generation inside the Depth Transformer. Because the semantic token emitted on beat `0` must wait $\Delta_a$ additional beats for its companion acoustic codebooks—on top of `1` physical beat (`80 ms`) to collect the initial `1,920` audio samples—the **theoretical algorithmic latency floor** for decoding the first complete waveform frame is fixed by:

$$
\Delta_{\mathrm{Moshi}} = \frac{1 + \Delta_a}{f_r} = \begin{cases} 160\ \mathrm{ms}, & \Delta_a = 1,\; f_r = 12.5\ \mathrm{Hz}, \\ 240\ \mathrm{ms}, & \Delta_a = 2,\; f_r = 12.5\ \mathrm{Hz}. \end{cases} \tag{19-4}
$$

Here, $f_r = 12.5\ \mathrm{Hz}$ denotes the `Mimi` frame rate, the leading `1` represents the causal framing window for the first `1,920` samples, and $\Delta_a$ represents the acoustic delay in beats. Adding forward-pass compute, vocoder decoding, and local transport jitter gives roughly **`200 ms`** end-to-end latency in the original paper, and **`265 ms`** smooth turn-taking latency under the unified Full-Duplex-Bench protocol.

<a name="sec-19-1-3"></a>

### 19.1.3 Three-Beat Grid Hand Calculation and `G28` Pure-NumPy Kernel Verification

To make delay alignment and inference compute savings tangible, consider a minimal hand-worked example with $Q = 4$ codebooks (`q=0` semantic, `q=1,2,3` acoustic), acoustic delay $\Delta_a = 1$ beat, and `80 ms` frame shift. Suppose three raw frames carry codebooks `(10, 11, 12, 13)` at frame `0`, `(20, 21, 22, 23)` at frame `1`, and `(30, 31, 32, 33)` at frame `2`. Writing each delayed token into the time grid (empty slots marked `<PAD>`, represented by `-1` in code) yields:

| Physical Step $t$ | Physical Time (`ms`) | Semantic `q=0` (Delay `0`) | Acoustic `q=1` (Delay `1`) | Acoustic `q=2` (Delay `1`) | Acoustic `q=3` (Delay `1`) | Complete Frame Ready to Decode |
| :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **`t = 0`** | `80 ms` | **`10`** (Frame 0) | `<PAD>` | `<PAD>` | `<PAD>` | None ready (semantic code `10` only) |
| **`t = 1`** | **`160 ms`** | `20` (Frame 1) | **`11`** (Frame 0) | **`12`** (Frame 0) | **`13`** (Frame 0) | **Frame 0 `[10, 11, 12, 13]` first ready** |
| **`t = 2`** | `240 ms` | `30` (Frame 2) | `21` (Frame 1) | `22` (Frame 1) | `23` (Frame 1) | Frame 1 `[20, 21, 22, 23]` ready |
| **`t = 3`** | `320 ms` | `<PAD>` | `31` (Frame 2) | `32` (Frame 2) | `33` (Frame 2) | Frame 2 `[30, 31, 32, 33]` ready |

Look closely at row `2` (`t = 1`): only at physical time `(1 + 1) × 80 ms = 160 ms` do all `4` codebooks `[10, 11, 12, 13]` for Frame `0` assemble for `Mimi` playback. Every subsequent `80 ms` beat completes one new frame smoothly. Notice also a clever inference optimization inside the Depth Transformer. During training, Depth predicts both the system's `Q` steps and the user's `Q` steps (`2Q = 16` steps total) for joint autoregressive loss. During live inference, however, user tokens come directly from the real microphone's `Mimi` encoder via teacher-forcing overwrite—the model never needs to guess what the user will say! Skipping the user's `Q` Depth steps gives an exact FLOP reduction:

$$
\eta_{\mathrm{depth}} = 1 - \frac{N_{\mathrm{infer}}}{N_{\mathrm{train}}} = 1 - \frac{Q}{2Q} = 0.50 \tag{19-5}
$$

Here, $\eta_{\mathrm{depth}}$ denotes the Depth Transformer compute savings fraction at inference, while $N_{\mathrm{train}} = 2Q$ and $N_{\mathrm{infer}} = Q$ represent the per-beat vertical Depth steps during training and inference. Because system and user Depth branches use separate per-step projections after the shared temporal context, skipping the user's `8` steps leaves system output logits mathematically untouched.

Running `run_demo()` in our zero-GPU NumPy kernel [`codes/kernels/g28_moshi_dual_stream_step.py`](../codes/kernels/g28_moshi_dual_stream_step.py) confirms every hand-calculated number exactly:

- **Delay alignment and lossless round-trip**: With `Q=4, delta_a=1, frame_ms=80.0`, the kernel outputs `first_frame_ready_step = 1`, `first_frame_ready_ms = 160.0 ms`, and `roundtrip_exact = True` via `moshi_delay_unalign`.
- **17-stream orthogonal embedding addition**: Constructing block-orthogonal tables for `1` text, `8` system-audio, and `8` user-audio streams (`n_streams = 17`) confirms zero cross-stream inner product up to floating-point precision, verifying interference-free summation.
- **Zero-drift user-Depth skipping**: Enabling `skip_user_depth = True` drops per-beat Depth steps from `full_depth_steps = 16` to `infer_depth_steps = 8` (`depth_flops_saved_ratio = 0.5`, exactly **`50%`** savings) with `system_logits_max_diff = 0.0` and `system_tokens_exact = True`.

You can open [Lab 2 Multi-Stream Delay Pattern Lab](../assets/readme/lab/lab02_delay_pattern_tmrope.html?lang=en) right now, toggle between `Flatten`, `Parallel`, `MusicGen Delay`, and `Moshi RQ-Depth`, and click single-step advance to inspect how step count, first-packet latency, and KV Cache memory diverge.

To examine barge-in yielding and micro-scale self-listening mismatch under `80 ms` lockstep, advance the same grid by `4` beats while the assistant says "Your order is confirmed" and the user suddenly interrupts with "Wait" at beat `t = 2` (`240 ms`):

| Beat $t$ (`80 ms`/beat) | Live User Mic Overwrite (`8` Codebooks) | Horizontal Monologue $W_t$ | System Semantic `q=0` | System Acoustic `q=1..7` (`+1` Beat) | Actual Speaker Playback and Memory State |
| :---: | :--- | :---: | :---: | :---: | :--- |
| **`t = 1`** | Silence codebooks (room floor) | `or-` | `or-` (semantic) | Prior `your` (acoustic) | Smooth playback; `1` beat buffered |
| **`t = 2`** | **Live "Wait" onset (`8` codebooks injected)** | `der` (inertia) | `der` (semantic) | `or-` (acoustic) | User onset arrives; barge-in not yet confirmed |
| **`t = 3`** | **Sustained "Wait" (`8` codebooks injected)** | **`<PAD>` (yields)** | Silence semantic | `der` (acoustic tail) | Trunk goes silent; hard client flush clips `der` |
| **`t = 4`** | Live "move to Wednesday" (`8` codebooks) | `<PAD>` (listening) | Silence semantic | Silence acoustic | Fully listening; yield completes in `160–240 ms` |

Row `3` exposes the subtle phenomenon called **micro-scale self-listening inconsistency**. Between `t = 2` and `t = 3`, `Moshi` records in its horizontal trunk memory that it already spoke the syllable `der`. Yet if the client playback buffer flushes `1–2` queued beats immediately upon detecting barge-in, the user's ears never actually heard `der`. For casual words this drift is benign, but when reading confirmation codes or order IDs, a `1–2` beat discrepancy can trigger follow-up confusion—motivating the `Self-Listening` playback-causal loop examined in Chapter 20.

![Figure 19-3 Moshi 12.5 Hz lockstep closed loop and PersonaPlex-7B three-part incremental overlay](../figures_en/svg/svg_arch_ch09_moshi_personaplex.svg)

*Figure 19-3 bottom half summarizes `Moshi`'s `80 ms` cycle combining 17 orthogonal stream embeddings, horizontal Temporal monologue decisions, and vertical Depth decoding of 8 Mimi codebooks. The top half previews how `PersonaPlex-7B` adds zero-shot voice and role control without altering the chassis.*

<a name="sec-19-1-4"></a>

### 19.1.4 Five-Stage Training Causality, the `100:1` Loss Ledger, and Strict Evidence Boundaries

Even with a clean dual-stream chassis, dumping raw two-channel phone audio into one end-to-end training run invites two disasters. First is a **language intelligence vacuum**: raw speech carries far lower semantic density than text, so a model without trillion-token text pretraining mimics laughter and cadence yet fails basic reasoning. Second is **acoustic gradient flooding**: if `1` semantic codebook and `7` fine acoustic codebooks receive equal cross-entropy weight, `87.5%` of backward gradients chase timbre texture and room noise, washing out core semantics.

Original `Moshi` (`arXiv:2410.00037`) solves both failures through a strict **text-backbone pretraining plus four-stage speech curriculum**, whose exact data volumes and loss settings are summarized below:

| Training Stage | Data Scale and Primary Source | Key Architecture / Loss Settings | Irreplaceable Engineering Role |
| :--- | :--- | :--- | :--- |
| **`Stage 0` Text Backbone** | **`Helium 7B`** text-only pretraining on **`2.1T` tokens** (`500k` steps, global `Batch Size = 4.2M` tokens, `lr = 3e-4`) | 32-layer causal Transformer (`d = 4,096`), SentencePiece vocab `32,000` | Anchors world knowledge, reasoning, and instruction capacity so speech never collapses into gibberish |
| **`Stage 1` Speech Pretraining** | **`7M` hours** of mono audio with Whisper timestamped pseudo-monologue (supervised only, `no GRPO`) | Enables `Mimi` 8-RVQ + Inner Monologue; staged backbone warm-up | Establishes frame-synchronous alignment between text monologue and discrete semantic codes |
| **`Stage 2` Multi-Stream Separation** | Diarized multi-speaker two-channel audio corpora | Acoustic delay $\Delta_a = 2$; activates full `17`-stream dual input | Teaches the trunk to separate left-channel user speech from right-channel assistant speech |
| **`Stage 3` Dual-Channel Phone SFT** | **`Fisher`** human stereo telephone corpus (`~2,000` hours) | **Core recipe: `100:1` semantic-to-acoustic codebook loss ratio** | Shields semantic and turn-taking gradients from being drowned out by `7` acoustic texture codebooks |
| **`Stage 4` Synthetic + Crosstalk FT** | `20,000+` hours synthetic dialogues plus simulated echo crosstalk | Tightens delay $\Delta_a: 2 \to 1$ (`240 ms → 160 ms`), `lr ≈ 3e-5` | Locks assistant timbre, lowers algorithmic latency floor, and hardens against mild acoustic leakage |

The weighted cross-entropy objective that protects semantics during `Stage 3` takes the form:

$$
\mathcal{L}_{\mathrm{Moshi}} = \lambda_{\mathrm{txt}}\,\mathcal{L}_{\mathrm{CE}}\!\left(W_t\right) + \lambda_{\mathrm{sem}}\,\mathcal{L}_{\mathrm{CE}}\!\left(\tilde{c}_{t,1}^{(\mathrm{sys})}\right) + \lambda_{\mathrm{ac}}\sum_{q=2}^{8}\mathcal{L}_{\mathrm{CE}}\!\left(\tilde{c}_{t,q}^{(\mathrm{sys})}\right), \qquad \frac{\lambda_{\mathrm{sem}}}{\lambda_{\mathrm{ac}}} = 100 \tag{19-6}
$$

Here, $\mathcal{L}_{\mathrm{CE}}$ denotes discrete cross-entropy loss, while $\lambda_{\mathrm{txt}}$, $\lambda_{\mathrm{sem}}$, and $\lambda_{\mathrm{ac}}$ represent loss weights for the Inner Monologue, semantic codebook `1`, and acoustic codebooks `2..8`. Setting the per-codebook ratio to `100:1` lifts semantic codebook `1`'s share of total audio gradient from `1 / 8 = 12.5%` under uniform weighting to `100 / (100 + 7) ≈ 93.5%`, safeguarding linguistic meaning while preserving enough gradient for crisp Depth synthesis.

> **Strict Evidence Boundary (Original vs. Later Extensions)**: Original `Moshi` (`arXiv:2410.00037`) consists solely of `Helium 7B` text pretraining plus the four supervised speech stages above; **original `Moshi` uses no GRPO or reinforcement learning whatsoever**. Subsequent multi-faceted interactivity alignment via RL (`arXiv:2606.11167`, with sample page `kyutai/interactivity-alignment-samples`) is a separate follow-up study and must not be conflated with the base paper.

**Falsifiable Failure Boundary**: `Moshi` sets the speed floor for neural barge-in (`1.00` interruption yield rate on Full-Duplex-Bench), yet exposes four reproducible limits. First is the **coupled speech tax**: continuous acoustic gradients erode instruction following and factual QA (`VoiceBench` AlpacaEval `2.01`; FDB post-barge-in semantics **`0.77 / 5`**). Second is **pause hypersensitivity**: without dedicated restraint alignment, base `Moshi` jumps in on mid-sentence breaths at a **`0.99`** pause takeover rate. Third is **fixed persona and missing echo reference**: speakerphone deployment still requires hardware AEC ahead of `Mimi`, and assistant voice and role remain baked into weights. Fourth is **micro-scale self-listening drift**: yielding relies on `<PAD>` in the next beat without explicit `played_ms` truncation, creating a `1–2` beat memory offset whenever the client flushes buffered playback.

---

<a name="sec-19-2"></a>

## 19.2 Parallel Dual-Stream Sibling Deltas: `PersonaPlex-7B` and `dGSLM`

With `Moshi` established as the flagship reference, the other two milestones on the parallel dual-stream branch need no repeated background. One transforms `Moshi` into an enterprise-ready zero-shot persona agent (**`PersonaPlex-7B`**); the other pioneered text-free dual-tower acoustic dialogue (**`dGSLM`**). Below we dissect only their decisive architectural deltas.

<a name="sec-19-2-1"></a>

### 19.2.1 `PersonaPlex-7B`: Hybrid System Prompt, `440 Hz` Sentinel, and Permanent KV Pinning

> **3-Second Skeleton Card**: `Moshi-7B + Mimi 12.5 Hz` dual-stream chassis | `7B` parameters | Zero-shot voice and role-prompt control over full-duplex speech | Baseline chassis in §19.1 ([`arXiv:2602.06053`](https://arxiv.org/abs/2602.06053); view the official architecture diagram via internal link [PersonaPlex Architecture Figure](../figures/papers/tier2/PF-16.png), sourced from `NVIDIA/personaplex`, `MIT` license).

Base `Moshi`'s sharpest production hurdle is its welded voice and persona: switching between a fraud-verification agent and a warm concierge requires fine-tuning the full `7B` checkpoint, and long calls eventually push opening instructions out of the sliding attention window. NVIDIA ADLR's **`PersonaPlex-7B`** keeps `Moshi`'s `12.5 Hz` lockstep engine intact and applies three surgical modifications illustrated in the upper half of Figure 19-3.

1. **Delta 1 · Two-Segment Hybrid System Prompt Prefill**: Before live audio begins, `PersonaPlex-7B` prefills two sequential prompt segments into the dual-stream chassis. `Segment A` feeds a reference speaker's `Mimi` 8-RVQ audio tokens into the system audio track for zero-shot timbre cloning. `Segment B` immediately feeds natural-language role instructions—policy boundaries, tone guidelines, and verification scripts—into the system text monologue track, enabling live persona and voice switching without touching model weights.
2. **Delta 2 · Mandatory `440 Hz` Pure-Tone Sentinel on the User Track**: This subtle detail determines whether prefill succeeds or collapses. While loading `Segment B` role text, the user has not spoken yet, so feeding zero silence into the user audio track looks tempting. Yet `Moshi` learned across thousands of telephone hours that sustained user silence means "my turn to speak"! Feeding silence triggers immediate distribution shift and erratic opening barge-ins. `PersonaPlex-7B` injects a **steady `440 Hz` sine wave** into the user audio track during prompt prefill as an explicit "system loading, hold floor" sentinel until real user audio arrives. Listen to bundled clip [`ch11_10_personaplex_440hz_prefill.wav`](../codes/chapters/ch11/audio/ch11_10_personaplex_440hz_prefill.wav) to hear the transition between reference voice and the `440 Hz` sentinel.
3. **Delta 3 · Permanent KV Pinning Against Long-Call Amnesia**: Standard sliding-window attention of length $W$ frames (`2,048` frames ≈ `163.8 s`) evicts opening voice and role instructions under FIFO after three minutes. `PersonaPlex-7B` pins the leading $S_p$ prompt slots permanently in GPU memory while rolling only the remaining $W - S_p$ dialogue slots:

$$
\mathcal{K}_t = \underbrace{\mathcal{K}_{1:S_p}}_{\text{Pinned Voice + Role}} \;\Vert\; \underbrace{\mathcal{K}_{\max(S_p+1,\; t - (W - S_p) + 1):t}}_{\text{Rolling Dialogue Window}}, \qquad M_{\mathrm{pin}} = 2\,L_{\mathrm{lyr}}\,n_{\mathrm{kv}}\,d_h\,b_{\mathrm{dtype}}\,S_p \tag{19-7}
$$

Here, $\mathcal{K}_t$ denotes the active KV cache visible at beat $t$, $S_p$ denotes the number of pinned voice-and-role prompt frames ($S_p < W$), $W$ is total sliding-window capacity, $M_{\mathrm{pin}}$ represents permanent KV memory in bytes for the pinned prefix, and $L_{\mathrm{lyr}}, n_{\mathrm{kv}}, d_h, b_{\mathrm{dtype}}$ denote layer count, KV head count, head dimension, and element byte size. With `S_p = 300` frames (`24 s` of voice plus instructions), plain FIFO wipes persona memory at `140–164 s`, whereas Equation (19-7) locks persona fidelity across arbitrarily long calls.

For post-training, `PersonaPlex-7B` replaces pure synthetic fine-tuning with **dual-source mixed post-training** totaling `< 5,000` hours: `1,217` hours (`7,303` calls) of real `Fisher` stereo telephone speech preserve natural backchannels and breathing cadence, while synthetic multi-turn service dialogues teach complex policy compliance. When citing benchmarks, always distinguish the paper's two checkpoints. The **paper experimental build (Table 2)** hits **`70 ms`** smooth turn-taking latency but keeps pause takeover at `0.584`. The public **`personaplex-7b-v1` release (Table 6)** rebalances real-phone weighting to hold smooth latency at **`170 ms`**—still faster than the `200 ms` human conversational mode—while cutting pause takeover to **`0.358`**, lifting post-barge-in semantics to **`4.29 / 5`**, and trimming backchannel interruption rate to **`0.27`**.

![Figure 19-4 PersonaPlex-7B permanent KV Pinning anti-amnesia safety band and experimental vs. release latency comparison](../figures_en/fig48_ch09_personaplex_kv_prefill.png)

*Figure 19-4 left panel quantifies how plain FIFO loses system prompts at roughly `140–164 s` under $W=2{,}048, S_p=300$, whereas KV Pinning stays locked inside the safe zone. The right panel plots the experimental checkpoint (`70 ms`) and public v1 release (`170 ms`) relative to the `200 ms` human turn-taking benchmark.*

**Falsifiable Failure Boundary**: Permanent KV Pinning preserves opening voice and role guidelines only; early dialogue facts older than $W - S_p$ frames (such as an order number read three minutes earlier) still roll off and require external structured memory. Inheriting `Moshi` also means speakerphones still need hardware AEC, and commercial deployment must check both the NVIDIA Open Model License and upstream `Mimi`'s CC-BY-4.0 attribution terms.

<a name="sec-19-2-2"></a>

### 19.2.2 `dGSLM`: The Text-Free Dual-Tower Cross-Attention Ancestor

> **3-Second Skeleton Card**: Symmetric `6+6`-layer dual-tower Transformer decoder | `~200M` pure-acoustic model | Pioneering text-free full-duplex spoken dialogue LM | Diagram in Figure 19-5 left panel ([`arXiv:2203.16502`](https://arxiv.org/abs/2203.16502)).

Two years before `Moshi`, Meta AI's **`dGSLM`** (Dialogue Generative Spoken Language Model) demonstrated that even without text vocabularies or ASR, training directly on two thousand hours of stereo human telephone speech enables a neural network to generate overlapping laughter, smooth yields, and natural breathing rhythms. As shown in Figure 19-5 left panel, three architectural choices laid the conceptual foundation for modern dual-stream systems.

![Figure 19-5 Comparison of three early native full-duplex prototypes: dGSLM dual-tower cross-attention, OmniFlatten micro-chunk flattening, and LSLM middle-layer fusion](../figures_en/svg/svg_arch_ch09_duplex_roots_dgslm_omniflatten_lslm.svg)

*Figure 19-5 compares three foundational exploration branches: the left panel shows `dGSLM` feeding `50 Hz` HuBERT units into dual towers with causal cross-channel attention in the top 4 layers; the middle panel shows `OmniFlatten` interleaving user audio chunks with `2:10` text-speech slices; the right panel shows `LSLM` injecting continuous SSL listening features into middle trunk layers (detailed in Chapter 20).*

1. **Delta 1 · Text-Free `50 Hz` HuBERT Discrete Clustering**: Stereo `Fisher` human telephone audio (native `8 kHz` resampled to `16 kHz` before HuBERT extraction) is clustered via $k = 500$ k-means into `50 Hz` (`20 ms/frame`) discrete pseudo-acoustic units. Bypassing text preserves sighs, chuckles, drawn-out vowels, and audible inhales directly inside the token stream.
2. **Delta 2 · Top-4 Causal Cross-Channel Cross-Attention**: Both speakers run through weight-shared `6`-layer Transformer decoders. The bottom `2` layers perform intra-channel self-attention to track local phonetic continuity, while the top `4` layers add **causal cross-channel cross-attention** where speaker $A$'s beat-$t$ hidden state queries speaker $B$'s history up to beat $t$:

$$
\mathbf{H}_{A,t}^{(l)} = \mathbf{H}_{A,t}^{(l-1)} + \mathrm{CausalCrossAttn}\!\Big(\mathbf{Q} = \mathbf{H}_{A,t}^{(l-1)},\; \mathbf{K} = \mathbf{H}_{B,\le t}^{(l-1)},\; \mathbf{V} = \mathbf{H}_{B,\le t}^{(l-1)}\Big) \tag{19-8}
$$

Here, $\mathbf{H}_{A,t}^{(l)}$ denotes speaker $A$'s hidden state at layer $l \in \{3, 4, 5, 6\}$ and beat $t$, while $\mathbf{H}_{B,\le t}^{(l-1)}$ represents speaker $B$'s causal history through beat $t$. Symmetrically, speaker $B$ observes $A$'s history every `20 ms`, allowing dual-channel vocoders at the output to render tight conversational interplay.
3. **Delta 3 · Edge Unit and Delayed Duration Dual Heads**: Because `50 Hz` frames repeat identical units across sustained vowels and silences, `dGSLM` predicts deduplicated transition tokens (Edge Units) alongside a Delayed Duration head estimating how many frames each unit lasts, modeling rhythm and pacing explicitly.

**Falsifiable Failure Boundary**: `dGSLM` provides an unmistakable cautionary lesson—**without a pretrained text backbone and textual alignment head, pure acoustic dual-stream models inevitably drift into semantic incoherence**. On `Full-Duplex-Bench`, `dGSLM` posts a `0.98` smooth takeover rate, `352 ms` smooth latency, and uncanny overlapping laughter, yet degrades into nonsense within seconds, scoring **`0.20 / 5`** on post-barge-in semantic coherence. That falsifiable collapse explains why every successor from `Moshi` to `MiniCPM-o 4.5` puts a strong text LLM back at the core of full-duplex dialogue.

---

<a name="sec-19-3"></a>

## 19.3 Time-Division Multiplexing Flagship: `MiniCPM-o 4.5` with `10 Hz` Audio and `1 Hz` Audiovisual Full-Duplex

Parallel dual-stream models push pure-voice latency into the `170–200 ms` band, yet pay two steep costs: heavy backbone surgery with text-intelligence degradation, and an `80 ms` lockstep tick that struggles to absorb dozens of live camera tokens per second. When an application needs **simultaneous camera vision, speech listening, and proactive speaking** while preserving mature `Qwen3-8B` reasoning and edge `llama.cpp` tooling, OpenBMB's open-source **`MiniCPM-o 4.5`** (`arXiv:2604.27393`, `Apache-2.0`) delivers the flagship **Time-Division Multiplexing (TDM)** blueprint.

![Figure 19-6 Original MiniCPM-o 4.5 omni-modal architecture: SigLIP2 vision, 10 Hz audio, and 1 Hz TDM proactive full-duplex framework (PF-116)](../figures/papers/tier1/PF-116.png)

*Figure 19-6 from the OpenBMB / ModelBest team (`OpenBMB/MiniCPM-o`, Apache-2.0, PF-116), showing how `MiniCPM-o 4.5` packages camera frames, 10 Hz streaming audio features, and backbone decisions on a fixed 1 Hz cadence while delegating speech synthesis to an independent asynchronous talking path.*

<a name="sec-19-3-1"></a>

### 19.3.1 Verifying Specimen `#05`: From `Whisper-medium` `10 Hz` Pooling to Asynchronous `S3Tokenizer`

Reading the official configuration specimen [`05_minicpm_o_4_5_config.json`](../assets/configs/specimens/05_minicpm_o_4_5_config.json) reveals the exact dimensions and memory math of `MiniCPM-o 4.5` (`9B` total parameters):

| Subsystem Module | Specimen `#05` Official Fields | Exact Engineering Specs and Memory / Frame Rate Math |
| :--- | :--- | :--- |
| **Streaming Audio Front End** | `audio_chunk_length: 1.0`, `audio_pool_step: 5`, `audio_config` (`openai/whisper-medium`, `24L`, `d_model: 1024`, `80-mel`) | `Whisper-medium` outputs `50 Hz` frames; **`5×` stride pooling** compresses them strictly to **`10 Hz` (`10 tok/s`)**, yielding `10` continuous acoustic vectors per `1.0 s` slice |
| **Streaming Vision Front End** | `vision_config` (`siglip_vision_model`, `27L`, `hidden_size: 1152`, `patch_size: 14`), `query_num: 64` | Live `1 fps` camera frames pass through `SigLIP2` and a `64`-query Resampler to yield **`64` visual tokens/s** |
| **Core Language Trunk** | `num_hidden_layers: 36`, `hidden_size: 4096`, `num_attention_heads: 32`, `num_key_value_heads: 8`, `head_dim: 128`, `max_position_embeddings: 40960` | Unmodified `Qwen3-8B`-class GQA trunk; BF16 KV cost per token is $2 \times 36 \times 8 \times 128 \times 2 = \mathbf{144\ \mathrm{KiB/tok}}$ |
| **Asynchronous Speech Engine** | `tts_config` (`minicpmtts`, `20L`, `hidden_size: 768`, `12H`, `audio_tokenizer_type: "s3tokenizer"`, `num_vq: 1`, `num_audio_tokens: 6562`) | Standalone async talking subnet producing `25 Hz` single-codebook `S3Tokenizer` audio tokens **outside the main KV Cache** |
| **Streaming Start and Decoupling** | `use_text: true`, `use_llm_hidden_state: false`, `condition_type: "hidden_text_merge"`, `s3_stream_chunk_size: 25`, `s3_stream_prelook_size: 3`, `streaming_text_chunk_min/max: 3/7` | Feeds `3–7`-word text chunks into the TTS head with `3`-frame `S3Tokenizer` lookahead and streaming `Token2Wav`; `use_llm_hidden_state: false` curbs the speech tax |

Two fields deserve special attention from systems engineers: **`audio_pool_step = 5`** and **`query_num = 64`**. Earlier multimodal models left audio at `25–50 Hz`, pushing audiovisual budgets past `300` tokens/s. Locking the per-second perception budget to **`64` visual + `10` audio + `2` unit delimiters = `76` tokens** lets edge devices sustain long live camera-plus-voice sessions without exhausting memory.

<a name="sec-19-3-2"></a>

### 19.3.2 `1 Hz` `<unit>` Time-Division Multiplexing, `listen_prob_scale`, and Sub-Second Barge-In Halt

![Figure 19-7 MiniCPM-o 4.5 (9B) 1 Hz proactive audiovisual TDM sequence flow, gating knob, and sub-second interrupt anatomy](../figures_en/svg/svg_arch_ch09_minicpmo45_tdm.svg)

*Figure 19-7 traces `MiniCPM-o 4.5`'s three-thread runtime: visual (`64 tok/s`) and audio (`10 tok/s`) streams pack every second into a 76-token `<unit>` fed to `Qwen3-8B`; the trunk gates silence vs. speech via `listen_prob_scale` and hands short text chunks to the async `20L` TTS head; on urgent barge-in, the red sub-second `<|interrupt|>` path cuts playback without waiting for the 1 s boundary.*

Following Figure 19-7 shows how a standard 1D Transformer achieves audiovisual full-duplex interaction. Physical time is sliced into **`1 Hz` (`1,000 ms`)** heartbeat packets `<unit>`. Whenever the clock ticks a full second—regardless of whether the assistant finished its prior sentence—the `64` camera tokens and `10` audio tokens collected during that second wrap into perception block $\mathbf{I}_k$ and append cleanly onto the 1D trunk sequence:

$$
\mathcal{S}_{1:K} = \Big[\, \mathbf{I}_1,\; \mathbf{O}_1,\; \mathbf{I}_2,\; \mathbf{O}_2,\; \dots,\; \mathbf{I}_K,\; \mathbf{O}_K \,\Big], \qquad \mathbf{O}_k = \begin{cases} \langle\mathrm{|listen|}\rangle, & \text{quiet}, \\ \langle\mathrm{|speak|}\rangle \Vert \mathbf{w}_k \Vert \langle\mathrm{|turn\_end|}\rangle, & \text{talk}. \end{cases} \tag{19-9}
$$

Here, $\mathcal{S}_{1:K}$ denotes the 1D TDM token sequence over $K$ seconds, $\mathbf{I}_k$ represents the `76`-token audiovisual packet at second $k$ (`<|unit_start|> + 64 visual + 10 audio + <|unit_end|>`, where `2` delimiters plus `74` sensory tokens sum to `76`), and $\mathbf{O}_k$ denotes the output gate and short text burst (`<= 20` tokens) handed to asynchronous `tts_thread` and `token2wav_thread` workers. At `50%` speaking duty cycle, silent seconds consume `77` tokens (`76 + 1`) and speaking seconds average `82` tokens—just **`4,770` tokens per minute**. Combined with dual-watermark sliding windows and RoPE left-shifting, a 4-bit quantized runtime fits comfortably inside `10–12 GiB` on a `16 GiB` consumer laptop.

Two runtime mechanisms make this TDM loop practical in deployment. First is the inference-time **proactivity knob `listen_prob_scale`**. Meeting transcription demands quiet listening, whereas kitchen monitoring requires proactive speaking the moment a pot boils over. Rather than training separate checkpoints, `MiniCPM-o 4.5` scales the gate token `<|listen|>` probability by $\gamma_{\mathrm{lst}} > 0$ (`listen_prob_scale`, default `1.0`) before renormalization:

$$
\tilde{p}\!\left(\langle\mathrm{|listen|}\rangle\right) = \frac{\gamma_{\mathrm{lst}}\, p\!\left(\langle\mathrm{|listen|}\rangle\right)}{\gamma_{\mathrm{lst}}\, p\!\left(\langle\mathrm{|listen|}\rangle\right) + \sum_{v \neq \langle\mathrm{|listen|}\rangle} p(v)} \tag{19-10}
$$

Here, $p(\cdot)$ denotes the trunk's raw softmax distribution over gate tokens, $\gamma_{\mathrm{lst}}$ represents `listen_prob_scale`, and $\tilde{p}(\langle\mathrm{|listen|}\rangle)$ denotes the renormalized quiet-listening probability. Plugging in simple numbers confirms the sensitivity: if raw $p(\langle\mathrm{|listen|}\rangle) = 0.80$ (leaving `0.20` for speaking tokens), lowering $\gamma_{\mathrm{lst}} = 0.25$ turns the numerator into `0.20` and denominator into `0.20 + 0.20 = 0.40`, dropping silence probability from `80%` to **`50%`** for proactive callouts. Raising $\gamma_{\mathrm{lst}} \ge 1.0$ alongside `force_listen_count` restores calm restraint.

Second is the **sub-second `<|interrupt|>` emergency halt** that breaks one-second rigidity. Critics of `1 Hz` TDM ask whether a user interrupting at `0.2 s` must wait `800 ms` until the `1.0 s` tick for the assistant to stop. In practice, `MiniCPM-o 4.5` runs finer-grained sub-second barge-in detection alongside the trunk. Upon high-confidence interruption, the scheduler fires a sub-second `<|interrupt|>` signal across the `1.0 s` boundary, cancels `tts_thread` and `token2wav_thread`, flushes queued audio, and truncates unspoken tail tokens inside `Qwen3-8B`'s KV Cache using actual playback duration `played_ms`—keeping real barge-in cutoffs well below half a second.

Running a `10`-minute edge memory ledger using Specimen `#05`'s BF16 KV price of `144 KiB/tok` quantifies the engineering gain. In `10`-minute audio-only mode (`10` audio + `3` avg control/text tokens = `13 tok/s`), total context stays at `7,800` tokens, or **`1.07 GiB`**. Enabling `1 fps` audiovisual duplexing (`4,770 tok/min`) accumulates `47,700` tokens in `10` minutes, which would exceed `max_position_embeddings = 40,960` and consume **`6.55 GiB`** of KV memory if left unbounded. The edge runtime therefore applies a **dual-watermark sliding window (high watermark `4,000` tokens, low reset `3,500` tokens) with RoPE position left-shifting**: whenever active context hits `4,000` tokens, mid-history audiovisual chunks are evicted while preserving the initial system prompt, capping steady-state KV memory around **`~562 MiB`**.

![Figure 19-8 Comparison between Moshi 80 ms parallel dual-stream and MiniCPM-o 4.5 1 Hz proactive time-division multiplexing](../figures_en/fig117_concept_moshi_minicpm_tdm.png)

*Figure 19-8 contrasts both dominant full-duplex paradigms on a single coordinate system: left favors `80 ms` parallel lockstep for voice-only companion calls and rapid barge-ins, whereas right favors `1 Hz` proactive TDM for `16 GiB` edge camera monitoring and active reminders.*

**Training Lineage and Falsifiable Failure Boundary**: `MiniCPM-o 4.5` progresses from multimodal backbone initialization to `1 Hz` audiovisual TDM alignment and proactive/barge-in preference tuning; note that the public technical report omits proprietary training hours and per-stage learning rates, so reproductions must treat those figures as undisclosed. Its falsifiable limit lies in **sub-100 ms rhythmic synchrony and pure-voice rapid-fire banter**: locked to a `1,000 ms` macro-tick, it cannot match `Moshi` or `PersonaPlex-7B` on overlapping chuckles or `80 ms` prosodic micro-adjustments, yet stands as the best-balanced open-source template for `16 GiB` edge audiovisual assistance and strong text retention.

---

<a name="sec-19-4"></a>

## 19.4 Single-Stream Flattening and Wall-Clock Synchronization: `OmniFlatten` and `SyncLLM`

When video is unnecessary and teams want pure-voice full-duplex inside an unmodified 1D LLM—without `Moshi`'s vertical Depth head or `1 Hz` coarse slices—two fine-grained single-stream routes stand out: **`OmniFlatten`** validates fixed micro-chunk flattening at ultra-small scale, while **`SyncLLM`** defeats wide-area network jitter through explicit wall-clock anchors.

<a name="sec-19-4-1"></a>

### 19.4.1 `OmniFlatten`: `2:10` Micro-Chunk Flattening and Three-Stage Curriculum on `Qwen2-0.5B`

> **3-Second Skeleton Card**: Standard 1D causal Transformer (**`Qwen2-0.5B`** backbone) | **`0.5B` ultra-compact scale** (`14–18×` smaller than `7B–9B` peers) | Fixed micro-chunk flattening with progressive crutch-removal curriculum | Diagram in Figure 19-5 middle panel ([`arXiv:2410.17799`](https://arxiv.org/abs/2410.17799)).

Before reading `OmniFlatten`'s metrics, draw a bright scale boundary: its `Qwen2-0.5B` backbone is **`1/14` to `1/18`** the size of `Moshi-7B` or `MiniCPM-o 4.5 (9B)`. It serves as a clean mechanistic proof that an unmodified GPT architecture can learn full-duplex control, not as a same-scale latency or memory peer to `8B` models.

`OmniFlatten` rests on two clear architectural deltas:

1. **Delta 1 · Fixed `Text 2 : Speech 10` Micro-Chunks with Strict User Loss Masking**: Bidirectional audio is discretized via CosyVoice speech tokens (rendered back through OT-CFM plus HiFi-GAN) and interleaved into repeating micro-chunks of user speech, assistant text, and assistant speech—pairing **`2` assistant text tokens with `10` assistant speech tokens**. Two text tokens keep first-packet delay tight, while ten speech tokens preserve local phonetic fluency. Crucially, training applies **strict loss masking** over user speech chunks so cross-entropy trains solely on system outputs:

$$
\mathcal{L}_{\mathrm{flat}} = -\frac{1}{|\mathcal{M}_{\mathrm{sys}}|}\sum_{t \in \mathcal{M}_{\mathrm{sys}}} \log P_\theta\!\left(x_t \mid x_{<t}\right), \qquad \mathcal{M}_{\mathrm{sys}} = \left\{t \;\middle|\; x_t \in \mathcal{V}_{\mathrm{sys\text{-}txt}} \cup \mathcal{V}_{\mathrm{sys\text{-}aud}}\right\} \tag{19-11}
$$

Here, $\mathcal{M}_{\mathrm{sys}}$ denotes the set of sequence positions belonging solely to system text vocabulary $\mathcal{V}_{\mathrm{sys\text{-}txt}}$ or system audio vocabulary $\mathcal{V}_{\mathrm{sys\text{-}aud}}$, and $x_t$ represents the flattened 1D token at position $t$. Masking user loss stops background noise and speaker accents from distorting the language distribution and dedicates `100%` of the tiny `0.5B` capacity to comprehension, turn-taking, and response generation.

2. **Delta 2 · Progressive `Half-Duplex → 4-Streaming → 3-Streaming → 2-Streaming` Curriculum**: Asking a `0.5B` model to learn raw audio-only interleaving from scratch rarely converges. `OmniFlatten` starts with half-duplex voice QA, then removes text crutches in three steps. **`4-Streaming`** interleaves user text, user speech, assistant text, and assistant speech so text scaffolds turn boundaries. **`3-Streaming`** drops user text, forcing barge-in detection directly from user audio micro-chunks. **`2-Streaming`** removes assistant text as well (`lr = 2e-5`, `5` epochs), yielding pure end-to-end speech duplexing capable of crisp mid-topic interruption switches.

**Falsifiable Failure Boundary**: Bounded by `Qwen2-0.5B`, `OmniFlatten` hits an early ceiling on complex world knowledge, multi-turn logic, and heavy background chatter. Moreover, micro-chunk length hard-codes minimum barge-in granularity, and packing both speakers onto one flat timeline still inflates context faster than `Moshi`'s orthogonal stream summation.

<a name="sec-19-4-2"></a>

### 19.4.2 `SyncLLM`: Explicit `[S0]/[S1]` Wall-Clock Anchors and Lookahead Jitter Buffers

> **3-Second Skeleton Card**: `Llama-3-8B` single-stream synchronized backbone | `8B` parameters | Explicit wall-clock slice anchors engineered for wide-area RTT jitter | Original diagram in Figure 19-9 ([`arXiv:2409.15594`](https://arxiv.org/abs/2409.15594)).

Flattening deduplicated speech units into a standard LLM hides a failure mode that stays invisible on localhost yet breaks live internet calls immediately: **deduplicated tokens erase physical wall-clock time**. Fast speech may pack `20` units into one second while a quiet pause emits just `1`. Without knowing how many real milliseconds elapsed per token, adding a few hundred milliseconds of public-internet round-trip time (RTT) starves the client audio buffer and triggers harsh dropouts. Meta AI and the University of Washington designed **`SyncLLM`** specifically to solve wide-area synchronization.

![Figure 19-9 Original SyncLLM diagram: explicit time-slice synchronization clock, deduplicated units, and lookahead jitter tolerance (PF-44)](../figures/papers/tier1/PF-44.png)

*Figure 19-9 from Veluri et al. (2024, `arXiv:2409.15594`, Fig. 1, CC BY-NC-SA 4.0, reproduced unmodified for non-commercial educational use, PF-44), showing how `SyncLLM` interleaves `[S0]` and `[S1]` sync tokens across fixed wall-clock slices and uses client lookahead buffers to absorb WAN round-trip latency.*

`SyncLLM` builds physical wall-clock time straight into the token stream via three core deltas:

1. **Delta 1 · Fixed Wall-Clock Slices `[S0]/[S1]` with Intra-Chunk Deduplication**: Continuous time is partitioned into fixed slices of duration $T_c \in \{160, 240\}\ \mathrm{ms}$. Every slice enforces a mandatory pair of clock anchors—**`[S0]`** framing the system's output segment and **`[S1]`** framing the user's input segment. Within each `200 ms` slice, `25 Hz` HuBERT units are run-length deduplicated to shrink sequence length; during playback, the streaming vocoder linearly interpolates unit durations across the known fixed span $T_c$, saving tokens without ever drifting off wall-clock time.
2. **Delta 2 · Anti-Jitter Lookahead Buffer Inequality (The `L_a` Pantry Law)**: To absorb network RTT, the client requests $L_a$ future system slices ahead of playback as a local buffer. Playback stays glitch-free if and only if buffered duration covers one-way network transit $\mathrm{RTT}/2$ plus server per-chunk inference time $T_{\mathrm{infer}}$:

$$
L_a \cdot T_c \ge \frac{\mathrm{RTT}}{2} + T_{\mathrm{infer}} \implies \mathrm{RTT}_{\max} = 2\big(L_a\, T_c - T_{\mathrm{infer}}\big) \tag{19-12}
$$

Here, $L_a \in \mathbb{Z}_{+}$ denotes the client's buffered lookahead chunk count, $T_c$ denotes wall-clock duration per slice, $T_{\mathrm{infer}}$ represents average server inference latency per slice, and $\mathrm{RTT}_{\max}$ is the maximum round-trip delay sustained without audio underrun.

Quick integer arithmetic reveals the exact operational envelope. Let $T_c = 200\ \mathrm{ms}$ and $T_{\mathrm{infer}} = 45\ \mathrm{ms}$. Holding `1` lookahead chunk ($L_a = 1$) tolerates at most $\mathrm{RTT}_{\max} = 2 \times (200 - 45) = \mathbf{310\ \mathrm{ms}}$. If a transoceanic link spikes to `420 ms`, one-way transit `210 ms` plus `45 ms` compute reaches `255 ms`, starving the `200 ms` buffer by **`55 ms`** per slice and producing stuttering dropouts.

Bumping the buffer to $L_a = 2$ lifts tolerance immediately to $2 \times (400 - 45) = \mathbf{710\ \mathrm{ms}}$, restoring smooth transoceanic audio.
3. **Delta 3 · Barge-In Buffer Flush and Synthetic-Plus-Human Training**: When the user interrupts, the client flushes all unplayed $L_a$ lookahead chunks and resynchronizes user audio at the next `[S1]` wall-clock boundary. Trained on `128×A100` atop `Llama-3-8B`, `SyncLLM` first absorbs `~212k` hours of synthetic synchronized duplex data before calibrating natural turn rhythm on `2k` hours of `Fisher` human telephone recordings.

**Falsifiable Failure Boundary**: Equation (19-12) encodes an unavoidable physical trade-off—each extra lookahead chunk $L_a$ buys `+400 ms` of RTT headroom but adds a full slice (`200 ms`) of barge-in inertia. In addition, deduplicated `HuBERT` clusters discard subtle timbre cues, and speakerphone setups still require hardware AEC to keep `[S1]` free of self-echo.

---

<a name="sec-19-5"></a>

## 19.5 Codec-Free Continuous Dual-Stream: `SALMONN-omni`

All six architectures above introduce discrete audio tokens either at the input or inside the backbone. Discrete quantization imposes a stubborn trade-off: small codebooks strip out breathy laughter, sarcastic inflection, and room acoustics, whereas large codebooks bloat the LLM vocabulary and slow autoregressive convergence. Tsinghua University (lead institution) and ByteDance sidestepped discrete input codebooks altogether in **`SALMONN-omni`** (`arXiv:2505.17060`, building on `arXiv:2411.18138`), charting a **standalone codec-free continuous dual-stream** route.

![Figure 19-10 Original SALMONN-omni architecture diagram: standalone codec-free continuous streaming encoder, Thinker state transitions, and streaming speech synthesis loop (PF-24)](../figures/papers/tier1/PF-24.png)

*Figure 19-10 from Yu et al. (2025, `arXiv:2505.17060`, Fig. 1, CC BY-SA 4.0, reproduced unmodified, PF-24). The diagram shows how a causal continuous acoustic encoder drives the Thinker LLM chunk by chunk, switching between listening and speaking via explicit state-transition tokens routed directly into a streaming vocoder.*

<a name="sec-19-5-1"></a>

### 19.5.1 Standalone 32-Layer Causal Mamba Streaming Encoder and Architectural Clarification

One frequent misconception about `SALMONN-omni` must be cleared up immediately. Earlier Whisper-based audio models bolted non-causal `Whisper-large-v3` directly onto the inference front end, yet Whisper requires `30 s` bidirectional context and cannot stream chunk by chunk at low latency. In **`SALMONN-omni`** (`arXiv:2505.17060`), live inference **does not run non-causal `Whisper-large-v3` at all**. Instead, a **standalone `32`-layer causal Mamba streaming encoder ($d = 2{,}048$)** extracts **`25 Hz` continuous acoustic features** directly from live audio—`Whisper-large-v3` acts strictly as an offline distillation teacher during training to transfer multilingual acoustic perception into the causal Mamba front end.

This front-end separation delivers three concrete engineering benefits:
- **Zero discrete input quantization loss**: Continuous high-dimensional vectors preserve subtle prosodic inflections, quiet sighs, and background cues without training or maintaining multi-level input RVQ codebooks.
- **Constant streaming encoder memory**: Because the front end relies on causal state-space blocks (Mamba), chunk-by-chunk recurrent state stays strictly $O(1)$, avoiding growing encoder sliding-window caches on long calls.
- **Direct state-transition tokens driving streaming TTS**: As shown in Figure 19-10, the Thinker LLM ingests `25 Hz` continuous features per block. While holding silence, it stays inside a latent `thinking` state; upon detecting a valid turn opening, it emits `<start_speak>` (or `<shift>` on turn handover) to trigger a streaming speech synthesizer such as `CosyVoice 2` directly from continuous conditioning embeddings and text.

<a name="sec-19-5-2"></a>

### 19.5.2 Dynamic `thinking` Latent State, Internalized Echo Suppression, and Three-Stage Training Chain

`SALMONN-omni` also demonstrates how barge-in gating and partial self-echo rejection can be internalized inside latent state transitions. On a live speakerphone, block-$t$ mixed microphone features $\mathbf{z}_{t}^{\mathrm{mix}}$ exiting the causal Mamba encoder blend user speech, room noise, and the system's own leaked playback echo. Because the Thinker context already stores its own past outputs $\mathbf{y}_{<t}$, each block updates a dynamic `thinking` state $\mathbf{s}_{t}^{\mathrm{thk}}$ and selects transition action $a_t \in \{\langle\mathrm{think}\rangle, \langle\mathrm{start\_speak}\rangle, \langle\mathrm{shift}\rangle\}$ by contrasting live mixed input against its own speech history:

$$
\mathbf{s}_{t}^{\mathrm{thk}} = f_{\theta}\!\left(\mathbf{z}_{1:t}^{\mathrm{mix}},\; \mathbf{y}_{<t},\; \mathbf{s}_{<t}^{\mathrm{thk}}\right), \qquad P\!\left(a_t,\, \mathbf{y}_t \mid \mathbf{z}_{1:t}^{\mathrm{mix}},\, \mathbf{y}_{<t}\right) = P\!\left(a_t \mid \mathbf{s}_{t}^{\mathrm{thk}}\right)\, P\!\left(\mathbf{y}_t \mid \mathbf{s}_{t}^{\mathrm{thk}},\, a_t\right) \tag{19-13}
$$

Here, $\mathbf{z}_{1:t}^{\mathrm{mix}}$ denotes causal Mamba continuous mixed-audio features through block $t$, $\mathbf{y}_{<t}$ represents the system's prior output representations, $\mathbf{s}_{t}^{\mathrm{thk}}$ denotes the dynamic thinking latent state, and $a_t$ is the discrete state-transition token. The physical intuition is direct: when microphone acoustics match the semantics and rhythm of $\mathbf{y}_{<t}$, the network recognizes its own echo and keeps speaking; only when orthogonal new user intent appears ("Wait, move it to Wednesday") does the Thinker emit `<shift>` to yield immediately.

![Figure 19-11 Original SALMONN-omni three-stage training pipeline: modality alignment, multi-task full-duplex SFT, and interactive preference alignment (PF-17)](../figures/papers/tier1/PF-17.png)

*Figure 19-11 from Yu et al. (2025, `arXiv:2505.17060`, Fig. 3, CC BY-SA 4.0, reproduced unmodified, PF-17), illustrating `SALMONN-omni`'s progression from encoder distillation and modality alignment through multi-task full-duplex fine-tuning to preference alignment via DPO/RL.*

To make latent echo rejection and `<start_speak>` / `<shift>` transitions reliable in practice, Figure 19-11 lays out a three-stage training chain. Stage 1 runs **causal encoder distillation and modality alignment**, mapping `25 Hz` Mamba features into Thinker space. Stage 2 executes **multi-task full-duplex SFT** spanning barge-ins, mixed echo, backchannels, and background noise. Stage 3 applies **interactive preference alignment (DPO / RL)**, contrasting timely yields against floor-hogging and steady echo-resistant speech against false self-stops:

$$
\mathcal{L}_{\mathrm{DPO}}^{\mathrm{duplex}} = -\mathbb{E}\!\left[\log \sigma\!\left(\beta_{\mathrm{KL}}\log\frac{\pi_\theta(\tau^{+} \mid \mathbf{z})}{\pi_{\mathrm{ref}}(\tau^{+} \mid \mathbf{z})} - \beta_{\mathrm{KL}}\log\frac{\pi_\theta(\tau^{-} \mid \mathbf{z})}{\pi_{\mathrm{ref}}(\tau^{-} \mid \mathbf{z})}\right)\right] \tag{19-14}
$$

Here, $\tau^{+}$ and $\tau^{-}$ denote preferred and dispreferred full-duplex state-and-response trajectories for the same input audio stream $\mathbf{z}$, $\pi_\theta$ and $\pi_{\mathrm{ref}}$ denote the active and reference policies, $\beta_{\mathrm{KL}}$ represents the KL divergence penalty (typically `~0.2` with `lr ≈ 1e-5`), and $\sigma(\cdot)$ is the logistic sigmoid. Interactive alignment lifts barge-in accuracy and naturalness decisively over purely supervised baselines.

**Falsifiable Failure Boundary**: Dropping discrete input codebooks preserves rich paralinguistics and yields useful neural echo resistance, yet continuous feature vectors cannot travel across narrow public links at `1.1 kbps` like `Mimi` indices or share a single discrete token vocabulary. Furthermore, under heavy reverberation (`RT60 > 0.8 s`) or severe speaker clipping, latent echo comparison trails hardware reference-channel AEC, so production speakerphones should keep physical AEC as the first line of defense.

---

<a name="sec-19-6"></a>

## 19.6 Comparison of Seven Native Full-Duplex Architectures, Microscope Lab, and Self-Check

Placing all **7 native full-duplex architectures** from this chapter into one `7`-column reference matrix highlights how parallel dual-stream, TDM/flattening, and codec-free continuous routes trade off latency, intelligence, and infrastructure fit. Chapter 20 §20.4 provides the complete `14`-system panoramic ledger and five-step selection decision tree.

| Architecture (Route) | Backbone Scale and Core Cadence | Input / Output Stream Topology | Turn-Taking and Barge-In Mechanism | Training Profile and Key Evidence | Primary Strengths | Falsifiable Failure Boundary |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **`Moshi`**<br>(Parallel Dual-Stream) | `Helium 7B` / **`80 ms` (`12.5 Hz`)** | 17-stream orthogonal sum → Temporal + Depth → `Mimi` 8-RVQ | Monologue yields via `<PAD>`; `160 ms` floor, `~200–265 ms` live | `Helium 7B` `2.1T` text (`BS 4.2M`) + **`7M` h** audio; `100:1` loss; **no GRPO** | Ultra-fast lockstep, `1.00` yield rate, `1.1 kbps` bitrate | Speech tax (FDB semantics `0.77/5`), `0.99` pause takeover, fixed voice, needs hardware AEC |
| **`PersonaPlex-7B`**<br>(Parallel Dual-Stream) | `Moshi 7B` / **`80 ms` (`12.5 Hz`)** | Voice audio + role text hybrid prompt + `440 Hz` sentinel + KV Pinning | Inherits `80 ms` lockstep; public `v1` smooth latency **`170 ms`** | `< 5,000 h` dual-source SFT (`1,217 h` Fisher + synthetic service) | Zero-shot voice/role swap, FDB semantics `4.29/5`, pause `0.358` | Dialogue facts beyond $W-S_p$ roll off; speakerphones still require hardware AEC |
| **`dGSLM`**<br>(Parallel Dual-Stream) | Dual-tower `6+6L` / **`20 ms` (`50 Hz`)** | Text-free HuBERT $k=500$ units + top-4 causal cross-channel attention | Edge Unit + Delayed Duration drive implicit dual-tower turns | Pure `Fisher` stereo telephone text-free self-supervision | Emergent overlapping laughter and smooth turn rhythm without text | No text alignment causes semantic collapse (FDB semantics **`0.20/5`**) |
| **`MiniCPM-o 4.5`**<br>(Time-Division TDM) | `Qwen3-8B` (`9B` total) / **`1 Hz` macro + `10 Hz` audio** | `64` visual + `10` audio packed per `<unit>`, async `20L` S3 TTS | `listen_prob_scale` proactivity knob + sub-second `<\|interrupt\|>` and `played_ms` trim | Multimodal base + `1 Hz` TDM SFT + alignment (private hours undisclosed) | Unmodified LLM, minimal speech tax, `16 GiB` edge audiovisual proactivity | `1 Hz` macro-tick trails `80 ms` dual-stream on dense overlapping banter |
| **`OmniFlatten`**<br>(Single-Stream Flatten) | **`Qwen2-0.5B`** / fixed micro-chunks | Flat cycle of user audio + assistant `Text 2 : Speech 10` | Micro-chunk boundaries; strict user Loss Masking against noise | Half-duplex → `4 → 3 → 2-Streaming` crutch-removal curriculum | Zero GPT architecture changes; proves end-to-end duplex at `0.5B` | `16×` smaller than `8B` peers; knowledge and noise tolerance hit early ceiling |
| **`SyncLLM`**<br>(Wall-Clock Single-Stream) | `Llama-3-8B` / **`160–240 ms` slices** | Forced `[S0]/[S1]` clock anchors + deduplicated HuBERT units | Client holds $L_a$ lookahead chunks for RTT; flushes and relocks on barge-in | `128×A100`: `212k h` synthetic + `2k h` Fisher human calibration | Explicit physical wall clock; $L_a=2$ rides through **`710 ms`** WAN RTT | Each lookahead chunk adds `200 ms` barge-in lag; deduplication loses fine cues |
| **`SALMONN-omni`**<br>(Codec-Free Continuous) | `Llama-3-8B` + `32L` Mamba / **`25 Hz` continuous** | Inference causal Mamba continuous features → Thinker → `CosyVoice 2` | Dynamic `thinking` state + `<start_speak>`/`<shift>` with latent echo shield | Offline `Whisper-large-v3` distillation → multi-task SFT → DPO/RL | Zero input codec quantization loss; rich paralinguistics and mild echo shield | Heavy reverb/clipping still needs hardware AEC; unsuitable for `1.1 kbps` links |

![Figure 19-12 Linear timeline comparison of five open-source full-duplex paradigms under a t = 400 ms barge-in event](../figures_en/svg/svg_ch09_duplex_paradigms.svg)

*Figure 19-12 places five open-source full-duplex timing paradigms onto one `0–1,000 ms` linear timeline during a `t = 400 ms` user barge-in, giving a unified visual ruler for frame arrival, playback halt, and takeover speech before interactive microscope testing.*

To ground all seven systems in a single realistic call, the table below tracks a `3.2 s` speakerphone rebooking clip—`-8 dB / +45 ms` echo leakage (`0.00–1.00 s`), a `280 ms` soft "uh-huh" backchannel (`1.00–1.35 s`), an urgent "Wait, move it to Wednesday!" barge-in (`1.60–1.85 s`), and clean takeover (`1.85–3.20 s`)—across all four native clocking families:

| Physical Time and Event | **`Moshi` / `PersonaPlex-7B`** (`80 ms` Lockstep) | **`MiniCPM-o 4.5`** (`1 Hz` TDM + Sub-Second Halt) | **`OmniFlatten` / `SyncLLM`** (Micro-Chunk / Wall-Clock) | **`SALMONN-omni`** (`25 Hz` Continuous Mamba) |
| :--- | :--- | :--- | :--- | :--- |
| **`0.00–1.00 s`**<br>Speakerphone leak `-8 dB` | No built-in echo ref; needs hardware AEC or leaks trigger self-stops | Front-end AEC cleans Whisper input; `1.0 s` `<unit>` holds `<\|speak\|>` | Needs hardware AEC to keep user chunks and `[S1]` echo-free | Contrasts mix against own history $\mathbf{y}_{<t}$ to reject mild self-echo |
| **`1.00–1.35 s`**<br>Soft "uh-huh" `280 ms` | Base `Moshi` false-stops (`BC TOR 1.00`); `PersonaPlex-v1` cuts to `0.27` | Short cue stays below sub-second gate; async `tts_thread` finishes cleanly | `SyncLLM` tolerates brief overlap within `200 ms`; `OmniFlatten` tracks chunk bounds | Dynamic `thinking` latent recognizes backchannel and withholds `<shift>` |
| **`1.60–1.85 s`**<br>Urgent rebooking barge-in | Monologue flips to `<PAD>` within `2–3` beats (`160–240 ms`) | Sub-second `<\|interrupt\|>` halts both threads and trims via `played_ms` | `SyncLLM` flushes $L_a$ lookahead chunks and relocks at next `[S1]` | Detects orthogonal user intent and fires `<shift>` immediately |
| **`1.85–3.20 s`**<br>Turn release and takeover | `PersonaPlex-v1` speaks in **`~170 ms`**, `4.29/5` semantics, pinned persona | Next `2.0 s` `<unit>` enters `Qwen3-8B` KV; `<\|speak\|>` starts in `300–500 ms` | Deduplicated or flat chunks continue seamlessly; $L_a=2$ smooths WAN jitter | Fires `<start_speak>` to stream the revised flight reply via `CosyVoice 2` |

<a name="sec-19-6-1"></a>

### 19.6.1 Hands-On Verification: Reproducing Dual-Stream Boundaries in `Sim 18` and `G28`

Complete this 10-minute verification loop right after reading to lock every beat, latency floor, and barge-in threshold into muscle memory:

1. **Run the `G28` pure-NumPy dual-stream kernel**: From the repository root, run `.venv/bin/python -c "import json; from codes.kernels.g28_moshi_dual_stream_step import run_demo; print(json.dumps(run_demo(), indent=2))"`. Confirm `first_frame_ready_ms = 160.0`, `depth_flops_saved_ratio = 0.5`, and `system_logits_max_diff = 0.0`. For an extra check, call `moshi_delay_align` with `delta_a = 2` and verify that first-frame readiness jumps to `240.0 ms`.
2. **Stress-test three counterexamples in [Sim 18 Full-Duplex Timeline Microscope](../assets/readme/lab/sim18_duplex_timeline_microscope.html?lang=en)**: The micro-simulator aligns multiple architectures on one `0–3,200 ms` physical timeline. Toggle all three top counterexamples in sequence. Start with **Counterexample A (Backchannel Hypersensitivity, threshold `0.20`)** and step beat by beat (`-80 ms` / `+80 ms`) to watch a polite "uh-huh" kill assistant playback. Switch to **Counterexample B (No Hardware AEC, `80%` echo residual)** and play the Audio Pack v2 stereo audition bench below to hear self-echo trigger repeated self-interruptions. Finish with **Counterexample C (High-Jitter WAN, `160 ms` jitter + `0.75` threshold)** and drag the jitter and `θ_barge` sliders to feel the latency-vs.-smoothness trade-off behind Equation (19-12).

<a name="sec-19-6-2"></a>

### 19.6.2 Chapter Self-Check Questions (Full Worked Solutions and Numeric Oracles in Standalone Workbook)

1. <a id="q-e19-01"></a>**[Compute and Latency]** Suppose `Moshi`'s `Mimi` codec scales from `8` codebooks to `12` codebooks while keeping `12.5 Hz` frame rate and $\Delta_a = 1$. With `skip_user_depth = True` enabled at inference, how many concurrent streams enter the horizontal trunk per beat, by what factor does orthogonal addition shrink self-attention area versus serial flattening, and does the theoretical first-frame latency floor change?
   <details><summary>Click to expand 1-line hint</summary>Total concurrent streams equal `1 + 2Q`, attention area scales quadratically with stream count, and Equation (19-4) depends solely on $f_r$ and $\Delta_a$, independent of $Q$.</details>

2. <a id="q-e19-02"></a>**[Gating Probability Arithmetic]** At a `1 Hz` `<unit>` boundary in `MiniCPM-o 4.5`, raw silence probability is `0.75` and all speaking candidates sum to `0.25`. To lower silence probability to `0.50` for proactive reminders, what value of `listen_prob_scale` ($\gamma_{\mathrm{lst}}$) should the product team configure?
   <details><summary>Click to expand 1-line hint</summary>Substitute into Equation (19-10) so $\frac{0.75\,\gamma_{\mathrm{lst}}}{0.75\,\gamma_{\mathrm{lst}} + 0.25} = 0.50$, yielding $\gamma_{\mathrm{lst}} = 1/3 \approx 0.33$.</details>

3. <a id="q-e19-03"></a>**[Jitter Buffer Sizing]** An international call sees WAN RTT fluctuate between `360 ms` and `540 ms`. Deploying `SyncLLM` with slice length $T_c = 160\ \mathrm{ms}$ and server per-slice compute $T_{\mathrm{infer}} = 40\ \mathrm{ms}$, what minimum integer lookahead $L_a$ guarantees zero underruns, and how much extra barge-in inertia does it introduce?
   <details><summary>Click to expand 1-line hint</summary>Equation (19-12) requires $160\,L_a \ge 540/2 + 40 = 310\ \mathrm{ms}$, giving minimum integer $L_a = 2$ and a $2 \times 160 = 320\ \mathrm{ms}$ barge-in inertia window.</details>

4. <a id="q-e19-04"></a>**[Architecture Diagnosis]** Why does `PersonaPlex-7B` inject a `440 Hz` sine tone—rather than digital zero silence—into the user audio track during role-prompt prefill? What live failure symptom appears first if an engineer accidentally substitutes silence?
   <details><summary>Click to expand 1-line hint</summary>Recall `Moshi`'s telephone-trained instinct: sustained digital silence on the user track signals "my turn to break the ice," causing distribution shift and erratic opening barge-ins.</details>

> **Cross-Chapter Handoff to [Chapter 20 · Full-Duplex Dialogue Architectures (Part II)](20_full-duplex-bypass-ssm-frontiers.md)**: First, this chapter dissected 7 native full-duplex architectures spanning parallel dual-stream, TDM/flattening, and codec-free continuous streams, revealing both millisecond lockstep floors and the twin bottlenecks of full-parameter speech tax and growing KV memory. Second, teams needing zero text-intelligence degradation alongside dozens of hour-long calls per GPU require fundamentally different engineering mechanisms. Third, Chapter 20 unpacks frozen-backbone bypasses, dual-resolution compression, constant-memory state-space models, five native frontier breakthroughs, and `MoshiVis`, concluding with a complete 14-architecture selection tree.

## Further Reading and Primary References

1. **Parallel Dual-Stream Route**: Nguyen et al. (2023), *Generative Spoken Dialogue Language Modeling (dGSLM)* (`arXiv:2203.16502`); Défossez et al. (2024), *Moshi: a speech-text foundation model for real-time dialogue* (`arXiv:2410.00037`); Roy et al. (2026), *PersonaPlex: Voice and Role Control for Full Duplex Conversational Speech Models* (`arXiv:2602.06053`); Ohashi et al. (2026), *Multi-Faceted Interactivity Alignment in Full-Duplex Speech Models* (`arXiv:2606.11167`).
2. **Time-Division Multiplexing and Single-Stream Sync Route**: Veluri et al. (2024), *Beyond Turn-Based Interfaces: Synchronous LLMs as Full-Duplex Dialogue Agents (SyncLLM)* (`arXiv:2409.15594`); Zhang et al. (2024), *OmniFlatten: An End-to-end GPT Model for Seamless Voice Conversation* (`arXiv:2410.17799`); Cui et al. (2026), *MiniCPM-o 4.5: Towards Real-Time Full-Duplex Omni-Modal Interaction* (`arXiv:2604.27393`).
3. **Codec-Free Continuous Dual-Stream and Benchmarks**: Yu et al. (2025), *SALMONN-omni: A Standalone Speech LLM without Codec Injection for Full-duplex Conversation* (`arXiv:2505.17060`, early codec-free study `arXiv:2411.18138`); Lin et al. (2025), *Full-Duplex-Bench* (`arXiv:2503.04721`, v1.5 `arXiv:2507.23159`, v2 `arXiv:2510.07838`); Lu et al. (2026), *A Survey of Full-Duplex Spoken Dialogue Systems* (`arXiv:2606.19453`).
