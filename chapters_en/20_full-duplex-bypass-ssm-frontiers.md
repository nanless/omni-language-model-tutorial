# Chapter 20 · Full-Duplex Dialogue Architectures (Part II): Frozen Bypasses, State-Space Models, and Native Frontiers

🌐 [简体中文](../chapters/20_full-duplex-bypass-ssm-frontiers.md) ｜ **English**

> **Estimated Reading Budget**: Quick scan of the 7 bypass/SSM architectures plus 5 frontier breakthroughs `30 min` | Deep read of Specimen `#17`, state-space ring-snapshot memory ledger, and 14-architecture decision tree `70–80 min` | Interactive testing of barge-in policies and double-buffer swap logic `25 min`.
>
> **Dual-Track Reading Path (`Skip-to-Delta`)**:
>
> - *Algorithm engineers upgrading an existing LLM to full-duplex with zero text degradation and modest compute*: Focus on §20.1.1 (`Freeze-Omni` frozen bypass flagship), §20.1.5 (`Fun-Audio-Chat` dual-resolution DRSR and Specimen `#17` template analysis), and §20.2.4 (`AdaptDuplex` zero-retrain logit bias tuning).
> - *Systems architects planning long-call memory ceilings, enterprise selection, and next-generation multimodal pipelines*: Prioritize §20.1.7 (constant-memory SSM/hybrid-linear attention and `500 ms` ring-snapshot rollback), §20.2 (five native frontier breakthroughs), §20.3 (`MoshiVis` live audiovisual cross-attention), and the 14-system selection ledger and decision tree in §20.4.
>
> **Prerequisites and Hands-On Entry Points**: Chapter 19 dissected 7 native full-duplex models across parallel dual-stream, TDM, and codec-free continuous routes, clarifying millisecond lockstep floors alongside the twin bottlenecks of full-parameter speech tax and KV Cache bloat. This chapter covers the complementary half of the landscape: **7 frozen-bypass, dual-resolution, and state-space architectures**, **5 native frontier breakthroughs** that internalize external engineering patches into the network, and **`MoshiVis`** for live visual injection atop an `80 ms` lockstep trunk. Companion assets include official specimens [`17_fun_audio_chat_8b_config.json`](../assets/configs/specimens/17_fun_audio_chat_8b_config.json) and [`17_fun_audio_chat_template.jinja`](../assets/configs/specimens/17_fun_audio_chat_template.jinja), linked with [Lab 4 Full-Duplex Five-State FSM](../assets/readme/lab/lab04_duplex_latency_bargein.html?lang=en) and [Sim 18 Full-Duplex Timeline Microscope](../assets/readme/lab/sim18_duplex_timeline_microscope.html?lang=en). Chapter 21 then connects these neural backbones to asynchronous tool execution, transactional compensation, and per-minute production cost modeling.

In production deployments, teams eager to fine-tune a high-IQ open text LLM end-to-end into a native full-duplex voice model routinely hit two sobering realities on acceptance day. The first is **intelligence erosion (the speech tax)**: on `VoiceBench` (`arXiv:2410.17196`) over the same `LLaMA-3.1-8B` backbone, backpropagating continuous speech gradients into the language trunk slashes complex instruction following (IFEval) from `69.53` down to `14.87`—a `54.66`-point drop—and drops safety refusal (AdvBench) from `98.08` to `11.35`. Even the native dual-stream flagship `Moshi` trails same-size cascades on open instruction reasoning. The second reality is the **long-call memory wall**: an `8B` GQA trunk (`32` layers, `8` KV heads, `head_dim = 128`, `64 KiB/tok` in FP8) running a `60`-minute `12.5 Hz` audio-only call accumulates `45,000` audio tokens (`2.75 GiB` per stream); adding prompts and dialogue text pushes `32` concurrent streams to **`96.00 GiB`**, blowing past a single `80 GiB` data-center GPU.

To deliver responsive full-duplex interaction without sacrificing text intelligence or exhausting single-GPU memory, industry and academia built a complementary trajectory. First, **seven bypass, dual-instance, external-filter, middle-fusion, dual-resolution, and state-space (SSM) architectures** shield the language brain while slashing compute and memory. Second, **five native breakthroughs**—`DuplexSLA`, `Self-Listening`, `Speculative Listening`, `AdaptDuplex`, and `StepAudio 3 Realtime`—fold rollback, speculation, tool coordination, and persona tuning directly inside the network, while **`MoshiVis`** grafts live vision onto an `80 ms` beat. We trace this progression layer by layer below.

---

<a name="sec-20-1"></a>

## 20.1 Frozen Bypasses, Dual Resolution, and State-Space Models: Seven Architectures Dissected

Before examining each chassis in detail, Figure 20-1 maps the shared engineering intent across all seven systems. Rather than rebuilding a `17`-stream lockstep giant from scratch, each architecture targets one or more of three core pain points: preserving LLM IQ, cutting redundant acoustic tokens, and ending linear KV Cache growth on hour-long calls.

![Figure 20-1 Panoramic comparison of seven frozen-bypass, dual-resolution, and state-space full-duplex architectures (Freeze-Omni / VITA-1.5 / FlexDuo / LSLM / Fun-Audio-Chat / Mini-Omni2 / DuplexMamba)](../figures_en/svg/svg_v3_v3_06_bypass_ssm_7models.svg)

*Figure 20-1 contrasts the seven architectures of this section: the top row groups IQ-preserving and lightweight wrappers (`Freeze-Omni`, `VITA-1.5`, `FlexDuo`, and middle-fusion `LSLM`), while the bottom row groups dual-resolution `Fun-Audio-Chat`, compact parallel `Mini-Omni2`, and constant-memory `DuplexMamba` plus hybrid-linear ring-snapshot rollback.*

<a name="sec-20-1-1"></a>

### 20.1.1 Bypass Flagship: `Freeze-Omni` Zero-Gradient Freezing, Buffer A/B Swap, and 3+3 Decoupled Training

If your team already owns a well-aligned text LLM such as `Qwen2-7B-Instruct`, has only `8` GPUs, and refuses to risk safety guardrails or reasoning quality under hundred-GPU pretraining, **`Freeze-Omni`** (`arXiv:2411.00774`) is the essential bypass blueprint. As illustrated in the top row of Figure 20-2, it bolts a streaming ear, a three-state turn referee, and a streaming vocal tract onto a completely sealed text engine.

![Figure 20-2 Three-way comparison of frozen-backbone sidecar, dual-instance hot-swap, and external filter gateway (Freeze-Omni / VITA-1.5 / FlexDuo)](../figures_en/svg/svg_arch_ch09_sidecar_freezeomni_flexduo_vita.svg)

*Figure 20-2 compares three low-invasion bypass topologies: top row shows `Freeze-Omni` locking `Qwen2-7B` weights with a three-state head and double-buffer swap; middle row shows `VITA-1.5` driving dual-instance hot-swap via `<1>/<2>` tokens; bottom row shows `FlexDuo` inserting a plug-in `Idle`-gated sliding control plane ahead of any half-duplex LLM.*

**First, end-to-end stream topology.** After hardware AEC and framing, microphone audio enters a `~350M`-parameter **streaming speech encoder** (`4×` convolutional downsampling plus `24` chunk-causal Transformer layers of width `1,024`) emitting **`12.5 Hz`** continuous features through a lightweight adapter into a **strictly frozen (zero-gradient) `Qwen2-7B-Instruct`** trunk. On the output side, rather than expanding the LLM vocabulary with audio codes, text hidden states feed two compact `4`-layer acoustic subnets (non-autoregressive NAR and autoregressive AR decoders, `~120M` each) that generate `40 Hz` single-codebook custom `TiCodec` tokens (vocab `1,024`) for real-time `24 kHz` streaming synthesis.

**Second, chunk-level three-state head and class-imbalance cure.** Because frozen `7B` weights cannot acquire implicit `Moshi`-style silence via full fine-tuning, `Freeze-Omni` attaches a lightweight **three-state classification head** onto the top frozen hidden state. For every incoming chunk $k$, it predicts `State 0` (continue listening), `State 1` (user barge-in: stop playback and flush immediately), or `State 2` (clean end-of-turn: begin assistant reply). Because over `90%` of live chunks belong to `State 0`, uniform cross-entropy causes the classifier to collapse into always predicting `State 0` and miss every barge-in. Training therefore requires explicit class-weighted cross-entropy:

$$
\mathcal{L}_{\mathrm{state}} = -\frac{1}{K}\sum_{k=1}^{K}\sum_{c \in \{0,1,2\}} \alpha_c\,\mathbb{I}\!\left[y_k = c\right]\log P_{\psi}\!\left(c \mid \mathbf{h}_{k}^{\mathrm{frozen}}\right), \qquad \alpha_1 > \alpha_2 > \alpha_0 \tag{20-1}
$$

Here, $K$ denotes total audio chunks in a session, $\mathbf{h}_{k}^{\mathrm{frozen}}$ represents the frozen `Qwen2-7B` hidden state on chunk $k$, $P_{\psi}$ denotes the compact trainable three-state classifier, $y_k \in \{0, 1, 2\}$ is the ground-truth floor state, and $\alpha_c$ represents per-class loss weights. Ordering $\alpha_1 > \alpha_2 > \alpha_0$ amplifies interruption gradients so the small head learns crisp barge-in sensitivity from just hours of data.

**Third, Buffer A / Buffer B double-buffer swap.** To keep listening uninterrupted while speaking and cut cleanly on barge-in, the serving scheduler alternates two buffers (`Buffer A` and `Buffer B`). While `Buffer A` streams response states to the vocal decoders, the listener writes fresh microphone chunks into `Buffer B` for three-state scoring. Whenever `State 1` triggers, the scheduler executes deterministic atomic handover:

```python
# Freeze-Omni double-buffer swap and frozen-prefix KV truncation skeleton
def on_audio_chunk(chunk_pcm, active_buf, listen_buf, session):
    feat = stream_encoder.step(chunk_pcm)
    listen_buf.append(feat)
    state = state_head.predict(frozen_llm.peek_hidden(listen_buf))
    if state == STATE_INTERRUPT and session.is_speaking:
        session.tts_queue.clear()                      # Flush unplayed vocoder frames immediately
        session.trim_kv_to_played_ms(session.played_ms)  # Trim prefix KV to actual played audio
        active_buf, listen_buf = listen_buf, active_buf  # Atomic read/write buffer swap
        listen_buf.reset()
        session.switch_to_listen()
    elif state == STATE_END_OF_TURN:
        session.trigger_response(active_buf)
    return active_buf, listen_buf
```

**Fourth, why `8` GPUs suffice (3+3 decoupled training causality).** Freezing the language trunk severs gradient interference between speech comprehension and speech synthesis, splitting training into two independent `3`-stage tracks: **3 input stages** (acoustic alignment → multi-turn spoken QA → three-state head tuning) and **3 output stages** (custom `TiCodec` pretraining → NAR/AR decoder mapping → streaming synthesis tuning). Without repeatedly retraining `7B` weights, `~60k` multi-turn dialogues on `8` GPUs complete the full pipeline.

**Falsifiable Failure Boundary**: Zero-gradient freezing earns **`0%` text forgetting** and a strong **`3.62 / 5`** semantic score on `Full-Duplex-Bench`, yet incurs a clear latency and prosody ceiling. Chunk framing, streaming encoding, three-state scoring, and serial NAR/AR/`TiCodec` decoding push smooth turn latency to **`953 ms`** (far slower than `PersonaPlex-7B`'s `170 ms`), and because the frozen brain never saw stereo turn rhythms, it struggles to emit natural backchannels and suffers a `0.64` backchannel interruption rate.

<a name="sec-20-1-2"></a>

### 20.1.2 `VITA-1.5`: Wake-Word-Free State Tokens and Dual-Instance Hot-Swap

> **3-Second Skeleton Card**: Multimodal audiovisual LLM (dual concurrent instances `A ∥ B`) | `7B` per instance (`2×` runtime memory) | Service-layer hot-swap replacing internal dual-stream surgery | Diagram in Figure 20-2 middle row ([`arXiv:2408.05211`](https://arxiv.org/abs/2408.05211), [`arXiv:2501.01957`](https://arxiv.org/abs/2501.01957)).

When a team already has a capable audiovisual LLM lacking internal dual-stream lockstep, **`VITA` and `VITA-1.5`** demonstrate a direct systems workaround built on two surgical deltas.

First is **vocabulary-level wake-word-free state tokens**. `VITA-1.5` adds three control symbols to its text vocabulary: **`<1>`** flags an audio clip as valid human speech directed at the assistant, **`<2>`** flags room noise or background chatter so the model stays silent without requiring "Hey Siri" wake words, and **`<end>`** closes a completed turn.

Second is **dual-instance hot-swapping (`Instance A` speaking ∥ `Instance B` listening)**. As shown in Figure 20-2 middle row, serving hosts two active model contexts sharing weights. While `Instance A` streams its reply, `Instance B` continuously inspects fresh microphone chunks. Emitting `<2>` ignores coughs or television noise without disturbing `A`; emitting `<1>` immediately kills `A`'s playback, copies `A`'s dialogue history truncated to `played_ms` into `B`, promotes `B` to speaker, and flips roles. The exact memory and handoff latency costs follow:

$$
M_{\mathrm{VITA}}^{\mathrm{dual}} = M_{\mathrm{weight}} + 2\,\mathrm{VRAM}_{\mathrm{KV}}(T), \qquad \Delta_{\mathrm{swap}} = t_{\mathrm{cls}}(\langle 1\rangle) + t_{\mathrm{sync}}(\mathrm{played\_ms}) + t_{\mathrm{TTFA}}^{(B)} \tag{20-2}
$$

Here, $M_{\mathrm{weight}}$ denotes read-only shared model weights inside one serving process, $2\,\mathrm{VRAM}_{\mathrm{KV}}(T)$ represents doubled KV Cache memory for two live contexts (weights also double across separate processes), and $\Delta_{\mathrm{swap}}$ denotes total barge-in hot-swap delay summing `Instance B`'s `<1>` classification time $t_{\mathrm{cls}}$, played-history sync time $t_{\mathrm{sync}}$, and `Instance B`'s time-to-first-audio $t_{\mathrm{TTFA}}^{(B)}$.

**Falsifiable Failure Boundary**: `VITA-1.5` upgrades an audiovisual LLM into a wake-word-free duplex assistant with minimal retraining, yet dual KV contexts halve per-GPU concurrency, and serial classification plus history sync push live barge-in handoffs into **`~1.0–1.5 s`**—too slow for brisk conversational banter.

<a name="sec-20-1-3"></a>

### 20.1.3 `FlexDuo`: Pluggable `120 ms` Sliding Control Plane and Selective-Listening `Idle` State

> **3-Second Skeleton Card**: External three-state control plane (`Idle / Listen / Speak`) + any half-duplex LLM | Ultra-lightweight gate | Cocktail-party noise filter inspired by human selective listening | Diagram in Figure 20-2 bottom row ([`arXiv:2502.13472`](https://arxiv.org/abs/2502.13472)).

Both `Freeze-Omni` and `VITA-1.5` still require per-model adapters or duplicated instances. Can a model-agnostic smart gateway sit in front of any existing spoken LLM to grant full-duplex resilience while filtering coughs and brief "uh-huh" cues? **`FlexDuo`** solves this by splitting the classic two-state listen/speak toggle into three states with an explicit **`Idle` noise-buffering state**.

In a noisy living room or office, human selective listening prevents television chatter or a partner's brief "mm-hmm" from derailing our train of thought. As shown in Figure 20-2 bottom row, `FlexDuo` slides a **`120 ms`** window through a compact three-state gate: only chunks classified as `Listen` (genuine user queries) enter the backend LLM's context buffer $\mathcal{C}_t$. Coughs, far-field talkers, filler words, and non-interrupting backchannels routed to `Idle` are silently dropped at the gate, keeping **every single byte out of the LLM's KV Cache**:

$$
\mathcal{C}_t = \begin{cases} \mathcal{C}_{t-1} \Vert \mathbf{u}_t, & \hat{z}_t = \mathrm{Listen}, \\ \mathcal{C}_{t-1}, & \hat{z}_t \in \{\mathrm{Idle},\, \mathrm{Speak}\}. \end{cases} \tag{20-3}
$$

Here, $\mathcal{C}_t$ denotes the sanitized input sequence passed to the backend spoken LLM at step $t$, $\mathbf{u}_t$ represents the incoming `120 ms` audio window, and $\hat{z}_t \in \{\mathrm{Idle}, \mathrm{Listen}, \mathrm{Speak}\}$ is the external control-plane verdict. On public noisy and overlapping benchmarks, adding this semantic `Idle` valve alone cuts **False Interruption Rate by `23%–24.9%`** without retraining a single backend parameter.

**Falsifiable Failure Boundary**: Decoupling the front gate from the backend LLM creates a pragmatic blind spot. Because the lightweight gate cannot inspect deep multi-turn dialogue state—such as whether the assistant just asked a yes/no confirmation question—it can misclassify a concise confirmation "okay" as an `Idle` backchannel and drop it.

![Figure 20-3 End-to-end loop linking external duplex control planes (AEC3 / Schmitt VAD / dual EOT / five-state FSM) with internalized bias and self-listening paths](../figures_en/svg/svg_arch_ch09_duplex_control_stack.svg)

*Figure 20-3 shows how external control layers (`FlexDuo`, AEC3 echo cancellation, and a five-state FSM) interface with a backend LLM, while the right-hand green loop previews §20.2's internalized `AdaptDuplex` bias and `Self-Listening` playback feedback.*

<a name="sec-20-1-4"></a>

### 20.1.4 `LSLM`: Middle-Layer Dual-Channel Fusion Optimum and `<IRQ>` Stop Token

> **3-Second Skeleton Card**: Autoregressive speaking trunk + streaming SSL listening channel fused inside one backbone | Medium-scale prototype | First systematic ablation proving the middle-layer fusion Pareto optimum | Diagram in Chapter 19 Figure 19-5 right panel ([`arXiv:2408.02622`](https://arxiv.org/abs/2408.02622)).

Suppose you want to inject continuous streaming listening features directly inside a speaking Transformer without dual instances or coarse input quantization. One architectural choice dominates all others: **at which layer depth should listening features enter the trunk?** **`LSLM` (Listening-while-Speaking Language Model)** settled this question via systematic early-, middle-, and late-fusion ablations.

`LSLM` pairs a discrete autoregressive speaking trunk with a streaming self-supervised listening encoder that extracts continuous microphone representations $\mathbf{z}_{t}^{\mathrm{SSL}}$. Injecting $\mathbf{z}_{t}^{\mathrm{SSL}}$ at different depths produced a sharp three-way split:
- **Early-layer injection**: Background noise and foreign phonemes corrupt shallow phonetic representations inside the speaking path, degrading speech clarity and word error rate.
- **Late-layer injection**: The speaking trunk has nearly finished its forward pass, leaving too few layers for semantic replanning and causing sluggish, awkward turn handoffs.
- **Middle-layer injection (Pareto optimum)**: Additively projecting streaming listening features into intermediate layers $l \in \mathcal{L}_{\mathrm{mid}}$ shields shallow acoustic rendering while preserving ample upper-layer depth for barge-in decisions:

$$
\mathbf{h}_{t}^{(l)} \leftarrow \mathbf{h}_{t}^{(l)} + \mathbf{W}_{\mathrm{mid}}\,\mathbf{z}_{t}^{\mathrm{SSL}} \quad \big(l \in \mathcal{L}_{\mathrm{mid}}\big), \qquad \text{stop speaking if } \arg\max P\!\left(y_t \mid \mathbf{h}_{t}^{(L)}\right) = \langle\mathrm{IRQ}\rangle \tag{20-4}
$$

Here, $\mathbf{h}_{t}^{(l)}$ denotes the speaking trunk's layer-$l$ hidden state at step $t$, $\mathbf{W}_{\mathrm{mid}}$ represents the trainable cross-channel projection matrix, $\mathbf{z}_{t}^{\mathrm{SSL}}$ denotes continuous streaming SSL features from the listening channel, and $\langle\mathrm{IRQ}\rangle$ (Interrupt Request) is an explicit stop-speaking control token inside the output vocabulary. Sampling `<IRQ>` at top layer $L$ immediately halts synthesis and hands over the turn.

**Falsifiable Failure Boundary**: Middle-layer fusion modifies internal trunk blocks and requires joint fine-tuning of upper weights, ruling out zero-weight wrapping over closed text APIs. Without front-end hardware AEC, loud speakerphone self-echo entering $\mathbf{z}_{t}^{\mathrm{SSL}}$ can also trigger false `<IRQ>` stops.

<a name="sec-20-1-5"></a>

### 20.1.5 `Fun-Audio-Chat`: DRSR `5→25 Hz` Dual-Resolution Compute Cut and Specimen `#17` Audit

> **3-Second Skeleton Card**: `Qwen3-8B`-class Core-LLM + `5 Hz / 25 Hz` dual-resolution encoder and refined head | `8B` dense (plus `30B-A3B` MoE variant) | Commercial-friendly open-source dual-resolution full-duplex benchmark | Original diagram in Figure 20-4 ([`arXiv:2512.20156`](https://arxiv.org/abs/2512.20156), `Apache-2.0`).

Most architectures above feed the language trunk at `12.5–50 Hz`. Alibaba Tongyi's **`Fun-Audio-Chat`** (with duplex extension `Fun-Audio-Chat-Duplex`) acts on a sharp compute insight: **the Core-LLM planning dialogue semantics does not need `25` acoustic ticks per second—`5 Hz` (`200 ms/frame`) already captures lexical intent and turn boundaries, while only the output acoustic head requires `25 Hz` resolution!** Figure 20-4 shows the original design.

![Figure 20-4 Original Fun-Audio-Chat Dual-Resolution Speech Representation (DRSR) and Core-LLM architecture diagram (PF-43)](../figures/papers/tier1/PF-43.png)

*Figure 20-4 from FunAudioLLM / Alibaba Tongyi Speech Lab (`FunAudioLLM/Fun-Audio-Chat`, Apache-2.0, PF-43), illustrating how `5 Hz` grouped features sharply reduce Core-LLM sequence load before an output `25 Hz` Speech Refined Head restores crisp acoustic detail.*

Auditing both bundled official specimens—[`17_fun_audio_chat_8b_config.json`](../assets/configs/specimens/17_fun_audio_chat_8b_config.json) and chat template [`17_fun_audio_chat_template.jinja`](../assets/configs/specimens/17_fun_audio_chat_template.jinja)—verifies its exact dual-resolution dimensions, special-token indices, and a treacherous production deployment trap:

| Config Region (Specimen `#17`) | Verified Official Fields and Values | Engineering Mechanism and Production Impact |
| :--- | :--- | :--- |
| **Audio Front End (`audio_config`)** | `32L`, `d_model: 1280`, `20H`, `128-mel`, `output_dim: 4096`, **`group_size: 5`**, `n_window: 100` | Folds upstream `25 Hz` features via **`group_size = 5`** into **`5 Hz` (`200 ms/frame`)** directly at width `4,096`, realizing DRSR factor $k = 5$ |
| **Input / Output Interface** | `continuous_features_mode: "replace"`, `enable_audio_invert_tower: true`, `codebook_size: 6565` (`bos: 6561`, `eos: 6562`, `pad: 6563`) | Replaces `audio_token_index: 151669` slots with continuous features; inverted tower bridges to a `6,565`-entry `S3Tokenizer`-style audio vocabulary |
| **Refined Output Subnet (`crq_transformer_config`)** | `Qwen3ForCausalLM`, `28L`, `hidden_size: 1024`, `16H`, `8 kv`, `head_dim: 128`, `use_cache: true` | Compact `1,024`-dim Qwen3 subnet upsamples `5 Hz` Core-LLM semantics back into **`25 Hz`** fine speech codes for crisp sibilants and prosody |
| **Core Trunk (`text_config`)** | `Qwen3ForCausalLM`, `36L`, `hidden_size: 4096`, `32H`, `8 kv`, `head_dim: 128`, `rope_theta: 5000000`, `max_position_embeddings: 262144` | Inherits a `256k`-context `Qwen3-8B` backbone with dedicated markers `audio_bos_index: 151670`, `audio_eos_index: 151671`, and **`sil_index: 151673`** |
| **High-Risk Deployment Trap** | Both top-level and `text_config` retain **`"use_cache": false`** (while `crq_transformer_config` sets `true`) | Artifact of gradient-checkpointing export; serving without overriding `use_cache=True` forces full prefix recomputation every step, multiplying latency |

Plugging `group_size = 5` ($k = 5$) into quadratic self-attention immediately explains why **DRSR (Dual-Resolution Speech Representation)** slashes training bills:

$$
\frac{C_{\mathrm{attn}}^{(5\ \mathrm{Hz})}}{C_{\mathrm{attn}}^{(25\ \mathrm{Hz})}} = \left(\frac{T / k}{T}\right)^2 = \frac{1}{k^2} = \frac{1}{25} = 0.04, \qquad \text{KV}_{\mathrm{main}}^{(5\ \mathrm{Hz})} = \frac{1}{5}\,\text{KV}_{\mathrm{main}}^{(25\ \mathrm{Hz})} \tag{20-5}
$$

Here, $T$ denotes raw `25 Hz` audio sequence length, $k = 5$ represents the DRSR compression factor, $C_{\mathrm{attn}}$ denotes quadratic trunk self-attention compute, and $\text{KV}_{\mathrm{main}}$ denotes trunk KV Cache size for audio segments. Even accounting for fixed encoder and FFN cost, dropping trunk rate from `25 Hz` to `5 Hz` cuts measured end-to-end **training GPU hours by roughly `50%`** while expanding audio context capacity `5×` for the same memory.

Applying Specimen `#17`'s `text_config` fields to the BF16 KV formula confirms the serving savings directly: `36` layers, `8` KV heads, and `head_dim = 128` cost $2 \times 36 \times 8 \times 128 \times 2\ \mathrm{B} = \mathbf{144\ \mathrm{KiB/tok}}$. Over a `10`-minute (`600 s`) live call, `25 Hz` input takes `15,000` audio tokens (`2.06 GiB` per stream), whereas `5 Hz` grouping takes just `3,000` tokens, dropping trunk KV to **`421.9 MiB`**.

Meanwhile, the `28`-layer `crq_transformer_config` (`112 KiB/tok`) operates only over local speech emission windows without hoarding multi-turn history, keeping total memory modest. To prevent speech-tax forgetting, `Fun-Audio-Chat` combines **Core-Cocktail two-stage model merging** with Multi-Task DPO, boosting spoken empathy, paralinguistics, and duplex responsiveness while holding text degradation near zero.

Inspecting companion template [`17_fun_audio_chat_template.jinja`](../assets/configs/specimens/17_fun_audio_chat_template.jinja) reveals two more high-value voice-agent details:
1. **Native XML tool protocol**: Lines 1–16 define native `<tools></tools>` declarations, `<tool_call>{"name": ..., "arguments": ...}</tool_call>` invocations, and `<tool_response></tool_response>` slots compatible with Chapter 21's asynchronous tool stack.
2. **Sliding `<think>` chain pruning for duplex context hygiene**: Lines 21–52 scan backward for `ns.last_query_index` (the most recent non-tool user turn) and **retain `<think>...</think>` reasoning blocks solely for the active turn onward, stripping older chain-of-thought drafts automatically** so multi-thousand-token scratchpads never crowd out live voice context.

**Falsifiable Failure Boundary**: A `5 Hz` (`200 ms/frame`) trunk cadence feels brisk for enterprise QA and customer support, yet `200 ms` sets a hard physical resolution floor against ultra-short (`< 150 ms`) overlapping banter or syllable-tight rhythm tracking. Production launchers must also explicitly force `text_config.use_cache = True` to avoid silent throughput collapse.

<a name="sec-20-1-6"></a>

### 20.1.6 `Mini-Omni2`: Multi-Stream Delayed Parallel Decoding and Compact Interrupt Detection

> **3-Second Skeleton Card**: Ultra-compact `Qwen2-0.5B` multimodal trunk + 7 parallel SNAC audio heads | `~0.5B` parameters | Text-instructed batch parallel decoding with explicit interruption detection ([`arXiv:2408.16725`](https://arxiv.org/abs/2408.16725), [`arXiv:2410.11190`](https://arxiv.org/abs/2410.11190)).

Unlike `7B–9B` trunks, **`Mini-Omni` and `Mini-Omni2`** pack vision, listening, real-time speaking, and voice interruption inside a sub-`1B` edge footprint. Their first delta is **Text-Instructed Batch Parallel Decoding**: duplicating each forward batch into two lanes where lane `1` generates plain text while lane `2` predicts `1` text stream plus `7` delay-staggered SNAC audio streams in parallel, starting speech emission from the very first generated word.

The second delta in `Mini-Omni2` couples lightweight visual and `Whisper` audio encoders with an explicit interrupt-state monitor that halts all `7` audio streams upon spotting a fresh user command. Note the architectural boundary clearly: unlike `Moshi`'s unconditional `80 ms` 17-stream lockstep, `Mini-Omni2` performs parallel multi-stream speech output paired with state-driven interruption switching, tailored for compact edge prototypes and teaching demos.

**Falsifiable Failure Boundary**: Like `OmniFlatten`, a `0.5B` backbone and simple interrupt gate cap open-domain knowledge, background-talker rejection, and nuanced distinction between "uh-huh" backchannels and urgent "wait" barge-ins, making it unsuitable for high-reliability enterprise call centers.

![Figure 20-5 Comparison of dual-resolution, parallel tool-track, and continuous frontier full-duplex variants](../figures_en/svg/svg_arch_ch09_variants_syncllm_salmonn_voicechat.svg)

*Figure 20-5 contrasts dual-resolution input compression (`Fun-Audio-Chat-Duplex`), wall-clock sync, continuous streams, and parallel tool tracks (`VoiceChat 11B`), bridging naturally to constant-memory state-space architectures below.*

<a name="sec-20-1-7"></a>

### 20.1.7 Constant-Memory State-Space and Hybrid-Linear Duplexing: `DuplexMamba`, `Gated DeltaNet`, and Rollback Contracts

No matter how aggressively a standard Transformer freezes weights or pools frames, attention still obeys one hard law: **KV Cache footprint and per-step memory bandwidth grow linearly with call duration $T$**. One hour-long call fits on a GPU, yet `32` or `64` concurrent calls smash straight into the memory wall. Compressing dialogue history into a **fixed $O(1)$ recurrent state matrix**—using identical memory at minute one and hour ten—drives **state-space models (SSMs) and hybrid-linear attention** into full-duplex speech.

On the pure SSM side, **`DuplexMamba`** (`arXiv:2502.11123`) connects a `ConMamba` streaming acoustic encoder, a lightweight `Speech Adapter`, and a constant-memory `Mamba` language trunk for $O(1)$ per-step memory and compute. In next-generation omni-modal trunks combining **`Gated DeltaNet`** (`arXiv:2412.06464`) inside a `3:1` hybrid-linear layout, each linear layer maintains a fixed matrix $\mathbf{S}_t \in \mathbb{R}^{d_v \times d_k}$ that decays old memory by $\alpha_t \in (0, 1)$, erases the old value along key $\mathbf{k}_t$, and writes the residual update:

$$
\mathbf{S}_t = \alpha_t\,\mathbf{S}_{t-1}\!\Big(\mathbf{I} - \beta_t\,\mathbf{k}_t\mathbf{k}_t^\top\Big) + \beta_t\,\mathbf{v}_t\mathbf{k}_t^\top \in \mathbb{R}^{d_v \times d_k} \tag{20-6}
$$

Here, $\mathbf{S}_t$ denotes the fixed-size recurrent state matrix at step $t$, $\alpha_t$ represents the scalar forgetting decay gate, $\beta_t \in (0, 1)$ denotes the write step size, $\mathbf{k}_t \in \mathbb{R}^{d_k}$ and $\mathbf{v}_t \in \mathbb{R}^{d_v}$ denote normalized key and value vectors, and $\mathbf{I}$ is the identity matrix.

Day one of full-duplex SSM deployment uncovers an unexpected engineering trap: **a recurrent linear state matrix cannot slice backward like a KV Cache!** In a standard Transformer, if the model synthesized `2.5 s` ahead and the user interrupted at `0.5 s`, truncating the physical KV page table to `played_ms` rewinds history cleanly in milliseconds. Look closely at Equation (20-6): whenever decay gate $\alpha_t$ approaches `0` or $(\mathbf{I} - \beta_t \mathbf{k}_t \mathbf{k}_t^\top)$ becomes singular, the transition is **mathematically irreversible**. You cannot subtract `2.0 s` of unplayed phantom speech out of $\mathbf{S}_t$! Without a dedicated contract, every barge-in forces full recomputation of the entire `60`-minute call, burning seconds of compute and ruining duplex responsiveness.

The standard production contract uniting constant memory with millisecond barge-in rollback is a **Periodic Ring Snapshot Buffer**. Every $\Delta_{\mathrm{snap}} = 500\ \mathrm{ms}$, the engine asynchronously copies each linear layer's state into a circular buffer of $K_{\mathrm{snap}} = 8$ slots covering the last `4.0 s` of barge-in horizon. When an interruption hits anywhere inside that `4.0 s` window, the runtime restores the latest snapshot at or before `played_ms` and replays only the sub-`500 ms` tail delta, cutting multi-second recomputation down to **`< 15 ms`**. Total snapshot memory per session obeys:

$$
M_{\mathrm{snap}} = L_{\mathrm{lin}} \cdot H \cdot d_k \cdot d_v \cdot b_{\mathrm{dtype}} \cdot K_{\mathrm{snap}} \tag{20-7}
$$

Here, $L_{\mathrm{lin}}$ denotes linear-attention or SSM layer count, $H$ represents attention head count, $d_k, d_v$ denote key and value state dimensions, $b_{\mathrm{dtype}}$ is element byte width (`2` for BF16, `4` for FP32), and $K_{\mathrm{snap}}$ represents circular snapshots retained per stream.

Plugging in a typical `3:1` hybrid-linear backbone (`24` linear layers $L_{\mathrm{lin}} = 24$, $H = 16$, $d_k = d_v = 128$, BF16, $K_{\mathrm{snap}} = 8$ covering `4.0 s`) gives exact hand-verified numbers: one snapshot takes $24 \times 16 \times 128 \times 128 \times 2\ \mathrm{B} = 12{,}582{,}912\ \mathrm{B} = \mathbf{12.00\ \mathrm{MiB}}$; `8` snapshots cost **`96.00 MiB/stream`**, or **`3.00 GiB`** across `32` concurrent calls. The ledger below compares rollback configurations on a `3.2 s` barge-in during a `60`-minute call:

| Rollback Configuration (`24` Linear Layers, $d_k=d_v=128$) | Single Snapshot Size | `8` Snapshots / Stream (`4.0 s`) | `32`-Stream Total Memory | `3.2 s` Rollback Latency at `60 min` | Production Verdict |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **Full-Attention Raw KV** (`8B GQA FP8`) | No snapshot | `3.00 GiB/stream` (w/ text) | **`96.00 GiB` (OOM)** | `< 5 ms` (page truncate) | Instant rewind, but blows single `80 GiB` GPU |
| **Pure Linear · No Ring Buffer** | `0` | `0` | Single live state only | **`~4,800 ms`** (full replay) | Full-call recompute on every barge-in; unusable |
| **`500 ms` Ring Snapshot (`H=16, BF16`)** | `12.00 MiB` | **`96.00 MiB/stream`** | **`3.00 GiB`** | **`< 15 ms`** (restore + delta) | Sweet spot for high-concurrency `80 GiB` serving |
| **`500 ms` Ring Snapshot (`H=16, FP32`)** | `24.00 MiB` | `192.0 MiB/stream` | `6.00 GiB` | `< 15 ms` | Highest precision; offloadable to host RAM |
| **`500 ms` Ring Snapshot (`H=8, BF16`)** | `6.00 MiB` | `48.00 MiB/stream` | `1.50 GiB` | `< 15 ms` | Ultra-lean footprint for smaller-head trunks |

Checking the complete system ledger clarifies the exact compression ratio. Across `32` concurrent `60`-minute calls, standard `32L` full-attention GQA hits **`96.00 GiB`**. In a `3:1` hybrid architecture, the `8` full-GQA layers take `24.00 GiB` while the `24` DeltaNet layers' `8` ring snapshots take `3.00 GiB`, totaling **`27.00 GiB`**—an exact **`3.56×` overall memory reduction** that brings `32` concurrent hour-long calls safely inside one `80 GiB` GPU. Looking solely at the `24` linear layers, their **`3.00 GiB`** snapshot pool is **`>30×`** smaller than `32L` full attention and **`24×`** smaller than an equivalent `24L` GQA (`72.00 GiB`), while eliminating the `4.8 s` full-replay catastrophe.

**Falsifiable Failure Boundary**: Pure state-space backbones face a finite-state recall ceiling for verbatim retrieval across long calls—such as repeating a `16`-digit policy ID read `40` minutes earlier. Production systems therefore pair **`3:1` hybrid linear-plus-full attention** with segmented compression and the five-step atomic engine rollback detailed in Chapter 22 to safeguard both constant memory and exact long-range recall.

---

<a name="sec-20-2"></a>

## 20.2 Five Native Frontier Breakthroughs: Internalizing External Patches into the Model

Reviewing all 14 foundational architectures across Chapter 19 and §20.1 exposes five stubborn flaws that external scripts and standard SFT never quite cure: dead air while calling external databases, phantom memory and echo drift when TTS outpaces playback, chunk-buffering tax in interleaved models, frozen conversational personality across shifting noise conditions, and unified native real-time multimodal convergence. Figure 20-6 maps the **five native frontier breakthroughs** engineered to solve them inside the model itself.

![Figure 20-6 Overview of five native full-duplex breakthroughs and MoshiVis zero-latency visual injection: DuplexSLA / Self-Listening / Speculative Listening / AdaptDuplex / StepAudio 3 Realtime / MoshiVis](../figures_en/svg/svg_v3_v3_07_5frontiers_duplexsla_stepaudio3.svg)

*Figure 20-6 presents five native breakthroughs alongside live audiovisual extension in a six-panel grid: `DuplexSLA` synchronizes speech-language-action tracks, `Self-Listening` feeds back played audio residuals, `Speculative Listening` pre-computes next-chunk barge-in branches, `AdaptDuplex` steers turn-taking via logit bias without retraining, `StepAudio 3 Realtime` converges native real-time multimodal dialogue, and Panel 6 (`MoshiVis`) previews §20.3.*

<a name="sec-20-2-1"></a>

### 20.2.1 `DuplexSLA`: Synchronized Speech, Language, and Action Latent Alignment

When a full-duplex voice agent must query flight inventories, inspect calendars, or amend orders, conventional serial pipelines pause speech, emit JSON tool calls, wait `1.5 s` in awkward silence, and resume talking—turning a `200 ms` neural duplex engine back into a walkie-talkie. In response, **`DuplexSLA`** (`arXiv:2605.20755`) pulls speaking, thinking, and acting onto one synchronized `160 ms` clock via a **Speech, Language, and Action tri-channel alignment architecture**. View the extended diagram via internal link [DuplexSLA Extended Figure](../figures/papers/tier2/PF-124.png); its aligned data pipeline appears in Figure 20-7.

![Figure 20-7 Original DuplexSLA tri-channel synchronized dialogue and action annotation pipeline (PF-125)](../figures/papers/tier1/PF-125.png)

*Figure 20-7 from Zhang et al. (2026, `arXiv:2605.20755`, Fig. 4, CC BY 4.0, PF-125), showing how live speech streams, lexical text, and asynchronous tool/state actions are co-aligned on one timeline to teach simultaneous filler reassurance and background tool execution.*

At each `160 ms` synchronized chunk $t$, `DuplexSLA` stops forcing tool invocations and speech generation to fight over one serial slot. Instead, outputs factor into three co-evolving channels—language chunk $\mathbf{w}_t$, explicit action directive $\mathbf{u}_{t}^{\mathrm{act}}$ (launch tool, wait, hold speech, or yield), and acoustic speech unit $\mathbf{s}_t$—governed by causal chain factorization:

$$
P\!\left(\mathbf{s}_t,\, \mathbf{w}_t,\, \mathbf{u}_{t}^{\mathrm{act}} \mid \mathbf{h}_{<t}\right) = P\!\left(\mathbf{w}_t,\, \mathbf{u}_{t}^{\mathrm{act}} \mid \mathbf{h}_{<t}\right)\,P\!\left(\mathbf{s}_t \mid \mathbf{h}_{<t},\, \mathbf{w}_t,\, \mathbf{u}_{t}^{\mathrm{act}}\right) \tag{20-8}
$$

Here, $\mathbf{h}_{<t}$ denotes synchronized multi-channel history, $\mathbf{w}_t$ and $\mathbf{u}_{t}^{\mathrm{act}}$ jointly decide current wording and asynchronous backend actions on the same tick, and speech channel $\mathbf{s}_t$ renders smooth transitional audio conditioned on both. Because speech and actions live in one synchronized latent space, the agent can fire a flight-lookup action on the exact beat it naturally says "Sure, checking Wednesday morning flights now—one moment," transitioning seamlessly once results arrive. Empirical evaluations report a **`4.3×`** speedup on spoken tool-use interaction and **`98.3%`** backchannel continuity under dense overlap.

**Falsifiable Failure Boundary**: When external APIs stall for `5–10+ s` or execute irreversible financial writes, neural action tracks cannot replace application-layer transaction locks, idempotency keys, and regret-window compensation (detailed in Chapter 21's `500 ms` delayed-commit grace window and SAGA rollback).

<a name="sec-20-2-2"></a>

### 20.2.2 `Self-Listening`: Monitoring Actual Played Waveforms to Cure Phantom Context and Echo Drift

One of the most insidious bugs in streaming voice systems is **Phantom Context**. Modern streaming TTS synthesizes `4–6×` faster than human speech, so a model generates `2.4 s` of response in `0.4 s` and commits the entire string into its memory. When the user interrupts at `0.8 s`, the model falsely believes it already read the remaining `1.6 s` confirmation code, causing immediate conversational derailing. Worse still, residual speakerphone echo leaking back into the microphone can fool an ungrounded model into reacting to its own voice.

**`Self-Listening`** (`arXiv:2609.05592`) fixes both bugs by mirroring human auditory physiology: humans track what they said by hearing their **actual outgoing sound**, not their silent draft plan. As illustrated in Panel 2 of Figure 20-6, `Self-Listening` replaces generation-time logging with a **Playback-Causal History** $\mathcal{H}_{<t}^{\mathrm{play}}$ that feeds the **physically played speaker stream** $\mathbf{a}_{k}^{(\mathrm{play})}$ back into the LLM alongside user microphone stream $\mathbf{a}_{k}^{(\mathrm{usr})}$ and aligned text $w_k$:

$$
P\!\left(w_t,\, \mathbf{a}_{t}^{(\mathrm{sys})} \mid \mathcal{H}_{<t}^{\mathrm{play}}\right), \qquad \mathcal{H}_{<t}^{\mathrm{play}} = \Big\{\big(\mathbf{a}_{k}^{(\mathrm{usr})},\; \mathbf{a}_{k}^{(\mathrm{play})},\; w_{k}\big)\Big\}_{k=1}^{t-1} \tag{20-9}
$$

Here, $\mathcal{H}_{<t}^{\mathrm{play}}$ denotes playback-causal history through step $t-1$, $\mathbf{a}_{k}^{(\mathrm{play})}$ is strictly the speaker audio actually emitted to the user (buffered unplayed audio never enters history), and $\mathbf{a}_{k}^{(\mathrm{usr})}$ represents live microphone input. This single redesign pays double dividends. First, upon barge-in, the model's final memory frame matches the exact last syllable the user heard, lifting `AnchorSpeech` post-interruption continuation accuracy from **`7.8%`** (without self-listening) to **`73.0%`**. Second, observing both $\mathbf{a}_{k}^{(\mathrm{play})}$ and the mixed microphone signal lets hidden layers compute feature-level echo residuals naturally, suppressing self-echo drift.

**Falsifiable Failure Boundary**: Playback-causal conditioning requires low-jitter telemetry reporting true played frame boundaries (or reference frames) from client to server. When wide-area jitter delays playback acknowledgments by several hundred milliseconds, a brief sync gap still opens between confirmed playback and speculative next-beat decoding.

![Figure 20-8 Echo-cancellation reference loop and voice-activity projection heatmap intuition bridging Self-Listening and Speculative Listening](../figures_en/fig150_concept_aec_loop_vap_heatmap.png)

*Figure 20-8 left panel shows how physical speaker references subtract microphone leakage—an idea `Self-Listening` lifts to neural feature-level playback comparison—while the right panel shows short-horizon voice-activity heatmaps underpinning `Speculative Listening` below.*

<a name="sec-20-2-3"></a>

### 20.2.3 `Speculative Listening`: Pre-Computing Barge-In Branches Before the Chunk Arrives

Every chunk-interleaved full-duplex architecture (using `160–240 ms` or longer slices) suffers a serial bottleneck: the LLM must wait until a complete user audio chunk finishes recording, encoding, and network transit before deciding whether to keep speaking or yield. That chunk-collection wait burns hundreds of milliseconds of latency budget on every turn.

**`Speculative Listening`** (*Decode Before You Hear*, `arXiv:2611.06982`) brings LLM speculative decoding onto the auditory timeline. Spoken conversation exhibits strong temporal inertia: if the user listened quietly during chunk $t-1$, chunk $t$ is overwhelmingly likely to remain quiet; if the user just raised pitch to break in, chunk $t$ will likely continue the barge-in. Rather than idling until real chunk $t$ arrives, the server **speculates next-chunk user state $\hat{u}_t$** (quiet, backchannel, or barge-in) at the close of chunk $t-1$ and pre-computes the assistant's matching response branch during idle GPU cycles.

Once real audio chunk $t$ lands, a fast verification step compares real observation $u_t$ against speculation $\hat{u}_t$. On a match (probability $p_{\mathrm{hit}}$), the pre-computed reply ships with zero decoding wait, erasing full chunk decode latency $T_{\mathrm{dec}}$. Only on an unexpected reversal (probability $1 - p_{\mathrm{hit}}$) does the engine discard the draft and run normal decoding. Expected chunk response latency obeys:

$$
\mathbb{E}\!\left[L_{\mathrm{spec}}\right] = p_{\mathrm{hit}}\,T_{\mathrm{verify}} + \big(1 - p_{\mathrm{hit}}\big)\big(T_{\mathrm{verify}} + T_{\mathrm{dec}}\big) = T_{\mathrm{verify}} + \big(1 - p_{\mathrm{hit}}\big)T_{\mathrm{dec}} \tag{20-10}
$$

Here, $p_{\mathrm{hit}} \in [0, 1]$ denotes the speculative listening hit rate, $T_{\mathrm{verify}}$ represents verification latency once real audio arrives, and $T_{\mathrm{dec}}$ denotes full autoregressive chunk decode time ($T_{\mathrm{verify}} \ll T_{\mathrm{dec}}$). In the original study, **`95.3%`** of silence chunks hit without rewrite, lifting speaking-chunk throughput by **`2.6–2.8×`** with zero audio degradation (matching Panel 3 of Figure 20-6). A quick calculation with $T_{\mathrm{dec}} = 100\ \mathrm{ms}$ and $T_{\mathrm{verify}} = 20\ \mathrm{ms}$ maps the payoff and break-even cliff across three traffic regimes:

| Dialogue Regime | Speculative Hit Rate $p_{\mathrm{hit}}$ | Expected Latency $\mathbb{E}[L_{\mathrm{spec}}]$ | Reduction vs. `100 ms` Baseline | Extra Compute Multiplier | Scheduler Policy |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **Calm Turn-Based QA** | `0.85` | **`35 ms`** | `-65%` | `1.15×` (high ROI) | Run speculation at full speed |
| **Standard Customer Support** | `0.75` | **`45 ms`** | `-55%` | `1.25×` (strong ROI) | Enable by default; monitor GPU load |
| **Heated Multi-Barge Debate** | `0.40` | `80 ms` | Only `-20%` | **`1.60×`** (wasteful) | Auto-fallback to normal decode at high load |

**Falsifiable Failure Boundary**: Row 3 marks the operational inflection point. Speculative Listening shines under spare GPU headroom, yet inside compute-bound peak concurrency or chaotic cross-talk where $p_{\mathrm{hit}}$ dips below `0.50`, discarded drafts burn over `60%` extra FLOPs and inflate queuing tail latency—requiring automatic load-aware disabling.

<a name="sec-20-2-4"></a>

### 20.2.4 `AdaptDuplex`: Zero-Retrain Logit Bias and Noise-Robust Runtime Steering

A single deployed full-duplex checkpoint routinely faces conflicting personality requirements. Elder companionship calls for patient restraint over long pauses; voice gaming teammates demand split-second reactions; and stepping from a quiet study into a subway car requires raising the barge-in bar so train announcements never hijack the floor. Training separate checkpoints for every acoustic profile is operationally unsustainable.

**`AdaptDuplex`** (`arXiv:2609.29217`) introduces a clean, zero-retrain inference control law. Right before softmax normalization, it adds dynamic logit biases $\lambda_{\mathrm{turn}}(e_t)$ and $\lambda_{\mathrm{hold}}(e_t)$—conditioned on live acoustic noise level $e_t$ or business mode—to the vocabulary's yield control set $\mathcal{C}_{\mathrm{yield}}$ and hold/speak control set $\mathcal{C}_{\mathrm{speak}}$:

$$
\tilde{\ell}_t(c) = \ell_t(c) + \lambda_{\mathrm{turn}}(e_t)\,\mathbb{I}\!\left[c \in \mathcal{C}_{\mathrm{yield}}\right] - \lambda_{\mathrm{hold}}(e_t)\,\mathbb{I}\!\left[c \in \mathcal{C}_{\mathrm{speak}}\right] \tag{20-11}
$$

Here, $\ell_t(c)$ denotes the trunk's raw unnormalized logit at beat $t$, $\tilde{\ell}_t(c)$ represents the steered logit, $\lambda_{\mathrm{turn}}$ and $\lambda_{\mathrm{hold}}$ denote runtime bias magnitudes for yield and hold control tokens, and $e_t$ represents real-time front-end background noise energy.

A one-line mental check verifies exact controllability. For a binary yield-vs.-hold choice, yield probability equals $\sigma(\Delta \ell) = 1 / (1 + e^{-\Delta \ell})$, where $\Delta \ell = \tilde{\ell}(\langle\mathrm{yield}\rangle) - \tilde{\ell}(\langle\mathrm{speak}\rangle)$. If a calm default model has raw margin `-0.85` (base yield probability **`0.30`**), applying a net `+2.10` bias lifts $\Delta \ell$ to `+1.25` and smoothly raises yield sensitivity to **`0.78`** without retraining a single weight. Conversely, when microphone noise energy $e_t$ spikes on a subway platform, boosting hold bias shifts the system instantly into noise-hardened playback, slashing false self-interruptions.

Production teams should bind `AdaptDuplex` biases to three auditable acoustic tiers rather than letting operators twist raw knobs ad hoc:

| Application and Acoustic Profile | Estimated Noise $e_t$ | Recommended Net Bias $(\lambda_{\mathrm{turn}} - \lambda_{\mathrm{hold}})$ | Resulting Yield Behavior | Primary Risk to Watch |
| :--- | :---: | :---: | :--- | :--- |
| **Fast Gaming / Rapid Banter** | Quiet (`< -45 dBFS`) | `+1.2` to `+2.1` | Hair-trigger yielding on brief pauses | Slight rise in mid-thought cut-ins; needs low noise |
| **Standard Support / Office** | Moderate (`-45` to `-30 dBFS`) | `0.0` (factory calibrated) | Balanced backchannel pass-through and barge-in | Zero distribution distortion |
| **Subway / In-Car / Elder Care** | Noisy (`> -30 dBFS`) | `-1.5` to `-0.8` | Steady hold filtering noise bursts and hesitations | True barge-ins require `1–2` extra sustained frames |

![Figure 20-9 Acoustic-semantic boundary between non-interrupting backchannels and urgent barge-ins with AdaptDuplex logit-bias intuition](../figures_en/fig118_concept_backchannel_vs_bargein.png)

*Figure 20-9 maps the acoustic-semantic boundary separating soft backchannels ("uh-huh") from urgent barge-ins ("Wait") across duration, onset slope, and semantic intent; `AdaptDuplex` logit biasing shifts this decision boundary live without retraining.*

**Falsifiable Failure Boundary**: Logit biasing works reliably only inside moderate bounds. Extreme magnitudes beyond `±5.0` either weld the assistant into an uninterruptible talker or trigger drops on faint breaths, while crowding normal lexical probability mass inside shared vocabularies and degrading speech fluency.

<a name="sec-20-2-5"></a>

### 20.2.5 `StepAudio 3 Realtime`: Convergence of Native Full-Duplex Multimodal Dialogue

Looking at industrial end-to-end speech foundation models, StepFun's **`StepAudio 3 Realtime`** (`arXiv:2609.14005`) illustrates how separate academic breakthroughs converge inside a unified production stack. Across four generations—**`Step-Audio`** (`arXiv:2502.11946`, exploring dual-codebook heterogeneous-rate alignment), **`Step-Audio 2`** (`arXiv:2507.16632`, integrating audio understanding, retrieval, and real-time reasoning), interim **`StepAudio 2.5`** (`arXiv:2605.23463`), and **`StepAudio 3 Realtime`** (`arXiv:2609.14005`)—three unifying trends stand out:

1. **End-to-end bidirectional streaming audio with low-latency synthesis**: Bypassing heavy external ASR bottlenecks aligns streaming auditory intake directly with low-latency acoustic decoding, responding cleanly to micro-pauses, pacing shifts, and emotional inflections.
2. **Unified floor-control and paralinguistic alignment**: Barge-in responsiveness, natural backchannel tolerance, pause restraint, and expressive prosody are jointly optimized during full-duplex post-training, narrowing the gap between hyperactive interruption and sluggish walkie-talkie restraint.
3. **Real-time tool and multimodal integration**: Preserving live conversational fluidity while strengthening end-to-end audio reasoning and live external tool hooks moves native models toward general-purpose real-time voice agents.

> **Strict Evidence Boundary**: `StepAudio 3 Realtime` is a production-targeted system whose public technical report (`arXiv:2609.14005`) documents system positioning, interactive capabilities, and benchmark outcomes without releasing full proprietary training mixes, per-layer weights, or serving cluster hyperparameters. Following strict primary-source hygiene, we record only report-verified capabilities and make no assumptions about undisclosed internals.

Viewed together, the five breakthroughs form one coherent blueprint: `DuplexSLA` synchronizes speech with backend actions, `Self-Listening` anchors memory and echo residuals to real playback, `Speculative Listening` removes chunk-waiting delay, `AdaptDuplex` opens zero-retrain runtime steering, and `StepAudio 3 Realtime` signals industrial convergence toward unified real-time engines.

![Figure 20-10 Full-duplex control-plane internalization spectrum from L0 to L3 with five-state interaction benchmarks](../figures_en/fig116_concept_l0_l3_duplex_levels.png)

*Figure 20-10 situates frozen bypasses (L1), native dual-stream and TDM models (L2), and latent-shared frontier mechanisms (approaching L3) along a single control-plane internalization spectrum, highlighting the trade-off between latency compression and deterministic controllability.*

---

<a name="sec-20-3"></a>

## 20.3 Live Audiovisual Full-Duplex Extension: `MoshiVis` Lightweight Visual Cross-Attention

Return to Chapter 19's `Moshi` backbone: it achieves `80 ms` lockstep and `~200 ms` barge-ins on voice-only calls, yet modern assistants increasingly need eyes—watching a coffee-machine error LED or kitchen stovetop through a phone camera while fielding live questions and interruptions. A sharp architectural conflict strikes immediately. Splicing `256` visual tokens per frame directly into `Moshi`'s `12.5 Hz` 1D sequence inflates Temporal Transformer context by thousands of tokens within seconds, blowing past the **`80 ms`** per-beat compute ceiling and shattering real-time lockstep!

Kyutai's **`MoshiVis`** (*Vision-Speech Models: Teaching Speech Models to Converse about Images*, `arXiv:2503.15633`) resolves this collision through restrained surgery: **freeze every weight of the pretrained `Moshi` voice trunk, keep visual tokens completely off the 1D timeline, and insert lightweight gated visual cross-attention layers plus a visual adapter inside the Temporal Transformer**.

The dataflow stays remarkably clean. A frozen visual tower (such as `PaliGemma`'s vision encoder) encodes an image or live keyframe into compact visual features $\mathbf{V}_{\mathrm{img}} \in \mathbb{R}^{N_v \times d_v}$, projected once into a read-only visual cache. On every `80 ms` beat, the horizontal Temporal Transformer still advances strictly **`1` step**—keeping sequence length pinned at `12.5` steps/s and leaving `100%` of base listening dynamics, barge-in reflexes, and `Mimi` acoustics intact—while selected layers query the visual cache through a zero-initialized residual gate $\tanh(\gamma_v)$:

$$
\tilde{\mathbf{h}}_{t}^{(l)} = \mathbf{h}_{t}^{(l)} + \tanh\!\left(\gamma_v^{(l)}\right) \cdot \mathrm{CrossAttn}\!\Big(\mathbf{Q} = \mathbf{h}_{t}^{(l)}\mathbf{W}_Q,\; \mathbf{K} = \mathbf{V}_{\mathrm{img}}\mathbf{W}_K,\; \mathbf{V} = \mathbf{V}_{\mathrm{img}}\mathbf{W}_V\Big) \tag{20-12}
$$

Here, $\mathbf{h}_{t}^{(l)}$ denotes the frozen `Moshi` Temporal hidden state at layer $l$ and beat $t$, $\mathbf{V}_{\mathrm{img}}$ represents the cached visual feature matrix, $\mathbf{W}_Q, \mathbf{W}_K, \mathbf{W}_V$ are lightweight cross-attention projections, and $\gamma_v^{(l)}$ denotes a zero-initialized learnable scalar gate. Initializing $\gamma_v^{(l)} = 0$ is pivotal: at step zero, $\tanh(0) = 0$ reproduces unmodified `Moshi` identically, so multimodal fine-tuning opens visual pathways gradually without damaging barge-in instincts forged across millions of speech hours.

A quick memory-and-latency comparison confirms why cross-attention wins here. Streaming `1 fps` video for `10` seconds at $N_v = 256$ tokens per frame via 1D concatenation dumps **`2,560`** visual tokens alongside `125` speech beats (`2,685` steps total, **`21.5×`** longer than pure speech), overflowing sliding windows and multiplying attention bandwidth twentyfold past the `80 ms` deadline. Under `MoshiVis` gated cross-attention, the temporal trunk stays fixed at **`125` steps**. Visual keys and values $\mathbf{K}, \mathbf{V} \in \mathbb{R}^{256 \times d}$ compute once per keyframe refresh and remain cached, so each `80 ms` beat executes only a tiny `1 × 256` vector-matrix product—**adding virtually zero real-time latency to `80 ms` lockstep** on consumer GPUs.

**Falsifiable Failure Boundary**: Lightweight cross-attention and sparse keyframe updates preserve millisecond speech duplexing at the cost of fine spatiotemporal video acuity. Tasks tracking `15 fps` sports mechanics or rapid continuous hand gestures outstrip `MoshiVis` and call for high-frame-rate native video-audio trunks. Freezing base `Moshi` also preserves its hardware-AEC requirement and baseline reasoning ceiling.

Comparing `MoshiVis`, Chapter 19's `MiniCPM-o 4.5`, and §20.1.2's `VITA-1.5` clarifies audiovisual division of labor cleanly. Pick **`MoshiVis`** to protect `80 ms` voice lockstep with static images or low-rate keyframes. Pick **`MiniCPM-o 4.5`** for `16 GiB` edge devices demanding strong text IQ, proactive screen reminders, and `1 fps` audiovisual integration. Pick **`VITA-1.5`** when rapidly upgrading an existing audiovisual LLM with zero retraining and generous GPU memory.

---

<a name="sec-20-4"></a>

## 20.4 Panoramic 14-Architecture Full-Duplex Selection Matrix and Engineering Decision Tree

Across Chapter 19 and this chapter, we have dissected all **14 foundational full-duplex neural architectures** (`7` native parallel/TDM/continuous systems in Part I plus `7` frozen-bypass/dual-resolution/SSM systems in Part II). Before consulting the master table, note one recurring empirical finding highlighted by `Full-Duplex-Bench` (`arXiv:2503.04721`, `2507.23159`) and survey analyses (`arXiv:2606.19453`): the **Realization Gap**. Models that shine on isolated unit metrics frequently trade off latency, pause restraint, backchannel stability, and post-barge-in semantics during live multi-turn calls.

![Figure 20-11 Full-Duplex-Bench Pareto frontier across turn-taking latency, pause takeover rate (Pause TOR), and post-barge-in semantics](../figures_en/fig49_ch09_fullduplex_bench_frontier.png)

*Figure 20-11 plots representative full-duplex models along the latency vs. pause-restraint Pareto frontier: no single architecture sweeps every axis automatically, and each metric traces directly back to structural choices analyzed in Chapters 19 and 20.*

Mapping headline `Full-Duplex-Bench` scores directly onto their architectural causes makes trade-offs transparent:

| Representative System | Headline FDB Empirical Metrics | Direct Architectural Cause | Open-Source Commercial Tier |
| :--- | :--- | :--- | :--- |
| **`dGSLM`** | Semantics **`0.20 / 5`**, smooth `352 ms` | Pure `50 Hz` HuBERT dual towers without text head; natural laughter but rapid semantic collapse | `[Conditional Yellow]` Research prototype |
| **`Moshi (7B)`** | Barge-in **`1.00`**, `265 ms`, pause TOR **`0.99`** | Unconditional `12.5 Hz` lockstep speeds yields, but lacks restraint alignment and text shield | `[Commercial Green]` Code `MIT` / Weights `CC-BY-4.0` |
| **`Freeze-Omni`** | Semantics **`3.62 / 5`**, smooth **`953 ms`** | Frozen `Qwen2-7B` eliminates forgetting, but chunk framing plus sidecar hops raise latency | `[Commercial Green]` `Apache-2.0` friendly |
| **`PersonaPlex-v1`** | **`170 ms`**, pause `0.36`, semantics **`4.29 / 5`** | Inherits `Moshi` lockstep; hybrid prompt + KV Pinning + Fisher human calibration align restraint | `[Conditional Yellow]` `MIT` + NVIDIA Open License (`Mimi` attribution) |
| **`MiniCPM-o 4.5`** | Audiovisual, `16 GiB` edge, `~300–500 ms` | `1 Hz` TDM preserves `Qwen3-8B` IQ; sub-second `<\|interrupt\|>` breaks 1 s lag | `[Commercial Green]` **`Apache-2.0`** |
| **`Fun-Audio-Chat`** | `5→25 Hz` saves `~50%` compute, strong tools | DRSR cuts trunk rate, `28L` CRQ refines output, Core-Cocktail prevents forgetting | `[Commercial Green]` **`Apache-2.0`** |
| **`VoiceChat (11B)`** | Pause **`0.15`**, BC hold **`93%`**, semantics **`4.33 / 5`** | Primary speech filler + parallel tool track decouple reasoning and speaking (`448 ms` latency) | `[Conditional Yellow]` `OpenMDW v1.1` legal review advised |

Below we consolidate all 14 foundational systems into one strict `7`-column master selection matrix, followed by a practical **five-step engineering decision tree**.

<a name="sec-20-4-1"></a>

### 20.4.1 Panoramic Selection Matrix of 14 Core Full-Duplex Architectures (Single Master Reference)

| # and Architecture | Technical Route | Backbone and Core Cadence | I/O Topology and Floor-Control Mechanism | Text IQ Retention | License and Deployment Bar | Primary Fit and Falsifiable Boundary |
| :--- | :--- | :--- | :--- | :---: | :--- | :--- |
| **01 · `Moshi`** | Native Parallel Dual | `Helium 7B` / `80 ms` | 17-stream orthogonal sum + Depth + `Mimi`; `<PAD>` yield | Low (heavy speech tax) | Code `MIT` / Weights `CC-BY-4.0`; mid-high single GPU | Pure-voice lockstep speed benchmark (`~200 ms`); high pause TOR, welded voice |
| **02 · `PersonaPlex-7B`** | Native Parallel Dual | `Moshi 7B` / `80 ms` | Voice+role hybrid prompt + `440 Hz` sentinel + KV Pinning | High (FDB `4.29/5`) | `MIT` + NVIDIA Open Model License (`Mimi` attribution) | Top zero-shot persona phone agent (`v1` `170 ms`); needs external fact store |
| **03 · `dGSLM`** | Native Parallel Dual | Dual `6+6L` / `20 ms` | Text-free `50 Hz` HuBERT + top-4 cross-channel attention | Very low (`0.20/5`) | Research open-source; minimal compute | Acoustic rhythm ancestor; no text head, unsuitable for knowledge tasks |
| **04 · `MiniCPM-o 4.5`** | Time-Division TDM | `Qwen3-8B` (`9B`) / `1 Hz` + `10 Hz` | `64` visual + `10` audio `<unit>` + `listen_prob_scale` + sub-sec halt | High (intact trunk) | **`Apache-2.0`**; runs on `16 GiB` edge devices | Top edge audiovisual + proactive assistant; trails `80 ms` on rapid overlap |
| **05 · `OmniFlatten`** | Micro-Chunk Flatten | `Qwen2-0.5B` / fixed chunks | Flat user chunks + `Text 2 : Speech 10` + 3-stage curriculum | Capped by `0.5B` scale | Research open-source; tiny single-GPU footprint | Compact 1D flattening teaching reference; limited QA and noise resilience |
| **06 · `SyncLLM`** | Wall-Clock Single | `Llama-3-8B` / `160–240 ms` | Mandatory `[S0]/[S1]` anchors + deduplicated HuBERT + $L_a$ buffer | Mid-high (`8B` base) | Academic open-source; ~100-GPU training | High-RTT WAN jitter benchmark; each lookahead chunk adds `200 ms` lag |
| **07 · `SALMONN-omni`** | Codec-Free Continuous | `Llama-3-8B` + `32L` Mamba / `25 Hz` | Causal Mamba continuous features + `thinking` state + `<shift>` | Mid-high (DPO aligned) | Academic open-source; moderate compute | Zero input codec loss with mild echo shield; heavy reverb needs AEC |
| **08 · `Freeze-Omni`** | Frozen Bypass | Frozen `Qwen2-7B` / `12.5 Hz` | `350M` streaming enc + 3-state head + Buffer A/B + TiCodec | **Zero loss** (`3.62/5`) | `Apache-2.0` friendly; **8-GPU reproducible** | Low-cost zero-forgetting upgrade; slow smooth turn (`953 ms`), weak BC |
| **09 · `VITA-1.5`** | Dual-Instance Swap | Audiovisual `7B` `A ∥ B` | Wake-free `<1>/<2>` tokens + dual-instance hot-swap | High (near-zero edits) | Open weights; **`2×` runtime KV/memory** | Fast wake-free audiovisual upgrade; halves density, `~1.0–1.5 s` handoff |
| **10 · `FlexDuo`** | External Filter Gate | Any half-duplex LLM / `120 ms` | External `Idle / Listen / Speak` valve blocking room noise | **Zero loss** (untouched) | Lightweight plug-in; negligible overhead | Cuts false barge-ins `23%–24.9%` on any LLM; lacks deep pragmatic context |
| **11 · `LSLM`** | Middle-Layer Fusion | AR speak + streaming SSL listen | Mid-layer residual continuous fusion + `<IRQ>` stop token | Moderate (upper FT) | Academic prototype; moderate compute | Establishes middle-layer Pareto optimum; cannot wrap closed APIs |
| **12 · `Fun-Audio-Chat`** | Dual-Resolution DRSR | `Qwen3-8B` (`30B-A3B`) / `5→25 Hz` | `5 Hz` trunk cuts `~50%` compute + `28L` CRQ refined head | High (Core-Cocktail) | **`Apache-2.0`**; must force `use_cache=True` | High-ROI commercial tool & long-context agent; `200 ms` frame floor |
| **13 · `Mini-Omni2`** | Compact Multi-Stream | `Qwen2-0.5B` / parallel heads | 7-stream SNAC parallel decode + vision + interrupt monitor | Capped by `0.5B` scale | Open-source ultra-light; consumer GPU | Compact edge multimodal prototype; unfit for noisy commercial hotlines |
| **14 · `DuplexMamba` / Hybrid SSM** | State-Space / Hybrid | `ConMamba` + SSM / `3:1` DeltaNet | $O(1)$ recurrent state + `500 ms` ring snapshots (`96 MiB/stream`) | Mid-high (`3:1` hybrid) | Open architecture; requires engine rollback | Breaks `32–64` hour-long concurrency wall; pure SSM weakens verbatim recall |

> **Quick Pairing Guide for the Five Frontier Upgrades and Visual Extension**: Any of the 14 base systems above can layer on mechanisms from §20.2–§20.3. Adopt **`DuplexSLA`** tri-channel alignment to remove tool-lookup dead air, **`Self-Listening`** playback feedback to cure phantom memory and residual echo, and **`Speculative Listening`** to trim chunk-buffering wait at low concurrency. Add **`AdaptDuplex`** logit biasing for zero-retrain noise and persona steering, **`MoshiVis`** gated cross-attention for live vision atop an `80 ms` voice trunk, or benchmark commercial full-stack targets against **`StepAudio 3 Realtime`** and Chapter 21's cloud real-time APIs.

![Figure 20-12 Full-duplex five-state FSM timeline serving as the dynamic engineering acceptance ruler](../figures_en/fig46_ch09_duplex_fsm_timeline.png)

*Figure 20-12 uses one realistic call timeline—combining mid-sentence hesitation, soft backchannels, and urgent barge-ins—as a dynamic acceptance ruler mapping static table specs back onto live user experience before applying the five-step decision tree.*

<a name="sec-20-4-2"></a>

### 20.4.2 Five-Step Production Decision Tree and Weighted Selection Score

When scoping a real production voice system, resist chasing single-metric leaderboard peaks. Filter candidate routes systematically through this **five-step decision tree**, then finalize trade-offs with an explicit multi-objective score:

1. **Step 1 · Ask: Does the workload demand deterministic DB queries, write transactions, and strict compliance guardrails?**
    - If core workflows involve banking transfers, ticket rebooking, or enterprise ticketing requiring `100%` text IQ, full audit logs, and word-exact truncation: choose a **modern streaming cascade or frozen bypass** (`FlexDuo` noise gating or Chapter 21's `LiveKit / Pipecat` orchestration, paired with a low-frame-rate tool trunk like `Fun-Audio-Chat`).
    - If core value lies in expressive companionship, rapid emotional cadence, sub-`200 ms` barge-ins, and overlapping banter: advance to Step 2.
2. **Step 2 · Ask: Does the assistant need live camera or screen vision?**
    - For `16 GiB` edge devices needing active screen reminders and `1 fps` audiovisual reasoning: pick **`MiniCPM-o 4.5`** (`1 Hz` TDM, `Apache-2.0`).
    - To preserve an existing `80 ms` pure-voice lockstep feel with static images or low-rate keyframes: attach **`MoshiVis`** gated cross-attention.
3. **Step 3 · Ask: Must the service switch cloned voices and tenant personas zero-shot?**
    - For multi-tenant phone agents needing custom voices, strict role adherence, `< 200 ms` smooth turns, and high coherence: pick **`PersonaPlex-7B` (`v1`)**, ensuring the `440 Hz` prefill sentinel, permanent KV Pinning, and external order-fact memory are wired in before launch.
4. **Step 4 · Audit WAN conditions and single-GPU hour-long concurrency:**
    - For transoceanic high-jitter links (`RTT > 350 ms`): apply **`SyncLLM`** wall-clock lookahead adaptation or WebRTC NetEQ jitter buffers.
    - For `32+` concurrent `30–60`-minute calls per GPU: prioritize **`Fun-Audio-Chat`'s `5 Hz` DRSR compression** or a **`3:1` Gated DeltaNet / SSM hybrid trunk with `500 ms` ring snapshots** so raw full-attention KV never triggers OOM.
5. **Step 5 · Layer on zero-retrain runtime hardening:**
    - Regardless of backbone choice, ship every production stack with front-end hardware AEC, `played_ms` truncation (or `Self-Listening` playback feedback), and `AdaptDuplex`-style noise-adaptive logit bias so laboratory demos survive real speakerphones and subway noise.

During formal architecture reviews, score each candidate architecture $m$ via a weighted composite across five normalized measured axes:

$$
J(m) = w_L\,\tilde{s}_{\mathrm{lat}}(m) + w_Q\,\tilde{s}_{\mathrm{sem}}(m) + w_B\,\tilde{s}_{\mathrm{barge}}(m) + w_M\,\tilde{s}_{\mathrm{mem}}(m) + w_T\,\tilde{s}_{\mathrm{tool}}(m), \qquad \sum w_i = 1 \tag{20-13}
$$

Here, $\tilde{s}_{\mathrm{lat}}, \tilde{s}_{\mathrm{sem}}, \tilde{s}_{\mathrm{barge}}, \tilde{s}_{\mathrm{mem}}, \tilde{s}_{\mathrm{tool}} \in [0, 1]$ denote candidate $m$'s normalized empirical scores on turn-taking latency, post-barge-in semantic coherence, backchannel/barge-in robustness, long-call concurrency memory efficiency, and asynchronous tool coordination, while $w_i \ge 0$ represents scenario-specific weights. Shifting weights toward $(w_L, w_B) = (0.35, 0.30)$ for companion calling selects `PersonaPlex-7B` or a native real-time flagship; shifting toward $(w_Q, w_T, w_M) = (0.30, 0.30, 0.20)$ for high-concurrency enterprise hotlines selects frozen bypasses, dual-resolution tool trunks, or streaming cascades.

<a name="sec-20-4-3"></a>

### 20.4.3 Chapter Self-Check Questions (Full Worked Solutions and Numeric Oracles in Standalone Workbook)

1. <a id="q-e20-01"></a>**[Config Troubleshooting and KV Ledger]** While deploying the `8B` model matching [`17_fun_audio_chat_8b_config.json`](../assets/configs/specimens/17_fun_audio_chat_8b_config.json), engineers notice two surprises: decoding slows steadily with every extra turn, yet actual trunk KV memory for an hour of audio is only one-fifth of their `25 Hz` estimate. Explain both findings using verified fields from Specimen `#17`.
   <details><summary>Click to expand 1-line hint</summary>Slowdown comes from residual `use_cache: false` forcing full prefix recomputation per step; the 5× smaller KV comes from `audio_config.group_size: 5` compressing trunk rate from `25 Hz` to `5 Hz` via Equation (20-5).</details>

2. <a id="q-e20-02"></a>**[Linear-State Rollback Memory]** A `3:1` hybrid-linear duplex trunk contains `24` Gated DeltaNet layers with $H = 8$ heads, state dimensions $d_k = d_v = 128$, and BF16 storage. Supporting `< 15 ms` barge-in rollback across the most recent `4.0 s` with `500 ms` snapshot spacing requires how much snapshot memory per stream and across `32` concurrent streams?
   <details><summary>Click to expand 1-line hint</summary>Covering `4.0 s` at `500 ms` spacing needs $K_{\mathrm{snap}} = 8$ snapshots; Equation (20-7) gives `6.00 MiB` per snapshot, `48.00 MiB` per stream, and `1.50 GiB` across 32 streams.</details>

3. <a id="q-e20-03"></a>**[Zero-Retrain Logit Bias]** Under `AdaptDuplex`, a model's baseline yield-minus-hold logit margin is `0.00` (`50%` yield probability). Inside a noisy subway station, adding a net hold bias shifts the margin to `-1.10`. Estimate the new yield probability (hint: $e^{1.10} \approx 3.0$).
   <details><summary>Click to expand 1-line hint</summary>Yield probability becomes $\sigma(-1.10) = 1 / (1 + e^{1.10}) \approx 1 / (1 + 3.0) = 0.25$, halving false-yield sensitivity without retraining.</details>

4. <a id="q-e20-04"></a>**[Audiovisual Route Selection]** Why does `MoshiVis` keep visual frames out of `Moshi`'s `12.5 Hz` 1D timeline and rely on a frozen trunk plus zero-initialized gated cross-attention? For which concrete visual workloads should you skip `MoshiVis` in favor of `MiniCPM-o 4.5` or a high-frame-rate native video-audio trunk?
   <details><summary>Click to expand 1-line hint</summary>1D splicing breaks the `80 ms` compute budget and erodes voice dynamics; choose `MiniCPM-o 4.5` or high-FPS native trunks when strong text IQ, dense screen reading, or fine continuous gesture tracking is required.</details>

> **Cross-Chapter Handoff to [Chapter 21 · Real-Time Voice Agent Architectures, Production Boundaries, and System Selection](21_voice-agents-frameworks-edge-cases.md)**: First, Chapters 19 and 20 have completed our tour of 14 full-duplex neural architectures, 5 native frontier breakthroughs, and audiovisual extensions, mapping how neural models listen, speak, and yield simultaneously. Second, wiring that voice brain into live airline booking databases, payment gateways, and enterprise telephony immediately triggers four systems failures: two-second API dead air, `350 ms` spoken-regret financial loss, corrupted post-barge-in transaction state, and quadratic multi-turn billing blowups. Third, Chapter 21 integrates dual-track routing, asynchronous MCP tools, a `500 ms` delayed-commit grace window with SAGA compensation, unified `played_ms` rollback, and a six-component per-minute cost model.

## Further Reading and Primary References

1. **Frozen Bypasses, Dual-Instance, External Filtering, and Middle Fusion**: Ma et al. (2024), *Language Model Can Listen While Speaking (LSLM)* (`arXiv:2408.02622`); Fu et al. (2024/2025), *VITA & VITA-1.5* (`arXiv:2408.05211`, `arXiv:2501.01957`); Xie & Wu (2024), *Mini-Omni & Mini-Omni2* (`arXiv:2408.16725`, `arXiv:2410.11190`); Wang et al. (2024), *Freeze-Omni* (`arXiv:2411.00774`); Liao et al. (2025), *FlexDuo* (`arXiv:2502.13472`).
2. **Dual Resolution, State-Space, and Hybrid-Linear Architectures**: Yang et al. (2024), *Gated Delta Networks: Improving Mamba2 with Delta Rule* (`arXiv:2412.06464`); *DuplexMamba: Enhancing Real-time Speech Conversations with Duplex and Streaming Capabilities* (`arXiv:2502.11123`); Tongyi Fun Team (2025), *Fun-Audio-Chat Technical Report* (`arXiv:2512.20156`).
3. **Five Native Frontiers and Live Audiovisual Extension**: Défossez et al. / Kyutai (2025), *Vision-Speech Models: Teaching Speech Models to Converse about Images (MoshiVis)* (`arXiv:2503.15633`); Zhang et al. (2026), *DuplexSLA: A Full-Duplex Spoken Language Model with Synchronized Speech, Language, and Action* (`arXiv:2605.20755`); Zhou et al. (2026), *What Did I Just Say? Self-Listening for Full-Duplex Speech Models* (`arXiv:2609.05592`); StepFun Audio Team (2026), *StepAudio 3 Realtime Technical Report* (`arXiv:2609.14005`; earlier series `arXiv:2502.11946`, `arXiv:2507.16632`, `arXiv:2605.23463`); Zhou et al. (2026), *AdaptDuplex: From Static to Adaptive Full-Duplex Spoken Dialogue* (`arXiv:2609.29217`); *Decode Before You Hear: Speculative Listening for Chunk-Interleaved Full-Duplex Speech Language Models* (`arXiv:2611.06982`).
4. **Full-Duplex Benchmarks and Speech-Tax Evaluations**: Chen et al. (2024), *VoiceBench* (`arXiv:2410.17196`); Li et al. (2025), *Mind the Gap!* (`arXiv:2502.15919`); Lin et al. (2025–2026), *Full-Duplex-Bench* (`arXiv:2503.04721`, `arXiv:2507.23159`, `arXiv:2510.07838`, `arXiv:2604.04847`); Lu et al. (2026), *A Survey of Full-Duplex Spoken Dialogue Systems* (`arXiv:2606.19453`).
