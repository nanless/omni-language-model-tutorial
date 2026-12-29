# Chapter 12 · Omni-Modal Backbone Internals: Multi-Rate Front-Ends, Sequence Interleaving, 3D Positional Encoding, and Hybrid Attention

🌐 [简体中文](../chapters/12_omni-backbone-tmrope-deltanet.md) ｜ **English**

> **Vol.2 Engine-Room Role and Reading Roadmap**: This chapter opens the engine room of *Vol.2: General Audio Understanding, Paralinguistics, Omni-Modal Backbone Architectures, Acoustic Reasoning, and Interpretability*. It dissects the six core mechanisms that let an omni-modal language model backbone (Thinker) ingest audio and video directly. These cover **multi-rate front-end tensor accounting (§12.1), BBPE vocabulary offsets and four-stage KV continuation (§12.2), 1D-to-3D interleaved TMRoPE (§12.3), dual pathologies in multimodal sparse MoE (§12.4), `3:1` Gated DeltaNet with the book-wide `96 MiB/stream` memory SSOT (§12.5), and an end-to-end 9-stage walkthrough of a 2.0 s coffee order (§12.6)**.
>
> - **Dual-Track Routing (`Skip-to-Delta`)**: Engineers already comfortable with text LLMs (GQA, 1D RoPE, BBPE) can skim the three just-in-time primer boxes and `§12.3.1`, jumping straight to `§12.1.2`, `§12.2.3`, `§12.3.2`, and `§12.4–§12.5`. Beginners and speech-background readers can follow the chapter sequentially.
> - **Prerequisite Self-Check (3 Questions)**: (1) Why can a `16 kHz` waveform not enter an LLM directly ([Vol.0 00c §2](00c_audio-llm-interfaces-metrics.md))? (2) What drives quadratic self-attention cost and why does KV caching work ([Vol.0 00c §3](00c_audio-llm-interfaces-metrics.md))? (3) How does a continuous encoder compress speech to `12.5 Hz` ([Vol.1 Chapter 4](04_continuous-audio-encoders-alignment.md))?
> - **Time Budget**: Architecture skeleton and 9-stage walkthrough **25 min** | Full derivations and hand checks **70 min** | Running `G18`–`G21`, micro-toys, and Lab 2 **30 min**.
> - **Kernels and Interactive Workbench**: Four pure-NumPy kernels—[`g18_bbpe_vocab_offset.py`](../codes/kernels/g18_bbpe_vocab_offset.py), [`g19_tmrope_3d_interleaved.py`](../codes/kernels/g19_tmrope_3d_interleaved.py), [`g20_moe_modality_balance.py`](../codes/kernels/g20_moe_modality_balance.py), and [`g21_gated_deltanet_wy.py`](../codes/kernels/g21_gated_deltanet_wy.py)—paired with `toy06 / toy16 / toy18` and [Lab 2: Multi-Stream Layout and 3D TMRoPE Clock Workbench](../assets/readme/lab/lab02_delay_pattern_tmrope.html?lang=en).

The previous two chapters proved from two independent angles—general soundscapes with music structure and paralinguistic sarcasm—why collapsing speech into plain text fails. Not only do background sirens and musical harmonies vanish entirely, but the smirk, hesitation, and emotional inflection carried inside the exact same transcript evaporate inside the text funnel.

Yet the moment we let a language model hear raw audio and see live video, two stark production bills hit the desk immediately. On a 48-layer Grouped-Query Attention (GQA) omni-modal backbone (`96 KiB` per token in BF16), a 10-minute audio-only call at `12.5 Hz` consumes just **`703.1 MiB`** of KV cache. Adding a `2 fps` video stream explodes that bill to **`28.81 GiB`**—roughly a `42×` jump. Meanwhile, `VoiceBench` (`arXiv:2410.17196`) shows that fine-tuning a text-only `LLaMA-3.1-8B` base into a speech dialogue model drops instruction following (IFEval) from `69.53` to `14.87`, a collapse of **`54.66 pp`**.

Those two bills expose four structural collisions when a standard text Transformer moves into omni-modal streaming. First, audio and video arrive far faster than words, triggering sequence-length explosion. Second, a 1D sequential index tears apart sounds and video frames that happen during the exact same second. Third, high-volume cross-modal gradients wash out text reasoning circuits—the **Speech Tax**. Fourth, linearly growing KV caches rapidly exhaust single-GPU memory during long calls. Bigger GPUs and longer training runs cannot cure these flaws because they live inside the text backbone's core assumptions. This chapter opens the hood on the six surgical components that fix them, giving you the exact toolkit needed in Chapter 13 to dissect 15 flagship omni-modal systems.

> **Minimal Operational Metrics Box (full definitions and four audio evaluation rules live in the Vol.5 evaluation chapter)**
>
> - **Frame Rate and Context Horizon**: Effective input rate $f_r$ (`Hz` or `tok/s`) sets the single-stream duration ceiling $T_{\max} = L_{\mathrm{ctx}} / f_r$. Always state the reference baseline—flattened `200 tok/s` single stream or parallel `25 Hz` frame stream—when quoting attention-compute savings.
> - **Memory and Throughput Units**: Report model weights and state memory in binary `KiB / MiB / GiB`, and transmission bitrates in decimal `bps / kbps`. Normalize Real-Time Factor (`RTF`) by newly arrived hop duration, alongside hardware SKU and concurrency $C$.
> - **Speech Tax and Routing Balance**: Measure Speech Tax as the absolute percentage-point gap (`pp`) between text and voice entry on the same base model and reasoning benchmark. Report sparse MoE load-balancing loss per modality so high-rate streams cannot hide small-modality collapse.

### Core Notation Quick Reference

| Symbol | Meaning and Engineering Intuition | First Appears |
|---|---|---|
| $f_{\mathrm{mel}},\ s_{\mathrm{enc}},\ s_{\mathrm{adp}},\ f_r$ | Mel front-end frame rate, encoder stride, adapter stride, and effective rate entering the backbone | §12.1.1 |
| $V_{\mathrm{txt}},\ Q,\ V_a,\ \Omega_m$ | Text BBPE vocabulary size, audio codebook depth, per-codebook size, and active output domain for modality $m$ | §12.2.1 |
| $L_{\mathrm{lyr}},\ n_{\mathrm{kv}},\ d_k,\ b$ | Total backbone layers, KV heads per layer, per-head dimension, and bytes per element | §12.2.3 |
| $\theta_{\mathrm{base}},\ \omega_j,\ \lambda_j^{\mathrm{sec}},\ \Delta t_{\mathrm{tick}}$ | RoPE base frequency (`10^6` in production), channel-$j$ angular speed, physical wavelength, and shared clock tick | §12.3.1 |
| $(t_{\mathrm{clk}}, h_{\mathrm{pos}}, w_{\mathrm{pos}}),\ \mathcal{J}_T$ | 3D TMRoPE wall-clock and image row/column coordinates, and channel indices assigned to time | §12.3.2 |
| $E,\ k,\ f_e^{(m)},\ P_e^{(m)},\ \lambda_m$ | Total MoE experts, active experts per token, modality-$m$ dispatch fraction, mean router probability, and loss weight | §12.4.2 |
| $\mathbf{S}_t,\ \alpha_t,\ \beta_t,\ H_{\mathrm{lin}},\ d_v$ | Gated DeltaNet fixed-size state matrix, forget decay gate, targeted write step, linear heads, and value dimension | §12.5.1 |

---

<a name="sec-12-1"></a>

## 12.1 Unified Tensor Accounting and Frame-Rate Bottlenecks Across Six Audio Front-Ends

Suppose we feed a `16 kHz` recording into a language model in the most literal way possible. We compute a standard `100 Hz` Mel spectrogram (`10 ms` hop), skip temporal subsampling, and project every frame into a vector matching the text embedding width. A short 4-second utterance already produces `400` audio tokens. Stretch that to a 30-minute meeting and audio alone bloats to `180,000` tokens, overflowing a standard `32k` context window and inflating quadratic self-attention dozens of times over.

Pushing to the opposite extreme fails just as badly. Crushing the frame rate down to `1 Hz` leaves a single vector per second to hold three to five spoken syllables or characters. Fast door knocks, brief sighs, and crisp consonant onsets blur into an unrecoverable smear.

<a name="sec-12-1-1"></a>

### 12.1.1 Unified Frame-Rate Equation and the `12.5 Hz / 6.25 Hz` Industrial Sweet Spot

From raw waveforms to Thinker input tokens, every audio front-end architecture obeys the same temporal downsampling law:

$$
f_r = \frac{f_{\mathrm{mel}}}{s_{\mathrm{enc}} \cdot s_{\mathrm{adp}}}, \qquad
T_{\mathrm{aud}} = \left\lceil D_{\mathrm{sec}} \cdot f_r \right\rceil \tag{12-1}
$$

Here, $f_{\mathrm{mel}}$ is the initial Mel frame rate (`100 Hz` with a `10 ms` hop across most production pipelines), and $s_{\mathrm{enc}}$ is the internal temporal stride of the acoustic encoder (`2` for Whisper's first convolution, `8` for `Qwen3-Omni`'s three-layer `AuT` stem, and `16` for `Qwen3.5-Omni`'s four-layer stem). The factor $s_{\mathrm{adp}}$ captures any extra compression stride in the cross-modal adapter, $f_r$ is the effective audio frame rate entering the LLM backbone, $D_{\mathrm{sec}}$ is clip duration in seconds, and $T_{\mathrm{aud}}$ is the resulting audio token count.

A quick mental calculation explains why **`12.5 Hz` (`80 ms` per frame)** and **`6.25 Hz` (`160 ms` per frame)** became industrial sweet spots. Natural Mandarin and English speech produces roughly `3–5` text tokens per second. Compressing a `100 Hz` Mel stream by `8×` to `12.5 Hz` makes each audio token span roughly half a syllable. That keeps acoustic transients legible while letting a `32,768`-token window hold `32,768 / 12.5 ≈ 2,621 s`—about **`43.7 minutes`**—of uninterrupted audio. Doubling total stride to `16×` (`6.25 Hz`) expands a `32k` window to nearly `87 minutes` and cuts audio-only quadratic attention cost by another `4×`.

![Figure 12-SVG-0: Four multi-codebook audio sequence layouts—flatten, parallel, delay pattern, and depth subnetwork](../figures_en/svg/svg_ch06_multistream_delay.svg)

*Figure 12-SVG-0 contrasts how discrete multi-codebook streams unroll inside a language model. Flattening chains all $Q$ codebooks sequentially and blows up length by $Q\times$, parallel summation preserves the single-stream rate at the price of within-frame conditional independence, and delay patterns or patch folding trade sequence length against initial lookahead.*

<a name="sec-12-1-2"></a>

### 12.1.2 Layer-by-Layer Tensor Accounting and Compute-Memory Comparison of Six Audio Front-End Families

Strip away model branding across global omni-modal systems, and audio enters a Thinker backbone along exactly **six architectural routes**: continuous Mel/Whisper/AuT encoders, single-codebook semantic tokens, multi-codebook RVQ streams (flattened, delayed, or summed), dual continuous-plus-discrete frame summation, high-ratio discrete patch folding, and audiovisual rate-adaptive interleaving. To make the black box transparent, let us feed the exact same clip—**`B = 1` mono recording, `D = 4.0 s` at `16 kHz` (`64,000` samples)**—through all six representative front-ends and track every tensor shape and capacity number.

If 3D tensor shapes feel abstract, read **`(1, 50, 2048)`** in plain English: **`1` four-second recording sliced into `50` steps of `80 ms` each, where every step carries `2,048` floating-point numbers describing its acoustic and paralinguistic state**. The table below audits all six families against this identical `4.0 s` input:

| Front-End Route and Representative Models | Encoder Output (`(B, T, D)`) | Adapter / Folding Operation | Thinker Input (`(B, T, D)`) | Effective Rate $f_r$ | 10-Min Audio Tokens | Compute / Memory Profile and Trade-Offs |
|---|---|---|---|---:|---:|---|
| **Route 1 · Continuous Whisper + 2× Adapter**<br>`Qwen2-Audio` / `Qwen2.5-Omni` | `128-Mel (1, 128, 400)` → Whisper-v3 `(1, 200, 1280)` @ `50 Hz` | Stride-`2` conv or linear pooling | `(1, 100, 4096)` or `(1, 100, 3584)` | `25.0 Hz` | `15,000` | Rich acoustic detail, but `30 s` fixed-window boundaries remain; 10-min KV cost is `2×` that of `12.5 Hz` |
| **Route 2 · Native High-Stride `AuT` / Causal Conformer**<br>`Qwen3-Omni` / `Qwen3.5-Omni` / `Phi-4-MM` | `Qwen3`: 3-layer Conv2D `8×`; `Qwen3.5`: 4-layer Conv2D `16×`; `Phi-4`: 24L Causal Conformer `8×` | Linear or 2-layer MLP aligned to backbone width | `Qwen3`: `(1, 50, 2048)`; `Qwen3.5`: `(1, 25, D)`; `Phi-4`: `(1, 50, 3072)` | `12.5 Hz` / `6.25 Hz` | `7,500` / `3,750` | No `30 s` truncation and native dynamic streaming windows; `6.25 Hz` blurs `<80 ms` sharp transients |
| **Route 3 · Single-Codebook Semantic Tokens**<br>`GLM-4-Voice` (`arXiv:2412.02612`) | Whisper encoder + supervised VQ bottleneck (`16,384` vocab) | Extended vocabulary embedding lookup $\mathbf{E}_{\mathrm{aud}}$ | `(1, 50, 4096)` (interleaved `13:26` with text) | `12.5 Hz` | `7,500` | Minimal single track enabling direct text-speech autoregressive output; VQ loses non-speech ambient detail |
| **Route 4 · Multi-Codebook RVQ (Flatten / Delay / Sum)**<br>`Moshi` (`arXiv:2410.00037`) / standard 8-RVQ | `Mimi` emits `12.5 Hz × 8` codebooks `(1, 8, 50)` (transposed to `(1, 50, 8)`) | Flatten `8×`; delay or within-frame sum keeps `1×` | Flattened `(1, 400, D)`; sum/delay `(1, 50, 4096)` | `100.0 Hz` vs `12.5 Hz` | `60,000` vs `7,500` | Full flattening inflates quadratic attention `64×`; sum/delay holds `12.5 Hz` but needs a Depth net for inter-layer structure |
| **Route 5 · Dual Continuous + Discrete Frame Sum**<br>`Kimi-Audio` (`arXiv:2504.18425`) | Continuous Whisper `4×` `(1, 50, D)` + discrete `GLM-4-Voice` VQ `(1, 50, D)` | Element-wise addition per frame, zero length growth | `(1, 50, 3584)` | `12.5 Hz` | `7,500` | Preserves continuous paralinguistic texture alongside discrete alignment; dual encoders add ~`1.4×` front-end cost |
| **Route 6 · High-Ratio Patch Folding and AV Interleaving**<br>`MiMo-Audio` (`arXiv:2512.23808`) / `MMS-LLaMA` | `MiMo`: `25 Hz × 8-RVQ` (`200 tok/s`); `MMS-LLaMA`: rate-adaptive AV Q-Former | `MiMo`: 6-layer Patch Encoder folds 4 frames (32 codes) into 1 block | `MiMo`: `(1, 25, 4096)`; `MMS-LLaMA`: ~`(1, 14, D)` | `6.25 Hz` / `~3.5 Hz` | `3,750` / `~2,100` | Cuts backbone length drastically, but waiting for 4 frames in `MiMo` imposes a `160 ms` startup latency floor |

![Figure 101: Four multi-codebook autoregressive scheduling patterns (Flatten, Parallel, Delay, and RQ-Transformer)](../figures_en/fig101_concept_four_ar_patterns.png)

![Figure 20: Backbone step scaling across audio duration and attention FLOPs versus first-frame readiness latency](../figures_en/fig20_ch04_delay_pattern_steps.png)

*Figure 101 contrasts visibility across a 4-codebook by 4-frame grid: flattening quadruples step count, parallel decoding drops cross-codebook conditioning, delay staggering trades `Q - 1` offset steps for layer causality, and RQ-Transformer holds four backbone steps while unrolling codebooks in a depth subnetwork. Figure 20 quantifies the `12.5 Hz`, `Q = 8` trade-off: flattening reaches `6,000` steps at `60 s` with `64×` attention FLOPs, whereas Moshi RQ and Qwen3 Talker+MTP stay at `1.0×` compute with `80–160 ms` algorithmic first-frame latency.*

The compute reduction reported for `MiMo-Audio` in the bottom row is routinely misquoted when readers mix up the baseline. Lock down both numbers with one quick calculation. Fully flattening `25 Hz × 8` codebooks yields a `200 tok/s` 1D sequence, whereas a 6-layer Patch Encoder folds `4` consecutive frames (`32` discrete codes) into `1` macro-token (`200 / 32 = 6.25 Hz`). Because self-attention scales with sequence length squared, the reduction factor depends strictly on your baseline:

$$
\rho_{\mathrm{attn}}^{(\mathrm{flat})} = (P \cdot Q)^2 = (4 \times 8)^2 = 1{,}024\times, \qquad
\rho_{\mathrm{attn}}^{(\mathrm{frame})} = P^2 = 4^2 = 16\times \tag{12-2}
$$

Here, $P=4$ is the number of consecutive frames folded into one macro-patch, $Q=8$ is the residual codebook depth per frame, $\rho_{\mathrm{attn}}^{(\mathrm{flat})}$ is the quadratic attention saving relative to a flattened `200 tok/s` sequence, and $\rho_{\mathrm{attn}}^{(\mathrm{frame})}$ is the saving relative to a `25 Hz` frame-summed stream.

In noisy audiovisual understanding, `MMS-LLaMA` (Yeo et al., ACL 2025) takes compression even further via early audiovisual fusion and a Speech Rate Predictor. It adaptively compresses a `25 Hz` audiovisual stream down to roughly **`3.5 tok/s`**—trimming `86%` of tokens and `35.7%` of backbone FLOPs while achieving `0.72%–0.74%` clean WER on `LRS3` and staying robust at `0 dB` noise. That mechanism links Vol.1 lip-reading perception cleanly to Vol.2 omni-modal backbones.

![Figure 12-SVG-1: Six industrial audio front-ends, BBPE vocabulary offsets, and four-stage KV-cache continuation](../figures_en/svg/svg_v3_v2_04_6frontends_bbpe_kv.svg)

*Figure 12-SVG-1 traces the complete omni-modal intake pipeline: left, six front-end routes compress `16 kHz` waveforms into `25 / 12.5 / 6.25 Hz` uniform vectors; center, BBPE vocabulary offsets and in-place `masked_scatter` merge modalities into one stream; right, the four-stage KV-cache state machine governs live streaming calls.*

> **Failure Boundary**: Raising front-end stride $s_{\mathrm{enc}} \cdot s_{\mathrm{adp}}$ cannot bypass physical temporal resolution limits. Once $f_r \le 6.25\ \mathrm{Hz}$ (`160 ms` per step), rapid knocks shorter than `100 ms`, plosive onset timestamps, and millisecond barge-in edges alias inside a single frame. High-resolution transient tasks must either stay at `12.5–25 Hz` or attach an on-demand zoom-in replay tool during inference (Chapter 15).

Front-ends turn continuous audio or discrete codes into vectors matching the backbone width. Immediately, however, we hit the first systems hurdle at the LLM boundary: continuous features carry no integer vocabulary IDs, and discrete audio codebooks cannot collide with text IDs. How do they merge cleanly into one input sequence without invalidating the KV cache across live turns and user interruptions?

---

<a name="sec-12-2"></a>

## 12.2 Multimodal Vocabulary Extension (`G18`), `masked_scatter` Replacement, and Four-Stage KV-Cache Continuation

> **Just-in-Time Primer Box 1 · Parcel-Locker Slots (Why Continuous Audio Cannot Enter `input_ids` Directly)**
>
> Picture an LLM's first-layer token embedding table as a wall of numbered **parcel lockers** (`151,936` slots). When a text tokenizer reads `"coffee"`, it passes an integer locker number—say `89,102`—and the model opens that door to pull out a `2,048`-dimensional float vector. A continuous audio encoder (`AuT` or `Whisper`), by contrast, hands over a raw float tensor `(1, 50, 2048)` with no integer locker ID at all, so it cannot be placed inside `input_ids`.
>
> Production systems use two clean pathways. (1) For **discrete audio codes**, extend the locker wall with fixed integer offsets (**BBPE vocabulary extension**) and apply domain-scoped output masking to prevent cross-modal leakage. (2) For **continuous float features**, insert matching `<|audio_pad|>` placeholder IDs into `input_ids`, run the normal embedding lookup to obtain a float tensor, and overwrite those placeholder rows in place with **`masked_scatter`**.

<a name="sec-12-2-1"></a>

### 12.2.1 Byte-Level BPE (BBPE) Vocabulary Offset Layout and Domain-Scoped Output Masking (`G18`)

Modern multilingual bases (Qwen, LLaMA, and Mistral families) rely on **Byte-Level BPE (BBPE)** tokenization. BBPE reserves the first `256` entries for raw UTF-8 bytes `0..255` and iteratively merges frequent adjacent byte pairs into subwords. English leading spaces often bind to a prefix marker such as `Ġ`, whereas a single CJK character splits into 3 UTF-8 bytes before merging. Because every valid Unicode string decomposes losslessly into bytes `0..255`, BBPE eliminates `<unk>` truncation at the root. Keep that 3-byte boundary in mind whenever running forced caption alignment across multilingual scripts.

When an omni-modal backbone predicts both text and $Q$ layers of discrete audio codebooks (each of size $V_a$), a linear offset layout packs text, audio codebooks, and special control tokens onto one non-overlapping integer axis:

$$
\mathrm{id}_{\mathrm{glob}}(q, k) = V_{\mathrm{txt}} + q \cdot V_a + k, \qquad
q = \left\lfloor \frac{\mathrm{id}_{\mathrm{glob}} - V_{\mathrm{txt}}}{V_a} \right\rfloor, \qquad
k = (\mathrm{id}_{\mathrm{glob}} - V_{\mathrm{txt}}) \bmod V_a \tag{12-3}
$$

Here, $V_{\mathrm{txt}}$ is the text BBPE vocabulary size, $q \in \{0, \dots, Q-1\}$ indexes the residual audio codebook layer, $V_a$ is the per-codebook size, $k \in \{0, \dots, V_a-1\}$ is the local codeword index, and $\mathrm{id}_{\mathrm{glob}}$ is the unified global token ID.

**Quick integer verification (matching [`g18_bbpe_vocab_offset.py`](../codes/kernels/g18_bbpe_vocab_offset.py) exactly)**: Set $V_{\mathrm{txt}} = 151{,}936$ with `Q = 8` audio RVQ layers of $V_a = 2{,}048$ entries each. The audio segment occupies `8 × 2,048 = 16,384` slots, bringing the combined vocabulary to **`168,320`**. Locating codeword `k = 42` in codebook `q = 3` takes one line of arithmetic:

| Vocabulary Partition | Global ID Half-Open Range | Slot Count | Mapping and Reverse Check for `q = 3, k = 42` |
|---|---|---:|---|
| **Text BBPE Domain** | `[0, 151936)` | `151,936` | Base 256 bytes + merged subwords; a 2-char CJK + ASCII string (`14` UTF-8 bytes) encodes via two merges to `12` IDs with zero `<unk>` roundtrip loss |
| **Audio Codebooks `q = 0..2`** | `[151936, 158080)` | `6,144` | Semantic layer and low-order acoustic residual layers |
| **Audio Codebook `q = 3`** | **`[158080, 160128)`** | `2,048` | **`151,936 + 3 × 2,048 + 42 = 158,122`**; inverse `divmod(158122 - 151936, 2048) = (3, 42)` |
| **Audio Codebooks `q = 4..7`** | `[160128, 168320)` | `8,192` | High-order fine acoustic and fricative residual layers |
| **Special Control Tokens** | `[168320, 168320 + V_sp)` | $V_{\mathrm{sp}}$ | `<\|audio_bos\|>` / `<\|audio_start\|>`, `<\|audio_pad\|>`, `<\|audio_eos\|>` / `<\|audio_end\|>`, `<\|vision_pad\|>` |

Unifying the vocabulary without constraining the decoder head invites cross-modal corruption: a text step could sample an audio code, or audio layer 2 could emit a punctuation mark. Production decoding heads mask every logit outside the current step's legal domain $\Omega_m$ to $-\infty$:

$$
p(y = i \mid \mathbf{z}, \Omega_m) =
\begin{cases}
\dfrac{\exp(z_i - z_{\max})}{\sum_{j \in \Omega_m} \exp(z_j - z_{\max})}, & i \in \Omega_m, \\[8pt]
0, & i \notin \Omega_m,
\end{cases}
\qquad z_{\max} = \max_{j \in \Omega_m} z_j \tag{12-4}
$$

Here, $\mathbf{z} \in \mathbb{R}^{V_{\mathrm{all}}}$ is the raw output-head logit vector, $\Omega_m$ is the valid ID set for the active modality step (`[0, V_txt)` for text or `[V_txt + q V_a, V_txt + (q+1) V_a)` for audio layer $q$), and $z_{\max}$ is the maximum logit inside $\Omega_m$ for numerical stability. Even when the `G18` kernel injects a massive `+50.0` adversarial logit into the inactive text region during an audio step, the maximum out-of-domain probability stays strictly IEEE-754 **`0.0`** while the active codebook sums cleanly to **`1.0`**.

<a name="sec-12-2-2"></a>

### 12.2.2 Special Delimiter Tokens, In-Place `masked_scatter` Injection, and Backward Gradient Routing

Continuous-encoder pipelines—including `Qwen2.5/3/3.5-Omni`, `Audio Flamingo 3`, `Phi-4-Multimodal`, and `Voxtral`—begin by inserting delimiter and placeholder IDs into `input_ids`. For a `2.0 s` clip at `12.5 Hz` (`25` frames), `Qwen3-Omni` inserts `<|audio_start|>`, `25` copies of `<|audio_pad|>`, and `<|audio_end|>`. The text embedding layer maps the full `input_ids` vector into a `(B, T, D)` float tensor $\mathbf{H}^{(0)}$, and a boolean mask $\mathbf{m}_{\mathrm{aud}} = (\mathrm{input\_ids} == \mathrm{ID}_{\mathrm{pad}})$ overwrites the placeholder slots in place:

$$
\mathbf{H}^{(0)}[b, t, :] =
\begin{cases}
\mathbf{E}_{\mathrm{aud}}[b, \psi(t), :], & \text{if } m_{\mathrm{aud}}[b, t] = 1, \\
\mathbf{E}_{\mathrm{txt}}[\mathrm{input\_ids}[b, t]], & \text{if } m_{\mathrm{aud}}[b, t] = 0
\end{cases} \tag{12-5}
$$

Here, $\mathbf{H}^{(0)} \in \mathbb{R}^{B \times T \times D}$ is the unified multimodal embedding fed into Transformer layer 1, $\mathbf{E}_{\mathrm{aud}} \in \mathbb{R}^{B \times T_{\mathrm{aud}} \times D}$ holds the projector-aligned continuous acoustic vectors, $\psi(t)$ tracks the sequential index of each audio slot, and $\mathbf{E}_{\mathrm{txt}}$ is the text embedding matrix.

From a backpropagation standpoint, `masked_scatter` routes gradients with surgical precision. **At every masked audio slot (`1`), backbone gradients $\partial \mathcal{L} / \partial \mathbf{H}^{(0)}[b,t,:]$ flow 100% into the cross-modal projector and audio encoder, while the `<|audio_pad|>` row in the text embedding table receives an exact zero gradient**, keeping frequent placeholders from distorting text space. At every unmasked slot (`0`), gradients update text embeddings and `<|audio_start|>/<|audio_end|>` delimiters normally, training those delimiters to act as attention mode switches.

> **Deployment Guardrail (Silent Deafness on Delimiter Mismatch)**: Feeding a `Qwen2.5-Omni` prompt template (`<|audio_bos|><|AUDIO|><|audio_eos|>`) into `Qwen3-Omni` (which expects `<|audio_start|><|audio_pad|><|audio_end|>`) rarely throws a shape exception. Instead, `audio_mask.sum() == 0` silently skips `masked_scatter`, leaving the model completely deaf. Always assert `int(audio_mask.sum()) == audio_embeds.shape[0]` at inference entry.

![Figure 102: Thinker-Talker omni-modal streaming input injection, causal KV maintenance, and decoupled dual-brain topology](../figures_en/fig102_concept_thinker_talker_qwen3.png)

*Figure 102 shows how continuous features enter the Thinker backbone via `masked_scatter`: the backbone maintains a strictly causal incremental KV cache while driving the streaming Talker through a gradient-detached mid-layer bridge.*

<a name="sec-12-2-3"></a>

### 12.2.3 Three Generations of Sequence Packing, the `head_dim` Decoupling Trap, and Four-Stage Streaming KV-Cache Continuation

Once audio, video, and text vectors merge via `masked_scatter`, sequence packing has evolved through three clear generations. First-generation systems (`Qwen2-Audio`) appended an entire offline recording after the system prompt, preventing mid-utterance understanding. Second-generation systems (`Qwen2.5-Omni`, `arXiv:2503.20215`) sliced long streams into fixed `2.0 s` interleaved chunks, locking in a `2.0 s` perceptual latency floor. Third-generation systems (`Qwen3-Omni`, `arXiv:2509.17765`; `MiniCPM-o 4.5`, `arXiv:2604.27393`) moved to frame-level dynamic interleaving or `1 Hz (1,000 ms)` time-division `<unit>` slices, cutting perceptual granularity below one second.

![Figure 146: Single-stream speech-only autoregression versus GLM-4-Voice 13:26 text-speech interleaving and dynamic evolution](../figures_en/fig146_concept_interleaved_ar_strip.png)

*Figure 146 compares speech-only autoregression against text-speech interleaving on a shared causal KV cache: anchoring `26` speech tokens (`2.08 s`) to `13` preceding text tokens preserves reasoning accuracy while enabling early time-to-first-audio, whereas dynamic interleaving adapts slice boundaries on semantic cues.*

Crucially, the LLM backbone must keep a **strict lower-triangular causal mask** rather than the bidirectional Prefix-LM mask popular in early vision-language models. The reason is KV-cache invariance in live dialogue. If frames inside an input block attend bidirectionally, every newly arriving `500 ms` chunk alters the hidden states of earlier frames, invalidating cached KV pages and forcing full recomputation. Confining bidirectional context to local encoder windows while keeping the backbone strictly causal guarantees mathematical invariance across incremental prefixes.

Before budgeting streaming memory, let us defuse a configuration trap that catches nearly every newcomer: **Grouped-Query Attention (GQA) paired with decoupled `head_dim` expansion**. Standard Multi-Head Attention (MHA) gives every query head its own Key and Value cache, which becomes prohibitive at long context. GQA (Ainslie et al., EMNLP 2023) lets multiple query heads share one KV group—for example, `32` query heads sharing `4` KV heads cuts KV memory `8×`. Even sneakier, real configs like `Qwen3-Omni-30B-A3B` set `hidden_size = 2048` alongside `num_attention_heads = 32`, `head_dim = 128` (`32 × 128 = 4096 ≠ 2048`), and `num_key_value_heads = 4`. Estimating `head_dim` naively as `hidden_size / num_attention_heads = 64` undercounts KV memory by half. Always compute per-token KV bytes from actual KV heads and true head dimension:

$$
m_{\mathrm{kv}}^{\mathrm{tok}} = 2 \cdot L_{\mathrm{lyr}} \cdot n_{\mathrm{kv}} \cdot d_k \cdot b \tag{12-6}
$$

Here, the factor `2` accounts for both K and V caches, $L_{\mathrm{lyr}}$ is backbone layer count, $n_{\mathrm{kv}}$ is KV heads per layer, $d_k$ is true per-head dimension (never blind-divided from `hidden_size`), and $b$ is bytes per element (`2 B` for BF16). Plugging in `48` layers, `n_kv = 4`, `d_k = 128`, and `b = 2 B` yields `2 × 48 × 4 × 128 × 2 = 98,304 B =` **`96 KiB`** per token.

That single number immediately reveals the 10-minute (`600 s`) memory cliff. Audio alone at `12.5 Hz` produces `7,500` tokens, taking `7,500 × 96 KiB ≈` **`703.1 MiB`**. Adding `2 fps` video at `256` visual tokens per frame (`+512 tok/s`, or `307,200` tokens over 10 minutes) drives total KV cache to `314,700 × 96 KiB ≈` **`28.81 GiB`**—a **`42×`** surge that nearly saturates a mid-range GPU for a single user. Production servers therefore enforce **asymmetric visual KV eviction**: pin system-prompt pages permanently, spatially thin or evict video frames older than `30 s`, and preserve audio and text semantic anchor pages at high priority.

During live full-duplex conversation, the backbone KV cache advances through a **four-stage incremental state machine**:

| Stage | Trigger Event and Written Payload | KV-Cache and Positional Behavior | Key Engineering Invariant |
|---|---|---|---|
| **Stage 1 · Prefill (Session Warm-Up)** | Session opens; writes System Prompt and persona (length $L_{\mathrm{sys}}$) | Computes once in parallel and pins shared prefix pages (Prefix Caching) across positions `0..L_sys-1` | Never evicted for session lifetime; shared read-only across concurrent sessions |
| **Stage 2 · Audio Chunk Append (Streaming Ingest)** | User speaks; new audio (and optional video) arrives every `80–500 ms` | Runs incremental prefill only on the fresh chunk, reusing cached KV and advancing 3D wall-clock coordinates | Any backward-peeking mask invalidates cached history; preserve encoder state across `1 s` boundaries |
| **Stage 3 · Text / Talker Decode (Autoregressive Reply)** | End-of-turn or duplex trigger fires; generates response token by token | Reads all active KV pages, appends 1 new KV column per step, and streams mid-layer states to Talker | Memory-bandwidth bound per step; logs exact playback timestamps per emitted word |
| **Stage 4 · Barge-In Rollback (User Interruption)** | User cuts in mid-sentence; client reports actual `played_ms` | Maps `played_ms` to spoken word count $N_{\mathrm{played}}$, logically truncates unspoken suffix pages, appends `<interrupted>`, and advances next turn start | **Skipping rollback creates phantom memory** (the model assumes the user heard unspoken confirmation codes); linear layers must roll back snapshots (§12.5) |

Merging audio, video, and text into one stream with four-stage KV continuation solves sequence ingestion, only to trigger an immediate structural breakdown inside positional encoding. Within the exact same second, video emits `64–256` tokens while audio emits just `12.5` tokens. Numbering them with a standard 1D counter `0, 1, 2, ...` rips synchronized sound and sight hundreds of steps apart.

---

<a name="sec-12-3"></a>

## 12.3 From the 1D RoPE Clockwork Ladder to Interleaved 3D TMRoPE (`G19`)

Before tackling interleaved 3D positional encoding, let us spend half a page laying bare the geometry of 1D Rotary Position Embedding (1D RoPE). Once you see hour, minute, and second hands turning on one watch dial, every equation of 3D TMRoPE falls into place naturally.

<a name="sec-12-3-1"></a>

### 12.3.1 Half-Page 1D RoPE Clockwork Ladder (Just-in-Time Primer Box 2)

> **Just-in-Time Primer Box 2 · Watch Hands Across Frequencies (Why 1D RoPE Preserves Only Relative Distance)**
>
> Self-attention scores relevance via the dot product between query $\mathbf{q}$ and key $\mathbf{k}$, which carries no notion of word order on its own. **Rotary Position Embedding (RoPE, Su et al., 2024)** pairs the $d_k = 128$ dimensions into `64` independent 2D planes. Imagine `64` watch hands stacked on one dial, spinning from a racing **millisecond hand** (`j = 0`) through **second and minute hands** down to an ultra-slow **long-range hour hand** (`j = 63`). Position $m$ rotates plane $j$ by $m\omega_j$ and position $n$ rotates it by $n\omega_j$. Rotating two 2D vectors on the same dial leaves their relative angle dependent solely on $(n - m)$, never on absolute page numbers. Fast hands resolve neighboring words; slow hands anchor long-range span.

Translating that watch-dial picture into 2D rotation matrices verifies relative-position invariance cleanly. Define the 2D rotation matrix $\mathbf{R}_2(\phi) = \begin{bmatrix}\cos\phi & -\sin\phi \\ \sin\phi & \cos\phi\end{bmatrix}$, which obeys orthogonality $\mathbf{R}_2(\phi)^\top \mathbf{R}_2(\phi) = \mathbf{I}_2$ and the angle-addition law $\mathbf{R}_2(\phi)^\top \mathbf{R}_2(\psi) = \mathbf{R}_2(\psi - \phi)$. Splitting a $d_k$-dimensional vector into $d_k/2$ pairs and applying block-diagonal rotations $\mathbf{R}_{\Theta}(m)$ and $\mathbf{R}_{\Theta}(n)$ to query $\mathbf{q}$ and key $\mathbf{k}$ gives:

$$
\begin{aligned}
\omega_j &= \theta_{\mathrm{base}}^{-2j/d_k}, \qquad j \in \left\{0, 1, \dots, \frac{d_k}{2} - 1\right\}, \\
\bigl\langle \mathbf{R}_{\Theta}(m)\mathbf{q},\; \mathbf{R}_{\Theta}(n)\mathbf{k} \bigr\rangle
&= \sum_{j=0}^{d_k/2 - 1} \mathbf{q}_j^\top \mathbf{R}_2(m\omega_j)^\top \mathbf{R}_2(n\omega_j)\mathbf{k}_j
= \sum_{j=0}^{d_k/2 - 1} \mathbf{q}_j^\top \mathbf{R}_2\bigl((n - m)\omega_j\bigr)\mathbf{k}_j
\end{aligned} \tag{12-7}
$$

Here, $\theta_{\mathrm{base}}$ is the rotary base frequency (`10^6` in long-context production models, versus `10^4` in older short-context backbones), $d_k$ is per-head dimension, $\omega_j$ is the angular velocity (radians per step) of channel pair $j$, and $\mathbf{q}_j, \mathbf{k}_j \in \mathbb{R}^2$ are the $j$-th 2D subvectors.

**Quick integer sanity check**: Take one pair with angular speed $\omega = \pi/2$ ($90^\circ$ per step) and $\mathbf{q} = [1, 0]^\top$, $\mathbf{k} = [1, 0]^\top$. At $m = 1, n = 2$, the rotated vectors become $[0, 1]^\top$ and $[-1, 0]^\top$, giving a dot product of `0`. Shift the entire sentence `100` steps forward to $m = 101, n = 102$: their gap stays $n - m = 1$ ($90^\circ$), and the dot product remains strictly `0`.

![Figure 12-SVG-1: 1D RoPE 2D clock-hand rotation, relative-angle invariance, and fast/mid/slow multi-band frequency division](../figures_en/svg/svg_ch00_rope_clock.svg)

*Figure 12-SVG-1 visualizes the 1D RoPE multi-dial intuition: the top panels compare sentence onset `(m = 2, n = 3)` against a 100-frame shift `(m = 102, n = 103)`, rotating the whole dial rigidly by $180^\circ$ while keeping the relative angle $\Delta\phi$ and dot product invariant; the bottom row shows fast, medium, and slow rotary hands dividing labor from millisecond consonants through utterance prosody to multi-minute dialogue.*

The moment audio and video arrive together, this 1D clock breaks in two ways. First, **cross-modal temporal tearing**: second `1.0` spawns `256` video patches alongside `12` audio frames at `12.5 Hz`, so a 1D index places the top-left pixel hundreds of steps away from the sound of a spoon clinking the mug in that exact frame. Second, **2D spatial flattening**: raster-scanning image patches into a 1D line separates vertically adjacent rows by an entire row width, destroying native 2D locality. An omni-modal backbone must therefore lift scalar positions into a 3D coordinate vector combining physical wall-clock time with image height and width: **$(t_{\mathrm{clk}}, h_{\mathrm{pos}}, w_{\mathrm{pos}})$**.

<a name="sec-12-3-2"></a>

### 12.3.2 Wall-Clock Alignment and the Upgrade from Contiguous to Interleaved 3D TMRoPE (`G19`)

**Time-Aligned Multimodal RoPE (3D TMRoPE)** debuted in `Qwen2.5-Omni` (`arXiv:2503.20215`) and received a decisive channel-interleaving upgrade in `Qwen3-Omni` (`arXiv:2509.17765`). Step one locks asynchronous audio, video, and text streams onto a single physical wall clock with tick step $\Delta t_{\mathrm{tick}}$:

$$
t_{\mathrm{clk}}(t_c) = \left\lfloor \frac{t_c}{\Delta t_{\mathrm{tick}}} \right\rfloor + t_0, \qquad
\mathbf{p}_{\mathrm{aud}}(t_c) = \bigl(t_{\mathrm{clk}},\, t_{\mathrm{clk}},\, t_{\mathrm{clk}}\bigr), \qquad
\mathbf{p}_{\mathrm{vid}}(t_c, r, c) = \bigl(t_{\mathrm{clk}},\, r,\, c\bigr) \tag{12-8}
$$

Here, $t_c$ is the physical timestamp in seconds, $\Delta t_{\mathrm{tick}}$ is the shared wall-clock tick (`40 ms` at `25 Hz` in `Qwen2.5-Omni`; `80 ms` matching `12.5 Hz` AuT in `Qwen3-Omni`, or `1/13 ≈ 76.9 ms` under integer tick config), $t_0$ is the starting offset of the current segment, and $(r, c)$ are the row and column indices of a video patch.

> **Primary Paper Architecture Diagram (Online Reference, Excluded from Print PDF)**: [Original Qwen2.5-Omni TMRoPE architecture diagram (`PF-07`, from Qwen2.5-Omni `arXiv:2503.20215` Fig. 3, CC BY 4.0)](../figures/papers/tier2/PF-07.png).

*Figure PF-07 illustrates how TMRoPE maps text, audio frames, and video grids onto one physical timeline: text and audio advance diagonally along $(t_{\mathrm{clk}}, t_{\mathrm{clk}}, t_{\mathrm{clk}})$, while video frames fan out vertically across $(h_{\mathrm{pos}}, w_{\mathrm{pos}})$ at their exact clock tick to achieve $\Delta t_{\mathrm{clk}} = 0$ audiovisual phase lock.*

Yet deciding how to partition the `64` rotary channel pairs ($d_k = 128$) across $(t_{\mathrm{clk}}, h_{\mathrm{pos}}, w_{\mathrm{pos}})$ created a **more than 60,000-fold gap** in physical period between the two generations. Each channel pair $j$ completes one full $2\pi$ rotation over a physical wavelength:

$$
\lambda_j^{\mathrm{sec}} = \frac{2\pi}{\omega_j}\,\Delta t_{\mathrm{tick}} = 2\pi\,\theta_{\mathrm{base}}^{2j/d_k}\,\Delta t_{\mathrm{tick}} \tag{12-9}
$$

Here, $\lambda_j^{\mathrm{sec}}$ is the physical duration in seconds for channel pair $j$ to wrap one full $2\pi$ cycle, $\theta_{\mathrm{base}}$ is the RoPE base frequency, $d_k$ is head dimension, and $\Delta t_{\mathrm{tick}}$ is the physical duration of one tick.

![Figure 12-SVG-2: Interleaved 3D TMRoPE channel allocation comparing the 6.40 s millimeter ruler against the 112.52 h kilometer ruler](../figures_en/svg/svg_v3_v2_05_tmrope_3d_interleaved.svg)

*Figure 12-SVG-2 compares contiguous blocking `[16, 24, 24]` against interleaved dealing `[24, 20, 20]` across all 64 pairs at $\theta_{\mathrm{base}}=10^6$. Contiguous blocking traps the time axis at `6.40 s`, while interleaving assigns the slowest channels `j = 60..63` to time, extending the collision-free horizon to `108.19–112.52 h`.*

Equation `(12-9)` immediately exposes the flaw in `Qwen2.5-Omni`'s contiguous `[16, 24, 24]` split: a **millimeter-ruler versus kilometer-ruler mismatch**. A single video frame spans only a few dozen spatial grid cells and never needs million-step kilometer rulers. Contiguous blocking handed the `16` fastest millimeter rulers ($j \in \{0, \dots, 15\}$) to the long-horizon time axis $t_{\mathrm{clk}}$, while giving the `48` slowest kilometer rulers to $h_{\mathrm{pos}}$ and $w_{\mathrm{pos}}$.

`Qwen3-Omni` fixed this by switching to **interleaved dealing `[24, 20, 20]`**: deal `(t, h, w)` round-robin for 20 rounds across the first `60` pairs, then assign all `4` slowest remaining channels to time:

$$
\mathcal{J}_T^{\mathrm{interleaved}} = \{3m \mid m = 0, 1, \dots, 19\} \cup \{60, 61, 62, 63\}, \qquad
\mathcal{J}_H = \{3m + 1\}_{m=0}^{19}, \qquad
\mathcal{J}_W = \{3m + 2\}_{m=0}^{19} \tag{12-10}
$$

Here, $\mathcal{J}_T^{\mathrm{interleaved}}, \mathcal{J}_H, \mathcal{J}_W$ are pairwise disjoint channel index sets whose union covers `{0, 1, ..., 63}` completely. The ledger below aligns directly with [`g19_tmrope_3d_interleaved.py`](../codes/kernels/g19_tmrope_3d_interleaved.py) and [`toy16_tmrope_ruler_scale.py`](../codes/toys/toy16_tmrope_ruler_scale.py) under the production base $\theta_{\mathrm{base}} = 10^6, d_k = 128$:

| Layout and Clock Configuration | Slowest Time Channel $j_{\max}$ | Tick Step $\Delta t_{\mathrm{tick}}$ | Full-Cycle Steps $\Lambda_{j_{\max}}$ | Longest Collision-Free Period $\lambda_{j_{\max}}^{\mathrm{sec}}$ | Stretch vs Contiguous Baseline |
|---|---:|---:|---:|---:|---:|
| **Fastest Channel Reference ($j=0$)** | `0` | `0.04 s` (`25 Hz`) | `6.28` steps | `0.2513 s` | — |
| **Contiguous `[16, 24, 24]`** (`Qwen2.5-Omni`) | `15` | `0.04 s` (`25 Hz`) | `160.11` steps | **`6.4046 s`** (~**`6.40 s`**) | `1×` (baseline) |
| **Interleaved `[24, 20, 20]`** (`25 Hz` raw clock) | `63` | `0.04 s` (`25 Hz`) | `5,063,255.79` steps | **`56.2584 h`** (~`56.26 h`) | `3.16 × 10^4×` |
| **Interleaved `[24, 20, 20]`** (`Qwen3-Omni` `config` `13/s`) | `63` | `1/13 ≈ 0.0769 s` | `5,063,255.79` steps | **`108.1892 h`** (~**`108.19 h`**) | **`6.08 × 10^4×`** |
| **Interleaved `[24, 20, 20]`** (`Qwen3-Omni` `12.5 Hz` AuT) | `63` | `0.08 s` (`12.5 Hz`) | `5,063,255.79` steps | **`112.5168 h`** (~**`112.52 h`**) | **`6.32 × 10^4×`** |
| **Interleaved `[24, 20, 20]`** (`Qwen3.5-Omni` `6.25 Hz` AuT) | `63` | `0.16 s` (`6.25 Hz`) | `5,063,255.79` steps | **`225.0336 h`** (~`225.03 h`) | `1.26 × 10^5×` |
| *Pedagogical Small-Base Check $\theta_{\mathrm{base}}=10^4$* | `15` / `63` | `0.04 s` / `0.08 s` | `54.44` / `54,435` steps | `2.18 s` vs `1.21 h` (see `toy16`) | `2,000×` |

> **Critical Boundary Distinction (Pure Audio vs. Audiovisual Synchronization)**: Do not misread `6.40 s` as saying pure audio in `Qwen2.5-Omni` forgets anything past 6.4 seconds. By Equation `(12-8)`, **pure audio and text tokens use diagonal coordinates `(t_clk, t_clk, t_clk)`, driving all `64` rotary pairs—including the slow hands `16..63` nominally labeled $h, w$—so pure audio collapses identically to full-capacity 1D RoPE** (`G19` verifies an exact `0.0` degeneracy error). What hits the `6.40 s` wrap-around wall is **long video timing and cross-modal audiovisual alignment**: because video patches pin $(h_{\mathrm{pos}}, w_{\mathrm{pos}})$ to spatial grid coordinates, only $\mathcal{J}_T$ resolves which sound matches which video frame. Once contiguous blocking traps $\mathcal{J}_T$ in high-frequency channels `0..15`, cross-modal temporal alignment degrades into high-frequency oscillation beyond `6.4 s`.

![Figure 21: 3D TMRoPE 40 ms physical timeline aligning text, audio, and 2 fps video tracks](../figures_en/fig21_ch04_tmrope_40ms_timeline.png)

*Figure 21 traces how text, audio, and 2 fps video share a single `40 ms` physical wall clock, illustrating diagonal audio coordinates intersecting 2D video slices.*

<a name="sec-12-3-3"></a>

### 12.3.3 Multi-Turn Injective Collision-Free Rule and Orthogonal Group Homomorphism Checks

When a user asks a follow-up question in turn `r + 1`, where should the next turn's 3D coordinates start? Picking `1 + max(t_clk)` from turn $r$ feels intuitive, yet it triggers an immediate **coordinate collision** on short video turns.

**Quick integer counterexample**: Suppose turn 1 contains a brief `0.4 s` video clip (`12.5 Hz`, so $t_{\mathrm{clk}} \in [0, 5]$) whose frames form a `16 × 16` spatial grid ($h_{\mathrm{pos}}, w_{\mathrm{pos}} \in [0, 15]$). Setting turn 2's diagonal text origin to `1 + max(t_clk) = 6` places turn 2 words at `(6, 6, 6)` and `(7, 7, 7)`, colliding straight into the interior spatial coordinates `(5, 6, 6)` of turn 1's video frame and corrupting cross-turn attention. The necessary and sufficient collision-free rule takes the joint maximum across all three axes:

$$
t_0^{(r+1)} = 1 + \max_{(t_{\mathrm{clk}}, h_{\mathrm{pos}}, w_{\mathrm{pos}}) \in \mathcal{P}^{(r)}} \max\bigl(t_{\mathrm{clk}},\; h_{\mathrm{pos}},\; w_{\mathrm{pos}}\bigr) \tag{12-11}
$$

Here, $\mathcal{P}^{(r)}$ is the set of all 3D coordinates emitted in turn $r$, and $t_0^{(r+1)}$ is the global starting offset for turn $r + 1$. Substituting our example yields $t_0^{(2)} = 1 + \max(5, 15, 15) = \mathbf{16}$, cleanly clearing the entire spatial bounding box. Likewise, in the `G19` kernel demo, after turn 1 reaches `(45, 63, 12)`, `next_turn_position_start` returns **`64`**.

![Figure 103: 3D TMRoPE coordinate cube comparing physical alignment against 1D index tearing](../figures_en/fig103_concept_tmrope_3d_cube.png)

*Figure 103 renders the 3D coordinate cube: audio travels along the main diagonal, video frames form orthogonal 2D planes, and each new turn jumps beyond the entire bounding box of prior coordinates.*

**3D TMRoPE Orthogonality, 3D Shift Invariance, and Exact 1D Degeneracy Proof (Eq. 12-12)**: Given the disjoint partition $\mathcal{J}_T, \mathcal{J}_H, \mathcal{J}_W$, assemble the $d_k \times d_k$ block-diagonal orthogonal matrix $\mathbf{R}_{\mathrm{3D}}(\mathbf{p})$ whose $j$-th $2 \times 2$ block is $\mathbf{R}_2(p_{a(j)}\omega_j)$ with axis $a(j) \in \{T, H, W\}$. Two properties hold identically:

$$
\begin{aligned}
\mathbf{R}_{\mathrm{3D}}(\mathbf{p})^\top \mathbf{R}_{\mathrm{3D}}(\mathbf{p}) &= \mathbf{I}_{d_k}, \\
\bigl\langle \mathbf{R}_{\mathrm{3D}}(\mathbf{p}_q + \boldsymbol{\delta})\mathbf{q},\; \mathbf{R}_{\mathrm{3D}}(\mathbf{p}_k + \boldsymbol{\delta})\mathbf{k} \bigr\rangle
&= \sum_{a \in \{T, H, W\}} \sum_{j \in \mathcal{J}_a} \mathbf{q}_j^\top \mathbf{R}_2\!\bigl((p_{k,a} - p_{q,a})\omega_j\bigr)\mathbf{k}_j
= \bigl\langle \mathbf{q},\; \mathbf{R}_{\mathrm{3D}}(\mathbf{p}_k - \mathbf{p}_q)\mathbf{k} \bigr\rangle
\end{aligned} \tag{12-12}
$$

Here, $\mathbf{R}_{\mathrm{3D}}(\mathbf{p})$ is the block-diagonal 3D rotation matrix and $\boldsymbol{\delta}$ is an arbitrary 3D translation shift. Whenever pure audio or text satisfies $p_{q,T} = p_{q,H} = p_{q,W} = p_q$ and $p_{k,T} = p_{k,H} = p_{k,W} = p_k$, the union of the three sets recovers $\{0, \dots, d_k/2 - 1\}$ exactly, matching standard 1D RoPE bit for bit. In `G19` float64 tests, orthogonality error, arbitrary 3D translation invariance under $\boldsymbol{\delta} = (120, 7, -3)$, and pure-audio 1D degeneracy all stay $< 10^{-12}$ (within float64 rounding precision; the full long-range cosine decay proof lives in Vol.7 Appendix C).

3D coordinates pin audio, video, and text onto one shared physical clock. Yet the moment we feed those aligned streams into a single dense Transformer for joint training, the second opening bill strikes: text reasoning and instruction following collapse under the **Speech Tax**. Why does this happen, and how do architectural isolation and multimodal sparse MoE cure it?

---

<a name="sec-12-4"></a>

## 12.4 Four Generations of Speech-Tax Isolation and Dual Pathologies in Multimodal Sparse MoE (`G20`)

The **Speech Tax** describes the sharp drop in reasoning or instruction-following accuracy when a text LLM is adapted to take spoken inputs—often dragging down text-only accuracy at the same time. Two public benchmarks quantify how severe this drop can be. `VoiceBench` (`arXiv:2410.17196`) measured a `LLaMA-3.1-8B`-based voice assistant falling from `69.53` to `14.87` (`-54.66 pp`) on IFEval and from `98.08` to `11.35` (`-86.73 pp`) on AdvBench safety. `VERA` (`arXiv:2509.26542`) similarly documented a **`-68.7 pp`** plunge (`74.8%` down to `6.1%`) on competition math when entering by voice instead of text.

<a name="sec-12-4-1"></a>

### 12.4.1 Root Causes of the Speech Tax and Four Generations of Architectural Isolation

Two concrete optimization dynamics drive the Speech Tax. First, **residual-stream norm dominance and distribution shock**: projected continuous audio embeddings often differ in norm and second-order statistics from pretrained text embeddings, so early full-parameter alignment gradients overwrite delicate logical and factual circuits inside the text backbone. Second, **vocabulary competition and conversational drift**: when one shared backbone also emits dense discrete audio codes, high-rate acoustic cross-entropy dominates the total gradient, pulling the model toward shallow, short-turn chit-chat.

Industry responded with four successive generations of architectural isolation, each patching the residual weakness of the previous generation:

| Isolation Generation | Core Mechanism and Representative Systems | Text-Capability Protection | Residual Limitation and Best Fit |
|---|---|---|---|
| **Gen 1 · Staged Freezing + Heavy Text Replay** | Freeze LLM in Stage 1 to train projector; unfreeze in Stage 2/3 while mixing `40%–60%` text instructions (`Qwen2-Audio`, `Qwen2.5-Omni`) | Strongly curbs catastrophic forgetting, though `2–5 pp` drift can persist | Relies on massive curated text replay mixtures and careful LR annealing |
| **Gen 2 · Frozen Backbone + Modality `MoLoRA`** | Freeze text weights permanently; attach high-rank LoRA adapters per modality (`Phi-4-Multimodal`, `arXiv:2503.01743`, audio rank `320`) | **Strictly `0%` text degradation** (disable adapters on text path) | Low-rank bottleneck caps very deep cross-modal reasoning; no native speech output |
| **Gen 3 · Sparse MoE + Modality-Specific Routing** | Split dense FFN into $E$ sparse experts dispatched dynamically per modality (`Qwen3-Omni`, `Ming-Omni` `arXiv:2506.09344`) | Separates high-rate acoustic and text paths inside expert space with lossless scaling | **Naive global routing triggers dual pathologies** (see §12.4.2) |
| **Gen 4 · Dual-Brain Decoupling + `detach()` Firewall** | Thinker focuses on understanding and text reasoning; gradient-detached bridge drives a separate Talker (`Qwen3-Omni` `accept_hidden_layer: 24`) | Blocks acoustic waveform and multi-codebook generation losses from ever reaching Thinker | Requires dual-brain sync and `played_ms` rollback; `disable_talker()` saves ~`10 GiB` for understanding-only use |

<a name="sec-12-4-2"></a>

### 12.4.2 Dual Pathologies of Multimodal Sparse MoE, Auxiliary-Loss-Free Bias, and Modality-Specific Routing (`G20`)

> **Just-in-Time Primer Box 3a · Hospital Triage Desk (How a Sparse MoE Router Works)**
>
> A dense LLM summons every specialist in the hospital for every single token, burning massive compute. **Sparse Mixture-of-Experts (Sparse MoE)** splits the feed-forward layer into $E$ specialty clinics (`128` experts per layer in `Qwen3-Omni`). A **triage nurse (Router)** glances at each token vector and dispatches it to only the top $k$ matching clinics (`Top-8`), leaving the other `120` idle. A `30.5B`-parameter backbone therefore activates only ~`3.35B` parameters per step, cutting theoretical FFN compute by $E/k = 16\times$.

Let $\mathrm{FFN}_e(\cdot)$ denote expert $e$ and $\mathbf{W}_r \in \mathbb{R}^{D \times E}$ the router projection. Classic unimodal MoE (Switch Transformer, Fedus et al., JMLR 2022) prevents routing collapse by adding a global load-balancing auxiliary loss $\mathcal{L}_{\mathrm{aux}} = E \sum_{e=1}^{E} f_e P_e$. Once audio, video, and text share a single batch, however, that text-era global loss triggers **two multimodal pathologies**:

- **Pathology 1 · Cross-Modal Load Collapse and Routing Dead Zones**: Audio and video tokens vastly outnumber text—often accounting for **over `90%`** of a 10-minute audiovisual stream while text prompts make up under `10%`. Under a pooled global loss, evenly spreading visual tokens across all experts makes the aggregate score look nearly ideal even when 100% of text tokens have collapsed into expert `0` (or when audio tokens saturate a handful of visual experts and starve the rest).
- **Pathology 2 · Cross-Modal Gradient-Scale Tearing**: Continuous audio and image patches exhibit higher feature norms and local redundancy than dense text tokens. Pulling them through shared experts with a classic auxiliary loss creates two conflicts: the auxiliary penalty forces acoustic tokens into suboptimal experts (injecting gradients that oppose the main task), while high-volume audiovisual gradients overwrite shared expert weights and drift text reasoning scales.

![Figure 23: Total versus active parameters across dense and sparse MoE omni-modal backbones](../figures_en/fig23_ch04_moe_active_params.png)

*Figure 23 contrasts active compute against total static weight memory across dense and MoE backbones. Sparse MoE slashes per-token FLOPs, yet full weights still reside in VRAM, and at large batch sizes $B$ the union of active experts $1 - (1 - k/E)^B$ rapidly approaches loading every expert.*

Modern multimodal MoE systems treat these two pathologies with two targeted remedies.

**Remedy 1: Decoupled per-modality load-balancing loss with modality-specific routers (`Ming-Omni`, `arXiv:2506.09344`; `Ming-Flash-Omni`, `arXiv:2510.24821`)**. Because text, audio, and video differ fundamentally in token density and geometry, assign each modality $m \in \{\mathrm{txt}, \mathrm{aud}, \mathrm{vis}\}$ its own routing matrix $\mathbf{W}_r^{(m)} \in \mathbb{R}^{D \times E}$ (optionally pairing modality-specific and cross-modal shared experts) and **compute balancing losses independently per modality**:

$$
\begin{aligned}
\mathbf{p}_i^{(m)} &= \mathrm{softmax}\!\bigl(\mathbf{x}_i \mathbf{W}_r^{(m)}\bigr), \qquad
\mathbf{y}_i = \sum_{e \in \mathcal{S}_k(\mathbf{x}_i)} \frac{p_{i,e}^{(m)}}{\sum_{j \in \mathcal{S}_k(\mathbf{x}_i)} p_{i,j}^{(m)}}\,\mathrm{FFN}_e(\mathbf{x}_i), \\
\mathcal{L}_{\mathrm{bal}} &= \sum_{m \in \{\mathrm{txt}, \mathrm{aud}, \mathrm{vis}\}} \lambda_m \, E \sum_{e=1}^{E} f_e^{(m)} P_e^{(m)}
\end{aligned} \tag{12-13}
$$

Here, $\mathbf{W}_r^{(m)}$ is the dedicated router for modality $m$, $\mathcal{S}_k(\mathbf{x}_i)$ is the selected top-$k$ expert set, $f_e^{(m)}$ is the fraction of modality-$m$ tokens dispatched to expert $e$ (summing to `1`, treated as stop-gradient), $P_e^{(m)}$ is modality $m$'s mean router probability for expert $e$, and $\lambda_m$ weights each modality term. Checking the boundary limits confirms clean behavior: uniform routing ($f_e^{(m)} = P_e^{(m)} = 1/E$) yields `1.0`, whereas total collapse onto one expert ($f_0^{(m)} = P_0^{(m)} = 1$) drives the penalty to its maximum $E$.

**Quick 90:10 counterexample (matching [`g20_moe_modality_balance.py`](../codes/kernels/g20_moe_modality_balance.py) exactly)**: Consider $E = 4$ experts processing a batch with `90%` visual tokens routed uniformly ($f^{(\mathrm{vis})} = P^{(\mathrm{vis})} = [0.25, 0.25, 0.25, 0.25]$) and `10%` text tokens collapsed completely onto expert `0` ($f^{(\mathrm{txt})} = [1, 0, 0, 0]$ with mean probabilities $P^{(\mathrm{txt})} = [0.90, 0.0333, 0.0333, 0.0333]$):

| Accounting Metric ($E = 4$) | Expert-0 Dispatch $f_0$ | Expert-0 Mean Prob $P_0$ | Balance Loss Value | Diagnostic Verdict |
|---|---:|---:|---:|---|
| **Legacy · Global Pooled Loss** (exact 90:10 mix) | `0.325` | `0.315` | **`1.026`** (`1.024` for 90+10 int batch) | **Severe false negative**: only `2.6%` above ideal `1.0`, masking total text collapse |
| **New · Vision Sub-Term** $\mathcal{L}^{(\mathrm{vis})}$ | `0.250` | `0.250` | **`1.000`** | Confirms balanced visual routing |
| **New · Text Sub-Term** $\mathcal{L}^{(\mathrm{txt})}$ | **`1.000`** | **`0.900`** | **`3.600`** (near ceiling `4.0`) | **Immediate alarm**: exposes text collapse unmistakably |
| **New · Decoupled Total** $\mathcal{L}_{\mathrm{bal}}$ ($\lambda_m=1$) | — | — | **`4.600`** (`2.3×` ideal `2.0`) | Forces the text router to spread tokens across experts 1–3 |

**Remedy 2: Auxiliary-loss-free dynamic bias routing (Wang et al., 2024; DeepSeek-V3, 2024)**. To eliminate auxiliary-loss gradient interference altogether (curing Pathology 2), remove $\mathcal{L}_{\mathrm{aux}}$ from the backward pass completely. Instead, add a **non-differentiable dynamic load bias $b_e^{(m)}$** strictly during Top-$k$ selection:

$$
\begin{aligned}
\mathcal{S}_k(\mathbf{x}_i) &= \mathrm{TopK}_e\!\bigl(s_{i,e}^{(m)} + b_e^{(m)}\bigr), \qquad
g_{i,e} = \frac{s_{i,e}^{(m)}}{\sum_{j \in \mathcal{S}_k(\mathbf{x}_i)} s_{i,j}^{(m)}}, \\
b_e^{(m)} &\leftarrow b_e^{(m)} + \gamma_{\mathrm{bias}}\,\mathrm{sign}\!\left(\frac{1}{E} - f_e^{(m)}\right)
\end{aligned} \tag{12-14}
$$

Here, $s_{i,e}^{(m)}$ is the raw affinity score (Softmax or Sigmoid output) for modality $m$, $b_e^{(m)}$ is the dynamic bias, $\gamma_{\mathrm{bias}}$ is a tiny step size (typically $10^{-3}$), and $g_{i,e}$ is the gating weight computed purely from raw scores $s_{i,e}^{(m)}$. The design succeeds because **selection and weighting are decoupled**: whenever audio tokens overload expert $e$ ($f_e^{(\mathrm{aud})} > 1/E$), $b_e^{(\mathrm{aud})}$ nudges slightly downward on the next step to steer borderline tokens elsewhere, while $g_{i,e}$ stays completely bias-free so task gradients remain 100% clean.

![Figure 12-SVG-3: Side-by-side view of multimodal sparse MoE pathologies and 3:1 Gated DeltaNet memory compression](../figures_en/svg/svg_v3_v2_06_moe_deltanet_memory.svg)

*Figure 12-SVG-3 pairs both mechanisms side by side: Panel A dissects MoE load collapse and gradient tearing alongside Aux-Loss-Free bias and modality-specific routing; Panel B previews Gated DeltaNet's three-step whiteboard update and its 1-hour audiovisual memory reduction (from `30.87 GiB/stream` in full GQA down to `7.81 GiB/stream` in `3:1` hybrid with rollback snapshots).*

<a name="sec-12-4-3"></a>

### 12.4.3 Six Tight-Coupling Interface Contracts Between Thinker and Talker (Boundary Overview)

Dual-brain architectures like `Qwen3-Omni` also enforce six crisp interface contracts between Thinker and Talker (full Talker multi-codebook decoding and streaming vocoders live in Vol.3 Chapter 17):
1. **Bridge Layer Selection**: Tap a deep intermediate hidden state rather than top-layer logits (`accept_hidden_layer: 24` in `Qwen3-Omni`) to carry both semantics and prosody, with mandatory `detach()` blocking speech loss from backpropagating into Thinker.
2. **Emission Cadence**: Stream discrete text tokens and mid-layer hidden features to Talker on a steady `12.5 Hz` (`80 ms`) or `25 Hz` beat.
3. **Display vs. Spoken Stream Isolation**: Separate formatted screen text (code blocks, URLs, math symbols) from the sanitized spoken-word stream sent to Talker.
4. **Paralinguistic Control Passing**: Convey emotion, pacing, and pauses via explicit control tokens or continuous mid-layer cues.
5. **Additive Latency Budget**: Thinker Time-to-First-Token (`TTFT`) and Talker Time-to-First-Audio (`TTFA`) stack strictly in series.
6. **`played_ms` Rollback and Optional Unloading**: On barge-in, convert real played milliseconds back into spoken words to truncate Thinker context; in understanding-only deployments, call `disable_talker()` to reclaim ~`10 GiB` of static VRAM.

With sparse MoE curbing per-step FLOPs and modality-specific routing plus dual-brain decoupling protecting text intelligence, one final barrier remains. During a 1-hour live audiovisual call or support session, standard Softmax GQA KV caches still grow linearly until they overflow a single GPU. Breaking that linear memory wall brings us to the chapter's final core component: hybrid linear attention and Gated DeltaNet.

---

<a name="sec-12-5"></a>

## 12.5 Hybrid Linear Attention and the Single Source of Truth for Gated DeltaNet (`G21`)

> **Just-in-Time Primer Box 3b · Conference-Room Whiteboard Rules (Why Standard KV Explodes and How DeltaNet Erases In Place)**
>
> A standard Softmax KV cache behaves like an **append-only notebook** that swells to tens of `GiB` over an hour. Early linear attention replaced it with a **fixed-size whiteboard** $\mathbf{S}_t$, yet additive updates ($\mathbf{S}_t = \mathbf{S}_{t-1} + \mathbf{v}_t\mathbf{k}_t^\top$) turn updating `"apple = 10"` to `"6"` into a garbled `16`, while uniform fading blurs `"banana = 5"` at the same time. **Gated DeltaNet** gives the fixed whiteboard three clean erase-and-write steps:
>
> 1. **Lightly fade the whole board with forget gate $\alpha_t$** (freeing long-term capacity): $\tilde{\mathbf{S}}_{t-1} = \alpha_t \mathbf{S}_{t-1}$;
> 2. **Query the faded board at address key $\mathbf{k}_t$ to measure prediction error**: $\mathbf{e}_t = \mathbf{v}_t - \tilde{\mathbf{S}}_{t-1}\mathbf{k}_t$;
> 3. **Write only the correction back along $\mathbf{k}_t$ with step $\beta_t$**: $\mathbf{S}_t = \tilde{\mathbf{S}}_{t-1} + \beta_t \mathbf{e}_t \mathbf{k}_t^\top$.

<a name="sec-12-5-1"></a>

### 12.5.1 From Linear Attention to Gated DeltaNet Targeted Error-Correction Recurrence (`G21`)

Combining those three whiteboard steps yields the core recurrence of **Gated DeltaNet** (`arXiv:2412.06464`), shown first in intuitive error-correction form and then distributed into a generalized Householder contraction matrix:

$$
\begin{aligned}
\mathbf{S}_t
&= \underbrace{\alpha_t \mathbf{S}_{t-1}}_{\text{global decay}}
 + \underbrace{\beta_t \bigl(\mathbf{v}_t - \alpha_t \mathbf{S}_{t-1}\mathbf{k}_t\bigr)\mathbf{k}_t^\top}_{\text{targeted delta correction}} \\
&= \alpha_t \mathbf{S}_{t-1}\bigl(\mathbf{I}_{d_k} - \beta_t \mathbf{k}_t \mathbf{k}_t^\top\bigr) + \beta_t \mathbf{v}_t \mathbf{k}_t^\top \in \mathbb{R}^{d_v \times d_k}, \qquad
\mathbf{o}_t = \mathbf{S}_t \mathbf{q}_t
\end{aligned} \tag{12-15}
$$

Here, $\mathbf{S}_t \in \mathbb{R}^{d_v \times d_k}$ is the fixed-size key-value state matrix at step $t$ (strictly $O(1)$ VRAM per head regardless of call duration), $\alpha_t \in (0, 1]$ is the scalar forget gate, and $\beta_t \in (0, 2)$ (typically $(0, 1]$ for clean overwriting) is the targeted write step along $\mathbf{k}_t$. The vector $\mathbf{k}_t \in \mathbb{R}^{d_k}$ is an $L_2$-normalized unit key ($\|\mathbf{k}_t\|_2 = 1$), $\mathbf{v}_t \in \mathbb{R}^{d_v}$ is the incoming value, $\mathbf{q}_t \in \mathbb{R}^{d_k}$ is the query, and $\mathbf{o}_t \in \mathbb{R}^{d_v}$ is the retrieved output.

Right-multiplying $\mathbf{S}_t$ by both the active key $\mathbf{k}_t$ and any orthogonal key $\mathbf{k}_\perp$ ($\mathbf{k}_t^\top \mathbf{k}_\perp = 0$) gives an immediate **limiting-case check**:

$$
\mathbf{S}_t \mathbf{k}_t = \alpha_t (1 - \beta_t \|\mathbf{k}_t\|_2^2)\,(\mathbf{S}_{t-1}\mathbf{k}_t) + \beta_t \|\mathbf{k}_t\|_2^2\,\mathbf{v}_t, \qquad
\mathbf{S}_t \mathbf{k}_\perp = \alpha_t\,(\mathbf{S}_{t-1}\mathbf{k}_\perp) \tag{12-16}
$$

Here, the factor $\|\mathbf{k}_t\|_2^2$ explains why $L_2$ key normalization is mandatory in practice. When $\|\mathbf{k}_t\|_2 = 1$ and $\alpha_t = \beta_t = 1$, the old-value multiplier $1 - \beta_t\|\mathbf{k}_t\|_2^2$ vanishes identically: the targeted slot is **erased 100% cleanly and overwritten with $\mathbf{v}_t$**, while every orthogonal memory $\mathbf{k}_\perp$ scales purely by $\alpha_t$ with zero crosstalk. Without normalization, any key with $\|\mathbf{k}_t\|_2 > \sqrt{2/\beta_t}$ pushes the multiplier below `-1` and triggers exponential oscillation.

**Two quick hand checks (first orthogonal intuition, second aligned with [`g21_gated_deltanet_wy.py`](../codes/kernels/g21_gated_deltanet_wy.py))**:

1. **Orthogonal Apple/Banana Overwrite**: Set $d_v = 1, d_k = 2$, initial board $\mathbf{S}_0 = [10,\ 5]$, apple key $\mathbf{k}_1 = [1, 0]^\top$, and banana key $\mathbf{k}_2 = [0, 1]^\top$. Updating apple from `10` to `6` ($\alpha = \beta = 1$) reads old value $\mathbf{S}_0\mathbf{k}_1 = 10$, computes delta $6 - 10 = -4$, and writes $\mathbf{S}_1 = [10, 5] + (-4)[1, 0] = \mathbf{[6,\ 5]}$. Apple updates cleanly to `6` while banana remains untouched at `5`.
2. **Oblique Unit-Key Overwrite (verified by `G21`)**: Set $\mathbf{S}_0 = [10,\ 0]$, oblique unit key $\mathbf{k} = [0.6,\ 0.8]^\top$ ($0.6^2 + 0.8^2 = 1.0$), target value $v = 10$, and $\alpha = \beta = 1$. Step 1 queries $\mathbf{S}_0\mathbf{k} = 10 \times 0.6 + 0 \times 0.8 = 6.0$. Step 2 computes error $10.0 - 6.0 = 4.0$. Step 3 writes $\mathbf{S}_1 = [10, 0] + 4.0 \times [0.6, 0.8] = \mathbf{[12.4,\ 3.2]}$. Immediate readback confirms $\mathbf{S}_1\mathbf{k} = 12.4 \times 0.6 + 3.2 \times 0.8 = 7.44 + 2.56 = \mathbf{10.0}$ with zero error.

![Figure 12-SVG-4: Gated DeltaNet fixed-size whiteboard in-place overwrite and 3:1 hybrid backbone stacking](../figures_en/svg/svg_ch06_gated_deltanet.svg)

*Figure 12-SVG-4 illustrates how each Gated DeltaNet layer runs decay, lookup, and delta write inside a fixed matrix, stacked `3:1` with one full-precision GQA layer every four layers.*

<a name="sec-12-5-2"></a>

### 12.5.2 Why a `3:1` Hybrid Backbone Is Required and the Book-Wide `96 MiB/stream` Constant-State SSOT Ledger

If Gated DeltaNet keeps memory constant while supporting targeted updates, why do next-generation omni-modal backbones such as `Qwen3.5-Omni` (`arXiv:2604.15804`) and `Qwen3.8-Omni-Flash` (`arXiv:2609.25611`) retain a **`3:1` hybrid layout**—3 Gated DeltaNet layers followed by 1 full-precision Softmax GQA layer—instead of replacing every layer?

Linear algebra enforces a hard capacity ceiling: $d_k$-dimensional Euclidean space holds **at most $d_k$ mutually orthogonal unit vectors** (`128` for $d_k = 128$). Pure text tasks can occasionally get by with lossy compression, but a `2 fps` live video stream pours hundreds of redundant visual patches into the whiteboard every second. In an all-linear network, ten seconds of routine visual frames obliquely overwrite an earlier voice command or confirmation code. Retaining `25%` full-precision GQA layers (1 in every 4) pairs the fast fixed-size whiteboard with a lossless archive every four layers—slashing memory growth by three quarters while preserving hour-long needle-in-a-haystack recall.

We now establish the book-wide single source of truth for **Gated DeltaNet live state and barge-in ring-buffer snapshots** (closed numerically against `codes/toys/toy18_deltanet_rollback_and_transport.py`; the 5-step atomic rollback protocol lives in Vol.3 Chapter 22). Standard GQA handles barge-in by simply dropping trailing KV pages. Because Gated DeltaNet combines decay $\alpha_t < 1$ with in-place overwriting, **a single forward step is numerically irreversible**: without snapshots, a user interruption would force full recomputation from second `0`. Production engines therefore store a lightweight ring buffer of snapshots every `500 ms` (`8` slots covering a `4.0 s` interruption window):

$$
\begin{aligned}
M_{\mathrm{delta}}^{\mathrm{live}} &= L_{\mathrm{lin}} \cdot H_{\mathrm{lin}} \cdot d_v \cdot d_k \cdot b_{\mathrm{state}}, \qquad
M_{\mathrm{delta}}^{\mathrm{snap}} = N_{\mathrm{snap}} \cdot M_{\mathrm{delta}}^{\mathrm{live}}, \\
M_{\mathrm{hyb}}^{\mathrm{total}}(S) &= \underbrace{2 L_{\mathrm{gqa}} n_{\mathrm{kv}} S d_k b}_{\text{25\% full GQA KV}} + \underbrace{M_{\mathrm{delta}}^{\mathrm{live}}}_{\text{75\% linear active state}} + \underbrace{(N_{\mathrm{snap}} - 1)\,M_{\mathrm{delta}}^{\mathrm{live}}}_{\text{rollback ring buffer (optional)}}
\end{aligned} \tag{12-17}
$$

Here, $L_{\mathrm{lin}}$ and $L_{\mathrm{gqa}}$ are linear and full-attention layer counts (`L_lin = 3 L_gqa` under `3:1`), $H_{\mathrm{lin}}$ is linear attention head count, $d_v, d_k$ are value and key head widths, $b_{\mathrm{state}}$ is state precision in bytes (`2 B` for BF16/FP16, `4 B` for FP32), $N_{\mathrm{snap}}$ is total ring-buffer slots (`8` including live state), and $S$ is accumulated sequence length.

**Exact dimension assumptions and 1-hour audiovisual ledger**: Our book-wide reference is a **32-layer `3:1` hybrid backbone** (`24` Gated DeltaNet layers + `8` full GQA layers), with linear layers at $H_{\mathrm{lin}} = 16, d_k = d_v = 128$ (BF16, `2 B`) and GQA layers at $n_{\mathrm{kv}} = 4, d_k = 128$ (BF16, `2 KiB/tok` per layer). A 48-layer `256k`-context comparison appears in the final row:

| Line Item and Workload (Exact Formula Audit, Evidence Tier `[Parameter Estimate]`) | 32L Full GQA (Baseline) | 32L `3:1` Hybrid (Live Only) | 32L `3:1` Hybrid (With `8` Snapshots) | Memory Savings and Key Takeaways |
|---|---:|---:|---:|---|
| **Single DeltaNet Layer State** ($16 \times 128 \times 128 \times 2\ \mathrm{B}$) | — | **`0.50 MiB`** | `0.50 MiB/slot` | Strictly constant $O(1)$, independent of call length |
| **24L DeltaNet Live Active State** ($24 \times 0.5\ \mathrm{MiB}$) | — | **`12.0 MiB/stream`** | `12.0 MiB/stream` | 32 concurrent live linear states take just `384 MiB` |
| **24L DeltaNet `8`-Slot Ring Buffer (Book SSOT)** | — | — | **`96.0 MiB/stream`** | **32 concurrent streams equal exactly `3.00 GiB`** (`toy18` verified) |
| **1-Hour Audio Only `12.5 Hz`** (`45,000` tokens) | **`2.75 GiB/stream`** | **`0.70 GiB/stream`** | **`0.78 GiB/stream`** | Saves **`71.6%–74.6%`**; 32 streams drop from `87.9 GiB` to `25.0 GiB` |
| **1-Hour AV `12.5 Hz` + `2 fps × 64 tok`** (`505,800` tokens) | **`30.87 GiB/stream`** | **`7.73 GiB/stream`** | **`7.81 GiB/stream`** | Saves **`74.7%–75.0%`**; expands single 80 GB GPU capacity nearly **`4×`** |
| *Ref: 48L `256k` Window (36L FP32 DeltaNet `1 MiB/L` + 12L GQA)* | `24.00 GiB/stream` | `6.04 GiB/stream` | — | 36 linear layers need only `36 MiB`, saving **`74.9%`** |

![Figure 152: 3:1 Gated DeltaNet hybrid topology and fixed-state overwrite recurrence](../figures_en/fig152_concept_hybrid_deltanet_kv_budget.png)

![Figure 22: Memory growth across MHA, full GQA, sliding window, and 3:1 hybrid attention under 8 concurrent long dialogues](../figures_en/fig22_ch04_dual_kv_memory.png)

*Figures 152 and 22 connect per-layer mechanics to multi-user serving curves: under a `3:1` hybrid stack, linear layers cut memory slope by three quarters, keeping 8 concurrent 60-minute calls well inside single-GPU bounds.*

**Chunkwise Parallel Gated DeltaNet via WY Representation (Eq. 12-18, Verified by `G21`)**: Stepping Equation `(12-15)` serially needs $O(1)$ memory during decoding, yet running tens of thousands of serial steps during training or long-audio prefill leaves GPU Tensor Cores idle. Yang et al. (ICLR 2025, `arXiv:2412.06464`) apply the classical **WY generalized Householder representation** from numerical linear algebra, slicing a length-$T$ sequence into chunks of size $C$ (`C = 64` in production). Intra-chunk work becomes high-throughput matrix multiplication (GEMM), while only fixed-size states $\mathbf{S}_{\mathrm{start}}$ cross chunk boundaries.

Within one chunk of length $c \le C$ (local steps $t = 1, \dots, c$), compute cumulative log-space decay $\gamma_t = \prod_{j=1}^t \alpha_j = \exp\bigl(\sum_{j=1}^t \ln \alpha_j\bigr)$ to prevent underflow. Expanding each step's effective delta $\mathbf{u}_t^{\mathrm{eff}} = \beta_t \bigl(\mathbf{v}_t - \alpha_t \mathbf{S}_{t-1}\mathbf{k}_t\bigr)$ back to the chunk's initial state $\mathbf{S}_0 = \mathbf{S}_{\mathrm{start}}$ reveals a **unit lower-triangular linear system**:

$$
\begin{aligned}
A_{t, j} &= \delta_{t, j} + \mathbb{I}[j < t]\,\beta_t\,\frac{\gamma_t}{\gamma_j}\,(\mathbf{k}_j^\top \mathbf{k}_t), \qquad
\mathbf{W} = \mathbf{A}^{-1}\mathrm{diag}(\boldsymbol{\beta} \odot \boldsymbol{\gamma})\mathbf{K}, \qquad
\mathbf{U} = \mathbf{A}^{-1}\mathrm{diag}(\boldsymbol{\beta})\mathbf{V}, \\
\mathbf{U}_{\mathrm{eff}} &= \mathbf{U} - \mathbf{W}\mathbf{S}_{\mathrm{start}}^\top, \qquad
\mathbf{O} = \mathrm{diag}(\boldsymbol{\gamma})\mathbf{Q}\mathbf{S}_{\mathrm{start}}^\top + \bigl(\mathbf{M}_{\mathrm{dec}} \odot (\mathbf{Q}\mathbf{K}^\top)\bigr)\mathbf{U}_{\mathrm{eff}}, \\
\mathbf{S}_{\mathrm{end}} &= \gamma_c \mathbf{S}_{\mathrm{start}} + \Bigl(\mathrm{diag}\!\bigl(\gamma_c / \boldsymbol{\gamma}\bigr)\mathbf{U}_{\mathrm{eff}}\Bigr)^\top \mathbf{K}
\end{aligned} \tag{12-18}
$$

Here, $\mathbf{A} \in \mathbb{R}^{c \times c}$ is unit lower-triangular (guaranteed invertible via fast parallel forward substitution), $\mathbf{W} \in \mathbb{R}^{c \times d_k}$ and $\mathbf{U} \in \mathbb{R}^{c \times d_v}$ are **state-independent intra-chunk WY factors** precomputed 100% in parallel across all chunks, $\mathbf{M}_{\mathrm{dec}}$ is the lower-triangular decay mask ($\gamma_t / \gamma_j$ for $j \le t$, else `0`), $\mathbf{O} \in \mathbb{R}^{c \times d_v}$ is the full chunk output, and $\mathbf{S}_{\mathrm{end}}$ passes to the next chunk.

Running [`codes/kernels/g21_gated_deltanet_wy.py`](../codes/kernels/g21_gated_deltanet_wy.py) on a random sequence ($T = 40, C = 8, d_k = 16, d_v = 12$) confirms that chunkwise WY matches step-by-step recurrence on every output $\mathbf{O}$ and final state $\mathbf{S}_T$ to within $< 10^{-12}$ (IEEE-754 float64 rounding precision). The general induction proof for arbitrary chunk size $C$ is archived in Vol.7 Appendix C.

> **Failure Boundary**: Fixed-size compression in Gated DeltaNet depends heavily on the forget gate $\alpha_t$, exposing two failure modes under high-rate video or sudden barge-in: long-tail instruction dilution and irreversible state updates. The `3:1` full-GQA anchor layers prevent dilution, while `8` ring-buffer snapshots every `500 ms` (`96 MiB/stream`) paired with Vol.3's 5-step rollback protocol close the interruption gap.

All six engine components have now been derived and verified individually. Next, let us bolt them back into one complete omni-modal backbone and follow a real spoken coffee order plus four tabletop camera frames across all nine pipeline stages.

---

<a name="sec-12-6"></a>

## 12.6 End-to-End 9-Stage Tensor Walkthrough for a 2.0 s Coffee Order, Labs, and Exercises

<a name="sec-12-6-1"></a>

### 12.6.1 Nine-Stage End-to-End Tensor Microscope (From 32,000 Samples to Barge-In Re-Anchoring)

Picture a user at a cafe holding a phone over the table and speaking a **`2.0 s`** request—**"Please get me a hot Americano"** (`16 kHz` mono = `32,000` samples)—while the camera captures **`4` frames** at `2 fps` (physical timestamps `0.0 s`, `0.5 s`, `1.0 s`, and `1.5 s`, each compressed by the vision encoder into `8 × 8 = 64` visual tokens, totaling `256` visual tokens). The system prompt takes `16` text tokens, plus `8` modality delimiter control tokens. Using the **`Qwen3 / 3.5-Omni` architecture family** ($D = 2048$, 48-layer sparse MoE with `3:1` hybrid linear comparison, `12.5 Hz` AuT front-end, and `96 KiB/tok` full-GQA KV reference), let us track every tensor across all nine stages:

| Stage | Core Module and Operation | Output Tensor Shape (Plain English) | Position Coordinates / Key Mathematical Values | Typical Stage Latency / Memory Delta |
|---|---|---|---|---|
| **L1 · Acoustic Front-End** | `16 kHz` PCM → `25 ms` window / `10 ms` hop STFT → `128-Mel` | `(1, 128, 200)` (`1` two-second clip, `200` Mel frames at `100 Hz`) | `10 ms` hop, lossless front-end representation | `< 1 ms`; transient activation ~`50 KiB` |
| **L2 · Audio Encoder** | `AuT` 3-layer Conv2D (`8×`) + local dynamic-window attention | `(1, 25, 1280)` (compressed to `25` acoustic steps of `80 ms` each) | Effective rate `12.5 Hz`; parallel 4 RGB frames produce ViT `(4, 64, 1280)` | Audio encoding ~`20–40 ms` (GPU SKU dependent) |
| **L3 · Modality Alignment** | Audio and vision cross-modal projectors (2-layer MLP) | Audio `(1, 25, 2048)`; Vision `(1, 256, 2048)` | Both streams aligned to shared backbone width $D = 2048$ | `< 2 ms`; tensors take `100 KiB` / `1.0 MiB` |
| **L4 · Vocab and Scatter** | BBPE text embedding + `<\|audio_pad\|>` + `masked_scatter` | **`(1, 305, 2048)`** (`16` sys + `25` audio + `256` vision + `8` control) | Zero gradient on `<\|audio_pad\|>` text row; 100% gradient into audio encoder | `< 1 ms`; input embedding ~`1.2 MiB` |
| **L5 · 3D TMRoPE** | Interleaved `[24, 20, 20]` ($\theta_{\mathrm{base}}=10^6$) rotary injection | `position_ids`: `(3, 1, 305)`; Q/K keep `(1, H, 305, 128)` | Net-modality position accounting (delimiters do not advance offsets): system prompt `0..15`; audio starts at $t_0=16$; **the `1.0 s` video frame and `0`-indexed audio frame `12` (`0.96–1.04 s`) lock at $t_{\mathrm{clk}} = 28$** ($\Delta t_{\mathrm{clk}}=0$); max coordinate `40` | `< 1 ms`; collision-free horizon `112.52 h` |
| **L6 · Sparse MoE** | Modality-specific Top-8 routing (`E = 128`) or Aux-Loss-Free bias | Hidden state stays `(1, 305, 2048)`; ~`3.35B` active params/step | Independent per-modality load control eliminates 90:10 text collapse | Theoretical FFN compute cut `16×` |
| **L7 · Hybrid Backbone** | Lower-triangular causal mask + `3:1` Gated DeltaNet / full GQA | Hidden `(1, 305, 2048)` + fixed whiteboard and GQA KV state | 48L full GQA KV delta **`305 × 96 KiB ≈ 28.6 MiB`** (excl. activations); `3:1` hybrid drops GQA KV to `7.15 MiB` + constant linear state | Chunkwise WY saturates Tensor Cores in prefill |
| **L8 · Decode and Talker** | Domain-masked Softmax text + `detach()` layer-24 state to Talker | Reply starts at `(41, 41, 41)`; Talker streams `12.5 Hz` audio codes | Out-of-domain prob strictly `0.0`; Thinker emits `"Sure, getting your hot Americano..."` | **`234 ms` audio-only cold-start baseline (see note)** |
| **L9 · Barge-In Rollback** | At `played_ms = 640 ms` (only 4 words heard), user says `"Make it iced!"` | Truncate unspoken suffix, append `<interrupted>`, roll back DeltaNet snapshot | Same net-modality accounting as L5: keep first 4 spoken tokens (`41..44`), delimiter adds no offset, **Turn 2 starts strictly at $t_0^{(2)} = 45$** (if a template advances offsets on delimiters, L5 and L9 shift together) | Snapshot replay `< 5 ms`; avoids 1-hour recompute |

> **Strict Scope Note on L8 End-to-End Latency**: The **`234 ms`** cold-start first-audio latency reported in Table 2 of the `Qwen3-Omni` technical report (Thinker first token `72 ms` + Talker first packet `88 ms` + Code2Wav `57 ms` + scheduling/post-processing `14 + 3 ms`) is a **`[Literature Reported]` audio-only, single-concurrency (`C = 1`) benchmark**. Raising concurrency to `C = 4 / 6` increases latency to `728 / 1,172 ms`. Because our walkthrough adds `4` RGB frames (`+256` visual tokens), actual audiovisual time-to-first-audio must also include ViT encoding and visual prefill overhead.

![Figure 12-SVG-5: Three-generation evolution from Qwen2.5-Omni to Qwen3-Omni and Qwen3.5-Omni](../figures_en/svg/svg_arch_ch06_qwen_omni_evolution_25_to_35.svg)

*Figure 12-SVG-5 ties all six components onto one industrial timeline: `25 Hz` dense backbone → `12.5 Hz` AuT with interleaved TMRoPE and MoE dual-brain → `6.25 Hz` AuT with `3:1` Gated DeltaNet.*

<a name="sec-12-6-2"></a>

### 12.6.2 Chapter-Wide Failure-Boundary Quick Reference

| Core Mechanism | One-Sentence Falsifiable Failure Boundary | Engineering Alternative or Mitigation |
|---|---|---|
| **Ultra-High-Stride Front-End (`≤ 6.25 Hz`)** | At `160 ms` per step, rapid pulses under `100 ms` alias and miscount | Keep `12.5 Hz` default; attach on-demand `100 Hz` local replay for transients |
| **Unchecked `masked_scatter`** | Renamed placeholder makes `audio_mask.sum() == 0`, causing silent deafness | Assert `audio_mask.sum() == audio_embeds.shape[0]` at inference entry |
| **Bidirectional Prefix-LM Backbone** | Every new streaming chunk invalidates and recomputes all cached KV history | Enforce strict lower-triangular causal mask in backbone; bound bidirectionality inside encoder |
| **Blind `hidden_size` KV Estimate** | Decoupled `head_dim = 128` makes `hidden_size / n_h` undercount VRAM by 50% | Compute KV cost strictly via `2 × L_lyr × n_kv × d_k × b` |
| **Contiguous `[16, 24, 24]` TMRoPE** | At $\theta_{\mathrm{base}}=10^6, 40\ \mathrm{ms}$, slowest time channel wraps at `6.40 s` | Switch to interleaved `[24, 20, 20]` to reach `108.19–112.52 h` |
| **Next Turn Using `max(t_clk) + 1`** | After a `0.4 s` `16 × 16` clip, origin `6` collides inside the image grid | Enforce 3-axis joint max: `1 + max(t_clk, h_pos, w_pos)` |
| **Global Pooled MoE Balance Loss** | A `90:10` vision-text batch scores `1.026` globally while text collapses (`3.60`) | Use modality-specific routing or Aux-Loss-Free dynamic bias |
| **All-Linear / Unsnapshotted DeltaNet** | Over `128` visual slots dilute instructions; barge-in without snapshots forces full replay | Stack `3:1` with full GQA + save `8` ring snapshots every `500 ms` (`96 MiB/stream`) |

<a name="sec-12-6-3"></a>

### 12.6.3 Interactive Micro-Simulator (Lab 2) and Zero-GPU Kernel / Micro-Toy Lab

Expand the offline interactive workbench **Lab 2 (Multi-Stream Layout and 3D TMRoPE Clock Workbench)** below to toggle between `Flatten`, `Delay`, `Qwen2.5 TMRoPE (40 ms)`, and `Qwen3 TM-RoPE (80 ms)` and inspect how audio frame rates, video token streams, and memory walls interact live:

<div class="sim-embed-card" data-sim-src="../assets/readme/lab/lab02_delay_pattern_tmrope.html?embed=1&amp;lang=en" data-sim-title="Lab 2 Interactive Micro-Simulator: Multi-Stream Layout, 3D TMRoPE Physical Clock, and Memory Ledger">
  <div class="sim-embed-bar">
    <div class="sim-embed-info">
      Micro-Simulator: Lab 2 Workbench — Multi-Stream Layout, 3D TMRoPE Physical Clock, and Memory Ledger
      <span class="sim-embed-sub">Load on demand · Compare Flatten/Delay sequence inflation, 40 ms vs 80 ms 3D clock lock, and Qwen3.8 Engram memory offload</span>
    </div>
    <div class="sim-embed-actions">
      <button type="button" class="sim-activate-btn" aria-expanded="false">Expand Interactive Simulator</button>
      <a href="../assets/readme/lab/lab02_delay_pattern_tmrope.html?lang=en" target="_blank" rel="noopener">Open in New Window</a>
    </div>
  </div>
  <div class="sim-embed-stage"></div>
</div>

> **Hands-On Reproduction Script (4 Zero-GPU Kernels + 3 Listening Micro-Toys, Seconds on CPU)**
>
> 1. **Run the four core kernels (matching every hand calculation in this chapter)**:
>     - `.venv/bin/python codes/kernels/g18_bbpe_vocab_offset.py` (`158122` offset and exact `0.0` out-of-domain prob);
>     - `.venv/bin/python codes/kernels/g19_tmrope_3d_interleaved.py` (`6.4046 s` vs `108.1892 / 112.5168 h`, pure-audio 1D degeneracy, and turn jump `64`);
>     - `.venv/bin/python codes/kernels/g20_moe_modality_balance.py` (90:10 global `1.026` vs text collapse `3.60`);
>     - `.venv/bin/python codes/kernels/g21_gated_deltanet_wy.py` (`[12.4, 3.2] · [0.6, 0.8] = 10.0` and WY equivalence).
> 2. **Run the three micro-toys (safe `-18 dBFS` shared-gain listening)**:
>     - `.venv/bin/python scripts/omni_lab.py toy 06 --break desync` (desynced ghosting `+1.7 dB` vs aligned `+85.6 dB`);
>     - `.venv/bin/python scripts/omni_lab.py toy 16 --break turn_collision` (`6.40 s` millimeter ruler vs `112.52 h` kilometer ruler and cross-turn collision; supports `--verify`);
>     - `.venv/bin/python scripts/omni_lab.py toy 18 --break no_snapshot` (zombie echo without snapshots, verifying `96.0 MiB/stream` and `3.00 GiB` across 32 streams).

> **Chapter Relay → Chapter 13**: All six omni-modal backbone mechanisms are now derived and verified. Chapter 13 carries these six surgical tools into the real industrial landscape, dissecting the latency, memory, Speech-Tax, and long-context trade-offs across 15 flagship omni-modal understanding models.

<a name="sec-12-6-4"></a>

### 12.6.4 Core Chapter Exercises (E12-01 to E12-08)

> Full worked solutions and non-circular verification assertions live in the standalone Vol.7 workbook `ex12`.

<div id="q-e12-01"></div>

1. **`E12-01` (Multi-Rate Front-Ends and Savings Baselines)**: For a `6.0 s` `16 kHz` recording, compute Thinker input shapes for `Whisper-v3 + 2×`, `AuT 8×/16×`, and `MiMo-Audio` (`25 Hz × 8-RVQ, P=4`), and prove both the `1,024×` and `16×` attention-saving baselines.

<div id="q-e12-02"></div>

2. **`E12-02` (BBPE Offset and Domain Masking)**: Given $V_{\mathrm{txt}}=151{,}936, Q=8, V_a=2{,}048$, compute the global ID for `(q=5, k=100)` and invert `156,080` back to `(domain, q, k)`. Explain why subtracting $z_{\max}$ before zeroing out-of-domain probabilities ensures stability. (Verify: `g18_bbpe_vocab_offset.py`)

<div id="q-e12-03"></div>

3. **`E12-03` (`head_dim` Trap and 10-Minute KV Budget)**: For a 48-layer backbone with `hidden_size=2048`, `n_kv=4`, and `head_dim=128` (BF16), calculate 10-minute KV cache totals for audio only (`12.5 Hz`) and audio plus `2 fps × 256` video, then quantify the error from naively dividing `hidden_size / 32`.

<div id="q-e12-04"></div>

4. **`E12-04` (3D TMRoPE Wavelengths and Pure-Audio Boundary)**: At $\theta_{\mathrm{base}}=10^6, d_k=128$, compute by hand `[16, 24, 24]` (`0.04 s` → `6.40 s`) versus `[24, 20, 20]` (`0.08 s` → `112.52 h` and `1/13 s` → `108.19 h`), and prove that pure audio `(t_clk, t_clk, t_clk)` collapses exactly to 1D RoPE. (Verify: `g19_tmrope_3d_interleaved.py`)

<div id="q-e12-05"></div>

5. **`E12-05` (Multi-Turn Collision Counterexample)**: For a `0.4 s` `16 × 16` video clip followed by a text question, compare the 3D coordinates of the next 5 words under naive `1 + max(t_clk)` versus Equation `(12-11)` to expose every colliding coordinate.

<div id="q-e12-06"></div>

6. **`E12-06` (MoE 90:10 Collapse and Aux-Loss-Free Bias)**: With $E=4$, recompute the 90:10 global loss (`1.026`) versus text-only loss (`3.60`), and use Equation `(12-14)` to explain why dynamic bias avoids polluting task gradients. (Verify: `g20_moe_modality_balance.py`)

<div id="q-e12-07"></div>

7. **`E12-07` (DeltaNet Overwrite and `96 MiB/stream` SSOT)**: Compute $\mathbf{S}_1$ and its readback for $\mathbf{S}_0=[10,0], \mathbf{k}=[0.6,0.8]^\top, v=10, \alpha=\beta=1$; then audit single-layer state, 8-snapshot per-stream VRAM, and 32-stream total VRAM for a 32-layer `3:1` hybrid (`24L` DeltaNet, $H_{\mathrm{lin}}=16, d_k=d_v=128$, BF16). (Verify: `g21_gated_deltanet_wy.py` and `toy18`)

<div id="q-e12-08"></div>

8. **`E12-08` (9-Stage Walkthrough Parameter Sweep)**: Change the `§12.6.1` input to `4.0 s` audio plus `8` video frames, then rewrite L1–L5 tensor shapes, the locked $t_{\mathrm{clk}}$ tick at `2.0 s`, and both full-GQA and `3:1` hybrid KV increments.

---

## Further Reading and Primary References

1. **Rotary Position Embedding and Grouped-Query Attention**: Su, J. et al. (2024), *RoFormer: Enhanced Transformer with Rotary Position Embedding* (Neurocomputing 2024); Ainslie, J. et al. (2023), *GQA: Training Generalized Multi-Query Transformer Models from Multi-Head Checkpoints* (EMNLP 2023).
2. **Omni-Modal Backbones, AuT, and 3D TMRoPE Evolution**: Xu, J. et al. (2025), *Qwen2.5-Omni Technical Report* (`arXiv:2503.20215`); Xu, J. et al. (2025), *Qwen3-Omni Technical Report* (`arXiv:2509.17765`); *Qwen3.5-Omni Technical Report* (`arXiv:2604.15804`); *Qwen3.8-Omni-Flash Technical Report* (`arXiv:2609.25611`); Chu, Y. et al. (2024), *Qwen2-Audio Technical Report* (`arXiv:2407.10759`).
3. **Multi-Rate Front-Ends, Discrete Fusion, and Edge Omni-Models**: Abouelenin, A. et al. (2025), *Phi-4-Mini Technical Report: Compact yet Powerful Multimodal Language Models via Mixture-of-LoRAs* (`arXiv:2503.01743`); Kimi Team (2025), *Kimi-Audio Technical Report* (`arXiv:2504.18425`); Xiaomi MiMo Team (2025), *MiMo-Audio: Audio Language Models are Few-Shot Learners* (`arXiv:2512.23808`); StepFun Audio Team (2025), *Step-Audio 2 Technical Report* (`arXiv:2507.16632`); OpenBMB (2026), *MiniCPM-o 4.5 Technical Report* (`arXiv:2604.27393`); Zeng, A. et al. (2024), *GLM-4-Voice* (`arXiv:2412.02612`); Défossez, A. et al. (2024), *Moshi* (`arXiv:2410.00037`); Yeo, J. H. et al. (2025), *MMS-LLaMA* (ACL 2025).
4. **Speech-Tax Benchmarks, Sparse MoE, and Modality-Specific Routing**: Chen, Y. et al. (2024), *VoiceBench: Benchmarking LLM-Based Voice Assistants* (`arXiv:2410.17196`); *VERA: Benchmarking Spoken Reasoning in Audio LLMs* (`arXiv:2509.26542`); Fedus, W. et al. (2022), *Switch Transformers* (JMLR 2022); Wang, L. et al. (2024), *Auxiliary-Loss-Free Load Balancing Strategy for Mixture-of-Experts*; DeepSeek-AI (2024), *DeepSeek-V3 Technical Report*; InclusionAI (2025), *Ming-Omni* (`arXiv:2506.09344`) and *Ming-Flash-Omni* (`arXiv:2510.24821`).
5. **Hybrid Linear Attention and Gated DeltaNet**: Yang, S. et al. (2025), *Gated Delta Networks: Improving Mamba2 with Delta Rule* (ICLR 2025, `arXiv:2412.06464`).
