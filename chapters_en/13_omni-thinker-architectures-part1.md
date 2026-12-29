# Chapter 13 · Dissecting Omni-Modal Understanding Backbones (Part 1): Dual-Brain Sparse MoE and Frontier Flagships

🌐 [简体中文](../chapters/13_omni-thinker-architectures-part1.md) ｜ **English**

> **Estimated Reading Time**: **65–75 minutes** for a full close read and verification across all seven factory config specimens. Architects who already know the Chapter 12 primitives and need rapid selection guidance can skip the routine field overview in §13.1, review its three production pitfalls first, and trace the "3-Second Skeleton Anchor Cards" across §13.2–§13.8 to map the engineering boundaries of dual-brain MoE and low-frame-rate flagships in **30 minutes**.
>
> **Dual-Track Navigation (`Skip-to-Delta`)**:
>
> - *Algorithm and systems engineers planning private on-premise deployment*: Read §13.1 ("Seven Golden Fields of a Hugging Face `config.json`") carefully to eliminate three silent failure traps—`hidden_size` vs. `head_dim` decoupling, renamed audio placeholder keys, and lingering `use_cache: false` flags—then jump straight to §13.2 (four generations of Qwen dual-brain MoE) and §13.7 (LongCat and Ming sparse routing).
> - *Readers grounded in text LLMs and ASR seeking the frontier landscape*: Use the 6-step deep dive on `Qwen3-Omni` in §13.2 as your structural yardstick. Then track only the single architectural delta each subsequent family operates on across §13.3–§13.8: 30-minute long-context curricula, frozen continuous inputs with native search tools, 32:1 discrete patch folding, frame-wise dual-stream addition, and modality-specific routing.
>
> **Prerequisites and Hands-On Entry**: Chapter 12 unpacked the six core components of an omni-modal backbone: multi-rate frontends, vocabulary stitching, interleaved masks, 3D positional encodings, sparse routing, and hybrid linear attention. In production, however, no single checkpoint maximizes memory efficiency, zero modality tax, ultra-long context, and millisecond latency simultaneously. This chapter dissects **dual-brain sparse MoE, long-window understanding, frozen continuous encoders with tool use, high-ratio discrete folding, and 100B+ sparse routing** against seven factory configs bundled in this repository: [`01_qwen3_omni_config.json`](../assets/configs/specimens/01_qwen3_omni_config.json), [`02_qwen2_5_omni_config.json`](../assets/configs/specimens/02_qwen2_5_omni_config.json), [`10_audio_flamingo_3_config.json`](../assets/configs/specimens/10_audio_flamingo_3_config.json), [`13_step_audio_2_mini_config.json`](../assets/configs/specimens/13_step_audio_2_mini_config.json), [`14_kimi_audio_7b_config.json`](../assets/configs/specimens/14_kimi_audio_7b_config.json), [`15_mimo_audio_7b_config.json`](../assets/configs/specimens/15_mimo_audio_7b_config.json), and [`15_mimo_audio_7b_tokenizer_config.json`](../assets/configs/specimens/15_mimo_audio_7b_tokenizer_config.json). Chapter 14 moves to edge-lightweight designs, physical anti-forgetting isolation, and single-stream evolution, closing with a 15-model, 12-field master comparison and a six-scenario decision tree.

Before deploying an open-weight omni-modal model, teams often spend days reading technical report summaries while ignoring the tiny `config.json` sitting in the repository root. Yet production outages erupt right inside that file. Send a `Qwen2.5-Omni` `<|AUDIO|>` placeholder string to `Qwen3-Omni`—which expects `<|audio_pad|>`—and inference runs with zero exceptions while the model turns completely deaf because acoustic embeddings never land in any placeholder slot. Launch `Audio Flamingo 3` without overriding the leftover `use_cache: false` flag in its config, and long-utterance decoding silently slows down by `5–10×`.

Rather than listing model names up front, this chapter hands you an X-ray ruler in three minutes. By reading seven golden fields from any Hugging Face `config.json`, you can calculate exact KV-cache memory cost, frame clock, context horizon, and deployment hazards before downloading tens of gigabytes of weights.

---

<a name="sec-13-1"></a>

## 13.1 Reading a Hugging Face `config.json` in Three Minutes: The Seven Golden Fields

When you open an open-weight omni-modal `config.json`, do not get distracted by a hundred serialized defaults. Seven fields govern whether a checkpoint fits on your GPU, runs fast, and actually hears audio.

| No. | Exact JSON Field | Physical Meaning at a Glance | Engineering Conclusion Derived Directly from the Field |
| :---: | :--- | :--- | :--- |
| **1** | `hidden_size` (with `head_dim`) | Residual stream width $d_{\mathrm{model}}$ and per-head dimension $d_k$ | Sets per-layer weight size and projector target dimension; **always check for an explicit `head_dim`** instead of assuming $d_k = d_{\mathrm{model}} / n_h$ |
| **2** | `num_hidden_layers` | Total Transformer or hybrid linear backbone layers $L_{\mathrm{lyr}}$ | Scales KV-cache footprint and serial decoding latency floor linearly; in dual-brain models, `accept_hidden_layer` sets which layer feeds the Talker |
| **3** | `num_key_value_heads` | Grouped-query attention (GQA) KV head count $n_{\mathrm{kv}}$ | Defines the long-audio memory cliff; compressing from MHA ($n_{\mathrm{kv}}=n_q$) to GQA ($n_{\mathrm{kv}}=4$) cuts KV memory by `7×` to `8×` |
| **4** | `vocab_size` | Text or joint audio-text vocabulary size $V$ | Comparing against the base text LLM exposes injected discrete audio codebooks; dictates `lm_head` weight size and training logit spikes |
| **5** | `audio_token_id` (or `audio_token_index`) | Integer ID of the audio feature replacement slot | Governs whether prompt templates connect to the forward pass; **cross-generation key or ID drift silently deafens the model** |
| **6** | `rope_theta` (with `rope_scaling`) | Rotary positional base $\theta_{\mathrm{base}}$ and multidimensional allocation | Determines whether audio-video time axes wrap around after a few seconds or stay unambiguous for over a hundred hours |
| **7** | `use_cache` | Whether autoregressive decoding enables KV caching by default | Must be `true` in serving; leftover `false` from training exports forces full-prefix recomputation on every token and craters throughput |

<a name="sec-13-1-1"></a>

### 13.1.1 Translating Config Fields into Memory and Duration with Two Hand Equations

With those seven fields in hand, two physical formulas suffice for a paper-and-pencil deployment audit. The first computes the KV-cache memory cost per multimodal token in the backbone:

$$
\mathrm{VRAM}_{\mathrm{KV}} = 2\, L_{\mathrm{lyr}}\, n_{\mathrm{kv}}\, d_k\, b_{\mathrm{dtype}} \tag{13-1}
$$

Here, $\mathrm{VRAM}_{\mathrm{KV}}$ is the KV-cache footprint in bytes per multimodal token, and the factor `2` accounts for separate Key and Value tensors. The counts $L_{\mathrm{lyr}}$ and $n_{\mathrm{kv}}$ come directly from `num_hidden_layers` and `num_key_value_heads`, while $d_k$ comes from an explicit `head_dim` field—falling back to `hidden_size / num_attention_heads` only when `head_dim` is omitted—and $b_{\mathrm{dtype}}$ is bytes per element (`2` for `bfloat16`/`float16`, `4` for `float32`).

Let us run a quick check on specimen [`01_qwen3_omni_config.json`](../assets/configs/specimens/01_qwen3_omni_config.json) to dodge the industry's most common **`hidden_size` vs. `head_dim` decoupling trap**. Inside `thinker_config.text_config`, four deceptively familiar numbers appear: `hidden_size = 2048`, `num_attention_heads = 32`, `num_key_value_heads = 4`, and `num_hidden_layers = 48`. Yet right above them sits `"head_dim": 128`. Assuming `2048 / 32 = 64` cuts your KV estimate in half. In reality, Qwen3 MoE projects queries up to $32 \times 128 = 4096$, giving an exact BF16 per-token KV cost via Equation (13-1):

$$
\mathrm{VRAM}_{\mathrm{KV}}^{\mathrm{Qwen3}} = 2 \times 48 \times 4 \times 128 \times 2\ \mathrm{B} = 98{,}304\ \mathrm{B} = 96\ \mathrm{KiB/tok} \tag{13-2}
$$

In Equation (13-2), $\mathrm{VRAM}_{\mathrm{KV}}^{\mathrm{Qwen3}}$ denotes the per-token KV footprint of the `Qwen3-Omni` Thinker backbone, and `98,304 B` equals `96 KiB` under binary `1 KiB = 1,024 B`. Multiplying this unit rate settles capacity planning immediately. Ten minutes (`600 s`) of audio at `12.5 Hz` produces `7,500` audio tokens costing only `7,500 × 96 KiB ≈ 703.1 MiB`, which fits effortlessly on one GPU. Add `2 fps` video at `256` visual tokens per frame, however, and ten minutes of video alone hits `307,200` tokens (`28.13 GiB` of KV for one stream), explaining why long video calls require historical visual KV eviction.

The second formula estimates the longest phase-wrap-free physical period along the time axis of a 3D rotary encoding from `rope_theta` and the time tick duration:

$$
\lambda_{\max}^{\mathrm{sec}} = 2\pi\, \theta_{\mathrm{base}}^{\,2 j_{\max} / d_k}\, \Delta t_{\mathrm{tick}} \tag{13-3}
$$

Here, $\lambda_{\max}^{\mathrm{sec}}$ is the physical period in seconds of the slowest rotary channel assigned to the time axis, and $\theta_{\mathrm{base}}$ is `rope_theta`. The index $j_{\max} \in \{0, \dots, d_k/2 - 1\}$ is the largest channel index allocated to time $T$, $d_k$ is the head dimension, and $\Delta t_{\mathrm{tick}}$ is physical seconds per position grid step (`1 / position_id_per_seconds`).

Plugging in two real specimens immediately exposes a massive architectural shift. Specimen `#02` (`Qwen2.5-Omni`) uses contiguous `mrope_section = [16, 24, 24]`, capping the time axis at $j_{\max}=15$. With $\theta_{\mathrm{base}}=10^6$ and `position_id_per_seconds=25` (`0.04 s/step`), its slowest time channel wraps every `6.40 s`. Specimen `#01` (`Qwen3-Omni`) switches to interleaved `[24, 20, 20]`, granting time the slowest trailing channels up to $j_{\max}=63$. Paired with `position_id_per_seconds=13` (`~76.9 ms/step`), the maximum period expands to **`108.19` hours** (`112.52` hours at a nominal `80 ms` step). Two lines of JSON predict hour-scale audio-visual alignment stability before a single experiment runs.

The table below aligns all six core model specimens analyzed in this chapter—alongside the `#15` tokenizer config—across the seven golden fields for direct side-by-side auditing:

| Specimen & Model | `hidden_size` / `head_dim` | `L` / `n_kv` (BF16 KV) | `vocab_size` | Audio Slot / Boundary IDs | `rope_theta` / `max_pos` | `use_cache` & Verified Pitfall |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **`#01` Qwen3-Omni** | `2048` / **`128`** | `48` / `4` (**`96 KiB`**) | `152,064` | `audio_token_id: 151675` | `1e6` / `65,536` | `true`; renamed slot key; compute KV with `head_dim=128` |
| **`#02` Qwen2.5-Omni** | `3584` / `128` | `28` / `4` (`56 KiB`) | `152,064` | `audio_token_index: 151646` | `1e6` / `32,768` | `true`; contiguous `[16,24,24]` caps time wavelength at `6.40 s` |
| **`#10` Audio Flamingo 3** | `3584` / `128` | `28` / `4` (`56 KiB`) | `151,672` | `audio_token_id: 151669` | `1e6` / `32,768` | **`false`** + `float32`; failing to override slows inference `5–10×` |
| **`#13` Step-Audio-2-mini** | `3584` / `128` | `28` / `4` (`56 KiB`) | **`158,720`** | No standalone slot key (custom forward) | `1e6` / `16,384` | Needs `auto_map`; vocab expanded by `+6,656` audio slots |
| **`#14` Kimi-Audio-7B** | `3584` / `128` | `28` / `4` (`56 KiB`) | **`168,448`** | `media_begin/end: 151661/151663` | `1e6` / `8,192` | `true`; **no top-level `model_type`**; requires remote code |
| **`#15` MiMo-Audio-7B** | `4096` / `128` | `36` / `8` (**`144 KiB`**) | `151,680` | `<\|sosp\|>/<\|eosp\|>: 151665/151666` | `6.4e5` / **`8,192`** | `true`; tokenizer states `131,072`, but positional cap is `8,192` |

<a name="sec-13-1-2"></a>

### 13.1.2 Three High-Frequency Production Pitfalls Exposed by Real Specimens

Auditing these factory configs prevents three subtle deployment failures before code ever hits staging:

1. **Silent placeholder and template renaming (Specimens `#01` vs. `#02`)**: Comparing [`02_qwen2_5_omni_config.json`](../assets/configs/specimens/02_qwen2_5_omni_config.json) against [`01_qwen3_omni_config.json`](../assets/configs/specimens/01_qwen3_omni_config.json) reveals a complete ID shift. `Qwen2.5-Omni` uses `audio_token_index: 151646` with start/end boundaries `151647 / 151648`, whereas `Qwen3-Omni` renames the key to `audio_token_id: 151675`, shifts boundaries to `151669 / 151670`, and changes the chat template marker from `<|AUDIO|>` to `<|audio_pad|>`. If a legacy string builder still injects `<|AUDIO|>`, the tokenizer splits it into plain subwords without error. Forward routing finds zero `151675` slots, silently discards the acoustic encoder output, and leaves the model guessing blindly.
2. **Leftover `use_cache: false` stealth slowdown (Specimen `#10`)**: Line 78 of [`10_audio_flamingo_3_config.json`](../assets/configs/specimens/10_audio_flamingo_3_config.json) explicitly stores `"use_cache": false` inside `text_config` alongside a top-level `"dtype": "float32"`. This artifact leaks out when weights are exported straight from a gradient-checkpointed training run. Unless serving code explicitly overrides `use_cache=True` and `torch_dtype=torch.bfloat16`, memory doubles and every generated word re-encodes the entire 10-minute audio prefix from scratch, cutting decode speed by `5–10×`.
3. **Missing top-level `model_type` load crash (Specimen `#14`)**: Inspecting [`14_kimi_audio_7b_config.json`](../assets/configs/specimens/14_kimi_audio_7b_config.json) shows only `architectures` and `auto_map` at the root—no standard Hugging Face `model_type` key exists. Calling default `AutoConfig.from_pretrained()` without `trust_remote_code=True` immediately fails with `ValueError: Unrecognized model`.

Armed with this seven-field X-ray card, we now put all eight frontier flagship families in Part 1 onto the dissection table. To avoid repeating identical boilerplate across checkpoints, we run the full **six-step deep dive** on our anchor lineage—four generations of **Qwen-Omni**—and then anchor every subsequent family with a single "3-Second Skeleton Anchor Card," focusing strictly on the core architectural delta it introduces.

---

<a name="sec-13-2"></a>

## 13.2 Four Generations of Dual-Brain Sparse MoE: Qwen2.5-Omni to Qwen3.8-Omni-Flash

Among open-weight omni-modal backbones, Alibaba's `Qwen-Omni` lineage stands out for iterating systematically across four documented generations: `Qwen2.5-Omni` (`arXiv:2503.20215`), `Qwen3-Omni` (`arXiv:2509.17765`), `Qwen3.5-Omni` (`arXiv:2604.15804`), and `Qwen3.8-Omni-Flash` (`arXiv:2609.25611`). Tracing each surgical upgrade across these four checkpoints illuminates almost every engineering trade-off behind modern dual-brain sparse MoE architectures.

![Figure 13-1 Four-generation Qwen-Omni architectural evolution from 2.5 to 3.8-Omni-Flash: from 25 Hz dense dual-brain to 6.25 Hz spatial hearing and hybrid linear MoE](../figures_en/svg/svg_v3_v2_07_qwen_omni_evolution.svg)

*Figure 13-1 maps four generations of structural upgrades: the audio frontend evolves from 25 Hz Whisper to 12.5 Hz AuT, 6.25 Hz 16× AuT, and parallel Spatial AuT; the backbone scales from 7B dense to 30B-A3B MoE and 3:1 Gated DeltaNet hybrid MoE; the Talker decouples into a multi-codebook causal vocoder reaching 48 kHz.*

<a name="sec-13-2-1"></a>

### 13.2.1 Anchor Model Six-Step Deep Dive: Qwen3-Omni and Cross-Generation Deltas

![Figure 13-2 Qwen3-Omni Thinker-Talker dual-brain sparse MoE, AuT audio encoder, and multi-codebook streaming speech architecture (PF-08)](../figures/papers/tier1/PF-08.png)

*Figure 13-2 from Xu et al. (`arXiv:2509.17765`, Fig. 2, CC BY 4.0, PF-08) illustrates how Qwen3-Omni routes text, vision, and audio into a unified Thinker MoE backbone, then feeds mid-layer hidden states plus discrete text tokens to an independent Talker and 5-layer MTP residual codebook predictor.*

**Step 1: Input and four-generation acoustic encoding (from `25 Hz` hard chunks to `6.25 Hz` general and spatial dual branches).** The first evolutionary axis continuously relaxes the three-way tension among lower frame rate, broader general-audio hearing, and tighter streaming latency:

- **`Qwen2.5-Omni` (`7B` dense)**: Uses a modified Whisper-large-v3 encoder (`32L, d=1280, 20H, 128-mel`), slicing audio into hard `2 s` chunks (`n_window=100`) and downsampling `2×` to **`25 Hz`** before projecting to `3584` dimensions. While it validates block-interleaved audio-video processing, the hard `2 s` window sets a rigid latency floor, and Whisper's speech-centric pretraining limits complex acoustic scene and music fidelity.
- **`Qwen3-Omni` (`30B-A3B` MoE)**: Retires Whisper completely and pretrains a fresh **AuT (Audio Transformer)** encoder from scratch on **`20M` hours** of supervised audio covering speech, environmental sound, and music. Its stem stacks **three stride-2 2D convolutions** (`8×` subsampling, `downsample_hidden_size=480`) to compress `100 Hz` `128-mel` spectrograms directly to **`12.5 Hz` (`80 ms/frame`)** at `2048` dimensions. Dynamic block attention (`n_window=50` in training, `n_window_infer=800` covering `1–8 s` at inference) balances low streaming latency with long-window offline accuracy.
- **`Qwen3.5-Omni`**: Doubles AuT pretraining scale to **`40M` hours** (with over `100M` hours of joint audio-video pretraining) and deepens the frontend stem to **four stride-2 2D convolutions (`16×` subsampling)**, halving the audio rate again to **`6.25 Hz` (`160 ms/frame`)**. As shown in Figure 13-3, this extra compression lets a single `256k` context window hold over **`10` hours** of continuous audio or **`400 s`** of 720P 1 FPS video, alongside 10-language speech synthesis.
- **`Qwen3.8-Omni-Flash`**: Pairs the `6.25 Hz` general AuT with a parallel multi-channel **`Spatial AuT`** encoder that injects inter-channel phase and level cues for sound-source localization, alongside explicit timestamp alignment and a **`48 kHz`** causal `Code2Wav` output branch. Provenance deserves strict care here: `arXiv:2609.25611` states that the Thinker inherits the `Qwen3.8-Next` sparse MoE hybrid backbone (Gated DeltaNet plus Qwen Sparse Attention, pretrained at `256K` and extended to `1M`) without printing an explicit total parameter count in the paper body. Repository cross-source ledgers record that base backbone at `125B` total / `6B` active parameters plus a `51.2B` lookup `Engram` module; technical citations should keep primary paper facts and cross-source ledger figures clearly separated.

![Figure 13-3 Qwen3.5-Omni 4-layer 16× subsampling 6.25 Hz AuT audio encoder (PF-67)](../figures/papers/tier1/PF-67.png)

*Figure 13-3 from Qwen Team (`arXiv:2604.15804`, Fig. 3, CC BY 4.0, PF-67) shows how four stride-2 2D convolutions compress 100 Hz Mel spectrograms by 16× down to 6.25 Hz, sharply expanding single-window long-audio capacity.*

**Step 2: Thinker-Talker dual-brain decoupling, `detach()` gradient firewall, and exact `ARIA` placement.** Training a single dense backbone to predict text subwords and multi-codebook acoustic tokens simultaneously creates severe gradient interference. Local high-frequency acoustic reconstruction pulls shared weights away from deep semantic reasoning, inflicting a heavy "modality tax" on text intelligence. Every Qwen-Omni generation therefore separates **Thinker (reasoning and text)** from **Talker (speech synthesis and prosody)**, progressively tightening the firewall across generations:

- `Qwen2.5-Omni` passes final-layer Thinker hidden states directly into a `24L` dense Talker, followed by a `22L` diffusion flow-matching DiT and a `BigVGAN` vocoder.
- `Qwen3-Omni` upgrades Thinker to a `48L` sparse MoE (`128` experts, top-`8` active, `~3.3B` active parameters). Specimen `#01` pins **`accept_hidden_layer: 24`**—the exact midpoint of 48 layers—to tap multimodal representations that retain rich paralinguistics before final-layer vocabulary projection squashes acoustic cues. These states combine with Thinker's discrete text tokens across a **`detach()`** gradient stop into a standalone `20L` sparse MoE Talker (`128` experts, top-`6` active, `3B-A0.3B`). Talker predicts codebook 0, a lightweight `5L` multi-token **`Code Predictor`** (`num_code_groups: 16`) fills residual codebooks 1–15 within the same frame, and a strictly causal conv-plus-sliding-window `Code2Wav` synthesizes waveforms directly, retiring multi-step DiT diffusion.
- `Qwen3.5-Omni` adopts a **`3:1` hybrid Gated DeltaNet + full-attention sparse MoE** Thinker (three constant-state linear layers per full GQA layer), shrinking long-call KV growth by roughly three quarters. Note the exact architectural boundary: **`ARIA` (Adaptive Rate Interleaved Alignment) belongs strictly to the Talker streaming synthesis side** to pace text progression against speech codebooks; it does not alter the Thinker understanding encoder.

| Generation | Audio Encoder & Frame Rate | Thinker Backbone & Window | Positional Encoding & Talker Path | Output Rate & Public Boundary |
| :--- | :--- | :--- | :--- | :--- |
| **`Qwen2.5-Omni`** | Modified Whisper, `2 s` chunks (`25 Hz`) | `7B` dense (`32K` window) | Contiguous `[16,24,24]`; `24L` Talker + DiT + BigVGAN | `24 kHz`; open Apache-2.0 |
| **`Qwen3-Omni`** | `AuT` `20M h`, `8×` 3-layer Conv2D (`12.5 Hz`) | `30B-A3B` MoE (`64K` window) | Interleaved `[24,20,20]`; `accept_hidden_layer=24` + `5L` MTP + Code2Wav | `24 kHz`; audio-only `C=1` first packet `234 ms`; Apache-2.0 |
| **`Qwen3.5-Omni`** | `AuT` `40M h`, `16×` 4-layer Conv2D (`6.25 Hz`) | `3:1` GDN hybrid MoE (`256K` window) | Interleaved 3D TMRoPE; Talker integrates `ARIA` adaptive alignment | `24 kHz` (10-lang TTS); `>10 h` audio and `400 s` 720P video |
| **`Qwen3.8-Omni-Flash`** | `6.25 Hz` `AuT` + parallel `Spatial AuT` | `Qwen3.8-Next` hybrid MoE + GDN + QSA (`1M` window) | Explicit timestamps; 5-stage Talker + causal Code2Wav | **`48 kHz`** audio; 6/12/20 s audio `RTF 0.1538`; closed API |

![Figure 13-4 Qwen3.8-Omni-Flash-Realtime and Qwen-Live-Harness real-time interactive pipeline (PF-123)](../figures/papers/tier1/PF-123.png)

*Figure 13-4 from Qwen Team (`arXiv:2609.25611`, Fig. 3, CC BY 4.0, PF-123) depicts the closed-loop real-time agent pipeline coupling 6.25 Hz AuT, Spatial AuT, the hybrid sparse Thinker, and 48 kHz causal Code2Wav.*

**Step 3: Multi-stage training curriculum (why naive end-to-end training fails).** Unfreezing a randomly initialized audio encoder, visual projector, text LLM, and Talker on step 1 destroys the model. Large initial gradient norms from the acoustic and visual branches scramble the pretrained residual stream, collapsing text instruction following while high-rate visual tokens starve MoE router balance. Every generation therefore unfreezes parameters in disciplined stages:

- `Qwen2.5-Omni` follows three stages: Stage 1 freezes the text LLM to align audio/vision encoders and projectors; Stage 2 unfreezes all weights over roughly **`1.2T`** multimodal tokens (`~800B` image-text, `~300B` audio-text, `~100B` audio-video); Stage 3 extends context to `32k`, followed by instruction SFT and independent Talker optimization.
- `Qwen3-Omni` pretrains AuT on `20M` hours first, runs balanced early omni pretraining over `~2T` tokens with text replay and load-balancing loss (`router_aux_loss_coef: 0.001`), and then forks into three specialized checkpoints: **`Instruct`** (general dual-brain dialogue), **`Thinking`** (Thinker-only slow reasoning via GSPO reinforcement learning), and **`Captioner`** (fine-grained audio description).
- `Qwen3.8-Omni-Flash` follows native `256K` hybrid pretraining with two post-training stages: **Multi-Teacher Distillation** aggregating vision, audio, reasoning, and tool-use teachers, followed by unified multimodal RL and `1M`-context extension. Talker runs a separate five-stage training pipeline, though the closed technical report omits per-stage learning rates and batch sizes.

**Step 4: Streaming latency circuit and strict `234 ms` measurement boundary.** Replacing diffusion DiT with causal `Code2Wav` dramatically compresses first-packet audio latency. In Table 2 of the `Qwen3-Omni` report, audio-only single-concurrency (`C=1`) cold-start first-packet latency totals **`234 ms`** across five serial stages: `72 ms` for AuT encoding, `88 ms` for Thinker's first token, `57 ms` for Talker's first semantic code, `14 ms` for the `5L` Code Predictor to emit 15 residual codebooks, and `3 ms` for `Code2Wav` synthesis.

Mark one strict guardrail beside that headline figure: **`234 ms` applies strictly to audio-only input at concurrency `C=1`**. Raising concurrency to `C=4` or `C=6` pushes first-packet latency up to **`728 ms`** and **`1,172 ms`** due to queuing and memory-bandwidth contention, and adding video frames layers ViT encoding and visual prefill directly on top. For comparison, `Qwen3.8-Omni-Flash` (Tables 9–10) measures `TTFT 591–618 ms`, `TTFC 978–1,026 ms`, and real-time factor **`RTF 0.1538`** on 6 s, 12 s, and 20 s pure-audio inputs—well below the `1.0` real-time ceiling.

**Step 5: Specimen `#01` vs. `#02` field-by-field diff and upsampling audit.** Comparing [`02_qwen2_5_omni_config.json`](../assets/configs/specimens/02_qwen2_5_omni_config.json) with [`01_qwen3_omni_config.json`](../assets/configs/specimens/01_qwen3_omni_config.json) verifies every architectural change straight from serialized JSON:

| Config Dimension | Specimen `#02`: `Qwen2.5-Omni-7B` | Specimen `#01`: `Qwen3-Omni-30B-A3B-Instruct` | Engineering Impact |
| :--- | :--- | :--- | :--- |
| **Audio stem & rate** | `qwen2_5_omni_audio_encoder`, `n_window=100` (`25 Hz`) | `qwen3_omni_moe_audio_encoder`, `n_window=50, n_window_infer=800` (`12.5 Hz`) | Halves token rate, cuts attention area `4×`, enables dynamic windows |
| **Thinker backbone** | Dense `28L, d=3584, 28Q/4KV`, `intermediate=18944` | MoE `48L, d=2048, 32Q/4KV, head_dim=128`, `128` experts top-`8` | `~3.3B` active per step; must use `head_dim=128` (`96 KiB/tok` KV) |
| **Context & RoPE** | `max_pos=32768`, contiguous `[16,24,24]`, `pos/s=25` | `max_pos=65536`, interleaved `[24,20,20]`, `pos/s=13` | Slowest time wavelength grows from `6.40 s` to `108.19 h` |
| **Audio slot & bounds** | `audio_token_index=151646`, bounds `151647 / 151648` | `audio_token_id=151675`, bounds `151669 / 151670` | Both key name and IDs changed; old templates silently deafen model |
| **Thinker-to-Talker bridge** | Final hidden state to `24L` dense Talker (`vocab=8448`) | `accept_hidden_layer=24` to `20L` MoE Talker (`128E/top-6`) + `5L` MTP | Mid-layer tap preserves prosody and semantics while blocking gradients |
| **Waveform backend** | `token2wav`: `22L` DiT (`dim=1024`) + `BigVGAN` (`80-mel`) | `code2wav`: `8L` causal Transformer (`sliding_window=72`) + upsampling conv | Removes multi-step diffusion; vocoder first packet drops to `3 ms` |

We can also cross-check the exact waveform sample rate from `code2wav_config` inside specimen `#01`, which lists `upsample_rates = [8, 5, 4, 3]` and `upsampling_ratios = [2, 2]`:

$$
f_{\mathrm{wav}} = f_{\mathrm{codec}} \cdot \prod_{m} u_m \cdot \prod_{r} v_r = 12.5 \times (8 \times 5 \times 4 \times 3) \times (2 \times 2) = 12.5 \times 1{,}920 = 24{,}000\ \mathrm{Hz} \tag{13-4}
$$

Here, $f_{\mathrm{wav}}$ is the final waveform sample rate, $f_{\mathrm{codec}} = 12.5\ \mathrm{Hz}$ is the `16`-codebook frame clock, $u_m \in \{8,5,4,3\}$ are the four transposed-convolution upsampling factors, and $v_r \in \{2,2\}$ are two front feature-upsampling ratios. Their product `1,920` maps `12.5 Hz` discrete codes cleanly to `24 kHz` speech.

**Step 6: Falsifiable failure boundaries and single `1×A800-80GB` guardrails.** Although `Qwen3-Omni` activates only `~3.3B` parameters per step, loading the full `30B` Thinker, `3B` Talker, and encoders in BF16 consumes roughly **`70 GiB`** of static weights, starving KV cache on a single `1×A800-80GB` GPU. A compact memory budget equation exposes the hard ceiling:

$$
M_{\mathrm{a800}}^{\mathrm{rem}} = 80\ \mathrm{GiB} - M_{\mathrm{weights}}(\mathrm{quant}, \mathrm{talker}) - M_{\mathrm{act}} \tag{13-5}
$$

In Equation (13-5), $M_{\mathrm{a800}}^{\mathrm{rem}}$ denotes the memory left for concurrent KV caches on an `80 GiB` GPU, $M_{\mathrm{weights}}$ is static weight memory under a chosen quantization and Talker state, and $M_{\mathrm{act}}$ is transient encoder and activation workspace (typically `4–6 GiB`). Full BF16 leaves under `6 GiB`, triggering OOM on long video or modest concurrency. For pure understanding jobs, calling `disable_talker()` immediately reclaims about **`10 GiB`**. Quantizing the Thinker backbone with **`W4A16 Marlin`** on Ampere `sm_80` compresses weights to roughly **`19.5 GiB`**, freeing over **`54 GiB`** for dozens of concurrent long-audio streams. Because `sm_80` lacks native FP8 tensor cores, never force native FP8 quantization on A800 hardware.

---

<a name="sec-13-3"></a>

## 13.3 30-Minute Long-Window Understanding and On-Demand Slow Thinking: Audio Flamingo 3 and AF-Next

> **3-Second Skeleton Anchor Card · Audio Flamingo 3 / AF-Next (`arXiv:2507.08128` / `arXiv:2604.10905`)**: `128-Mel → AF-Whisper (32L, d=1280, 50 Hz) → stride=2 pooling (25 Hz) + GELU MLP → Qwen2.5-7B (28L, d=3584, 28Q/4KV) + optional think LoRA (10 min in AF3, 30 min via sequence parallelism in AF-Next)`.

While `Qwen-Omni` optimizes general dual-brain live interaction, NVIDIA ADLR's `Audio Flamingo` lineage tackles a different extreme: half-hour podcasts, interviews, and dense multi-event acoustic scene reasoning. The first two generations (`AF1`, `arXiv:2402.01831`; `AF2`, `arXiv:2503.03983`) injected audio into frozen language models via gated cross-attention (Gated XATTN-Dense). Cross-attention protects the text backbone, yet it prevents fine-grained acoustic frames and text tokens from attending freely across every layer and struggles with mixed long-form speech and ambient scenes.

`Audio Flamingo 3` (`AF3`) and `Audio Flamingo Next` (`AF-Next`) execute one clean architectural surgery: **retire gated cross-attention, train a unified all-audio `AF-Whisper` encoder wired straight into the LLM prefix, and tame 10–30 minute reasoning through a five-stage curriculum plus sequence parallelism and an optional thinking adapter**.

![Figure 13-5 Audio Flamingo 3 unified AF-Whisper encoder, sliding-window long-audio fusion, and multi-stage training architecture (PF-12)](../figures/papers/tier1/PF-12.png)

*Figure 13-5 from Goel et al. (`arXiv:2507.08128`, Fig. 2, CC BY 4.0, PF-12) shows AF3 replacing cross-attention with a unified audio encoder, 2× strided pooling, and an MLP projector feeding Qwen2.5-7B, plus an optional thinking adapter toggling fast answers and slow reasoning.*

<a name="sec-13-3-1"></a>

### 13.3.1 Unified Encoding, Sliding-Window Memory, and the Five-Stage Curriculum

At the frontend, `AF3` adopts the Whisper-large-v3 geometry (`32L`, `d=1280`, `20` heads, `128-mel`) but retrains it jointly on speech, environmental sounds, and music to build **`AF-Whisper`** (`50 Hz`). A `stride=2` temporal pooling layer halves the rate to **`25 Hz`** (`750` tokens per `30 s` window), followed by a two-layer `GELU` MLP projecting into `Qwen2.5-7B`'s `3584`-dimensional residual stream. Note this distinction carefully: `AF3` uses `stride=2` pooling plus MLP rather than 4-frame channel stacking.

Clips exceeding `30 s` are sliced into contiguous `30 s` windows, encoded in parallel by `AF-Whisper`, and spliced deterministically back into the backbone sequence, reaching `10 min` natively in `AF3`. As illustrated in Figure 13-6, `AF-Next` adds **Sequence Parallelism** across GPUs during training and inference to split long-sequence activation memory, pushing single-pass understanding to **`30 min`** while weaving explicit timestamps into reasoning chains to anchor multi-event answers. At `25 Hz`, total audio tokens for duration $D$ seconds follow:

$$
N_{\mathrm{af}}(D) = \left\lceil \frac{D}{30} \right\rceil \cdot 750 \approx 25\, D \tag{13-6}
$$

Here, $N_{\mathrm{af}}(D)$ is the post-pooling audio token count for a $D$-second clip sliced in `30 s` windows. Ten minutes (`600 s`) yields `20 × 750 = 15,000` audio tokens, fitting comfortably inside specimen `#10`'s `max_position_embeddings = 32,768`. Thirty minutes (`1,800 s`) jumps to `45,000` audio tokens, exceeding single-GPU `80 GiB` training activation limits and directly explaining why `AF-Next` introduces sequence parallelism. On public reasoning benchmarks, `AF-Next` reaches **`75.76%` on `MMAU`**, **`63.0%` on `MMAR`**, and **`58.7%` on `MMAU-Pro`**.

![Figure 13-6 Audio Flamingo Next 30-minute long-audio sequence parallelism and timestamp-grounded slow reasoning architecture (PF-41)](../figures/papers/tier1/PF-41.png)

*Figure 13-6 from Ghosh et al. (`arXiv:2604.10905`, Fig. 3, CC BY 4.0, PF-41) illustrates AF-Next scaling multi-window encoding to 30 minutes via sequence parallelism while grounding hybrid fast/slow reasoning with explicit timestamps.*

Why not skip short clips and train directly on 10–30 minute recordings from scratch? Across tens of thousands of tokens per sample, early alignment gradients get diluted across thousands of background frames, preventing the projector from converging. `AF3` therefore separates alignment, skill breadth, length scaling, and reasoning into a five-stage curriculum:

| Training Stage | Primary Objective & Corpus | Trainable Modules & Freeze Policy | Engineering Bottleneck Solved |
| :---: | :--- | :--- | :--- |
| **Stage 1** | Short-audio alignment (speech, soundscapes, music) | MLP projector only (`AF-Whisper` and `Qwen2.5-7B` frozen) | Prevents random-projector gradients from distorting LLM residual norms |
| **Stage 2** | Unified all-audio encoder and projector tuning | Unfreeze `AF-Whisper` + MLP (LLM remains frozen) | Reshapes speech-biased Whisper weights into general acoustic features |
| **Stage 3** | Full-skill auditory instruction tuning (`AudioSkills-XL ~10M`) | Unfreeze adapter and LLM backbone jointly | Builds open-ended QA over speech, music, and complex audio scenes |
| **Stage 4** | Long-window scaling (`LongAudio-XL 10 min`) + `AF-Think` | Long-window SFT + optional `think/` LoRA (`50%` empty think) | Breaks the `30 s` ceiling while stopping overthinking on simple queries |
| **Stage 5** | Multi-turn, multi-audio dialogue (`AF-Chat`) & voice commands | Multi-turn interaction alignment | Supports sequential multi-clip uploads and cross-turn acoustic memory |

<a name="sec-13-3-2"></a>

### 13.3.2 Specimen `#10` Audit and Non-Commercial License Boundary

Inspecting [`10_audio_flamingo_3_config.json`](../assets/configs/specimens/10_audio_flamingo_3_config.json) confirms four decisive engineering facts:

- **Exact layer specs**: `audio_config` specifies `num_mel_bins: 128`, `max_source_positions: 1500`, `hidden_size: 1280`, `num_hidden_layers: 32`, and `num_attention_heads: 20`. `text_config` pins `model_type: "qwen2"`, `28L`, `hidden_size: 3584`, `28Q/4KV`, `rope_theta: 1000000.0`, `vocab_size: 151672`, and `audio_token_id: 151669`.
- **Two mandatory serving overrides**: Root `"dtype": "float32"` and `text_config` `"use_cache": false` both ship in the factory JSON. Always override them to BF16 and `use_cache=True` at load time.
- **Conservative thinking-LoRA scaling**: The standalone `think/` adapter uses `r=64, lora_alpha=16`, giving a scaling factor $\alpha/r = 0.25$. Compared to `Phi-4-Multimodal`'s $\alpha/r = 2.0$ in Chapter 14, this step size is `8×` more conservative—deliberately nudging reasoning pathways on demand without disrupting the pretrained hearing core.
- **Capability and license boundaries**: `AF3` is an understanding and multi-turn QA model with no built-in real-time Talker. Its Hugging Face weights carry the **`NVIDIA OneWay Noncommercial License` `[Non-Commercial]`**, requiring formal licensing review before commercial deployment.

---

<a name="sec-13-4"></a>

## 13.4 Frozen Continuous Inputs and Native Voice Search: Step-Audio 2 and Step-Audio-R1.5

> **3-Second Skeleton Anchor Card · Step-Audio 2 (`arXiv:2507.16632`, `v2-mini` Apache-2.0)**: `128-Mel → frozen 25 Hz continuous encoder (32L, d=1280) → 2× conv adapter (12.5 Hz) → Qwen2.5-7B expanded by +6.6K audio output tokens (vocab=158,720) + native Web/Audio Search tool blocks → Flow Matching synthesis`.

Almost every team entering omni-modal modeling faces one recurring fork: **should audio enter the LLM as discrete codec tokens or as continuous acoustic features?** The abrupt six-month pivot by StepFun's `Step-Audio` team offers the industry's cleanest controlled experiment.

First-generation `Step-Audio` (`arXiv:2502.11946`) committed to **dual discrete inputs**, interleaving a `16.7 Hz` semantic codebook (`1,024` entries) and a `25 Hz` acoustic codebook (`4,096` entries) in a `2:3` ratio inside a `130B` LLM. Production tests soon exposed two structural drawbacks: input-side quantization permanently erased faint ambient cues and subtle prosody, while dual codebooks bloated sequence lengths and crowded the vocabulary. In **`Step-Audio 2`** (`arXiv:2507.16632`), the team reversed course completely on the input side: **drop discrete audio inputs, feed a frozen `25 Hz` continuous encoder downsampled `2×` to `12.5 Hz`, expand the output vocabulary by roughly `+6.6K` discrete speech tokens, and compile external Web Search and Audio Search blocks natively into the dialogue stream**.

<a name="sec-13-4-1"></a>

### 13.4.1 Specimen `#13` Vocabulary Ledger and the `1.356T` Three-Stage Curriculum

Opening [`13_step_audio_2_mini_config.json`](../assets/configs/specimens/13_step_audio_2_mini_config.json) reveals the entire single-backbone "continuous-in, discrete-out" blueprint in twenty lines:

```json
{
  "model_type": "step_audio_2",
  "text_config": {
    "hidden_size": 3584,
    "intermediate_size": 18944,
    "num_attention_heads": 28,
    "num_key_value_heads": 4,
    "num_hidden_layers": 28,
    "max_position_embeddings": 16384,
    "vocab_size": 158720,
    "rope_theta": 1000000.0
  },
  "audio_encoder_config": {
    "n_mels": 128,
    "n_audio_ctx": 1500,
    "n_audio_state": 1280,
    "n_audio_head": 20,
    "n_audio_layer": 32,
    "n_codebook_size": 4096,
    "llm_dim": 3584,
    "kernel_size": 3,
    "adapter_stride": 2
  }
}
```

Checking this specimen against §13.1 exposes every design choice immediately. `text_config` matches standard `Qwen2.5-7B` (`28L, d=3584, 28Q/4KV`, base vocabulary `152,064`), yet `vocab_size` expands to `158,720`. The net discrete audio expansion is exact:

$$
\Delta V_{\mathrm{aud}} = V_{\mathrm{ext}} - V_{\mathrm{base}} = 158{,}720 - 152{,}064 = 6{,}656 \tag{13-7}
$$

Here, $V_{\mathrm{ext}}$ is the expanded joint output vocabulary, $V_{\mathrm{base}} = 152{,}064$ is the original text vocabulary, and $\Delta V_{\mathrm{aud}} = 6{,}656$ matches the paper's `~6.6K` discrete speech tokens and control slots. On the input side, `n_mels=128, n_audio_layer=32, n_audio_state=1280` connects to `kernel_size=3, adapter_stride=2`, compressing `25 Hz` continuous states to `12.5 Hz` at `llm_dim=3584`. Notice `max_position_embeddings: 16384` as well: `v2-mini` ships with a `16K` window (`~20 min` theoretical audio at `12.5 Hz`), markedly shorter than `Qwen3-Omni`'s `64K` horizon.

Why cannot a single backbone with `+6,656` newly appended audio output embeddings train end-to-end in one shot? Randomly initialized audio embeddings generate large early cross-entropy gradients that rapidly distort pretrained text embeddings if everything unfreezes at once. `Step-Audio 2` therefore runs a tightly metered **`1.356T`-token three-stage pretraining** and post-training schedule:

1. **Stage 1 (`100B` tokens · adapter cold start)**: Freeze both the audio encoder and the text LLM, training only the `2×` convolutional adapter on large-scale ASR so continuous acoustics map cleanly into text space.
2. **Stage 2 (`256B` tokens · balanced vocabulary expansion)**: Append the `+6.6K` discrete audio output tokens while keeping the audio encoder frozen, training the LLM and expanded head on a strict `1:1` mix of **`128B` text + `128B` speech** tokens to protect linguistic intelligence.
3. **Stage 3 (scaling to `1.356T` tokens · full multi-task continual pretraining)**: Mix over **`8M` hours** of diverse speech and dialogue data to unify audio understanding, interleaved voice generation, and tool-call emission. Multi-task SFT and PPO/GRPO follow, teaching the model to invoke **Web Search** when asked about live news or **Audio Search** to fetch reference voices and sound clips for its downstream Flow Matching vocoder.

<a name="sec-13-4-2"></a>

### 13.4.2 Reasoning Lineage Delta: Step-Audio-R1.5 and the Verifiable-Reward Trap

Extending the same frozen continuous frontend into deep acoustic reasoning produced `Step-Audio-R1` (`arXiv:2511.15848`) and **`Step-Audio-R1.5`** (`arXiv:2604.25719`, paper CC BY 4.0, weights closed). `Step-Audio-R1.5` pairs a frozen `Qwen2` audio encoder (`25 Hz → 12.5 Hz` via `2×` downsampling) with a `Qwen2.5-32B` backbone and highlights a crucial post-training lesson: **relying solely on reinforcement learning with verifiable multiple-choice rewards (RLVR) turns a conversational model into a rigid test-taking robot**.

To break that collapse, `Step-Audio-R1.5` follows audio-centric mid-training and cold-start SFT with fine-grained **Rubric-based RLHF**, preserving multi-hop acoustic accuracy alongside natural open-ended dialogue. Under its published evaluation protocol, it achieves `77.9%` on `MMAU`, `79.03%` on `MMSU`, and `98.3%` on `Big-Bench Audio S2T`. The structural trade-off stays clear: freezing the input encoder cuts training memory and reduces overfitting, yet caps low-level acoustic adaptation to rare dialects or specialized industrial sounds.

---

<a name="sec-13-5"></a>

## 13.5 32:1 Discrete Patch Folding and 100M-Hour In-Context Learning: MiMo-Audio

> **3-Second Skeleton Anchor Card · MiMo-Audio-7B (`arXiv:2512.23808`, MIT)**: `24 kHz waveform → MiMo-Audio-Tokenizer (1.2B, 25 Hz × 8-RVQ = 200 tok/s) → 6L Patch Encoder (4 frames × 8 codes = 32:1 → 6.25 Hz) → MiMo-7B (36L, d=4096, 32Q/8KV) → 16L Patch Decoder delayed unfolding`.

If `Step-Audio 2` walked away from discrete audio inputs, is the multi-codebook discrete route dead? Xiaomi's **`MiMo-Audio`** (`arXiv:2512.23808`, MIT) mounts a formidable counterargument. Multi-codebook discrete streams suffer primarily from sequence explosion: `25 Hz` audio with `8` residual vector quantization (RVQ) layers flattens to `200` tokens per second, or `12,000` tokens per minute, crushing quadratic Transformer attention.

`MiMo-Audio`'s surgical innovation is a hierarchical **Patch-LLM folding architecture** (Figure 13-7). A `1.2B` tokenizer trained on `10M` hours outputs a `25 Hz × 8-RVQ` stream into a **`6`-layer Patch Encoder** (`local_dim=1024, local_ffn_dim=4096, local_attn_heads=64`), which folds every `4` consecutive frames (`group_size=4`) across all `8` codebooks (`4 × 8 = 32` discrete codes) into **one `6.25 Hz` (`160 ms`) patch vector** for the `36`-layer `MiMo-7B` backbone. On output, a symmetric **`16`-layer Patch Decoder** unfolds each backbone patch back into `25 Hz × 8-RVQ` codes using a staggered `0-1-2-3-4-5-6-7` delay pattern.

![Figure 13-7 MiMo-Audio 32:1 discrete patch folding across Patch Encoder, Main LLM, and Patch Decoder (PF-05)](../figures/papers/tier1/PF-05.png)

*Figure 13-7 from Core Team et al. (`arXiv:2512.23808`, Fig. 3, CC BY 4.0, PF-05) traces 25 Hz 8-RVQ audio folding through the 6-layer Patch Encoder into 6.25 Hz main-LLM patches and unfolding via the 16-layer delayed Patch Decoder.*

<a name="sec-13-5-1"></a>

### 13.5.1 Fixing a Classic Misreading: `1,024×` or `16×` Attention Reduction?

Industry commentary frequently repeats a half-true slogan: "`MiMo-Audio`'s `32:1` folding cuts backbone attention compute by `1,024×`." Without naming the exact baseline, that headline seriously skews compute budgets. Writing quadratic self-attention ratios under both baselines clears up the confusion immediately:

$$
R_{\mathrm{attn}}^{\mathrm{flat}} = (G \cdot Q)^2 = (4 \times 8)^2 = 1{,}024\times, \qquad R_{\mathrm{attn}}^{\mathrm{frame}} = G^2 = 4^2 = 16\times \tag{13-8}
$$

Here, $G = 4$ is frames per patch (`group_size`) and $Q = 8$ is parallel RVQ channels per frame (`audio_channels`). The ratio $R_{\mathrm{attn}}^{\mathrm{flat}}$ compares against a naive 1D stream flattening all `8` codebooks to `200 tok/s`, whereas $R_{\mathrm{attn}}^{\mathrm{frame}}$ compares against frame-level `25 Hz` sequences that sum same-frame codebook embeddings before entering the LLM.

Equation (13-8) settles the debate cleanly: **`1,024×` holds only against a flattened `200 tok/s` 1D sequence**. Relative to standard `25 Hz` continuous or frame-summed backbones like `Qwen2.5-Omni` or `Audio Flamingo 3`, folding `25 Hz` to `6.25 Hz` reduces backbone attention area by **`16×`** (and **`4×`** relative to `12.5 Hz` backbones), while still incurring local compute inside the `6L` Patch Encoder and `16L` Patch Decoder.

<a name="sec-13-5-2"></a>

### 13.5.2 Specimen `#15` and Tokenizer Audit Plus 100M-Hour Audio ICL Emergence

Inspecting [`15_mimo_audio_7b_config.json`](../assets/configs/specimens/15_mimo_audio_7b_config.json) alongside [`15_mimo_audio_7b_tokenizer_config.json`](../assets/configs/specimens/15_mimo_audio_7b_tokenizer_config.json) reveals four gritty implementation details:

- **Asymmetric pyramid codebooks**: `config.json` sets `"speech_vocab_size": "1025-1025-129-129-129-129-129-129"` and `"speech_zeroemb_idx": "1024-1024-128-128-128-128-128-128"`. The 8 channels are not uniform: the first two semantic layers allocate `1,024` active codes plus an empty slot (`1024`), while the remaining six acoustic residual layers shrink to `128` active codes plus an empty slot (`128`), paired with `"empty_loss_weight": 0.01` so padding slots do not dilute acoustic gradients.
- **Backbone and delay fields**: Although `model_type` reads `"qwen2"`, the custom backbone configures `36L`, `hidden_size: 4096`, `intermediate_size: 11008`, `32Q/8KV`, `head_dim: 128`, `rope_theta: 640000`, and `vocab_size: 151680`. It explicitly enables `add_input_local_transformer: true`, `input_full_attention: true` (bidirectional attention within each patch), and `delay_pattern: "0-1-2-3-4-5-6-7"`.
- **Control tokens and context-limit mismatch**: `tokenizer_config.json` registers eight consecutive audio control tokens across IDs `151665–151672`: `<|sosp|>`, `<|eosp|>`, `<|empty|>`, `<|Human|>`, `<|SpeechLM|>`, `<|sostm|>`, `<|eostm|>`, and `<|eot|>`. Crucially, **`tokenizer_config.json` declares `"model_max_length": 131072`, whereas `config.json` sets `"max_position_embeddings"` to `8192`**. Trusting the tokenizer's `131K` label without configuring RoPE extrapolation degrades attention sharply past `8,192` steps.
- **100M-hour Audio ICL emergence**: High `6.25 Hz` throughput enabled pretraining past **`100M` hours** of audio in two stages—**PT-S1 comprehension-first** (computing cross-entropy only on text slots so early discrete audio prediction cannot derail the backbone) followed by **PT-S2 joint audio-text pretraining**—then SFT with dual-side `<think>` reasoning (`MMAU 74.90%`). This scale reliably unlocks GPT-3-style **Audio In-Context Learning** on the `Base` model: one or two demonstration clips in the prompt enable zero-fine-tuning voice conversion and style transfer. The falsifiable boundary is equally crisp: coarse `160 ms` patches restrict temporal precision on rapid millisecond transients, and the 100M-hour pretraining bar puts from-scratch reproduction out of reach for small teams.

---

<a name="sec-13-6"></a>

## 13.6 Dual-Head Backbone with Frame-Wise Continuous-Plus-Discrete Addition: Kimi-Audio

> **3-Second Skeleton Anchor Card · Kimi-Audio-7B (`arXiv:2504.18425`, MIT)**: `[Continuous Whisper-v3 4× downsampled to 12.5 Hz (input_dim=5120)] + [Discrete GLM-4-Voice 12.5 Hz / 16,384 VQ lookup] added frame-wise → Qwen2.5-7B shared lower layers (L0–L21) → parallel dual Transformer heads (Text 152,064 / Audio 16,896, 6L, delay=6) → Chunk-wise Flow Matching (~300 ms)`.

The previous two sections illustrate opposite trade-offs. `Step-Audio 2` preserves acoustic detail through pure continuous inputs but separates input and output spaces; `MiMo-Audio` unifies discrete scaling via patch folding but absorbs input quantization loss. Moonshot AI's **`Kimi-Audio`** (`arXiv:2504.18425`; per `README.md#License`, Qwen2.5 derivatives follow Apache-2.0 while core original code follows MIT) strikes an inventive middle path: **sum continuous acoustic embeddings and discrete semantic tokens frame by frame at the input, then fork the upper backbone into parallel text and audio Transformer heads**.

![Figure 13-8 Kimi-Audio continuous-plus-discrete dual-path input fusion, shared lower layers, and parallel dual Transformer heads (PF-115)](../figures/papers/tier1/PF-115.png)

*Figure 13-8 from Moonshot AI Kimi-Audio Team (`MoonshotAI/Kimi-Audio`, cited under `README.md#License` MIT notice, PF-115) shows continuous Whisper vectors and discrete semantic token embeddings summed at each 12.5 Hz frame before entering shared layers and parallel Text/Audio heads.*

<a name="sec-13-6-1"></a>

### 13.6.1 Frame-Wise Addition Mechanics and Specimen `#14` Verification

Once both branches align onto the same **`12.5 Hz` (`80 ms/frame`)** grid, the composite input vector fed to the backbone at step $t$ is simply:

$$
\mathbf{x}_t = \mathrm{Proj}_{4\times}\!\big(\mathrm{Concat}(\mathbf{h}_{4t}^{\mathrm{whisp}}, \dots, \mathbf{h}_{4t+3}^{\mathrm{whisp}})\big) + \mathbf{E}_{\mathrm{vq}}\!\big[z_t^{\mathrm{sem}}\big] \in \mathbb{R}^{3584} \tag{13-9}
$$

Here, $\mathbf{h}_{4t..4t+3}^{\mathrm{whisp}} \in \mathbb{R}^{1280}$ are four adjacent `50 Hz` `Whisper-large-v3` hidden vectors concatenated to dimension `4 × 1280 = 5120` and projected by $\mathrm{Proj}_{4\times}$ to `3584`. The index $z_t^{\mathrm{sem}}$ is a reused `GLM-4-Voice` (`12.5 Hz / 16,384`) supervised semantic code embedded via $\mathbf{E}_{\mathrm{vq}}[\cdot]$. Frame-wise addition keeps sequence length strictly unchanged while pairing Whisper's rich ambient and paralinguistic cues with an input anchor aligned directly to the `12.5 Hz` output codebook.

Checking [`14_kimi_audio_7b_config.json`](../assets/configs/specimens/14_kimi_audio_7b_config.json) confirms every structural number in the paper:

- **Input fusion and exact fork layer**: The JSON sets `"use_whisper_feature": true` and `"kimia_adaptor_input_dim": 5120` (`4 × 1280`) feeding a `28`-layer `Qwen2.5-7B` base (`hidden_size: 3584`, `intermediate_size: 18944`, `28Q/4KV`, `rope_theta: 1e6`). Layers `0–21` stay shared; at **`kimia_mimo_transformer_from_layer_index: 21`**, an independent **`kimia_mimo_layers: 6`** audio decoding branch forks in parallel with **`kimia_mimo_audiodelaytokens: 6`** (`6 × 80 ms = 480 ms` text lead so the audio head previews upcoming words before speaking).
- **Partitioned vocabulary offsets**: Text output uses `kimia_text_output_vocab: 152064` (matching `kimia_token_offset: 152064`), while audio output uses `kimia_audio_output_vocab: 16896` (`16,384` semantic codes plus `num_audio_special_tokens: 512`). The shared embedding table holds `vocab_size: 168448` (`152,064 + 16,384`, with the 512 special audio slots extending the audio head to `16,896`), and audio boundaries sit at `kimia_media_begin: 151661` and `kimia_media_end: 151663`.
- **Three engineering caveats**: First, as warned in §13.1.2, specimen `#14` omits top-level `model_type`, requiring `trust_remote_code=True`. Second, `max_position_embeddings: 8192` caps native single-turn audio near `10 min`, ruling out hour-long recordings without chunking. Third, pretraining spans over **`13M` hours** of unimodal, ASR/TTS, and interleaved audio-text data followed by SFT and chunk-wise Flow Matching (`~300 ms` chunks); maintaining dual Whisper and VQ frontends adds serving memory overhead, and the backbone carries no native vision branch.

To contrast all three input paradigms side by side, the table below tracks a single **`4.0 s` utterance (`B=1`)** through four architectures right up to the LLM entry tensor:

| Representative Model | Raw Feature / Code Shape (`4.0 s`) | Frontend Transform & Folding | Exact LLM Entry Tensor `(B, T, D)` | Effective Rate |
| :--- | :--- | :--- | :---: | :---: |
| **`Qwen3-Omni`** | `128-Mel` `(1, 128, 400)` @ `100 Hz` | `AuT` 3-layer Conv2D (`8×`) + `32L` Transformer | `(1, 50, 2048)` | `12.5 Hz` |
| **`Step-Audio-2-mini`** | `128-Mel` `(1, 128, 400)` @ `100 Hz` | Frozen `25 Hz` continuous encoder + `stride=2` conv adapter | `(1, 50, 3584)` | `12.5 Hz` |
| **`Kimi-Audio-7B`** | Whisper `50 Hz` `(1, 200, 1280)` + VQ `(1, 50)` | Continuous `4×` concat `5120 → 3584` added to VQ embedding | `(1, 50, 3584)` | `12.5 Hz` |
| **`MiMo-Audio-7B`** | `8-RVQ` `(1, 100, 8)` @ `25 Hz` (`800` flat codes) | `6L` Patch Encoder folding `4` frames × `8` codes (`32:1`) | **`(1, 25, 4096)`** | **`6.25 Hz`** |

---

<a name="sec-13-7"></a>

## 13.7 Ultra-Large Sparse MoE Flagships: LongCat-Flash-Omni and the Ming-Omni Family

The models across §13.2–§13.6 activate roughly `3B` to `8B` parameters per step, serving single-GPU and small-cluster deployments well. Pushing to the cloud extreme raises a harder systems question: **how do 100B-to-560B sparse Mixture-of-Experts (MoE) architectures combine broad multimodal world knowledge with low per-token FLOPs?** This section compares two major open-weight sparse flagships: **`LongCat-Flash-Omni`** (`560B` total / `27B` active, MIT) and **`Ming-Omni / Ming-Flash-Omni`** (modality-specific MoE routing).

<a name="sec-13-7-1"></a>

### 13.7.1 Sparse Activation Ratios and the Memory-Compute Asymmetry Law

One concise formula captures the physical trade-off governing every sparse MoE deployment:

$$
\eta_{\mathrm{act}} = \frac{P_{\mathrm{act}}}{P_{\mathrm{total}}}, \qquad M_{\mathrm{static}} \approx P_{\mathrm{total}} \cdot b_{\mathrm{dtype}} \tag{13-10}
$$

Here, $\eta_{\mathrm{act}}$ is the per-token activation fraction, $P_{\mathrm{act}}$ is active parameters multiplied per step, $P_{\mathrm{total}}$ is total static parameters across all experts, and $M_{\mathrm{static}}$ is the static weight memory floor excluding KV caches and activations.

![Figure 13-9 Comparison of total parameters versus active parameters per token across sparse MoE omni-modal models](../figures_en/fig23_ch04_moe_active_params.png)

*Figure 13-9 contrasts total static weights against per-step active parameters across sparse omni-modal models: active parameters govern compute speed, whereas total parameters lock in multi-GPU memory procurement.*

Equation (13-10) and Figure 13-9 expose MoE's double-edged sword: **FLOPs scale with $P_{\mathrm{act}}$, but GPU count scales rigidly with $P_{\mathrm{total}}$**. `Qwen3-Omni` activates roughly `11%` (`3.3B / 30B`), `Ming-Flash-Omni` activates `6.1%` (`6.1B / 100B`), `ZONOS3-Small` activates `6.4%` (`3.9B / 61B`), and `LongCat-Flash-Omni` pushes activation down to **`4.8%`** (`27B / 560B`)—matching a 27B dense model in FLOPs while storing 560B parameters of knowledge.

Teams building self-hosted MoE clusters must also budget for the **Expert Parallelism (EP) communication tax**. When experts span `8` or `16` GPUs, top-$K$ routing requires All-to-All collectives to dispatch hidden states across cards and gather results back. Under concurrent live speech traffic, hot-expert congestion on a single GPU stalls the entire All-to-All barrier—the exact systems motive behind zero-computation experts in `LongCat-Flash-Omni` and modality-specific routers in `Ming-Omni`.

<a name="sec-13-7-2"></a>

### 13.7.2 LongCat-Flash-Omni: 560B/27B Zero-Computation Experts and Six-Stage Curriculum

> **3-Second Skeleton Anchor Card · LongCat-Flash-Omni (`arXiv:2511.00279`, MIT)**: `Efficient audio-visual perception encoders → LongCat-Flash ScMoE (560B total / 27B active, with zero-computation experts) → six-stage progressive multimodal curriculum → real-time audio-visual understanding and voice dialogue`.

Meituan's open-weight **`LongCat-Flash-Omni`** (`arXiv:2511.00279`, **MIT** code and weights) ranks among the largest open omni-modal sparse flagships. As shown in Figure 13-10, it introduces two sharp architectural mechanisms:

![Figure 13-10 LongCat-Flash-Omni 560B total / 27B active Shortcut-Connected MoE (ScMoE) omni-modal architecture (PF-127)](../figures/papers/tier1/PF-127.png)

*Figure 13-10 from Meituan LongCat Team (`meituan-longcat/LongCat-Flash-Omni`, MIT, PF-127) outlines how audio and visual encoders feed the 560B/27B Shortcut-Connected MoE (ScMoE) backbone paired with live speech generation.*

First, it pairs **`Shortcut-Connected MoE (ScMoE)` with Zero-Computation Experts**. Standard MoE forces every token through $K$ heavy FFN experts in every layer. Yet minute-long audio and video streams are packed with silence, steady ambient hum, and redundant frames that do not justify heavy FFN compute. By reserving identity-like zero-computation slots in the expert pool, the router diverts trivial multimodal tokens along shortcut paths and concentrates the `27B` active compute budget on semantic pivots, speaker turns, and hard reasoning steps.

Second, it stabilizes 560B multimodal routing via a **six-stage progressive curriculum**—advancing from a text base through perception alignment, modality expansion, long-context scaling, joint omni pretraining, multi-task SFT, and live interaction preference tuning. On public omni benchmarks, `LongCat-Flash-Omni` reports **`61.38%` on `OmniBench`**, **`60.89%` on `WorldSense`**, and **`78.2%` on `Video-MME` (with native audio)**. Record the evidence boundaries honestly: granular per-layer encoder widths, stage learning rates, and per-SKU latency tables are not fully disclosed in public summaries. Moreover, `560B` weights exceed `1.1 TiB` in BF16—even under 4-bit quantization, deployment demands an `8×A800/H800` cluster with expert parallelism.

<a name="sec-13-7-3"></a>

### 13.7.3 Ming-Omni and Ming-Flash-Omni: Modality-Specific MoE Routers and MingTok

> **3-Second Skeleton Anchor Card · Ming-Omni / Ming-Flash-Omni (`arXiv:2506.09344` / `arXiv:2510.24821`)**: `Whisper-style audio frontend (128-Mel → Conv1d+MLP ~25 Hz) + dynamic vision → Ling-lite (16.8B/2.8B) or Ling-Flash-2.0 (100B/6.1B) with modality-specific MoE routers → frozen Thinker driving parallel audio and image generation heads`.

When text, audio, and video share a single linear MoE router, **high-volume modalities drown out low-volume ones**. In an audio-visual stream where visual tokens exceed `90%` of sequence length, a shared gate quickly skews toward visual statistics and destabilizes text and speech expert assignment. Ant Group's inclusionAI team attacks this bottleneck directly in **`Ming-Omni`** (`arXiv:2506.09344`) and **`Ming-Flash-Omni`** (`arXiv:2510.24821`).

![Figure 13-11 Ming-Omni modality-specific MoE routers and frozen-backbone parallel generation heads (PF-38)](../figures/papers/tier1/PF-38.png)

*Figure 13-11 from AI et al. (`arXiv:2506.09344`, Fig. 2, CC BY 4.0, PF-38) shows separate gating routers for text, audio, and vision eliminating cross-modal expert crowding, followed by Stage 2 parallel training of generation heads on a frozen Thinker.*

As Figure 13-11 details, the Ming family builds around three clean pillars:

1. **Two-tier capacity ladder**: First-generation **`Ming-Omni`** runs on `Ling-lite` (**`16.8B` total / `~2.8B` active**), fitting 1–2 GPUs; **`Ming-Flash-Omni`** scales up to `Ling-Flash-2.0` (**`100B` total / `6.1B` active**), boosting complex audio-visual reasoning while keeping per-step FLOPs modest.
2. **Modality-specific routers**: All modalities share the underlying expert pool, yet text, audio, and vision each own a dedicated gating matrix $\mathbf{W}_g^{(m)}$ and per-modality load-balancing loss. Visual floods can no longer crowd out speech routing while shared experts still transfer cross-modal semantics.
3. **Frozen-backbone generation and `MingTok` extension**: Stage 1 runs `8K → 24K` multimodal pretraining, SFT, and `D-GRPO / U-DPO` alignment. Stage 2 **freezes the entire Ling Thinker** and trains a BPE speech generation head and a DiT image head in parallel, guaranteeing zero regression in understanding. Extending this line, **`Ming-UniAudio / MingTok-Audio`** (`arXiv:2511.05516`, MIT code / Apache-2.0 weights) introduces a unified **`50 Hz` continuous speech representation (`MingTok`)** supporting understanding, generation, and editing (reporting Seed-EN reconstruction PESQ `4.04`, SIM `0.96`, and STOI `0.98`; the source table omits a narrowband/wideband PESQ suffix). Engineering boundaries remain clear: the `100B` variant requires multi-GPU memory, and its native `24K` context window trails million-token architectures on hour-long audio.

---

<a name="sec-13-8"></a>

## 13.8 Hybrid Linear Audio MoE and Closed Commercial Coordinates: ZONOS3-Small, GPT-4o, and Gemini Live

Before closing Part 1, we add two vital reference coordinates: **`ZONOS3-Small`**, an open-weight model uniting `Gated DeltaNet` hybrid linear attention with `Latent MoE`, and the commercial closed-API yardsticks **`GPT-4o / gpt-realtime-2.1`** and **`Gemini 1.5 / 2.5 / 3.1·4 Live`**.

<a name="sec-13-8-1"></a>

### 13.8.1 ZONOS3-Small: Open `3:1` Gated DeltaNet + Latent MoE Reference

> **3-Second Skeleton Anchor Card · ZONOS3-Small (`Zyphra/ZONOS3-Small`, Apache-2.0)**: `16L context-compression encoder (2× reference / 8× understanding) + ZAC 1 (15 fps, 10 cb, 44.1 kHz) → 48L (36L Gated DeltaNet + 12L Global Attn) Latent MoE (61B total / 3.9B active, 256 experts top-8) + 40,960 SuperBPE`.

Zyphra's open-weight **`ZONOS3-Small`** (Apache-2.0) gives systems engineers a transparent open checkpoint combining hybrid linear attention with latent sparse routing. Four architectural choices stand out:

![Figure 13-12 Interleaved 3:1 Gated DeltaNet hybrid linear attention and full global attention backbone](../figures_en/svg/svg_ch06_gated_deltanet.svg)

*Figure 13-12 illustrates the 3:1 hybrid block pattern: three constant-state Gated DeltaNet linear layers handle routine long-range stream memory before one full global-attention layer serves as a high-precision retrieval anchor.*

- **Latent-space MoE routing**: Total weights reach `61B` with **`3.9B` active** (`256` experts, top-`8`), yet gating projections run inside a compressed **`640`-dimensional latent space** rather than the full `2560`-dimensional residual stream, trimming routing memory bandwidth on high-rate audio.
- **`3:1` Gated DeltaNet hybrid backbone**: Its `48` layers interleave **`36` Gated DeltaNet layers** (`12` Q/K heads, `24` V heads) with **`12` Global Attention layers** plus Attention Residuals, operationalizing the constant-state scratchpad plus full-attention anchor derived in Chapter 12.
- **Full-band `44.1 kHz` codec and dual-rate input compression**: Output runs on `Zyphra Audio Codec 1 (ZAC 1)` (`15 fps`, `10` codebooks, native `44.1 kHz`). Input passes through a `16L` Transformer encoder switching compression by task: `2×` preserves voiceprint detail for reference cloning (up to `240 s` across clips), while `8×` accelerates ASR and general understanding by `1.29×`.
- **Transparent pretraining recipe**: Built on a `40,960`-token SuperBPE vocabulary, it trained with a hybrid `Muon + AdamW` optimizer and Warmup-Stable-Decay (`20%` final decay) for **`269,000` steps × `12M` tokens/step (`~3.23T` tokens)** spanning `35%` text and `100+` spoken languages. Note the disclosure boundary: single-GPU latency profiles and per-loss weights are omitted from the public model card, and edge targets require smaller sibling checkpoints.

The asymptotic KV-memory savings of this `3:1` hybrid ratio on long streams follow directly:

$$
\gamma_{\mathrm{kv}}^{\mathrm{hybrid}} = \frac{L_{\mathrm{attn}}}{L_{\mathrm{attn}} + L_{\mathrm{gdn}}} = \frac{12}{12 + 36} = \frac{1}{4} = 25\% \tag{13-11}
$$

Here, $\gamma_{\mathrm{kv}}^{\mathrm{hybrid}}$ is the fraction of linearly growing sequence-length KV cache relative to a pure full-attention backbone of identical depth, with $L_{\mathrm{attn}} = 12$ full-attention layers and $L_{\mathrm{gdn}} = 36$ constant-state Gated DeltaNet layers. Across tens of minutes of continuous audio, linearly growing KV memory drops by **`75%`**, while the `12` full-attention layers preserve sharp long-range coreference and speaker identity recall.

<a name="sec-13-8-2"></a>

### 13.8.2 Closed Commercial Coordinates: Verified Facts vs. Undisclosed Boundaries

Production architecture reviews inevitably benchmark self-hosted clusters against commercial real-time APIs. To separate verified facts from rumor, the table below isolates **primary published measurements** from **undisclosed internals**. Live API pricing and deprecation calendars shift monthly and therefore live exclusively in Layer-4 ecosystem ledgers rather than textbook prose.

| Closed Commercial System & Primary Source | Verified Public Capabilities & Protocol Facts | Strict Boundary: Undisclosed Internals | Measured Ceiling & Production Constraints |
| :--- | :--- | :--- | :--- |
| **`GPT-4o` (`arXiv:2410.21276`) & live `gpt-realtime-2.1`** | System Card confirms one end-to-end multimodal network rather than an ASR+LLM+TTS cascade; measured mean speech latency **`320 ms`** (min **`232 ms`**); native paralinguistics, expressive prosody, and live tool calling; active API sits at `gpt-realtime-2.1` | Audio encoder topology, internal frame rate, dual-brain vs. single-stream structure, total/active parameters, training corpus, and hyperparameters remain **undisclosed** | Cannot attach private acoustic hotword trees; external audio transit conflicts with financial/medical data residency; long multi-turn calls compound prefix billing |
| **`Gemini 1.5` (`arXiv:2403.05530`), `Gemini 2.5` (`arXiv:2507.06261`) & `Gemini 3.1 / 4 Live`** | Sparse MoE backbone with `1M–2M` context; public API audio rate is **`32 tok/s`** (Live streaming baseline **`25 tok/s`**); `1.5` ingests **`9.5 h`** audio natively; `Gemini 4 Live` reports `~0.39 s` first-audio latency, with Live dialogue and `translate` as separate models | Acoustic encoder design, multimodal routing mix, internal audio vocoder, and full post-training recipe remain **undisclosed** | On `BLAB` (`arXiv:2505.03054`), second-level event localization over `51 min` average recordings still scores just **`3.02` F1**—long context capacity does not guarantee second-level precision |

A 10-second mental check verifies `Gemini 1.5`'s `9.5 h` audio window:

$$
N_{\mathrm{gem}} = 9.5 \times 3{,}600\ \mathrm{s} \times 32\ \mathrm{tok/s} = 1{,}094{,}400\ \mathrm{tok} \approx 1.09\mathrm{M}\ \mathrm{tok} \tag{13-12}
$$

Here, $N_{\mathrm{gem}}$ is total context tokens consumed by 9.5 hours of audio at the published `32 tok/s` rate. That simple product reinforces a unifying physical law across the entire book: whether via `AuT 6.25 Hz`, `MiMo 32:1` patches, or million-token commercial streams, backbone evolution consistently strives to **spend the lowest frame rate that preserves critical acoustic and paralinguistic detail, trading token economy for longer memory and lower latency**.

Choosing between commercial APIs and self-hosted clusters ultimately hinges on three long-term operational levers beyond raw latency. First is **prefix control and version pinning**: open Thinkers allow private lexicon injection and immutable weight hashes, eliminating silent behavior drift. Second is **data sovereignty**: financial contact centers, clinical consultations, and enterprise meetings often forbid audio leaving local infrastructure, making self-hosted `Qwen3-Omni`, `Step-Audio 2`, `MiMo-Audio`, or `LongCat-Flash-Omni` mandatory. Third is **concurrency economics**: low-traffic prototypes save fixed GPU rent on APIs, whereas hundreds of concurrent 15-minute calls quickly make compounding multi-turn audio prefix billing costlier than owned clusters.

The summary table below consolidates all eight Part 1 frontier families so you can snap them seamlessly onto Part 2's edge and single-stream lineages:

| Part 1 Frontier Family | Core Architectural Delta | Typical Active / Total Params | Audio Input Rate | Typical GPU / Cluster Tier |
| :--- | :--- | :---: | :---: | :--- |
| **`Qwen-Omni` (4 Gens)** | Thinker-Talker decoupling + `AuT` `12.5→6.25 Hz` + `Spatial AuT` + `3:1` GDN | `3.3B / 30B` (`3`) to hybrid MoE | `25 → 12.5 → 6.25 Hz` | Single `A800` (`W4A16` or `disable_talker`) to multi-GPU |
| **`Audio Flamingo 3 / Next`** | Replaces XATTN with `AF-Whisper` + 30 min SP + optional `<think>` LoRA | `~8B` dense | `25 Hz` | Single `24–80 GiB` (multi-GPU SP for 30 min) |
| **`Step-Audio 2 / R1.5`** | Frozen continuous input + `+6.6K` audio output + native Search + Rubric RLHF | `~8B` (mini) / `~33B` (R1.5) | `12.5 Hz` | Single `24–80 GiB` (`R1.5` weights closed) |
| **`MiMo-Audio`** | `32:1` discrete patch folding + 100M-hour zero-shot Audio ICL | `~8.2B` dense | `6.25 Hz` | Single `24–80 GiB` (`8,192` pos cap) |
| **`Kimi-Audio`** | Frame-wise Whisper + VQ addition + shared `L0–L21` & parallel dual heads | `~7B+` dense | `12.5 Hz` | Single `24–80 GiB` (audio-only, no vision) |
| **`LongCat-Flash-Omni`** | `560B/27B` ScMoE with zero-computation experts + 6-stage curriculum | `27B / 560B` | Multi-stream AV | `8×A800/H800` expert-parallel cluster |
| **`Ming-Omni / Flash`** | Modality-specific MoE routers + Stage 2 frozen Thinker + `MingTok` | `2.8B/16.8B` or `6.1B/100B` | `~25 Hz` (`MingTok 50 Hz`) | 2-GPU to multi-GPU cluster (`24K` native window) |
| **`ZONOS3-Small` & Closed** | `61B/3.9B` Latent MoE + `3:1` GDN; `GPT-4o / Gemini Live` yardsticks | `3.9B / 61B` (closed undisclosed) | `15 fps` / `25–32 tok/s` | Multi-GPU open cluster or cloud live API |

We have now dissected the heavyweight frontier: dual-brain sparse MoE, 30-minute long-window curricula, frozen continuous search agents, 32:1 patch folding, dual-path addition, and 100B+ sparse routing. Most engineering teams, however, do not own an `8×A800` cluster. They operate on a single `24 GiB` card, a smartphone with `2–3 GiB` of spare memory, or a strict business mandate forbidding even `0.1%` text regression. [Chapter 14 · Dissecting Omni-Modal Understanding Backbones (Part 2): Edge-Lightweight, Anti-Forgetting Isolation, and Single-Stream Evolution](14_omni-thinker-architectures-part2.md) brings the same specimen-level rigor to edge, isolated-LoRA, and single-stream families, culminating in the full 15-model master ledger and six-scenario decision tree.

---

<a name="sec-13-9"></a>

## 13.9 Chapter Review Questions and Practice Exercises

> These exercises test `config.json` reverse-engineering, KV and frame-rate arithmetic, attention-reduction baselines, multi-stage training stability, and sparse MoE deployment sizing. Complete worked solutions and numeric checks reside in Vol.7 workbook `ex13`.

- <a id="q-e13-01"></a>**`E13-01` (`hidden_size` vs. `head_dim` KV accounting)**: Open [`01_qwen3_omni_config.json`](../assets/configs/specimens/01_qwen3_omni_config.json) and [`02_qwen2_5_omni_config.json`](../assets/configs/specimens/02_qwen2_5_omni_config.json). Compute the exact BF16 per-token Thinker KV footprint (`KiB/tok`) for both generations, then find the ratio of total pure-audio KV memory for a `15 min` clip (`25 Hz` in `Qwen2.5` vs. `12.5 Hz` in `Qwen3`).
- <a id="q-e13-02"></a>**`E13-02` (Three real-config production failure triage cases)**: An inference script loads `Qwen3-Omni`, `Audio Flamingo 3`, and `Kimi-Audio-7B` in turn, producing three failures: (1) `Qwen3-Omni` runs without errors yet answers completely off-topic; (2) `Audio Flamingo 3` answers accurately but decodes `7×` slower than comparable 7B models; (3) `Kimi-Audio-7B` crashes at init with `Unrecognized model`. Cite exact field names from specimens `#01/#02/#10/#14` to diagnose each root cause and give the minimal code fix.
- <a id="q-e13-03"></a>**`E13-03` (`MiMo-Audio` attention-baseline critique and context hazard)**: A design review claims: "`MiMo-Audio`'s `32:1` folding cuts self-attention compute `1,024×` compared to `Qwen2.5-Omni (25 Hz)`, and its `131,072` tokenizer length handles 5-hour single clips natively." Using Equation (13-8) and specimen `#15` plus its `tokenizer_config.json`, refute both errors and supply the verified numbers.
- <a id="q-e13-04"></a>**`E13-04` (Vocabulary expansion and multi-stage anti-pollution reasoning)**: Compare [`13_step_audio_2_mini_config.json`](../assets/configs/specimens/13_step_audio_2_mini_config.json) against [`14_kimi_audio_7b_config.json`](../assets/configs/specimens/14_kimi_audio_7b_config.json). Calculate how many audio slots each adds beyond base `Qwen2.5-7B`, and explain why `Step-Audio 2` enforces a `1:1` mix (`128B` text + `128B` audio) in Stage 2 while keeping the audio encoder frozen.
- <a id="q-e13-05"></a>**`E13-05` (Single `1×A800-80GB` capacity engineering)**: A team plans to serve `Qwen3-Omni-30B-A3B-Instruct` on one `1×A800-80GB (sm_80)` for 12 concurrent QA streams (`8 min` calls outputting structured JSON text only, no speech synthesis). Using §13.1 and §13.2 memory equations, explain why default BF16 full loading OOMs, and specify two mandatory optimizations—including why native FP8 must not be enabled on `sm_80`.
- <a id="q-e13-06"></a>**`E13-06` (Long-audio localization vs. raw window size)**: A pipeline must extract second-level ad-break timestamps and summaries from thousands of `45 min` podcasts daily. Evaluate the context capacity and published localization boundaries of `Audio Flamingo Next`, `Qwen3.5-Omni`, and closed `Gemini 1.5/2.5`, explaining why a million-token window alone does not guarantee accurate second-level localization.

---

## Further Reading and Primary References

1. **Four Generations of Qwen-Omni Dual-Brain Sparse MoE**: Xu, J. et al. (2025), *Qwen2.5-Omni Technical Report* (`arXiv:2503.20215`); Xu, J. et al. (2025), *Qwen3-Omni Technical Report* (`arXiv:2509.17765`); Qwen Team (2026), *Qwen3.5-Omni Technical Report* (`arXiv:2604.15804`); Qwen Team (2026), *Qwen3.8-Omni: Towards Native Omni-Modal Agents* (`arXiv:2609.25611`).
2. **Long-Audio Understanding and On-Demand Slow Thinking**: Kong, Z. et al. (2024), *Audio Flamingo* (`arXiv:2402.01831`); Ghosh, S. et al. (2025), *Audio Flamingo 2* (`arXiv:2503.03983`); Goel, A. et al. (2025), *Audio Flamingo 3: Advancing Audio Intelligence with Fully Open Large Audio Language Models* (`arXiv:2507.08128`); Ghosh, S. et al. (2026), *Audio Flamingo Next* (`arXiv:2604.10905`).
3. **Continuous vs. Discrete Pivots, Patch Folding, and Dual-Path Fusion**: Huang, A. et al. (2025), *Step-Audio* (`arXiv:2502.11946`); Wu, B. et al. (2025), *Step-Audio 2 Technical Report* (`arXiv:2507.16632`); StepFun Audio Team (2025), *Step-Audio-R1 Technical Report* (`arXiv:2511.15848`); StepFun Audio Team (2026), *Step-Audio-R1.5 Technical Report* (`arXiv:2604.25719`); Core Team et al. (2025), *MiMo-Audio: Audio Language Models are Few-Shot Learners* (`arXiv:2512.23808`); Ding, D. et al. (2025), *Kimi-Audio Technical Report* (`arXiv:2504.18425`).
4. **Ultra-Large Sparse MoE and Hybrid Linear References**: Meituan LongCat Team (2025), *LongCat-Flash-Omni Technical Report* (`arXiv:2511.00279`); InclusionAI (2025), *Ming-Omni* (`arXiv:2506.09344`); InclusionAI (2025), *Ming-Flash-Omni* (`arXiv:2510.24821`); InclusionAI (2025), *Ming-UniAudio* (`arXiv:2511.05516`); Zyphra (2026), *ZONOS3-Small Model Card* (`Zyphra/ZONOS3-Small`).
5. **Closed Commercial Coordinates and Long-Audio Localization**: OpenAI (2024), *GPT-4o System Card* (`arXiv:2410.21276`); Gemini Team (2024), *Gemini 1.5* (`arXiv:2403.05530`); Gemini Team (2025), *Gemini 2.5* (`arXiv:2507.06261`); Ahia, O. et al. (2025), *BLAB: Brutally Long Audio Bench* (`arXiv:2505.03054`).
