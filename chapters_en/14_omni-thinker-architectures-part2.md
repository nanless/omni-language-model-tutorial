# Chapter 14 · Dissecting Omni-Modal Understanding Backbones (Part 2): Edge-Lightweight, Anti-Forgetting Isolation, and Single-Stream Evolution

🌐 [简体中文](../chapters/14_omni-thinker-architectures-part2.md) ｜ **English**

> **Estimated Reading Time**: **60–70 minutes** for a complete read covering all four edge/streaming config specimens and the 15-model master ledger. Engineers who completed Chapter 13 and need an immediate single-GPU, mobile, or zero-forgetting choice can scan each section's "3-Second Skeleton Anchor Card," focus on §14.2 (`MiniCPM-o 4.5` TDM), §14.3 (`Phi-4-Multimodal` isolated LoRA), §14.7 (`Voxtral` causal sliding window), and §14.8 (15-model master ledger and six-scenario decision tree) to lock in a design within **28 minutes**.
>
> **Dual-Track Navigation (`Skip-to-Delta`)**:
>
> - *Mobile, laptop, and single `24 GiB` edge deployment engineers*: Focus on §14.2 (`MiniCPM-o 4.5` `10 Hz + 1 Hz` audio-video TDM), §14.4 (`Gemma 3n/4` `6.25 tok/s + MatFormer + PLE` and `LFM2.5 → LFM3-Audio-2B`), and §14.7 (`Voxtral-Mini-4B-Realtime` `750`-frame rolling causal window).
> - *Text-LLM engineers guarding against voice-induced text degradation*: Prioritize §14.3 (`Phi-4-Multimodal` frozen backbone plus modality-exclusive `MoLoRA` at strict `0%` text regression), §14.6 (`LLaMA-Omni`'s classic `VoiceBench` modality-tax warning), and §14.7 (`DeSTA2.5-Audio` self-generated alignment cutting forgetting to `-3.57%`).
>
> **Prerequisites and Hands-On Entry**: Chapter 13 dissected dual-brain sparse MoE and massive cloud flagships led by `Qwen-Omni`, `LongCat-Flash-Omni`, and `Ming-Flash-Omni`. Most real products, however, face three far tighter constraints: **on-device memory capped at `2–12 GiB`, zero tolerance for text intelligence drop, or a preference for clean single-stream audio-text interaction**. Part 2 traces the remaining eight representative families along those three axes against four factory configs in this repository: [`05_minicpm_o_4_5_config.json`](../assets/configs/specimens/05_minicpm_o_4_5_config.json), [`06_phi4_multimodal_config.json`](../assets/configs/specimens/06_phi4_multimodal_config.json), [`07_voxtral_mini_3b_2507_config.json`](../assets/configs/specimens/07_voxtral_mini_3b_2507_config.json), and [`18_voxtral_mini_4b_realtime_2602_config.json`](../assets/configs/specimens/18_voxtral_mini_4b_realtime_2602_config.json). §14.8 then merges all 15 models from Chapters 13 and 14 into a unified 12-field master table and six-scenario engineering decision tree.

Running a `560B` sparse giant across an `8×H800` cluster is undeniably impressive. Yet the engineering innovations that carry omni-modal intelligence into everyday devices are often far more restrained and inventive. How do you fit a full-duplex model that sees, listens, and barges in proactively onto a single consumer GPU? How do you bolt `12.5 Hz` hearing onto a text LLM without modifying a single base parameter? How can a phone with just `2–3 GiB` of spare NPU memory keep local multimodal audio resident? And why do two `7B` speech models differ by over fifty percentage points in text instruction-following retention?

---

<a name="sec-14-1"></a>

## 14.1 Landscape of Edge-Lightweight, Anti-Forgetting Isolation, and Single-Stream Evolution

From first principles of deployment engineering, every architecture in Part 2 negotiates three quantifiable hard constraints: **resident on-device memory**, **multimodal text degradation (the Modality Tax)**, and **end-to-end causal sliding-window latency**. Two compact equations capture both the text tax and the edge memory ceiling:

$$
\Delta_{\mathrm{tax}} = \mathrm{Score}_{\mathrm{text}}(\theta_{\mathrm{omni}}) - \mathrm{Score}_{\mathrm{text}}(\theta_{\mathrm{base}}), \qquad M_{\mathrm{edge}} = M_{\mathrm{core}} + M_{\mathrm{enc}} + \mathrm{VRAM}_{\mathrm{KV}}(f_r, W_{\mathrm{win}}) \tag{14-1}
$$

Here, $\Delta_{\mathrm{tax}}$ measures the score shift of the multimodal checkpoint $\theta_{\mathrm{omni}}$ relative to its original text base $\theta_{\mathrm{base}}$ on the same text benchmark—larger negative values indicate worse forgetting, while physically frozen backbones guarantee $\Delta_{\mathrm{tax}} = 0$. The edge footprint $M_{\mathrm{edge}}$ sums resident core LLM weights $M_{\mathrm{core}}$, audio/vision encoder weights $M_{\mathrm{enc}}$, and rolling KV memory $\mathrm{VRAM}_{\mathrm{KV}}$ governed by frame rate $f_r$ and window length $W_{\mathrm{win}}$.

![Figure 14-1 Four-quadrant architectural landscape of the 15 omni-modal understanding backbones by deployment footprint and representation paradigm](../figures_en/svg/svg_v3_v2_08_thinker_15_landscape.svg)

*Figure 14-1 unifies the flagship Thinker families across Chapters 13 and 14: the horizontal axis spans from `<4 GiB` mobile devices to multi-GPU 100B+ sparse MoE clusters, while the vertical axis separates continuous-projection / isolated-LoRA designs from discrete and single-stream interleaved paradigms across all 15 flagship Thinkers (including `ZONOS3-Small`).*

Organized around Equation (14-1), the next seven sections follow a tight problem-driven arc. In §14.2, `MiniCPM-o 4.5` runs single-GPU full-duplex audio-video via `10 Hz` compression and `1 Hz` time-division multiplexing. In §14.3, `Phi-4-Multimodal` locks in zero text degradation using a frozen backbone and isolated `MoLoRA`. Moving to mobile footprints, §14.4 breaks the `2–3 GiB` smartphone wall with `Gemma 3n/4` and `LFM2.5 → LFM3-Audio-2B`. Turning to interleaved designs, §14.5 and §14.6 trace single-stream and half-duplex lessons across `Baichuan-Omni-1.5`, `MOSS-Speech`, `GLM-4-Voice`, `LLaMA-Omni 1/2`, and `VITA-1.5`. Finally, §14.7 pairs `DeSTA2.5-Audio`, `Ultravox`, and the offline/realtime `Voxtral` duo before §14.8 delivers the 15-model master comparison.

---

<a name="sec-14-2"></a>

## 14.2 Edge Audio-Video Time-Division Full-Duplex Benchmark: MiniCPM-o 4.5

> **3-Second Skeleton Anchor Card · MiniCPM-o 4.5 (`arXiv:2604.27393`, Apache-2.0)**: `Whisper-medium (50 Hz) → audio_pool_step=5 down to 10 Hz + SigLIP2 (64 queries) → 1 Hz (1,000 ms) TDM <unit> slices → Qwen3-8B (36L, d=4096, 32Q/8KV) → CosyVoice2 / s3tokenizer streaming synthesis`.

If `Qwen3-Omni` in Chapter 13 sets the ceiling for dual-brain sparse MoE, OpenBMB and ModelBest's **`MiniCPM-o 4.5`** (`arXiv:2604.27393`, Apache-2.0) is the textbook reference for **single-GPU edge full-duplex audio-video interaction**. Its challenge is concrete: on one `16–24 GiB` GPU or personal workstation, how do you ingest live camera frames and microphone audio, synthesize streaming speech, accept instant user barge-in, and speak up proactively when the visual scene changes?

![Figure 14-2 MiniCPM-o 4.5 edge audio-video full-duplex and 1 Hz time-division multiplexing architecture (PF-116)](../figures/papers/tier1/PF-116.png)

*Figure 14-2 from OpenBMB / ModelBest Team (`OpenBMB/MiniCPM-o`, Apache-2.0, PF-116) shows MiniCPM-o 4.5 packing Whisper-medium audio and SigLIP2 visual streams into 1 Hz time-division slices for the edge LLM while driving a streaming vocoder for simultaneous seeing, listening, and speaking.*

<a name="sec-14-2-1"></a>

### 14.2.1 Cross-Generation Surgery from `v2.6` to `v4.5` and `1 Hz` TDM Slicing

As Part 2's anchor edge model, `MiniCPM-o 4.5` executes four targeted upgrades over `v2.6`:

1. **Cutting audio rate from `25 Hz` to `10 Hz`**: `MiniCPM-o 2.6` pooled `Whisper-medium (50 Hz)` by `2×` to `25 Hz` into `Qwen2.5-7B` plus `ChatTTS-200M`. Version **`4.5`** keeps the compact `24L` `Whisper-medium` (`80-mel, d=1024, 16H`) but widens pooling to **`audio_pool_step = 5`**, compressing speech through an MLP straight to **`10 Hz` (`10` audio tokens/s)**. Simultaneously, the backbone upgrades to `36L` `Qwen3-8B` (`hidden_size=4096`, `32Q/8KV`, `max_position_embeddings=40960`) and the speech generator switches to streaming `CosyVoice2`.
2. **`1 Hz (1,000 ms)` Time-Division Multiplexing (TDM) and per-second budget**: High-rate video frames rapidly exhaust edge KV memory. `v4.5` locks onto `audio_chunk_length = 1.0` second, packaging every second into a uniform `1 Hz` `<unit>` slice: compressed `SigLIP2` visual tokens (`query_num = 64`), `10` audio tokens for that second, and lightweight full-duplex control tokens such as `<|listen|>` or `<|speak|>`. Per-second multimodal token budget is:

$$
N_{\mathrm{tdm}} = f_a \cdot \Delta t_{\mathrm{unit}} + N_v + N_{\mathrm{ctrl}} = 10 \times 1 + 64 + N_{\mathrm{ctrl}} \approx 76\ \mathrm{tok/s} \tag{14-2}
$$

Here, $N_{\mathrm{tdm}}$ is context tokens consumed per `1 Hz` slice, $f_a = 10\ \mathrm{Hz}$ is the compressed audio frame rate, $\Delta t_{\mathrm{unit}} = 1.0\ \mathrm{s}$ is slice duration, $N_v = 64$ is compressed visual tokens per frame (`query_num`), and $N_{\mathrm{ctrl}}$ is boundary and listen/speak control tokens (`~2`). With a native `40,960`-token window at `~76 tok/s`, one continuous turn holds nearly `9` minutes of simultaneous audio-video memory. On public audio-video benchmarks, `v4.5` scores **`55.7` on `WorldSense`** and **`80.2` on `Daily-Omni`**, leading its parameter class.

![Figure 14-3 MiniCPM-o 4.5 1 Hz TDM slice interleaving, state-token routing, and barge-in truncation](../figures_en/svg/svg_arch_ch09_minicpmo45_tdm.svg)

*Figure 14-3 zooms inside each 1-second `<unit>` slice of MiniCPM-o 4.5, showing how 64 visual queries, 10 audio frames, and `<|listen|>/<|speak|>` decision tokens coordinate live full-duplex turn-taking.*

3. **Four-stage progressive training**: Mixing vision, audio, and proactive barge-in rules from step 1 causes chronic false interruptions during listening. The team therefore progresses through four stages: single-modality encoder alignment, joint audio-video omni pretraining, `<unit>` full-duplex listen/speak SFT, and RLAIF / GRPO tuning for proactive initiative and barge-in timing (total pretraining token count is not publicly itemized).

| Cross-Generation Dimension | `MiniCPM-o 2.6` (Prior Baseline) | `MiniCPM-o 4.5` (Current Open Mainline) | Edge Engineering Gain |
| :--- | :--- | :--- | :--- |
| **Audio stem & pooling** | `Whisper-medium` `2×` pool (`25 Hz`) | `Whisper-medium` **`audio_pool_step = 5` (`10 Hz`)** | Cuts audio token density `2.5×`, saving edge KV |
| **Audio-video cadence** | Standard chunked streaming | **`1 Hz (1,000 ms)` TDM `<unit>`** + listen/speak tags | Fixed `~76 tok/s`; native proactive alerts and barge-in |
| **Backbone & window** | `Qwen2.5-7B` | **`Qwen3-8B`** (`36L, d=4096, max_pos=40960`) | Stronger multimodal reasoning and `~9 min` live AV memory |
| **Synthesis & lookahead** | `ChatTTS-200M` | `CosyVoice2` + `s3tokenizer` (`prelook=3`, `120 ms`) | Higher cloning naturalness and expressive streaming prosody |

<a name="sec-14-2-2"></a>

### 14.2.2 Specimen `#05` Audit, Failure Boundaries, and `v5.5` Closed Status

Reading [`05_minicpm_o_4_5_config.json`](../assets/configs/specimens/05_minicpm_o_4_5_config.json) verifies four concrete implementation facts directly from factory metadata:

- **Compression and backbone specs**: Root fields record `"version": "4.5"`, `"audio_chunk_length": 1.0`, `"audio_pool_step": 5` (`50 / 5 = 10 Hz`), `"query_num": 64`, `"hidden_size": 4096`, `"num_hidden_layers": 36`, `"num_attention_heads": 32`, `"num_key_value_heads": 8`, `"head_dim": 128`, `"max_position_embeddings": 40960`, `"vocab_size": 151748`, and `"stream_input": true`.
- **Explicit acoustic lookahead (Audio Red Line 3)**: Inside `tts_config`, we find `"audio_tokenizer_type": "s3tokenizer"`, `"num_audio_tokens": 6562`, `"s3_stream_chunk_size": 25`, `"s3_stream_n_timesteps": 10` (10-step flow matching), and **`"s3_stream_prelook_size": 3`**. On a `25 Hz` semantic token clock, peeking `3` frames ahead adds **`120 ms`** of explicit acoustic lookahead—a textbook reminder of Chapter 1's Audio Red Line 3 that `streaming` does not mean zero-lookahead `strictly causal`.
- **Text-bridge decoupling proof**: `tts_config` explicitly sets **`"use_llm_hidden_state": false`** and **`"use_text": true`**, confirming that synthesis is driven by discrete text tokens rather than tightly coupled hidden states, preserving stability under quantization.
- **Falsifiable boundary and `v5.5` note**: Barge-in sensitivity depends strongly on `listen_prob_scale`; under loud speaker playback, setting it too low causes false interruptions, while setting it too high feels sluggish. Note also that the later **`MiniCPM-o 5.5`** (advertised with a `35B-A3B MoE`, `LES 2.0`, and `OmniAgent-Flow`) is closed-API only with no open weights or code, excluding it from self-hosted open selections.

---

<a name="sec-14-3"></a>

## 14.3 Physical Isolation for Zero Modality Tax: Phi-4-Multimodal

> **3-Second Skeleton Anchor Card · Phi-4-Multimodal (`arXiv:2503.01743`, MIT)**: `80-Mel (100 Hz) → 3-Conv (8×) + 24L strictly causal Conformer (d=1024, left_chunk=18 → 12.5 Hz) + 2L MLP → 100% frozen Phi-4-Mini (3.8B, 32L, d=3072) + modality-exclusive MoLoRA (speech r=320 / vision r=256, 5.6B total)`.

Every architecture examined so far—from `Qwen-Omni` to `MiniCPM-o 4.5`—unfreezes its language backbone during joint multimodal training. Even with heavy text replay, updating backbone weights leaves a nonzero risk of degrading enterprise code, math, or instruction precision. Microsoft's **`Phi-4-Multimodal`** (`arXiv:2503.01743`, MIT) answers a blunt engineering question: **if your SLA forbids even a `0.1`-point drop on pure text ($\Delta_{\mathrm{tax}} \equiv 0$), how do you enforce physical isolation?**

![Figure 14-4 Phi-4-Multimodal frozen text backbone with isolated Mixture-of-LoRAs multimodal routing (PF-35)](../figures/papers/tier1/PF-35.png)

*Figure 14-4 from Microsoft et al. (`arXiv:2503.01743`, Fig. 1, CC BY 4.0, PF-35) shows vision and speech branches passing through independent encoders and projectors, then attaching via non-overlapping modality-specific LoRA adapters onto a permanently frozen Phi-4-Mini text backbone.*

<a name="sec-14-3-1"></a>

### 14.3.1 Isolated `MoLoRA` Formulation and the Two-Stage Anti-Pollution Rule

As Figure 14-4 illustrates, `Phi-4-Multimodal` keeps the `Phi-4-Mini` text backbone (`3.8B`, `32L`, `d=3072`, `24Q/8KV`, `vocab_size=200064`) **100% physically frozen**. For any linear projection $\mathbf{W}_0$, inference switches low-rank deltas dynamically by input modality:

$$
\mathbf{W}_{\mathrm{eff}}^{(m)} = \mathbf{W}_0 + \frac{\alpha_m}{r_m}\, \mathbf{B}_m \mathbf{A}_m, \qquad m \in \{\mathrm{text},\ \mathrm{audio},\ \mathrm{vision}\} \tag{14-3}
$$

Here, $\mathbf{W}_0$ is the untouched `Phi-4-Mini` weight matrix. Pure-text requests ($m = \mathrm{text}$) load zero LoRA delta, locking in **`0.0%` text regression** on math, coding, and reasoning. Audio inputs activate speech-only $\text{LoRA}_A$ (`r = 320, lora_alpha = 640`, `~460M` params), and visual or audio-visual inputs route through vision-only $\text{LoRA}_V$ (`r = 256, lora_alpha = 512`), totaling `5.6B` parameters.

One training sequence detail trips up almost every independent reproduction: **why not train the audio encoder, projector, and $\text{LoRA}_A$ together in Stage 1?** On step 1, a randomly initialized `2L MLP` emits high-variance noise. Unfreezing a high-rank `r=320` $\text{LoRA}_A$ immediately twists backbone adapters into acoustic denoising patches, ruining semantic compositionality. `Phi-4-Multimodal` therefore enforces **strict two-stage isolated unfreezing**:

1. **Stage 1 (`~2M` hours of 8-language ASR alignment)**: **Keep both the text LLM and $\text{LoRA}_A$ frozen**; train only the `24L` strictly causal Conformer encoder and `2L MLP` projector until acoustic features land smoothly inside the frozen text embedding space.
2. **Stage 2 (`~100M` curated audio instruction and multi-task SFT pairs)**: **Freeze the converged audio encoder alongside the text base**, unfreezing only the projector and $\text{LoRA}_A$ (`r=320, lora_alpha=640`) to sharpen QA, translation, summarization, and instruction following without disturbing acoustic feature extraction.

<a name="sec-14-3-2"></a>

### 14.3.2 Specimen `#06` Decoding: Strictly Causal Conformer and the `8×` Scaling Contrast

Inspecting [`06_phi4_multimodal_config.json`](../assets/configs/specimens/06_phi4_multimodal_config.json) exposes this strictly causal frontend and isolated dual-LoRA design verbatim:

```json
{
  "architectures": ["Phi4MMForCausalLM"],
  "hidden_size": 3072,
  "num_hidden_layers": 32,
  "num_attention_heads": 24,
  "num_key_value_heads": 8,
  "max_position_embeddings": 131072,
  "partial_rotary_factor": 0.75,
  "tie_word_embeddings": true,
  "vocab_size": 200064,
  "audio_processor": {
    "config": {
      "attention_dim": 1024,
      "attention_heads": 16,
      "causal": true,
      "left_chunk": 18,
      "chunk_size": -1,
      "linear_units": 1536,
      "num_blocks": 24,
      "time_reduction": 8
    }
  },
  "speech_lora": {"r": 320, "lora_alpha": 640, "dp": 0.01},
  "vision_lora": {"r": 256, "lora_alpha": 512, "dp": 0.0}
}
```

Four high-signal engineering lessons jump straight off this excerpt:

- **Verified strictly causal encoder**: `audio_processor.config` declares `"causal": true`, `"left_chunk": 18`, `"chunk_size": -1`, `"time_reduction": 8`, `"num_blocks": 24`, `"attention_dim": 1024`, `"attention_heads": 16`, `"linear_units": 1536`, `"input_size": 80` (`80-mel`), and T5 relative bias (`"type": "t5", "t5_bias_max_distance": 500`). It peeks at zero future frames while outputting a clean `12.5 Hz` (`8×` subsampled) streaming representation.
- **Cross-chapter LoRA scaling contrast**: Specimen `#06` sets `speech_lora` to `r: 320, lora_alpha: 640` ($\alpha/r = 2.0$) and `vision_lora` to `r: 256, lora_alpha: 512` ($\alpha/r = 2.0$), injected into `qkv_proj / o_proj / gate_up_proj / down_proj` across every layer. Set this `2.0` scaling beside `Audio Flamingo 3`'s `think/` LoRA ($\alpha/r = 16/64 = 0.25$) in Chapter 13, and the architectural intent becomes unmistakable: `Phi-4` needs high rank and an aggressive `2.0` step to carve a brand-new sensory highway through a frozen backbone, whereas `AF3` uses a conservative `0.25` nudge to toggle slow reasoning without shaking existing hearing weights.
- **Long context and parameter efficiency**: Combining `"partial_rotary_factor": 0.75` with `"rope_scaling": {"type": "longrope"}` stretches a `4,096` base window to **`131,072`**, while `"tie_word_embeddings": true` shares the massive `200,064`-entry embedding matrix to save edge parameters.
- **Falsifiable boundary**: `Phi-4-Multimodal` is a pure understanding model with **no built-in speech synthesis Talker**—voice dialogue requires an external streaming TTS engine. Confining cross-modal adaptation to a fixed rank-`320` subspace also caps its ceiling on ultra-complex long-video multi-hop reasoning relative to fully co-trained sparse MoE flagships.

---

<a name="sec-14-4"></a>

## 14.4 Smartphone-Resident and Liquid Hybrid Backbones: Gemma 3n / 4 Audio and LFM2.5 to LFM3-Audio-2B

Drop the deployment budget down to **`2–3 GiB` of spare smartphone NPU/GPU memory** or a fanless laptop without a discrete GPU, and even `5.6B` `Phi-4-Multimodal` or `8B` `MiniCPM-o 4.5` becomes too heavy. Google DeepMind's **`Gemma 3n / Gemma 4 Audio`** and Liquid AI's **`LFM2.5 → LFM3-Audio-2B`** conquer this extreme tier via two distinct routes: memory offloading with nested elastic subnetworks versus liquid convolutional hybrid backbones.

<a name="sec-14-4-1"></a>

### 14.4.1 Gemma 3n and Gemma 4 Audio: `6.25 tok/s` USM, MatFormer, and PLE

> **3-Second Skeleton Anchor Card · Gemma 3n / Gemma 4 Audio (`google-deepmind/gemma`, `arXiv:2607.02770`)**: `Compact USM audio encoder (Gemma 3n: 6.25 tok/s / 160 ms; Gemma 4: 25 tok/s / 40 ms) → MatFormer nested elastic backbone + PLE per-layer embeddings offloaded to CPU RAM → 2–3 GiB smartphone-resident inference`.

How does a `5B–8B` total-parameter multimodal checkpoint run smoothly inside **`2–3 GiB`** of smartphone accelerator memory? `Gemma 3n`—and its Apache-2.0 successor `Gemma 4`—combine three interlocking on-device innovations:

1. **Ultra-low-rate USM encoder (`6.25 tok/s`)**: Streamlined from Google's Universal Speech Model, `Gemma 3n` emits just **`1` audio token every `160 ms` (`6.25 tok/s`)**, slashing prefill compute and KV memory by `4×` compared to `25 Hz` encoders to curb mobile heat and battery drain. **`Gemma 4`** (`arXiv:2607.02770`) adds a finer `40 ms` (`25 tok/s`) tier to capture fast speech and fine phonetic detail.
2. **`MatFormer` (nested Matryoshka subnetworks)**: Training nests smaller, medium, and full FFN widths—such as `E2B` inside `E4B`—within one shared checkpoint. When a handset hits its `42°C` thermal throttle or low battery, runtime Mix-and-Match drops immediately into a leaner subnetwork without downloading a second model, keeping live audio uninterrupted.
3. **`PLE` (Per-Layer Embeddings offloaded to CPU RAM)**: Huge multilingual vocabularies (`>256K` entries) often swallow over half of a small model's total bytes. `Gemma 3n` factors per-layer token lookup tables into sparse `PLE` parameters **parked in abundant host CPU RAM**, streaming only the tiny indexed vectors for active tokens onto the GPU or NPU. Resident accelerator memory shrinks to:

$$
M_{\mathrm{dev}} = M_{\mathrm{core}}^{\mathrm{quant}} + M_{\mathrm{usm}} + \mathrm{VRAM}_{\mathrm{KV}}(f_r) \ll M_{\mathrm{core}}^{\mathrm{quant}} + M_{\mathrm{ple}} \tag{14-4}
$$

Here, $M_{\mathrm{dev}}$ is fast GPU/NPU memory actually occupied on device, $M_{\mathrm{core}}^{\mathrm{quant}}$ is quantized non-embedding core weights (`~2B / 4B` active in `E2B / E4B`), $M_{\mathrm{usm}}$ is the compact USM audio encoder, and $M_{\mathrm{ple}}$ is the massive per-layer embedding store offloaded to host RAM.

Respect two selection boundaries during deployment. First, **variant filtering is critical**: inside the **`Gemma 4` repository, only `E2B`, `E4B`, and `12B Unified` include native audio encoders**—never deploy text-only or vision-only variants for speech tasks. Second, **licensing shifts across generations**: `Gemma 3n` uses the `Gemma Terms of Use` behind manual Hugging Face gating (hence excluded from our anonymous specimen pack), whereas `Gemma 4` moves to permissive **Apache-2.0**.

<a name="sec-14-4-2"></a>

### 14.4.2 LFM2.5-Audio to LFM3-Audio-2B: Strictly Causal Liquid Convolutions and Single-Core Speed

> **3-Second Skeleton Anchor Card · LFM2.5-Audio (1.5B) → LFM3-Audio-2B (`arXiv:2511.23404` backbone lineage, `LFM Open License v1.0`)**: `128-Mel → strictly causal LFM sliding-window encoder (sliding_window=32 + short conv) → hybrid conv-attention LFM backbone (6 text : 12 audio interleaving) → LiquidCodec (80 ms / 12.5 Hz / 12 codebooks, maskgit_steps=3) → 24 kHz speech`.

Pure Transformers hit a steep memory-bandwidth wall when running long voice conversations on edge CPUs. Built atop Liquid AI's hybrid foundation architecture (`LFM2`, `arXiv:2511.23404`), two ultra-light audio generations showcase the speed of **short gated convolutions mixed with local sliding-window attention**:

- **First-generation `LFM2.5-Audio-1.5B`**: Pairs a `1.2B` hybrid conv-attention backbone (`block_dim=2048, ff=12288, SwiGLU`) with a `17L` non-causal FastConformer (`115M`, `8×` subsampling from `canary-180m-flash`) and an `8`-codebook RQ-Transformer, interleaving `6` text and `12` audio tokens with `semantic_codebook_factor=100` and `codebook_weight="log"` to anchor semantic alignment.
- **Second-generation `LFM3-Audio-2B` upgrade**: Replaces the non-causal FastConformer with a **strictly causal LFM audio encoder** (right-padded causal STFT `n_fft=400, hop=160`, `sliding_window=32`, and gated short convolutions with `dim_in=128, dim_conv=256, dim_out=768`) while introducing **`LiquidCodec`** (`80 ms / 12.5 Hz`, `12` codebooks, `audio_vocab_size=2017`, `maskgit_steps=3` parallel decoding).

On edge hardware, this combination delivers striking speed: **streaming prefill TTFT drops to `50 ms`, and `LiquidCodec` runs at `87×` real time on a single Apple M4 Max CPU core**, backed by native `GGUF / ONNX / MLX` exports. Mark two firm boundaries: both checkpoints carry the **`LFM Open License v1.0`** (free commercial use below an annual revenue cap; larger organizations require a commercial license), and `1.5B–2B` backbones cannot match `7B–30B` cloud models on deep world knowledge or multi-hop reasoning, fitting fast offline voice assistants and private translation instead.

The table below compares both edge-resident families across hardware targets and licensing constraints:

| Edge Dimension | `Gemma 3n / Gemma 4 Audio` | `LFM2.5-Audio (1.5B) → LFM3-Audio-2B` |
| :--- | :--- | :--- |
| **Core memory/compute relief** | `USM 6.25 tok/s` (`25 tok/s` in G4) + `MatFormer` subnetworks + **`PLE` offloaded to CPU RAM** | **Strictly causal LFM short-conv encoder** + hybrid conv-attention backbone + `3`-step `LiquidCodec` |
| **Memory & runtime ecosystem** | Smartphone GPU/NPU **`2–3 GiB`** (embeddings in host RAM); `LiteRT-LM` ready | Laptop CPU / mobile **`< 3 GiB`**; native `GGUF / ONNX / MLX`; M4 Max single-core `87×` real time |
| **Speech output & role** | Understanding only (no built-in Talker); private dictation, translation, AV QA | Built-in `24 kHz` streaming speech (`TTFT ~50 ms`); low-latency offline voice assistants |
| **License & deployment traps** | `3n` is gated Gemma ToU; `4` is **Apache-2.0**, but **only `E2B/E4B/12B Unified` carry audio** | `LFM Open License v1.0` (revenue-capped free commercial); `2B` scale limits deep reasoning |

One practical **heterogeneous quantization and thermal-throttling rule** governs real edge deployments. When compressing `Gemma 4 Audio` or `LFM3-Audio-2B` to `4-bit`, apply `Q4_K_M / W4A16` to language-backbone linear layers, yet keep the acoustic encoder and `LiquidCodec` vocoder layers at `F16` or `Q8_0` so quantization noise does not erode `4–8 kHz` fricatives or tonal $f_0$ contours. During continuous `15+ min` sessions, tie runtime schedulers to thermal sensors: crossing `42°C` should drop `MatFormer` width or lower camera FPS first so speech synthesis stays below `RTF < 0.85` without audio stutter.

---

<a name="sec-14-5"></a>

## 14.5 Three Pillars of Native Single-Stream Evolution: Baichuan-Omni-1.5, MOSS-Speech, and GLM-4-Voice

Returning from smartphones to mainstream single `24 GiB` GPUs (`7B–9B` scale), a durable counter-movement rejects heavy dual-brain Talkers altogether, aiming to **handle audio understanding, text thought, and speech synthesis inside one unified single-stream backbone**. This section examines three milestone single-stream designs: five-stage quad-modal `Baichuan-Omni-1.5`, text-guidance-free `MOSS-Speech`, and `GLM-4-Voice`, creator of the ecosystem's most widely reused single-codebook semantic tokenizer.

![Figure 14-5 Side-by-side architectural contrast of GLM-4-Voice single-codebook interleaving, Step-Audio 2 hybrid, and Kimi-Audio dual-head single stream](../figures_en/svg/svg_arch_ch06_glm4voice_stepaudio2_kimiaudio.svg)

*Figure 14-5 compares input representations (supervised single-codebook VQ vs. frozen continuous vs. continuous-plus-discrete addition) and output interleaving cadences across single-stream and quasi-single-stream architectures.*

<a name="sec-14-5-1"></a>

### 14.5.1 Baichuan-Omni-1.5: Five-Stage Quad-Modal Unlocking and Config-Over-Name Verification

> **3-Second Skeleton Anchor Card · Baichuan-Omni-1.5 (`baichuan-inc/Baichuan-Omni-1.5`, Apache-2.0)**: `Baichuan-Audio-Tokenizer (8-RVQ @ 12.5 Hz) + vision encoder → quad-modal 64k single-stream interleaving → verified Qwen2.5-7B backbone (28L, d=3584, vocab=152,064) → text head + independent Audio Head → Flow Matching`.

> **Extended Web Reference (Tier-2 web-only figure, excluded from print PDF)**: [Baichuan-Omni-1.5 original architecture diagram](../figures/papers/tier2/PF-36.png) (from `baichuan-inc/Baichuan-Omni-1.5`, Apache-2.0).

`Baichuan-Omni-1.5` teaches two high-value engineering lessons. **The first lesson comes straight from config inspection**: despite its `Baichuan-Omni-1.5` brand name, inspecting `config.json` in `baichuan-inc/Baichuan-Omni-1d5` (`1d5` encodes `1.5` in the repo slug) confirms that the underlying language backbone is **`Qwen2.5-7B` geometry** (`hidden_size=3584`, `num_hidden_layers=28`, `intermediate_size=18944`, `vocab_size=152064`). This underscores Chapter 13's golden rule: always inspect the factory JSON rather than inferring internals from a model's brand name.

**The second lesson is its disciplined five-stage quad-modal unlocking schedule**. Packing image, video, audio, and text into one `7B` backbone at `64K` context requires strict ordering. In **Stage 1**, vision aligns with text; in **Stage 2**, `Baichuan-Audio-Tokenizer` (`8-RVQ @ 12.5 Hz` built on Whisper-large plus residual convolutions) and audio embeddings join for speech understanding. Next, **Stage 3** runs quad-modal continual pretraining while expanding context to `64K`. Then **Stage 4.1** performs omni-understanding SFT, and **Stage 4.2** activates the standalone `Audio Head` plus a streaming Flow Matching decoder for bilingual voice dialogue. Its boundary lies at the discrete `8-RVQ` input bottleneck, which caps subtle non-speech textures and faint high-frequency harmonics.

<a name="sec-14-5-2"></a>

### 14.5.2 MOSS-Speech: Native Single-Stream Speech Without Explicit Text Guidance

> **3-Second Skeleton Anchor Card · MOSS-Speech (`arXiv:2510.00499`, Apache-2.0)**: `Native discrete speech and text tokens interleaved in one stream → Modality-Splitting Layers decouple interference → direct speech-to-speech understanding and generation without internal text drafts`.

> **Extended Web Reference (Tier-2 web-only figure, excluded from print PDF)**: [MOSS-Speech original architecture diagram](../figures/papers/tier2/PF-131.png) (from Fudan OpenMOSS Team, `OpenMOSS/MOSS-Speech`, Apache-2.0).

Both `Qwen-Omni`'s Thinker-Talker and `GLM-4-Voice`'s interleaved text-speech stream lean on a "text crutch": the model writes internal text tokens before speaking. That scaffold protects logical reasoning, yet imposes a synchronization lag between text and speech clocks while struggling to produce non-transcribable humming, spontaneous laughter bursts, or pure prosodic variations.

Fudan University's OpenMOSS **`MOSS-Speech`** (`arXiv:2510.00499`, Apache-2.0) challenges that constraint directly with a **text-guidance-free native speech-to-speech single-stream architecture**. Its core surgical piece introduces **Modality-Splitting Layers** inside a single autoregressive LLM paired with progressive frozen-to-unfrozen transition from a text base. Shallow and deep layers allocate split routing or FFN parameters for speech versus text tokens while middle layers share semantic reasoning weights, letting the checkpoint operate natively in pure speech-to-speech or switch seamlessly to mixed audio-text modes.

From a training standpoint, adapting a text backbone into pure single-stream speech fails if `3–5×` longer discrete speech streams overwrite shallow lexical and deep syntactic weights. Splitting edge layers while sharing middle reasoning layers achieves soft parameter isolation inside one unified stream. Its boundary remains predictable: dropping the explicit text scaffold still lowers stability on dense multi-step math or strict coding compared to explicit-text Thinkers.

<a name="sec-14-5-3"></a>

### 14.5.3 GLM-4-Voice: Supervised Single-Codebook Foundation and `13:26` Interleaving

> **3-Second Skeleton Anchor Card · GLM-4-Voice (`arXiv:2412.02612`, Apache-2.0)**: `Whisper encoder + single-layer supervised VQ bottleneck (12.5 Hz / 16,384 codebook) → GLM-4-9B single-stream interleaving (13 text : 26 speech tokens) → streaming Flow Matching + HiFi-GAN vocoder`.

> **Extended Web Reference (Tier-2 web-only figure, excluded from print PDF)**: [GLM-4-Voice original architecture diagram](../figures/papers/tier2/PF-68.png) (from Zeng et al., `arXiv:2412.02612`, Fig. 2, CC BY 4.0).

Although Zhipu AI's **`GLM-4-Voice`** (`arXiv:2412.02612`, Apache-2.0) predates the dual-brain MoE wave, it gave the open ecosystem its most reused single component: the **`12.5 Hz / 16,384` supervised single-codebook semantic tokenizer**—later adopted verbatim inside `Kimi-Audio` (Chapter 13).

How does a **single** codebook carry both clear semantics and basic emotional prosody? By inserting a vector-quantization (VQ) bottleneck atop a Whisper encoder and training end-to-end under large-scale ASR supervision. Whisper's noise-robust frontend preserves prosodic and paralinguistic cues, ASR loss forces the `16,384` codes to track phonetic and lexical boundaries cleanly, and the low `12.5 Hz` clock drops straight into `GLM-4-9B`'s vocabulary without multi-codebook delay scheduling.

During synthesis, `GLM-4-Voice` runs a crisp **`13:26` text-to-speech block interleaving protocol**: the backbone emits `13` text tokens establishing content and tone, then flips to the speech sub-vocabulary to emit `26` audio tokens (`~2.08 s`, streamed incrementally before all `26` finish), repeating cyclically. First-audio block latency follows:

$$
T_{\mathrm{blk}} = \frac{N_{\mathrm{txt}}}{r_{\mathrm{txt}}} + \frac{N_{\mathrm{aud}}^{\mathrm{first}}}{r_{\mathrm{aud}}} + T_{\mathrm{fm}} \tag{14-5}
$$

Here, $T_{\mathrm{blk}}$ is wait time until the first playable audio chunk, $N_{\mathrm{txt}} = 13$ is the leading text scaffold, $r_{\mathrm{txt}}$ and $r_{\mathrm{aud}}$ are backbone text and audio decode rates (`tok/s`), $N_{\mathrm{aud}}^{\mathrm{first}}$ is minimum speech codes needed to start Flow Matching playback (for example, `10` tokens for an initial `0.8 s` streaming chunk), and $T_{\mathrm{fm}}$ is local vocoder synthesis latency. At a `80 tok/s` single-GPU decode rate, `13` text tokens take `162.5 ms` and `10` speech tokens take `125 ms`, reaching first audio smoothly within half a second. Its clear limits are acoustic ceiling—one codebook trails `16`-codebook models on rich music and extreme timbre fidelity—and an audio-only backbone without vision.

---

<a name="sec-14-6"></a>

## 14.6 Half-Duplex Streaming Read-Write and Wake-Word-Free Prototypes: LLaMA-Omni 1/2 and VITA / VITA-1.5

Not every team commands millions of audio hours or thousand-GPU pretraining budgets. This section dissects two influential low-budget prototypes—**`LLaMA-Omni 1 & 2`** and **`VITA / VITA-1.5`**—while correcting two widespread misconceptions: classifying `LLaMA-Omni 2` accurately as **half-duplex streaming read-write**, and presenting quantitative proof of severe modality tax when teams fine-tune without isolation.

<a name="sec-14-6-1"></a>

### 14.6.1 LLaMA-Omni 1 and 2: Half-Duplex `R:W = 3:10` and `VoiceBench` Modality-Tax Proof

> **3-Second Skeleton Anchor Card · LLaMA-Omni 1 / 2 (`arXiv:2409.06666` / `arXiv:2505.02625`)**: `Whisper encoder → lightweight downsampling adapter → LLaMA-3.1-8B / Qwen2.5 → parallel CTC unit head (v1) or autoregressive streaming read-write decoder (v2, R:W = 3:10 half-duplex)`.

![Figure 14-6 Lightweight encoder-to-LLM attachment and streaming speech decoder contrast in LLaMA-Omni](../figures_en/svg/svg_arch_ch06_llama_omni_mini_omni.svg)

*Figure 14-6 illustrates the ultra-low-cost prototype pattern of LLaMA-Omni, wiring a Whisper encoder straight into an open text LLM paired with a synchronized or streaming discrete speech decoder.*

Developed at ICT-CAS, **`LLaMA-Omni`** (`arXiv:2409.06666`) built a low-latency speech assistant in under three days on just `4` GPUs using `200K` synthetic speech dialogues. It linked Whisper, a lightweight adapter, `LLaMA-3.1-8B`, and a non-autoregressive CTC unit decoder. **`LLaMA-Omni 2`** (`arXiv:2505.02625`) upgraded the output side to an autoregressive streaming speech decoder using a **`Read-Write (R:W = 3:10)` alternating schedule**: for every `3` text tokens read from the LLM, the speech decoder emits `10` discrete speech units into a streaming vocoder, boosting prosodic fluency sharply.

Draw one firm taxonomic line here: **`LLaMA-Omni 2`'s `R:W = 3:10` is half-duplex streaming read-write**. The model waits for the user's turn to end and then speaks while generating text to shrink first-packet wait time; never confuse it with `MiniCPM-o 4.5`'s full-duplex TDM (simultaneous listening, speaking, and live barge-in).

Even more instructive is `LLaMA-Omni`'s benchmark warning on unisolated speech tuning. On **`VoiceBench`** (`arXiv:2410.17196`), fine-tuning `LLaMA-3.1-8B` directly on small synthetic speech dialogues without anti-forgetting protection sent **IFEval crashing from `69.53` to `14.87` (`-54.66` percentage points)** and collapsed safety refusal on **AdvBench from `98.08` to `11.35` (`-86.73` percentage points)**. Similarly, on competition math inside **`VERA`** (`arXiv:2509.26542`), unguarded speech adaptation fell from `74.8%` to `6.1%` (`-68.7` percentage points). Those stark numbers directly motivated `Phi-4`'s isolated `MoLoRA` and `DeSTA2.5`'s self-generated alignment.

<a name="sec-14-6-2"></a>

### 14.6.2 VITA and VITA-1.5: Three-Stage Anti-Forgetting on `14,000` Hours and Wake-Word-Free Control Tokens

> **3-Second Skeleton Anchor Card · VITA / VITA-1.5 (`arXiv:2408.05211` / `arXiv:2501.01957`)**: `Mel-fbank → 4× conv + 24L Transformer (~350M) → conv adapter (12.5 Hz) + wake-word-free state tokens → Qwen2.5-7B (v1.5) → frozen LLM feeding built-in speech decoder (~1.5 s end-to-end latency)`.

![Figure 14-7 Wake-word-free state-token routing and lightweight sidecar interaction in VITA-1.5](../figures_en/svg/svg_arch_ch09_sidecar_freezeomni_flexduo_vita.svg)

*Figure 14-7 depicts the lightweight sidecar pattern exemplified by VITA-1.5: special state tokens filter valid queries from ambient chatter before generation, while Stage 3 freezes the LLM to train the speech decoder without text collapse.*

For teams lacking million-hour corpora yet unwilling to wreck their text base like `LLaMA-Omni`, **`VITA`** (`arXiv:2408.05211`, originally using dual hot-swapped Mixtral 8×7B instances) and **`VITA-1.5`** (`arXiv:2501.01957`, migrated to `Qwen2.5-7B`) offer a lean three-stage recipe:

- **Wake-word-free state control tokens**: Instead of forcing rigid wake words in noisy living rooms, `VITA` adds special vocabulary state tokens classifying each incoming audio chunk as either a genuine assistant query or background speech/TV noise, emitting a silent skip token on noise to abort responses cleanly.
- **Lean `14,000 h` three-stage anti-forgetting pipeline**: Stage 1 aligns vision; Stage 2.1 aligns the `~350M` acoustic encoder and `12.5 Hz` conv adapter on just **`11,000 h`** via auxiliary CTC loss, followed by light Speech QA tuning in Stage 2.2; Stage 3 **freezes the LLM completely** and trains the speech decoder on **`3,000 h`** of audio.
- **Latency and license boundaries**: `VITA-1.5`'s end-to-end voice latency sits near **`1.5 s`**—far slower than `Qwen3-Omni` (`234 ms` audio-only `C=1`) or native full-duplex systems—restricting it to modest-concurrency prototyping. In addition, its repository carries the **`VITA Research License` `[Non-Commercial]`**, requiring formal review before commercial use.

---

<a name="sec-14-7"></a>

## 14.7 Self-Generated Anti-Forgetting, Minimal Scaffolding, and Causal Sliding-Window Agents: DeSTA2.5-Audio, Ultravox, and Voxtral

Our final trio spotlights three intensely practical engineering niches for pure audio understanding: **lowest-cost forgetting prevention (`DeSTA2.5-Audio`)**, **cleanest open customization scaffold (`Ultravox`)**, and **commercial-grade 40-minute function calling plus infinite-stream strictly causal sliding windows (`Voxtral` offline and realtime)**.

<a name="sec-14-7-1"></a>

### 14.7.1 DeSTA2.5-Audio: Curing Modality Tax via Frozen-Base Self-Generated Distributions

> **3-Second Skeleton Anchor Card · DeSTA2.5-Audio (`arXiv:2507.02768`, Apache-2.0)**: `Whisper encoder + lightweight Q-Former / adapter → frozen text LLM self-generates target responses → zero human speech-instruction labeling (Speech-IFEval forgetting cut to -3.57%)`.

![Figure 14-8 DeSTA2.5-Audio cross-modal anti-forgetting alignment using frozen-LLM self-generated responses (PF-69)](../figures/papers/tier1/PF-69.png)

*Figure 14-8 from Lu et al. (`arXiv:2507.02768`, Fig. 2, CC BY 4.0, PF-69) shows DeSTA2.5-Audio bypassing human speech-instruction rewriting by having the frozen text base answer transcript-plus-attribute prompts first, then aligning the audio branch directly to its own native output distribution.*

Why does fine-tuning on external synthetic speech instructions trigger catastrophic drops like `LLaMA-Omni`'s `-54.66 pp` collapse? Because external answers carry a **distribution mismatch** against the base LLM's own phrasing and reasoning habits—forcing cross-entropy toward foreign phrasing unravels pretrained instruction following. **`DeSTA2.5-Audio`** (`arXiv:2507.02768`, Apache-2.0) solves the problem from within.

First, offline extractors convert each audio clip $x$ into a rich text description $\mathcal{T}(x)$ combining its transcript and acoustic attributes (emotion, speaking rate, ambient events). Next, the **untouched frozen text base $p_{\theta_0}$** generates a reference answer $\hat{y} \sim p_{\theta_0}(\cdot \mid \mathcal{T}(x), q)$ matching its own native distribution. Training then aligns the audio adapter $\psi$ directly onto those self-generated targets:

$$
\mathcal{L}_{\mathrm{self\text{-}align}}(\psi) = -\mathbb{E}_{(x, q)}\!\left[\sum_{u=1}^{|\hat{y}|} \log p_{\theta_0, \psi}\!\big(\hat{y}_u \mid x, q, \hat{y}_{<u}\big)\right], \qquad \hat{y} \sim p_{\theta_0}\!\big(\cdot \mid \mathcal{T}(x), q\big) \tag{14-6}
$$

Here, $\psi$ denotes trainable cross-modal adapter parameters, $p_{\theta_0}$ is the frozen text backbone, $\mathcal{T}(x)$ is the offline transcript-and-attribute text prompt, and $\hat{y}$ is the base model's own sampled reply. Because the target distribution originates from the LLM itself, optimization maps acoustic embeddings into the exact latent neighborhood of $\mathcal{T}(x)$ without warping base behavior—slashing `Speech-IFEval` forgetting to just **`-3.57%`** with zero manual speech-instruction labeling. Its boundaries are clear: it includes no built-in Talker, and training fidelity depends on how thoroughly $\mathcal{T}(x)$ captures subtle paralinguistics.

<a name="sec-14-7-2"></a>

### 14.7.2 Ultravox: Transparent Minimal Scaffold for Adding Voice to Any Open LLM

> **3-Second Skeleton Anchor Card · Ultravox (`fixie-ai/ultravox`, MIT)**: `Whisper encoder → Stack-and-Project frame-stacking downsampler → open Llama / Qwen text backbone (cleanest open teaching and customization scaffold)`.

![Figure 14-9 Ultravox minimal open audio encoder and stack-and-project adapter attached directly to a text LLM (PF-70)](../figures/papers/tier1/PF-70.svg)

*Figure 14-9 from Fixie.ai Ultravox Team (`fixie-ai/ultravox`, MIT, PF-70) illustrates the minimal stack-and-project pattern embedding Whisper audio frames directly into an open text LLM's token space.*

For teams attaching speech understanding to an existing domain-tuned text LLM for the first time, Fixie.ai's **`Ultravox`** (MIT) is the cleanest production scaffold to read and fork. As Figure 14-9 shows, it avoids opaque routing and proprietary vocoders: adjacent Whisper frames are stacked along the channel axis, projected through a compact SwiGLU/linear adapter into backbone space, and substituted into audio placeholder slots for voice QA and tool calling. Its boundaries are equally transparent: inheriting standard Whisper caps each acoustic window at `30 s`, requiring outer chunking for long audio plus an external streaming TTS for speech output.

<a name="sec-14-7-3"></a>

### 14.7.3 Voxtral Mini 3B and Voxtral-Mini-4B-Realtime: 40-Minute Long Window vs. `750`-Frame Causal Sliding Window

> **3-Second Skeleton Anchor Card · Two Voxtral Generations (`arXiv:2507.13264` / `arXiv:2602.11298`, Apache-2.0)**:
>
> - Offline `Voxtral Mini 3B` (`~4.7B` total with encoder): `Whisper-v3 (50 Hz) → 4× GELU MLP (12.5 Hz) → 30L Llama-style LM (128K window, 40 min inside 32K + native voice JSON function calling)`;
> - Streaming `Voxtral-Mini-4B-Realtime` (`~4.4B` total): `2L causal conv + 32L causal sliding-window encoder (sliding_window=750 frames / 15 s) → 4× (12.5 Hz) → 26L sliding-window LM (sliding_window=8192) + runtime delay conditioning`.

![Figure 14-10 Voxtral Realtime strictly causal sliding-window audio encoder, dynamic delay conditioning, and rolling KV streaming architecture (PF-40)](../figures/papers/tier1/PF-40.jpg)

*Figure 14-10 from Mistral AI (`arXiv:2602.11298`, Fig. 2, CC BY 4.0, PF-40) contrasts full-utterance offline encoding against Voxtral Realtime's strictly causal sliding-window streaming alignment and runtime delay control.*

Mistral AI's two open-weight **`Voxtral`** models both ship under clean **Apache-2.0**—note that only the separate `Voxtral-4B-TTS` checkpoint carries non-commercial dataset restrictions; the understanding and realtime transcription checkpoints are fully Apache-2.0. Comparing [`07_voxtral_mini_3b_2507_config.json`](../assets/configs/specimens/07_voxtral_mini_3b_2507_config.json) against [`18_voxtral_mini_4b_realtime_2602_config.json`](../assets/configs/specimens/18_voxtral_mini_4b_realtime_2602_config.json) illuminates the exact architectural watershed between an **offline long-window audio agent** and an **infinite-duration strictly causal streaming engine**:

| Key Config Field | Specimen `#07`: `Voxtral-Mini-3B-2507` (Offline Agent) | Specimen `#18`: `Voxtral-Mini-4B-Realtime-2602` (Live Stream) | Architectural & Physical Meaning |
| :--- | :--- | :--- | :--- |
| **Total parameter scale** | **`~4.7B`** (`3B` LM + `~640M` encoder + large vocab) | **`~4.4B`** (`~3.4B` 26L LM + `~970M` 32L causal encoder) | Never read `3B`/`4B` names without counting the audio encoder |
| **Encoder attention & window** | `voxtral_encoder`: `32L, 20H, head_dim=64`, `max_source_positions=1500` (non-causal 30 s) | `voxtral_realtime_encoder`: `32L, 32H, head_dim=64`, **`sliding_window: 750`** (strictly causal `15 s`) | Retires non-causal Whisper for a strictly causal rolling window |
| **Downsampling & clock** | `50 Hz → 4×` GELU MLP → **`12.5 Hz`** | `downsample_factor: 4`, `audio_length_per_tok: 8` → **`12.5 Hz`** (`80 ms/tok`) | Shares the `12.5 Hz` clock, upgraded from chunked to causal step-by-step |
| **LM backbone & rolling KV** | `30L, d=3072, 32Q/8KV, intermediate=8192`, `sliding_window: null`, `rope_theta=1e8` | `26L, d=3072, 32Q/8KV, intermediate=9216`, **`sliding_window: 8192`**, `rope_theta=1e6` | Caps LM KV at `8,192` steps for constant memory on infinite streams |
| **Control & delay fields** | `audio_token_id: 24`, `vocab_size: 131072` (ultra-clean `1,361 B` JSON) | **`default_num_delay_tokens: 6`**, `tie_word_embeddings: true` | Exposes discrete runtime delay control (`6 × 80 = 480 ms` default) |

Two 10-second equations verify both models' exact physical envelopes:

$$
N_{\mathrm{vox}}^{\mathrm{40m}} = 40 \times 60\ \mathrm{s} \times 12.5\ \mathrm{Hz} = 30{,}000\ \mathrm{tok} < 32{,}768, \qquad D_{\mathrm{delay}} = \tau_{\mathrm{delay}} \cdot \frac{1{,}000}{f_r} = 6 \times 80\ \mathrm{ms} = 480\ \mathrm{ms} \tag{14-7}
$$

Here, $N_{\mathrm{vox}}^{\mathrm{40m}}$ is total audio tokens for `40 min` of audio at `12.5 Hz`, and $D_{\mathrm{delay}}$ is the default acoustic lookahead delay in `Voxtral-Mini-4B-Realtime` using $\tau_{\mathrm{delay}} = 6$ (`default_num_delay_tokens` in specimen `#18`) at $f_r = 12.5\ \mathrm{Hz}$ (`80 ms/tok`). Because `30,000` tokens sit comfortably inside a `32K` slice of its `128K` window, `Voxtral Mini 3B` and `Small 24B` bypass separate ASR pipelines to ingest `40`-minute meetings directly and emit structured JSON function calls.

Even more valuable for streaming systems is `Voxtral-Mini-4B-Realtime`'s **constant-memory rolling KV ceiling**. The encoder caps causal history at `sliding_window = 750` frames (`15 s` at `50 Hz`), while the `26`-layer LM (`8` KV heads, `head_dim = 128`) caps KV cache at `sliding_window = 8192` (`~10.9 min` at `12.5 Hz`). Multiplying in BF16 (`2 B`) pins down the exact per-stream LM KV ceiling:

$$
\mathrm{VRAM}_{\mathrm{KV}}^{\mathrm{vox\text{-}rt}} = 2 \times 26 \times 8 \times 128 \times 2\ \mathrm{B} \times 8{,}192 = 872{,}415{,}232\ \mathrm{B} = 832\ \mathrm{MiB} \tag{14-8}
$$

In Equation (14-8), $\mathrm{VRAM}_{\mathrm{KV}}^{\mathrm{vox\text{-}rt}}$ denotes the exact BF16 LM KV ceiling across a full `8,192`-step window (`2` for K/V, `26` layers, `8` KV heads, `128` head dim = `104 KiB/tok`). Even across an uninterrupted 8-hour broadcast, per-stream LM KV stays strictly flat at `832 MiB`, while runtime conditioning dials $\tau_{\mathrm{delay}}$ seamlessly across `240 ms`, `480 ms`, or `960 ms` to trade latency for accuracy. Both models share one clear boundary: they specialize in understanding, transcription, and tool calling with **no built-in Talker**, requiring an external streaming TTS for spoken replies.

The table below positions all three pure-understanding open toolkits from §14.7 side by side:

| Dimension | `DeSTA2.5-Audio` | `Ultravox` | `Voxtral Mini 3B` / `4B-Realtime` |
| :--- | :--- | :--- | :--- |
| **Core engineering niche** | Zero-annotation text anti-forgetting alignment | Transparent open scaffold for custom LLMs | `40 min` JSON meeting agent / infinite causal stream |
| **Anti-forgetting / streaming core** | Frozen-base self-generated distribution (`-3.57%`) | Whisper + stack-and-project direct attach | Offline `128K` window / live `750`-frame + `8192` dual windows |
| **Typical window & clock** | `30 s` Whisper window alignment | `30 s` Whisper window (stacked compression) | **`12.5 Hz`** (`40 min` offline; flat `832 MiB` live KV) |
| **License & speech boundary** | Apache-2.0; no built-in Talker | MIT; no built-in Talker | Apache-2.0 (`Voxtral-4B-TTS` is NC); no built-in Talker |

---

<a name="sec-14-8"></a>

## 14.8 Master 15-Model 12-Field Comparison Ledger and Six-Scenario Engineering Decision Tree

Combining Chapter 13 (dual-brain sparse MoE and frontier flagships) with Chapter 14 (edge-lightweight, anti-forgetting isolation, and single-stream evolution) completes the 15-family map of modern omni-modal understanding backbones. To guarantee zero horizontal overflow across desktop web views and print PDFs, we split all **12 architecture and deployment fields** cleanly into two synchronized 7-column ledgers: **Ledger A (Structure & Capabilities, Fields 1–6)** and **Ledger B (Training, Pitfalls, Licensing & Boundaries, Fields 7–12)**.

<a name="sec-14-8-1"></a>

### 14.8.1 Master 15-Model Ledger A: Scale, Frontend, Backbone, Context, Anti-Tax, and Speech/Tools

| No. & Flagship Family | 1. Total / Active Params | 2. Audio Encoder & Rate | 3. Backbone & Pos Encoding | 4. Context & Native Modalities | 5. Anti-Modality-Tax Mechanism | 6. Built-In Speech & Tools |
| :---: | :--- | :--- | :--- | :--- | :--- | :--- |
| **01 · `Qwen3 / 3.5 / 3.8-Omni`** | `30B/3.3B` (`3`); `3.8` cross-source base `125B/6B` | `AuT 8× (12.5 Hz)` → `16× (6.25 Hz)` + `Spatial AuT` | Sparse MoE + `3:1` GDN; interleaved 3D TMRoPE `[24,20,20]` | `64K → 256K → 1M`; audio/video/image/text | Dual-brain decoupling + `accept_hidden_layer=24` `detach()` + replay | Causal `Code2Wav` (`24→48 kHz`) + tool calling |
| **02 · `Audio Flamingo 3 / Next`** | `~8B` dense | `AF-Whisper (50 Hz)` → `stride=2` (`25 Hz`) + MLP | `Qwen2.5-7B` (`28L, 28Q/4KV`); 1D RoPE `1e6` | `32K` (`10 min`) → SP `30 min`; audio+text | 5-stage progressive unfreezing + optional `think/` LoRA | Understanding only (no Talker); on-demand `<think>` |
| **03 · `Step-Audio 2 / R1.5`** | `~8B` (mini) / `~33B` (R1.5) | Frozen `25 Hz` continuous → `2×` adapter (`12.5 Hz`) | `Qwen2.5-7B / 32B` + `+6,656` audio output vocab | `16K` (mini); audio+text | Frozen encoder + S2 `1:1` (`128B` txt + `128B` aud) + Rubric RLHF | Discrete stream + Flow Matching; native Web/Audio Search |
| **04 · `MiMo-Audio-7B`** | `~8.2B` dense (incl. `1.2B` Tokenizer) | `25 Hz × 8-RVQ` → `6L` Patch Enc `32:1` (**`6.25 Hz`**) | `MiMo-7B` (`36L, d=4096, 32Q/8KV`); RoPE `6.4e5` | Pos cap `8,192`; audio+text | PT-S1 text-loss-only comprehension → PT-S2 100M-h joint | `16L` delayed Patch Dec; emergent Audio ICL |
| **05 · `Kimi-Audio-7B`** | `~7B+` dense (dual frontend) | Continuous Whisper `4×` + discrete `GLM-4-Voice VQ` sum (`12.5 Hz`) | `Qwen2.5-7B` shared `L0–L21` + `6L` parallel heads (`delay=6`) | `8,192`; audio+text | Forked Text/Audio heads after L21 avoid vocab clash | Chunk-wise Flow Matching (`~300 ms` chunks) |
| **06 · `LongCat-Flash-Omni`** | **`560B / 27B`** sparse MoE | Efficient audio-visual perception encoders | `LongCat-Flash ScMoE` (with zero-computation experts) | Audio/video/image/text | 6-stage progressive curriculum + zero-compute routing | Live speech synthesis & multimodal interaction |
| **07 · `Ming-Omni / Flash`** | `16.8B/2.8B` or `100B/6.1B` | Whisper-style (`~25 Hz`); `MingTok-Audio` `50 Hz` | `Ling-lite` / `Ling-Flash-2.0` + modality-specific routers | `24K`; audio/video/image/text | **Modality-specific MoE routers** + Stage 2 frozen Thinker | External BPE speech head + DiT image head |
| **08 · `ZONOS3-Small`** | `61B / 3.9B` Latent MoE | `16L` context encoder (`2×` ref / `8×` understanding) | `48L` (`36L` GDN + `12L` Global Attn) + `640d` latent gate | Long multi-task audio+text | `35%` text mix + Latent MoE specialization | `ZAC 1` (`15 fps / 10 cb / 44.1 kHz`) + tool calling |
| **09 · `MiniCPM-o 4.5`** | `~9B` dense (`Qwen3-8B` base) | `Whisper-medium` `5×` pool (**`10 Hz`**) + `SigLIP2` | `36L, d=4096, 32Q/8KV` + **`1 Hz` TDM `<unit>`** | `40,960`; full-duplex AV/img/text | Text-bridge decoupling (`use_llm_hidden_state: false`) | `CosyVoice2` streaming (`120 ms` prelook) + barge-in |
| **10 · `Phi-4-Multimodal`** | **`5.6B`** (`3.8B` frozen + `MoLoRA`) | `3-Conv (8×)` + `24L` **strictly causal Conformer** (`12.5 Hz`) | Frozen `Phi-4-Mini` (`32L, d=3072`); `LongRoPE 0.75` | `131,072`; audio/image/text | **Physically frozen base + exclusive `MoLoRA` (`0%` tax)** | Understanding only (no Talker); strong multi-tasking |
| **11 · `Gemma 3n / 4 Audio`** | `E2B / E4B` (G4 adds `12B`) | Compact USM: `6.25 tok/s` (3n) / `25 tok/s` (4) | **`MatFormer` nested subnets + `PLE` in CPU RAM** | Edge audio/image/text | Joint edge training + nested subnetwork isolation | Understanding only (no Talker); ultra-light mobile |
| **12 · `LFM2.5 → LFM3-Audio-2B`** | `1.5B → ~2B` hybrid | Strictly causal LFM short-conv encoder (`12.5 Hz`) | Liquid hybrid conv + local attention (`6:12` interleave) | Edge live stream; audio+text | High semantic codebook weight (`factor=100`) + joint SFT | `LiquidCodec` (`12` cb, `3`-step parallel, `50 ms` TTFT) |
| **13 · `Baichuan-Omni-1.5 / MOSS / GLM-4-Voice`** | `~7B–9B` dense single-stream | `8-RVQ 12.5 Hz` / native speech / `12.5 Hz` supervised VQ | `Qwen2.5-7B` (Baichuan) / Modality-Splitting / `GLM-4-9B` | `64K` (Baichuan) / single stream | 5-stage unlock / split layers / ASR-supervised VQ | Single-stream interleave (`13:26`) or Audio Head + FM |
| **14 · `LLaMA-Omni 1/2` & `VITA-1.5`** | `~7B–8B` dense | Whisper (`LLaMA-Omni`) / `~350M` encoder (`VITA-1.5`) | `LLaMA-3.1-8B` / `Qwen2.5-7B` + wake-free state tags | Standard dialogue; audio / AV | VITA freezes LLM for decoder; **`LLaMA-Omni` = unisolated warning** | `R:W=3:10` half-duplex / `~1.5 s` end-to-end speech |
| **15 · `DeSTA2.5 / Ultravox / Voxtral`** | `~4.4B–8B` (`Voxtral Small 24B`) | Whisper / `32L` causal sliding (`750` frames → `12.5 Hz`) | Llama/Mistral base; `Voxtral-RT` `8,192` rolling KV | `128K` (`40 min`) / infinite stream | `DeSTA2.5` self-generated targets (`-3.57%`); Voxtral alignment | Understanding + native voice JSON function calling |

<a name="sec-14-8-2"></a>

### 14.8.2 Master 15-Model Ledger B: Training, Benchmarks, Hardware Tier, Specimens, Licensing, and Boundaries

![Figure 14-11 Parameter scale, frame rate, and hardware tier distribution across all 15 omni-modal understanding backbones](../figures_en/fig24_ch04_omni_model_landscape.png)

*Figure 14-11 projects all 15 mainstream omni-modal understanding families onto a shared engineering coordinate plane, connecting the structural profile in Ledger A with the training costs, hardware thresholds, and compliance limits in Ledger B.*

| No. & Flagship Family | 7. Training Stages & Data Scale | 8. Published Headline Metrics (Strict Protocols) | 9. Verified Hardware & Memory Tier | 10. Bundled Specimen & Primary Pitfall | 11. Open License & Compliance | 12. One-Line Falsifiable Failure Boundary |
| :---: | :--- | :--- | :--- | :--- | :--- | :--- |
| **01 · `Qwen3 / 3.5 / 3.8-Omni`** | `AuT 20M→40M h`; `2.5` S2 `~1.2T`; `3` `2T`+GSPO; `3.8` multi-teacher | `3` audio-only `C=1` `234 ms`; `3.8` `RTF 0.1538` | `3` BF16 `>70 GiB`; `W4A16` `~19.5 GiB` (`sm_80`) | `#01/#02`: `head_dim=128` decoupling; renamed slot key | `2.5/3`: **Apache-2.0**; `3.8`: closed API | `C=4/6` rises to `728/1,172 ms`; BF16 on 1 card needs `disable_talker` |
| **02 · `Audio Flamingo 3 / Next`** | 5-stage curriculum: `AudioSkills-XL ~10M` + `LongAudio-XL` + SP | `AF-Next`: MMAU `75.76%` / MMAR `63.0%` / Pro `58.7%` | Single `24 GiB` (BF16); 30 min needs multi-GPU SP | `#10`: **`use_cache: false`** + `float32` must be overridden | **`NVIDIA OneWay NC`** `[Non-Commercial]` | No built-in speech; un-overridden `use_cache` slows `5–10×` |
| **03 · `Step-Audio 2 / R1.5`** | `1.356T` 3-stage (S1 `100B`→S2 `256B`→S3 `>8M h`) + Rubric RLHF | `R1.5`: MMAU `77.9%` / MMSU `79.03%` / BBA `98.3%` | `mini` fits `24 GiB`; `R1.5` weights closed | `#13`: `vocab=158,720` (`+6,656`), `16K` cap | `v2-mini`: **Apache-2.0**; `R1.5`: closed | Frozen encoder limits rare acoustic domains; `16K` mini window |
| **04 · `MiMo-Audio-7B`** | `10M h` Tokenizer; **`>100M h`** 2-stage PT + `<think>` | MMAU `74.90%`; zero-shot Few-Shot Audio ICL | Single `24–40 GiB` (BF16) | `#15`: `max_pos=8192` vs. tokenizer `131,072` | **MIT** | Coarse `160 ms` patches blur fast transients; short native window |
| **05 · `Kimi-Audio-7B`** | **`>13M h`** audio-text PT + SFT + separate Detokenizer | Balanced speech understanding, paralinguistics, live chat | Single `24 GiB` (dual frontend adds overhead) | `#14`: **missing top-level `model_type`**, needs remote code | **MIT** (per README; Qwen2.5 base Apache-2.0) | Audio-only (no vision); dual frontend cost; `8,192` cap |
| **06 · `LongCat-Flash-Omni`** | 6-stage progressive multimodal curriculum (hyperparams partial) | OmniBench `61.38%` / WorldSense `60.89%` / Video-MME `78.2%` | Multi-GPU cluster (BF16 `>1.1 TiB`, Q4 needs `8×80 GiB` EP) | Official weight card verified (too large for light pack) | **MIT** | `560B` static weight floor rules out single/dual-GPU hosting |
| **07 · `Ming-Omni / Flash`** | S1 `8K→24K` + `D-GRPO/U-DPO` → S2 frozen Thinker gen heads | `MingTok`: Seed-EN PESQ `4.04` / SIM `0.96` / STOI `0.98` | `lite` `1–2` GPUs; `Flash 100B` needs multi-GPU or quant | Modality-specific gates; supports `vLLM-Omni / SGLang` | **MIT / Apache-2.0** (`MingTok`) | Native `24K` window trails 1M models; `100B` static floor |
| **08 · `ZONOS3-Small`** | **`269k` steps × `12M` tok (`~3.23T`)** Muon+AdamW WSD | Full-band `44.1 kHz` synthesis & `100+` languages | Multi-GPU (`61B` total); edge uses sibling Mini | `Zyphra/ZONOS3-Small` transparent model card | **Apache-2.0** | `61B` static weights miss consumer cards; per-GPU latency unlisted |
| **09 · `MiniCPM-o 4.5`** | Unimodal align → Omni PT → `<unit>` duplex SFT → RL | WorldSense `55.7` / Daily-Omni `80.2` | Single `24 GiB` BF16 or `12–16 GiB` quant / `llama.cpp` | `#05`: `audio_pool_step=5`, `s3_stream_prelook_size=3` | **Apache-2.0** (`v5.5` is closed API) | `listen_prob_scale` sensitive to speaker noise; needs tuning |
| **10 · `Phi-4-Multimodal`** | **S1 `2M h` Enc+Proj only (no LoRA) → S2 `100M` Proj+LoRA** | Strict `0%` text tax; strong 8-lang ASR & edge tasks | Single `12–16 GiB` BF16 or `6–8 GiB` quantized | `#06`: `causal=true, left_chunk=18`, `alpha/r=2.0` | **MIT** | No built-in speech; rank-`320` caps ultra-long AV multi-hop |
| **11 · `Gemma 3n / 4 Audio`** | Joint multimodal + `MatFormer` nested subnet optimization | Local smartphone offline understanding & thermal stability | **Mobile `2–3 GiB` GPU/NPU** (`PLE` in CPU RAM) | `3n` gated; **`G4` only `E2B/E4B/12B` carry audio** | `3n`: Gemma ToU; `4`: **Apache-2.0** | Coarse `6.25 tok/s` trails `25 Hz` on fine acoustic transients |
| **12 · `LFM2.5 → LFM3-Audio-2B`** | Liquid hybrid base + causal encoder & `LiquidCodec` joint | `LFM3`: **TTFT `~50 ms`**; M4 Max 1-core **`87×` real time** | **Laptop 1-core CPU / mobile `<3 GiB`** (GGUF/MLX) | `LFM2.5` repo points directly to `LFM3-Audio-2B` | **`LFM Open v1.0`** (revenue-capped commercial) | `2B` scale limits deep logic and long-tail world knowledge |
| **13 · `Baichuan-Omni-1.5 / MOSS / GLM-4-Voice`** | 5-stage unlock / text-free single stream / ASR-VQ interleave | Foundational single-stream voice chat & supervised VQ | Single `24 GiB` (`7B–9B` BF16) | `Baichuan-1.5` config reveals **`Qwen2.5-7B`** backbone | **Apache-2.0** | Discrete input caps fine texture; text-free lags explicit thought |
| **14 · `LLaMA-Omni 1/2` & `VITA-1.5`** | `200K` synthetic (`4` GPUs `<3` d) / `14,000 h` 3-stage | **VoiceBench**: `LLaMA-Omni` IFEval `-54.66 pp` / Adv `-86.73 pp` | Single `16–24 GiB` | Classify `LLaMA-Omni 2` strictly as half-duplex `R:W=3:10` | `LLaMA-Omni`: Apache-2.0; **`VITA`: Non-Commercial** | Severe `LLaMA-Omni` text collapse; `VITA-1.5` `~1.5 s` latency |
| **15 · `DeSTA2.5 / Ultravox / Voxtral`** | Self-generated align / stack-project SFT / long-window tools | `DeSTA2.5`: Speech-IFEval **`-3.57%`**; `Voxtral` `40 min` | Single `12–16 GiB` (`~4.4–4.7B`); flat `832 MiB` RT KV | `#07/#18`: offline `4.7B` 30 s vs. live `4.4B` `750`-frame | **Apache-2.0** / **MIT** (`Ultravox`) | None includes built-in Talker; `Voxtral-4B-TTS` is NC |

<a name="sec-14-8-3"></a>

### 14.8.3 Six-Scenario Pure-Engineering Decision Tree (Primary, Fallback, and Disqualifying Warnings)

During architecture sign-off, set marketing leaderboards aside and map your project directly onto one of six hard hardware-and-business scenarios:

```text
Scenario 1 · Smartphone / Ultrabook On-Device Resident (Available Accelerator Memory < 4 GiB)
 ├── Primary: Gemma 4 Audio (E2B / E4B, Apache-2.0) -- USM + MatFormer thermal throttle + PLE offload into 2-3 GiB
 ├── Fallback (needs ultra-fast built-in speech): LFM3-Audio-2B -- 50 ms TTFT + M4 single-core 87× RT (check LFM revenue cap)
 └── Disqualifying Warning: Never grab a non-audio Gemma 4 variant; do not assign complex legal/financial multi-hop to 2B models.

Scenario 2 · Single 24-80 GiB GPU Private Deployment (Strict Zero Text Tax or Balanced All-Rounder)
 ├── Hard 0% Text Degradation SLA: Phi-4-Multimodal (MIT, 5.6B) -- frozen backbone + causal Conformer + MoLoRA
 ├── 24 GiB Full-Duplex Audio-Video: MiniCPM-o 4.5 (Apache-2.0) -- 10 Hz + 1 Hz TDM; calibrate listen_prob_scale
 ├── 80 GiB (A800 sm_80) Dual-Brain Flagship: Qwen3-Omni-30B-A3B -- enable disable_talker() or W4A16 Marlin
 └── Disqualifying Warning: Never force native FP8 on A800 sm_80; never replace a production text base with unisolated prototypes.

Scenario 3 · Multi-GPU High-Throughput Cloud Cluster (Maximum World Knowledge + Low Per-Token FLOPs)
 ├── Open Ultra-Large Sparse MoE: LongCat-Flash-Omni (560B/27B, MIT) or Ming-Flash-Omni (100B/6.1B) with EP
 ├── Open Hybrid Linear Long-Stream: ZONOS3-Small (61B/3.9B, 3:1 GDN + Latent MoE)
 └── Disqualifying Warning: Never size GPU counts from active params -- static total params set hardware floor; split Encode/Decode pools.

Scenario 4 · Ultra-Low-Latency Live Interaction (Target First-Audio < 300-500 ms, Infinite Streaming)
 ├── Open Dual-Brain Streaming Speech: Qwen3-Omni (audio-only C=1 234 ms) or LFM3-Audio-2B (50 ms TTFT)
 ├── Open Infinite Causal Agent + External Streaming TTS: Voxtral-Mini-4B-Realtime (750-frame causal window, 240/480 ms)
 ├── Zero-Ops Commercial Yardstick: gpt-realtime-2.1 / Gemini 4 Live (0.39 s; audit data residency and prefix billing)
 └── Disqualifying Warning: Never ship half-duplex LLaMA-Omni 2 (R:W=3:10) or VITA-1.5 (~1.5 s) as low-latency full-duplex.

Scenario 5 · Strong Mandarin Paralinguistics, Dialects, Voice Search, and Style Transfer
 ├── General Mandarin Dual-Brain & Dialects: Qwen3-Omni / Qwen3.5-Omni (40M h AuT + Mandarin dialects)
 ├── Mandarin Voice Chat & Native Search Tools: Step-Audio-2-mini (Apache-2.0) or Kimi-Audio-7B (continuous + discrete sum)
 ├── Zero-Fine-Tuning Audio Style ICL: MiMo-Audio-7B (MIT, 100M-hour Audio ICL)
 └── Disqualifying Warning: Pass trust_remote_code for Kimi-Audio; guard against positional overflow past 8,192 in MiMo-Audio.

Scenario 6 · Long-Audio Understanding (> 10 min Meetings, Lectures, Podcasts, and Event Sourcing)
 ├── Open 40 min Meeting Agent + Native JSON Calling: Voxtral Mini 3B / Small 24B (Apache-2.0, 12.5 Hz)
 ├── Open 10-30 min Soundscape/Music Slow Reasoning: Audio Flamingo 3 / AF-Next (check NC license; override use_cache=True)
 ├── Open Hour-Scale Native Ingestion: Qwen3.5-Omni (6.25 Hz AuT + 256K >10 h) or closed Gemini 1.5/2.5 (9.5 h)
 └── Disqualifying Warning: Never equate "fits in context window" with "accurate second-level timestamps" -- pair with Chapter 15 zoom tools.
```

Having mapped the static skeletons of all fifteen mainstream omni-modal brains, a deeper and more surprising puzzle emerges. Even when you enable `<think>` slow reasoning on top models, why do longer reasoning drafts sometimes make the model *deafen itself* in an inverted scaling collapse? And on an hour-long podcast, how can on-demand high-rate audio zoom tools and hierarchical memory engines crack second-level localization? Chapter 15 shifts from static backbone anatomy to dynamic acoustic reasoning and long-horizon memory.

---

<a name="sec-14-9"></a>

## 14.9 Chapter Review Questions and Practice Exercises

> These exercises cover edge TDM token budgets, isolated-LoRA scaling ratios, offline vs. realtime Voxtral config auditing, modality-tax attribution, and six-scenario architecture selection. Full step-by-step solutions live in Vol.7 workbook `ex14`.

- <a id="q-e14-01"></a>**`E14-01` (`MiniCPM-o 4.5` TDM budget and lookahead audit)**: Inspect [`05_minicpm_o_4_5_config.json`](../assets/configs/specimens/05_minicpm_o_4_5_config.json) using `audio_pool_step`, `query_num`, `max_position_embeddings`, and `s3_stream_prelook_size`. Calculate: (1) the compressed audio frame rate and total tokens per `1 Hz` slice; (2) the maximum continuous audio-video duration fitting inside the native context window; (3) why its synthesis stack cannot be labeled "zero-lookahead strictly causal streaming."
- <a id="q-e14-02"></a>**`E14-02` (`Phi-4-Multimodal` anti-pollution staging and LoRA scaling contrast)**: Open [`06_phi4_multimodal_config.json`](../assets/configs/specimens/06_phi4_multimodal_config.json) and compare $\alpha/r$ for `speech_lora` (`r=320, lora_alpha=640`) against Chapter 13's `Audio Flamingo 3` `think/` LoRA (`r=64, lora_alpha=16`). Explain why `Phi-4` freezes both the text base and $\text{LoRA}_A$ during Stage 1, then flips to freezing the audio encoder while training $\text{LoRA}_A$ in Stage 2.
- <a id="q-e14-03"></a>**`E14-03` (`Voxtral` offline vs. realtime dual-specimen audit)**: Compare [`07_voxtral_mini_3b_2507_config.json`](../assets/configs/specimens/07_voxtral_mini_3b_2507_config.json) with [`18_voxtral_mini_4b_realtime_2602_config.json`](../assets/configs/specimens/18_voxtral_mini_4b_realtime_2602_config.json). Compute: (1) maximum audio minutes fitting inside `32K` tokens on the offline model; (2) the physical history durations (in seconds) of `sliding_window=750` (encoder) and `sliding_window=8192` (LM) plus the BF16 LM KV ceiling (`MiB`) on the realtime model; (3) the `num_delay_tokens` setting required to cut streaming delay from `480 ms` down to `240 ms`.
- <a id="q-e14-04"></a>**`E14-04` (Trade-off matrix across three anti-tax strategies)**: Given a finely tuned enterprise legal-and-code text backbone, compare three voice-attachment paths: (1) full-parameter tuning on `200K` voice QA pairs (`LLaMA-Omni` pattern); (2) frozen base plus modality-exclusive `MoLoRA` (`Phi-4-Multimodal` pattern); (3) frozen-base self-generated alignment (`DeSTA2.5-Audio` pattern). Evaluate text forgetting, labeling cost, memory overhead, and cross-modal reasoning ceiling.
- <a id="q-e14-05"></a>**`E14-05` (`2–3 GiB` smartphone memory partitioning)**: A mobile team must run offline audio understanding on a phone with `3 GiB` of spare NPU memory and `12 GiB` of host RAM. Map each of `Gemma 3n / 4`'s three mechanisms—`6.25 tok/s` USM, `MatFormer`, and `PLE`—to the exact hardware bottleneck it relieves, and explain why `MatFormer` outperforms bundling multiple static checkpoints during `15 min` thermal throttling.
- <a id="q-e14-06"></a>**`E14-06` (End-to-end 15-model selection practicum)**: Using the §14.8 ledgers, choose a primary open-weight backbone, mandatory deployment guardrails, and license checks for three projects: (1) private single-`24 GiB` financial compliance QA extracting structured JSON violations from `35 min` calls with zero commercial license risk; (2) portable offline translator earbuds under `< 3 GiB` memory and `< 100 ms` first-token latency; (3) single-GPU in-cabin automotive assistant seeing the cabin, hearing dialect emotion, and supporting instant barge-in.

---

## Further Reading and Primary References

1. **Edge Time-Division Full-Duplex and Mobile-Resident Models**: OpenBMB Team (2026), *MiniCPM-o 4.5: Towards Real-Time Full-Duplex Omni-Modal Interaction* (`arXiv:2604.27393`); Google DeepMind (2026), *Gemma 4 Technical Report* (`arXiv:2607.02770`); Liquid AI (2025), *LFM2 Technical Report* (`arXiv:2511.23404`) & `LiquidAI/LFM3-Audio-2B` Model Card.
2. **Physical Anti-Forgetting Isolation and Self-Generated Alignment**: Microsoft et al. (2025), *Phi-4-Mini Technical Report: Compact yet Powerful Multimodal Language Models via Mixture-of-LoRAs* (`arXiv:2503.01743`); Lu, K. et al. (2025), *DeSTA2.5-Audio: Toward General-Purpose Large Audio Language Model with Self-Generated Cross-Modal Alignment* (`arXiv:2507.02768`); Fixie.ai Ultravox (`fixie-ai/ultravox`).
3. **Native Single-Stream Evolution and Supervised Semantic Codebooks**: Baichuan Inc. (2025), *Baichuan-Omni-1.5* (`baichuan-inc/Baichuan-Omni-1.5`); OpenMOSS Team (2025), *MOSS-Speech: Towards True Speech-to-Speech Models Without Text Guidance* (`arXiv:2510.00499`); Zeng, A. et al. (2024), *GLM-4-Voice: Towards Intelligent and Human-Like End-to-End Spoken Chatbot* (`arXiv:2412.02612`).
4. **Half-Duplex Read-Write, Wake-Word-Free Prototypes, and Modality-Tax Benchmarks**: Fang, Q. et al. (2024), *LLaMA-Omni* (`arXiv:2409.06666`); Fang, Q. et al. (2025), *LLaMA-Omni2* (`arXiv:2505.02625`); Fu, C. et al. (2024), *VITA* (`arXiv:2408.05211`); Fu, C. et al. (2025), *VITA-1.5* (`arXiv:2501.01957`); Chen, Y. et al. (2024), *VoiceBench: Benchmarking LLM-Based Voice Assistants* (`arXiv:2410.17196`); VERA Team (2025), *Voice Evaluation of Reasoning Ability* (`arXiv:2509.26542`).
5. **Long-Window Audio Agents and Strictly Causal Sliding-Window Streaming**: Mistral AI (2025), *Voxtral* (`arXiv:2507.13264`); Mistral AI (2026), *Voxtral Realtime* (`arXiv:2602.11298`).
