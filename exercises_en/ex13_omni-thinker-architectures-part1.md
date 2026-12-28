# Standalone Solutions · Chapter 13 · Dissecting Omni-Modal Understanding Backbones (Part 1): Dual-Brain Sparse MoE and Frontier Flagships

🌐 [简体中文](../exercises/ex13_omni-thinker-architectures-part1.md) ｜ **English**

> This booklet belongs to *Vol. 7 · Standalone Exercise Solutions* and accompanies [Chapter 13 · Dissecting Omni-Modal Understanding Backbones (Part 1): Dual-Brain Sparse MoE and Frontier Flagships](../chapters_en/13_omni-thinker-architectures-part1.md). It covers all **11** zero-GPU exercises (`E13-01`–`E13-11`) with independent equation numbering (`S13-k`), verified against in-repo config specimens and `omni_lab.py`.

| Exercise | Core Topic | Difficulty | CLI Route | Section |
| :--- | :--- | :---: | :--- | :--- |
| [`E13-01`](#e13-01) | RQ-Transformer chain rule and independent depth-weight inflation | ★★★☆ | `E06-04` | §13.2 |
| [`E13-02`](#e13-02) | MiMo-Audio patch encoding $P=4$ compression and attention speedup | ★☆☆☆ | `E06-05` | §13.5 |
| [`E13-03`](#e13-03) | Unified-vocabulary Softmax partition competition and gradient leakage | ★★☆☆ | `E06-08` | §13.4 |
| [`E13-04`](#e13-04) | Thinker–Talker continuous hidden bridge vs. hard text bottleneck | ★★☆☆ | `E06-09` | §13.2 |
| [`E13-05`](#e13-05) | Open-weight omni MoE total, active, and Engram parameter ledger | ★★★★ | `E06-14` | §13.2 / §13.7 |
| [`E13-06`](#e13-06) | Generational config diff: Qwen3-Omni vs. Qwen2.5-Omni | ★☆☆☆ | `V3-E13-06` | §13.1 / §13.2 |
| [`E13-07`](#e13-07) | Audio-tower bridge diff: Audio Flamingo 3 vs. Qwen2-Audio-7B | ★★☆☆ | `V3-E13-07` | §13.3 |
| [`E13-08`](#e13-08) | MiMo-Audio-7B config audit for `group_size=4` folding | ★★☆☆ | `V3-E13-08` | §13.5 |
| [`E13-09`](#e13-09) | Three-specimen comparison: Step-Audio-2, Kimi-Audio, Fun-Audio-Chat | ★★☆☆ | `V3-E13-09` | §13.4 / §13.6 |
| [`E13-10`](#e13-10) | `masked_scatter` slot identity and 4-stage multi-turn KV ledger | ★★★☆ | `V3-E13-10` | §13.1 |
| [`E13-11`](#e13-11) | Spatial AuT FOA 4-channel early fusion and 3D position budget | ★★★★ | `V3-E13-11` | §13.2 |

### Chapter Review Questions ↔ Workbook CLI Solutions

| Chapter Anchor | Solution ID | Mapping and Notes |
| :---: | :---: | :--- |
| [`q-e13-01`](../chapters_en/13_omni-thinker-architectures-part1.md#q-e13-01) | [`E13-06`](#e13-06) | Extended specimen KV math (`96 vs. 56 KiB/tok`, `15 min` ratio `6/7`); see end notes |
| [`q-e13-02`](../chapters_en/13_omni-thinker-architectures-part1.md#q-e13-02) | [`E13-06`](#e13-06) / [`E13-07`](#e13-07) / [`E13-09`](#e13-09) | Three config-field traps (renamed pad token, `use_cache`, missing `model_type`); see end notes |
| [`q-e13-03`](../chapters_en/13_omni-thinker-architectures-part1.md#q-e13-03) | [`E13-02`](#e13-02) / [`E13-08`](#e13-08) | Refuting `MiMo-Audio` `16×` baseline confusion and `8,192` native cap; see end notes |
| [`q-e13-04`](../chapters_en/13_omni-thinker-architectures-part1.md#q-e13-04) | [`E13-03`](#e13-03) / [`E13-09`](#e13-09) | Vocabulary expansion counts and `Step-Audio 2` `1:1` balanced mixing; see end notes |
| [`q-e13-05`](../chapters_en/13_omni-thinker-architectures-part1.md#q-e13-05) | [`E13-05`](#e13-05) / [`E13-06`](#e13-06) | Standalone serving budget (`1×A800-80GB`, 12 QA streams, `W4A16`); see end notes |
| [`q-e13-06`](../chapters_en/13_omni-thinker-architectures-part1.md#q-e13-06) | [`E13-07`](#e13-07) (related) | Boundary critique (`45 min` podcast timestamping and 1M-window myth); see end notes |

---

<a id="e13-01"></a>

### E13-01: RQ-Transformer Chain-Rule Verification and Independent Depth-Weight Inflation

**Type and Difficulty**: Code Experiment and Parameter Accounting · ★★★☆ (Tier 3) | **CLI**: `python3 scripts/omni_lab.py run E06-04 --trace`

**Problem**: On a micro temporal–depth backbone ($d_{\mathrm{temp}} = 8, d_{\mathrm{dep}} = 4, Q = 4$, target `(1, 0, 3, 2)`), verify the chain-rule factorization error. Then compare parameter counts for a 6-layer, $d = 1024$ Depth Transformer (`12 d²` per layer) under shared weights versus 8 independent per-codebook weight sets.

$$
\log P(\mathbf{c}_t \mid \mathbf{h}_t) = \sum_{q=1}^{Q} \log P(c_{t,q} \mid \mathbf{h}_t, c_{t,<q}), \qquad N_{\mathrm{ind}} = Q \cdot L_{\mathrm{dep}} \cdot 12 d^2 \tag{S13-1}
$$

Here, $\mathbf{h}_t$ denotes the temporal backbone hidden state, $c_{t,q}$ denotes the $q$-th codebook token, $Q$ denotes the codebook count, $L_{\mathrm{dep}} = 6$ denotes depth layers, $d = 1024$ denotes hidden width, and $N_{\mathrm{ind}}$ denotes total independent depth parameters.

<details>
<summary>Worked Solution and Numerical Verification</summary>

The frame joint log-probability evaluates to **`-6.825390`** with strictly **`0.0`** chain-rule error. One shared 6-layer stack holds **`75.50 M`** parameters, whereas 8 independent stacks expand 8-fold to **`603.98 M`**, multiplying memory-bandwidth traffic by 8 during low-batch autoregressive decoding.

</details>

**Common Pitfall**: Focusing only on small per-step FLOPs for the Depth Transformer while ignoring that 8 independent weight sets become memory-bandwidth bound at low concurrency.

---

<a id="e13-02"></a>

### E13-02: MiMo-Audio Patch Encoding $P=4$ Compression and Quadratic Attention Speedup

**Type and Difficulty**: Hand Derivation and Verification · ★☆☆☆ (Tier 1) | **CLI**: `python3 scripts/omni_lab.py run E06-05 --trace`

**Problem**: Feed `8.0 s` of `25 Hz`, $Q = 8$ audio into a patch encoder ($P = 4$, projection width `24`). Compute the input token rate, patch frame rate, patch duration, total patches, output shape, and quadratic attention speedup against both frame-level and fully flattened baselines.

$$
f_{\mathrm{patch}} = \frac{f_r}{P}, \qquad R_{\mathrm{frame}} = P^2, \qquad R_{\mathrm{flat}} = (P Q)^2 \tag{S13-2}
$$

Here, $f_{\mathrm{patch}}$ denotes the post-patch frame rate, $f_r = 25\ \mathrm{Hz}$ is the raw frame rate, $P = 4$ is the grouping factor, $Q = 8$ is the codebook count, and $R_{\mathrm{frame}}, R_{\mathrm{flat}}$ denote quadratic attention speedups relative to frame-level and flattened baselines.

<details>
<summary>Worked Solution and Numerical Verification</summary>

The input rate of `200 tok/s` folds down to **`6.25 Hz`** (`160.0 ms` per patch). Over `8.0 s`, this yields **`50`** patches (`32` codewords each) with output shape **`50 × 24`**, achieving **`16.0×`** speedup over frame-level attention and **`1,024.0×`** over fully flattened sequences.

</details>

**Common Pitfall**: Claiming `1,024×` speedup against a `25 Hz` continuous-feature encoder conflates the flattened multi-codebook baseline with the frame-level baseline.

---

<a id="e13-03"></a>

### E13-03: Unified-Vocabulary Softmax Partition Competition and Cross-Modal Gradient Leakage

**Type and Difficulty**: Probabilistic Derivation and Verification · ★★☆☆ (Tier 2) | **CLI**: `python3 scripts/omni_lab.py run E06-08 --trace`

**Problem**: Given text logits `[2.5, 1.0, 0.2, -0.5]` (ground truth index `0`) and audio logits `[1.2, 0.8, 0.5, 0.1, -0.2, -0.6]`, compare separate versus unified heads on text cross-entropy and audio probability leakage under zero drift and `+2.0` uniform upward audio logit drift.

$$
P_{\mathrm{leak}}^{\mathrm{aud}} = \frac{Z_A}{Z_T + Z_A}, \qquad \mathcal{L}_{\mathrm{uni}} = \mathcal{L}_{\mathrm{sep}} - \ln\!\left(1 - P_{\mathrm{leak}}^{\mathrm{aud}}\right) \tag{S13-3}
$$

Here, $P_{\mathrm{leak}}^{\mathrm{aud}}$ denotes probability mass leaking into the audio domain, $Z_T$ and $Z_A$ denote the text and audio partition functions, and $\mathcal{L}_{\mathrm{uni}}, \mathcal{L}_{\mathrm{sep}}$ denote unified-head and separate-head text cross-entropy losses.

<details>
<summary>Worked Solution and Numerical Verification</summary>

The separate text head stays fixed at **`0.317126 nats`**. In the unified head, zero drift leaks **`36.62%`** (`0.366236`) to audio and lifts text loss to **`0.773205 nats`**. Shifting audio logits by `+2.0` scales $Z_A$ by $e^2$, driving leakage to **`81.02%`** (`0.810245`) and surging text loss to **`1.979147 nats`** (**`6.24×`** the separate head).

</details>

**Common Pitfall**: Assuming unchanged text logits guarantee unchanged text loss ignores denominator coupling in a shared Softmax, which leaks cross-modal gradients into text weights.

---

<a id="e13-04"></a>

### E13-04: Thinker–Talker Continuous Hidden Bridge vs. Hard Text Bottleneck

**Type and Difficulty**: Vector Geometry Accounting · ★★☆☆ (Tier 2) | **CLI**: `python3 scripts/omni_lab.py run E06-09 --trace`

**Problem**: Two identical wording responses share $\mathbf{e}_{\mathrm{txt}} = [1.0, 0.5, -0.5, 0.2]^\top$ while carrying distinct Thinker hidden states $[0.8, 0.6, 0.4, 0.2]^\top$ and $[-0.8, -0.6, 0.4, 0.2]^\top$. Under $\mathbf{c} = \mathbf{e}_{\mathrm{txt}} + \alpha \mathbf{h}$, compute the raw hidden separation and the conditioned separation at $\alpha = 0$ and $\alpha = 0.5$.

$$
\|\mathbf{c}_1 - \mathbf{c}_2\|_2 = |\alpha|\,\|\mathbf{h}_1 - \mathbf{h}_2\|_2 \tag{S13-4}
$$

Here, $\mathbf{c}_1, \mathbf{c}_2$ denote the conditioning vectors fed into Talker, $\mathbf{h}_1, \mathbf{h}_2$ denote the two Thinker hidden states, and $\alpha$ denotes the continuous bridge coupling coefficient.

<details>
<summary>Worked Solution and Numerical Verification</summary>

The raw hidden distance is $\sqrt{1.6^2 + 1.2^2} =$ **`2.0`**. A hard text bottleneck ($\alpha = 0$) collapses separation to **`0.0`**, whereas continuous bridging at $\alpha = 0.5$ preserves distance **`1.0`**, retaining paralinguistic intent cleanly.

</details>

**Common Pitfall**: Wiring a continuous bridge without calling `detach()` on Thinker hidden states lets acoustic gradients from Talker backpropagate and degrade Thinker's text intelligence.

---

<a id="e13-05"></a>

### E13-05: Open-Weight Omni MoE Total, Active, and Engram Lookup Parameter Ledger

**Type and Difficulty**: System Parameter Accounting · ★★★★ (Tier 4) | **CLI**: `python3 scripts/omni_lab.py run E06-14 --trace`

**Problem**: Compute total parameters, active compute parameters, and FFN speedup for Qwen3-Omni Thinker (`48L`, $d = 2048, E = 128$, Top-8, SwiGLU $d_{\mathrm{ff}} = 768$, untied $V = 151{,}936$). Compare active ratios across five flagship backbones, and break down BF16 static VRAM plus compute-active share for Qwen3.8-Omni-Flash (`125B` backbone / `6.0B` active + `51.2B` Engram).

$$
N_{\mathrm{exp}} = 3 d d_{\mathrm{ff}}, \qquad S_{\mathrm{FFN}} = \frac{E}{k}, \qquad \rho_{\mathrm{act}} = \frac{N_{\mathrm{calc}}}{N_{\mathrm{backbone}} + N_{\mathrm{engram}}} \tag{S13-5}
$$

Here, $N_{\mathrm{exp}}$ denotes single SwiGLU expert parameters, $d$ and $d_{\mathrm{ff}}$ denote model and expert inner widths, $S_{\mathrm{FFN}}$ denotes sparse FFN speedup, $E$ and $k$ denote total and active experts, $\rho_{\mathrm{act}}$ denotes compute-active share, and $N_{\mathrm{calc}}, N_{\mathrm{backbone}}, N_{\mathrm{engram}}$ denote active compute, backbone total, and external lookup parameters.

<details>
<summary>Worked Solution and Numerical Verification</summary>

Qwen3-Omni Thinker totals **`30.53 B`** with **`3.35 B`** active parameters and **`16.0×`** FFN sparsity. Flagship active shares (CLI basis): Thinker `10.82%`, Talker `10.00%`, Ming-Flash-Omni-2.0 `6.10%`, Qwen3.8-Omni-Flash `4.80%`, and LongCat-Flash-Omni `4.82%`. Qwen3.8-Omni-Flash stores `176.2 B` total (`232.83 + 95.37 = 328.20 GiB` in BF16), while per-step matrix-multiply active weights represent just **`3.41%`** of stored parameters.

</details>

**Common Pitfall**: Writing SwiGLU expert parameters as $2 d d_{\mathrm{ff}}$ by dropping the gate matrix, or counting $O(1)$ Engram table lookups as dense matrix-multiply FLOPs.

---

<a id="e13-06"></a>

### E13-06: Generational Config Diff: Qwen3-Omni vs. Qwen2.5-Omni

**Type and Difficulty**: Configuration Specimen Audit · ★☆☆☆ (Tier 1) | **CLI**: `python3 scripts/omni_lab.py run V3-E13-06 --trace`

**Problem**: Parse in-repo specimens `01_qwen3_omni_config.json` and `02_qwen2_5_omni_config.json` to verify generational changes across `mrope_section`, `interleaved`, sparse MoE expert counts, and AuT `n_window`.

$$
\Delta_{\mathrm{cfg}} = \bigl(\text{mrope\_section},\ \text{interleaved},\ (E, k),\ n_{\mathrm{window}}\bigr)_{\mathrm{v3}} - (\cdot)_{\mathrm{v2.5}} \tag{S13-6}
$$

Here, $\Delta_{\mathrm{cfg}}$ denotes the structural diff from `Qwen2.5-Omni` to `Qwen3-Omni` across 3D rotary channel allocation, interleaved low-frequency routing, sparse expert tuple $(E, k)$, and streaming local window $n_{\mathrm{window}}$.

<details>
<summary>Worked Solution and Numerical Verification</summary>

Verified diffs: `mrope_section` shifts from `[16, 24, 24]` to **`[24, 20, 20]`**; `interleaved` flips from `false` to **`true`**; Thinker moves to **`128` experts / Top-`8`**; AuT `n_window` shrinks from **`100`** to **`50`** to lower streaming startup wait.

</details>

**Common Pitfall**: Running `Qwen3-Omni` with legacy contiguous TMRoPE code while ignoring `interleaved: true` causes silent long-clip audio-video drift.

---

<a id="e13-07"></a>

### E13-07: Audio-Tower Bridge Diff: Audio Flamingo 3 vs. Qwen2-Audio-7B

**Type and Difficulty**: Configuration Specimen Audit · ★★☆☆ (Tier 2) | **CLI**: `python3 scripts/omni_lab.py run V3-E13-07 --trace`

**Problem**: Parse `10_audio_flamingo_3_config.json` and `11_qwen2_audio_7b_config.json` to compare audio-tower hidden width, LLM hidden width, maximum context window, and vocabulary size.

$$
d_{\mathrm{aud}} \xrightarrow{\mathrm{Projector}} d_{\mathrm{llm}}, \qquad R_{\mathrm{ctx}} = \frac{L_{\max}^{(\mathrm{AF3})}}{L_{\max}^{(\mathrm{Q2A})}} = \frac{32{,}768}{8{,}192} = 4.0 \tag{S13-7}
$$

Here, $d_{\mathrm{aud}}$ and $d_{\mathrm{llm}}$ denote audio encoder and language backbone widths, $R_{\mathrm{ctx}}$ denotes the context-length expansion ratio, and $L_{\max}$ denotes maximum position length.

<details>
<summary>Worked Solution and Numerical Verification</summary>

Both specimens bridge **`1,280 -> 3,584`** (`same_audio_encoder_dim = true`). Audio Flamingo 3 extends the context window **`4.0×`** to `32,768`, with vocabularies of **`151,672`** (AF3) versus **`156,032`** (Qwen2-Audio-7B).

</details>

**Common Pitfall**: Hardcoding `audio_config.d_model` crashes when parsing Audio Flamingo 3, which stores encoder width under `hidden_size`.

---

<a id="e13-08"></a>

### E13-08: MiMo-Audio-7B Config Audit for `group_size=4` Folding

**Type and Difficulty**: Configuration Specimen Audit · ★★☆☆ (Tier 2) | **CLI**: `python3 scripts/omni_lab.py run V3-E13-08 --trace`

**Problem**: Parse `15_mimo_audio_7b_config.json` to inspect `group_size`, `hidden_size`, `vocab_size`, and the local-transformer flag, then compute the effective backbone frame rate after folding `25 Hz` codebooks.

$$
f_{\mathrm{llm}} = \frac{f_{\mathrm{codec}}}{G} = \frac{25.0}{4} = 6.25\ \mathrm{Hz} \tag{S13-8}
$$

Here, $f_{\mathrm{llm}}$ denotes the effective frame rate entering the language backbone, $f_{\mathrm{codec}} = 25.0\ \mathrm{Hz}$ is the upstream discrete audio rate, and $G$ denotes `group_size`.

<details>
<summary>Worked Solution and Numerical Verification</summary>

Specimen `#15` reports `group_size = 4`, `hidden_size = 4,096`, `vocab_size = 151,680`, and `add_input_local_transformer = true`, folding 25 Hz audio codebooks down to **`6.25 Hz`** at the LLM input.

</details>

**Common Pitfall**: Treating the tokenizer's nominal `131K` limit as a verified audio window overlooks the backbone's native `8,192` position ceiling.

---

<a id="e13-09"></a>

### E13-09: Three-Specimen Comparison: Step-Audio-2-Mini, Kimi-Audio-7B, and Fun-Audio-Chat-8B

**Type and Difficulty**: Cross-Specimen Audit · ★★☆☆ (Tier 2) | **CLI**: `python3 scripts/omni_lab.py run V3-E13-09 --trace`

**Problem**: Compare hidden width, vocabulary size, Kimi's dedicated audio output vocabulary, and the context-length expansion ratio of Fun-Audio-Chat-8B over Step-Audio-2-Mini across specimens `#13`, `#14`, and `#17`.

$$
R_{\mathrm{fun/step}} = \frac{L_{\max}^{(\mathrm{Fun})}}{L_{\max}^{(\mathrm{Step2})}} = \frac{262{,}144}{16{,}384} = 16.0 \tag{S13-9}
$$

Here, $R_{\mathrm{fun/step}}$ denotes the maximum context ratio between the two models, and $L_{\max}$ denotes each config's `max_position_embeddings`.

<details>
<summary>Worked Solution and Numerical Verification</summary>

Hidden width and vocabulary sizes read: Step-Audio-2-Mini `3,584 / 158,720` (`max_pos = 16,384`), Kimi-Audio-7B `3,584 / 168,448` (plus `kimia_audio_output_vocab = 16,896`), and Fun-Audio-Chat-8B `4,096 / 151,936` (`max_pos = 262,144`, exactly **`16.0×`** Step-Audio-2-Mini).

</details>

**Common Pitfall**: Treating Kimi-Audio-7B's `168,448` vocabulary as pure text ignores its separate `16,896`-slot audio output head.

---

<a id="e13-10"></a>

### E13-10: `masked_scatter` Slot Identity and 4-Stage Multi-Turn KV Length Ledger

**Type and Difficulty**: Tensor Indexing Verification · ★★★☆ (Tier 3) | **CLI**: `python3 scripts/omni_lab.py run V3-E13-10 --trace`

**Problem**: Apply `masked_scatter` to a length-8 sequence holding 4 audio placeholders (`-1`), verifying audio copy error and zero text overwrite. Then accumulate 4-stage KV increments `(13, 6, 5, 8)`.

$$
\mathbf{H}_{\mathrm{merged}}[i] = \begin{cases} \mathbf{E}_{\mathrm{aud}}[\mathrm{rank}(i)], & M_i = 1 \\ \mathbf{E}_{\mathrm{txt}}[i], & M_i = 0 \end{cases}, \qquad L_{\mathrm{KV}}^{(s)} = \sum_{r=1}^{s} \Delta L_r \tag{S13-10}
$$

Here, $\mathbf{H}_{\mathrm{merged}}$ denotes the merged input embeddings, $\mathbf{E}_{\mathrm{aud}}$ and $\mathbf{E}_{\mathrm{txt}}$ denote audio and text embedding tables, $M_i$ denotes the audio placeholder mask, $L_{\mathrm{KV}}^{(s)}$ denotes cumulative KV length after stage $s$, and $\Delta L_r$ denotes tokens added in stage $r$.

<details>
<summary>Worked Solution and Numerical Verification</summary>

All `4` audio slots copy with maximum error **`0.0`**, and non-audio text slots exhibit **`0.0`** mutation. Cumulative KV lengths across the 4 stages track **`[13, 19, 24, 32]`**, ending at **`32`**.

</details>

**Common Pitfall**: Failing to match the exact count of audio encoder output frames to placeholder tokens causes `masked_scatter` to silently truncate features or throw an out-of-bounds crash.

---

<a id="e13-11"></a>

### E13-11: Spatial AuT FOA 4-Channel Early Fusion and 3D Position Budget

**Type and Difficulty**: Spatial Audio Sequence Budgeting · ★★★★ (Tier 4) | **CLI**: `python3 scripts/omni_lab.py run V3-E13-11 --trace`

**Problem**: For `10.0 s` of 4-channel First-Order Ambisonics (FOA) audio at a `12.5 Hz` backbone rate, compare token counts and compression ratio for early fusion versus naive 4-channel concatenation, then find the next-turn TMRoPE start ID.

$$
N_{\mathrm{fused}} = f_r D, \qquad N_{\mathrm{naive}} = C f_r D, \qquad R_{\mathrm{comp}} = \frac{N_{\mathrm{naive}}}{N_{\mathrm{fused}}} = C \tag{S13-11}
$$

Here, $N_{\mathrm{fused}}$ and $N_{\mathrm{naive}}$ denote token counts under early fusion and naive concatenation, $R_{\mathrm{comp}}$ denotes the compression ratio, $C = 4$ is the FOA channel count, $f_r = 12.5\ \mathrm{Hz}$ is the backbone rate, and $D = 10.0\ \mathrm{s}$ is duration.

<details>
<summary>Worked Solution and Numerical Verification</summary>

Early fusion consumes only **`125`** tokens versus **`500`** for naive concatenation, giving a **`4.0×`** reduction. Because fused frames occupy zero-based positions `0..124`, the next-turn injective TMRoPE origin is **`125`**.

</details>

**Common Pitfall**: Concatenating four spatial channels serially into Thinker quadruples KV VRAM while breaking same-frame inter-channel phase alignment.

---

## Supplementary Notes for End-of-Chapter Review Questions

<details>
<summary>Expand supplementary notes (parameter-sweep and standalone review hints)</summary>

- **`q-e13-01` (Per-token and `15 min` pure-audio KV across two Qwen-Omni generations)**: `Qwen3-Omni` (`48L`, `4` KV heads, explicit `head_dim = 128`, BF16) uses $2\times 48\times 4\times 128\times 2 = \mathbf{96\ \mathrm{KiB/tok}}$, so `15 min` at `12.5 Hz` (`11,250` tokens) takes **`1,054.69 MiB`**. `Qwen2.5-Omni` (`28L`, `4` KV heads, $3584/28 = 128$, BF16) uses **`56 KiB/tok`**, so `15 min` at `25 Hz` (`22,500` tokens) takes **`1,230.47 MiB`**. The pure-audio KV ratio is $(96\times 12.5)/(56\times 25) = \mathbf{6/7 \approx 0.8571}$, meaning `Qwen3` saves **`14.29%`** KV memory despite having more layers.
- **`q-e13-02` (Three production config triage fixes)**: (1) `Qwen3-Omni` answers off-topic when a script reuses `Qwen2.5`'s `<|AUDIO|>` (`audio_token_index: 151646`) instead of `audio_token_id: 151675` (`<|audio_pad|>`), silently dropping audio features; switch to the official `processor.apply_chat_template`. (2) `Audio Flamingo 3` runs `7×` slower because specimen `#10` ships with `text_config.use_cache: false` and `dtype: float32`; override explicitly with `use_cache=True, torch_dtype=torch.bfloat16`. (3) `Kimi-Audio-7B` fails with `Unrecognized model` because specimen `#14` omits top-level `model_type` and relies on `auto_map`; load with `from_pretrained(..., trust_remote_code=True)`.
- **`q-e13-03` (Refuting two `MiMo-Audio` review errors)**: (1) The `32:1` fold yields `1,024×` savings only relative to fully flattened `25 Hz × 8-RVQ` (`200 tok/s`). Against `Qwen2.5-Omni`'s `25 Hz` frame-level features, folding by $P = 4$ cuts quadratic attention by $4^2 = \mathbf{16\times}$, not `1,024×`. (2) Specimen `#15` caps native backbone positions at `max_position_embeddings = 8,192` (~`21.8 min` at `6.25 Hz`); the `131,072` field in `tokenizer_config.json` does not validate 5-hour single-clip audio inference.
- **`q-e13-04` (Vocabulary slots and `Step-Audio 2` `1:1` mixing)**: Over the `152,064`-token `Qwen2.5-7B` base, `Step-Audio-2-mini` (`158,720`) adds **`+6,656`** audio slots, while `Kimi-Audio-7B` (`168,448`) adds **`+16,384`** input slots plus `kimia_audio_output_vocab = 16,896` and `512` control tokens. `Step-Audio 2` enforces a `1:1` Stage-2 mix (`128B` text + `128B` audio) so vocabulary-expansion gradients do not erode text fluency, while freezing the audio encoder prevents acoustic representation drift.
- **`q-e13-05` (`1×A800-80GB` 12-stream `8 min` QA capacity)**: Full BF16 weights (~`70 GiB`) plus `4–6 GiB` transient activations leave under `6 GiB` free, whereas 12 streams of `8 min` audio at `12.5 Hz` need $12\times 480\times 12.5\times 96\ \mathrm{KiB} = \mathbf{6.75\ \mathrm{GiB}}$ of KV cache—guaranteed OOM. Apply two fixes together: (1) call `disable_talker()` for text-only QA to reclaim ~`10 GiB`; (2) quantize Thinker with **`W4A16 Marlin`** to shrink weights to ~`19.5 GiB` (`> 54 GiB` headroom), avoiding native FP8 because Ampere `sm_80` lacks native FP8 tensor cores.
- **`q-e13-06` (`45 min` podcast second-level localization critique)**: `Audio Flamingo Next`'s public window caps around `30 min` and requires chunking; `Qwen3.5-Omni` targets hour-scale video understanding. Closed-source `Gemini 1.5/2.5` million-token windows can fit `45 min` (~`86k` audio tokens) in one pass, yet fitting an entire clip does not guarantee second-level boundary accuracy. Long-range attention dilution, RoPE scaling, and sparse frame-level supervision still induce timestamp drift, requiring measured IoU benchmarks or external acoustic segmentation checks.

</details>
