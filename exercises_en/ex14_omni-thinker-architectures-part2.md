# Standalone Solutions · Chapter 14 · Dissecting Omni-Modal Understanding Backbones (Part 2): Edge-Lightweight, Anti-Forgetting Isolation, and Single-Stream Evolution

🌐 [简体中文](../exercises/ex14_omni-thinker-architectures-part2.md) ｜ **English**

> This booklet belongs to *Vol. 7 · Standalone Exercise Solutions* and accompanies [Chapter 14 · Dissecting Omni-Modal Understanding Backbones (Part 2): Edge-Lightweight, Anti-Forgetting Isolation, and Single-Stream Evolution](../chapters_en/14_omni-thinker-architectures-part2.md). It covers all **11** zero-GPU exercises (`E14-01`–`E14-11`) with independent equation numbering (`S14-k`), verified against edge config specimens and `omni_lab.py`.

| Exercise | Core Topic | Difficulty | CLI Route | Section |
| :--- | :--- | :---: | :--- | :--- |
| [`E14-01`](#e14-01) | GLM-4-Voice `13:26` interleaving and 175 bps startup buffer | ★☆☆☆ | `E06-06` | §14.5 |
| [`E14-02`](#e14-02) | Step-Audio `2:3` dual-codebook harmonic alignment and total bitrate | ★★☆☆ | `E06-07` | §14.5 |
| [`E14-03`](#e14-03) | Strictly causal Code2Wav upsampling vs. sliding-window DiT lookahead | ★★★★ | `E06-15` | §14.2 |
| [`E14-04`](#e14-04) | ARIA adaptive interleaving vs. fixed `1:2` robustness | ★★★★ | `E06-17` | §14.5 |
| [`E14-05`](#e14-05) | Multi-constraint omni-model selection audit (four workloads) | ★★★★ | `E06-18` | §14.8 |
| [`E14-06`](#e14-06) | MiniCPM-o 4.5 config audit for streaming chunks and pooling | ★☆☆☆ | `V3-E14-06` | §14.2 |
| [`E14-07`](#e14-07) | Phi-4-Multimodal large-vocabulary edge VRAM ledger | ★☆☆☆ | `V3-E14-07` | §14.3 |
| [`E14-08`](#e14-08) | Config diff: Voxtral-Mini 3B offline vs. 4B realtime | ★★☆☆ | `V3-E14-08` | §14.7 |
| [`E14-09`](#e14-09) | Edge 3B/4B/8B INT4 vs. BF16 footprint and bandwidth decode ceilings | ★★☆☆ | `V3-E14-09` | §14.4 |
| [`E14-10`](#e14-10) | MoLoRA modality-isolated low-rank adapters and zero text drift | ★★★☆ | `V3-E14-10` | §14.3 |
| [`E14-11`](#e14-11) | Decoupled `head_dim=128` GQA KV ledger (audio-only vs. video) | ★★★★ | `V3-E14-11` | §14.8 |

### Chapter Review Questions ↔ Workbook CLI Solutions

| Chapter Anchor | Solution ID | Mapping and Notes |
| :---: | :---: | :--- |
| [`q-e14-01`](../chapters_en/14_omni-thinker-architectures-part2.md#q-e14-01) | [`E14-06`](#e14-06) | Extends `MiniCPM-o 4.5` TDM tokens/s, `9.23 min` cap, and lookahead check; see end notes |
| [`q-e14-02`](../chapters_en/14_omni-thinker-architectures-part2.md#q-e14-02) | [`E14-07`](#e14-07) / [`E14-10`](#e14-10) | Contrasts `Phi-4` $\alpha/r = 2.0$ vs. `AF3` $0.25$ and two-stage unfreezing; see end notes |
| [`q-e14-03`](../chapters_en/14_omni-thinker-architectures-part2.md#q-e14-03) | [`E14-08`](#e14-08) | Extends `Voxtral` `40 min` offline cap, `750 / 8192` windows, and `832 MiB` ceiling; see end notes |
| [`q-e14-04`](../chapters_en/14_omni-thinker-architectures-part2.md#q-e14-04) | [`E14-10`](#e14-10) | Four-dimensional trade-off across three anti-speech-tax paths; see end notes |
| [`q-e14-05`](../chapters_en/14_omni-thinker-architectures-part2.md#q-e14-05) | [`E14-09`](#e14-09) (related) | Standalone `3 GiB NPU + 12 GiB RAM` smartphone partitioning problem; see end notes |
| [`q-e14-06`](../chapters_en/14_omni-thinker-architectures-part2.md#q-e14-06) | [`E14-05`](#e14-05) | 15-model selection practicum across three enterprise projects; see end notes |

---

<a id="e14-01"></a>

### E14-01: GLM-4-Voice `13:26` Interleaving Schedule and 175 bps Startup Buffer

**Type and Difficulty**: Hand Derivation and Verification · ★☆☆☆ (Tier 1) | **CLI**: `python3 scripts/omni_lab.py run E06-06 --trace`

**Problem**: Given $f_r = 12.5\ \mathrm{Hz}$ and $V_a = 16{,}384$, schedule `26` text and `52` speech tokens under `13:26` interleaving. Find bits per token, bitrate, total steps, global step of the 10th speech token, and startup audio buffer duration.

$$
B_{\mathrm{tok}} = \log_2 V_a, \qquad R_{\mathrm{bit}} = f_r B_{\mathrm{tok}}, \qquad s_{\mathrm{start}}(k) = N_{\mathrm{txt,1}} + k \tag{S14-1}
$$

Here, $B_{\mathrm{tok}}$ denotes bits per speech token, $R_{\mathrm{bit}}$ denotes audio bitrate (`bps`), $s_{\mathrm{start}}(k)$ denotes the global step of the $k$-th speech token, $V_a = 16{,}384$ is codebook size, $f_r = 12.5\ \mathrm{Hz}$ is frame rate, $N_{\mathrm{txt,1}} = 13$ is the first text block size, and $k = 10$ is the startup buffer length.

<details>
<summary>Worked Solution and Numerical Verification</summary>

Each token encodes **`14 bits`**, yielding **`175.0 bps`** over **`78`** total steps. The 10th speech token arrives at global step **`23`**, requiring only an **`800.0 ms`** startup buffer rather than waiting for the full `2,080.0 ms` block.

</details>

**Common Pitfall**: Treating the entire `26`-token speech block as the playback threshold ignores that the streaming vocoder begins emitting audio after `10` buffered tokens.

---

<a id="e14-02"></a>

### E14-02: Step-Audio `2:3` Dual-Codebook Harmonic Alignment and Total Bitrate

**Type and Difficulty**: Hand Derivation and Verification · ★★☆☆ (Tier 2) | **CLI**: `python3 scripts/omni_lab.py run E06-07 --trace`

**Problem**: A linguistic stream (exact $50/3\ \mathrm{Hz}$, nominal `16.7 Hz`, $V_1 = 1{,}024$) and a semantic stream (`25 Hz`, $V_2 = 4{,}096$) interleave at `2:3`. Compute block period, drift, nominal merged token rate, and exact versus nominal total bitrate.

$$
T_{\mathrm{blk}} = \frac{2}{50/3} = \frac{3}{25} = 0.12\ \mathrm{s}, \qquad R_{\mathrm{tot}} = f_1 \log_2 V_1 + f_2 \log_2 V_2 \tag{S14-2}
$$

Here, $T_{\mathrm{blk}}$ denotes the interleaved block period, $R_{\mathrm{tot}}$ denotes combined dual-stream bitrate, $f_1$ and $f_2$ denote the two frame rates, and $V_1, V_2$ denote their respective codebook sizes.

<details>
<summary>Worked Solution and Numerical Verification</summary>

Both streams span exactly **`120.0 ms`** per block with **`0.0 ms`** drift. The nominal merged rate is **`41.7 tok/s`**, and total bitrate is **`466.67 bps`** exact (**`467.0 bps`** nominal).

</details>

**Common Pitfall**: Computing block periods from the rounded `16.7 Hz` figure invents phantom drift by ignoring the exact rational rate $50/3\ \mathrm{Hz}$.

---

<a id="e14-03"></a>

### E14-03: Strictly Causal Code2Wav Upsampling vs. Sliding-Window DiT Lookahead

**Type and Difficulty**: Vocoder Latency Accounting · ★★★★ (Tier 4) | **CLI**: `python3 scripts/omni_lab.py run E06-15 --trace`

**Problem**: Compute total upsampling factor, sample rate, and first-frame latency for Code2Wav mapping `12.5 Hz` through strides `[8, 5, 4, 3]` and `[2, 2]`. Compare against a `50 Hz` sliding-window DiT (block size `24`, `2` past blocks, `1` lookahead block) on receptive field and first-block wait.

$$
U_{\mathrm{tot}} = \prod_{i} s_i, \qquad f_s = f_r U_{\mathrm{tot}}, \qquad L_{\mathrm{DiT}} = \frac{(1 + B_{\mathrm{look}}) C_{\mathrm{blk}}}{f_{\mathrm{in}}} \tag{S14-3}
$$

Here, $U_{\mathrm{tot}}$ denotes total upsampling factor, $s_i$ denotes each stage stride, $f_s$ denotes output sample rate, $f_r = 12.5\ \mathrm{Hz}$ is codebook rate, $L_{\mathrm{DiT}}$ denotes first-block DiT latency, $B_{\mathrm{look}} = 1$ is lookahead blocks, $C_{\mathrm{blk}} = 24$ is block length, and $f_{\mathrm{in}} = 50\ \mathrm{Hz}$ is input rate.

<details>
<summary>Worked Solution and Numerical Verification</summary>

Code2Wav upsamples by **`1,920×`** to **`24,000.0 Hz`** and plays the first frame in **`80.0 ms`** with zero lookahead. The sliding-window DiT spans a **`4`**-block receptive field and must buffer current plus lookahead (`48` tokens), incurring **`960.0 ms`** first-block wait.

</details>

**Common Pitfall**: Omitting the `1`-block future lookahead when pricing sliding-window DiT startup latency undercounts delay by a full `480 ms`.

---

<a id="e14-04"></a>

### E14-04: ARIA Adaptive Interleaving vs. Fixed `1:2` Interleaving Robustness

**Type and Difficulty**: Scheduling Invariant Analysis · ★★★★ (Tier 4) | **CLI**: `python3 scripts/omni_lab.py run E06-17 --trace`

**Problem**: Compare ARIA against fixed `1:2` interleaving on speech overshoot and trailing end-of-utterance speech queue across a digit-dense stream (`40` text / `50` speech, $R = 1.25$) and a slow expressive stream (`20` text / `85` speech, $R = 4.25$).

$$
\text{emit speech iff}\quad \frac{N_{\mathrm{sp}} + 1}{N_{\mathrm{txt}}} \le R_{\mathrm{global}}, \qquad \Delta_{\mathrm{over}} = \max\!\left(0,\ \frac{N_{\mathrm{sp}}}{N_{\mathrm{txt}}} - R_{\mathrm{global}}\right) \tag{S14-4}
$$

Here, $N_{\mathrm{sp}}$ and $N_{\mathrm{txt}}$ denote emitted speech and text token counts, $R_{\mathrm{global}}$ denotes the target speech-to-text ratio, and $\Delta_{\mathrm{over}}$ denotes speech overshoot.

<details>
<summary>Worked Solution and Numerical Verification</summary>

On the digit-dense stream, ARIA keeps overshoot at **`0.0`** while fixed `1:2` overshoots by **`+0.75`**. On the slow expressive stream, fixed `1:2` leaves a **`47`**-frame trailing queue at sentence end, whereas ARIA trims it to **`5`** frames.

</details>

**Common Pitfall**: Applying rigid `1:2` interleaving to dense numeric strings or slow recitation triggers severe speech run-ahead or long end-of-sentence tail latency.

---

<a id="e14-05"></a>

### E14-05: Multi-Constraint Omni-Modal Architecture Selection Audit

**Type and Difficulty**: System Architecture Selection · ★★★★ (Tier 4) | **CLI**: `python3 scripts/omni_lab.py run E06-18 --trace`

**Problem**: Among `MiniCPM-o-4.5`, `Qwen3-Omni-30B-A3B`, `Qwen3.5-Omni-Flash-API`, `Gemma-4-E4B`, and `Qwen2.5-Omni-3B`, select the unique feasible architecture for: (1) laptop edge ($\le 12\ \mathrm{GiB}, \le 500\ \mathrm{ms}$); (2) single-GPU self-hosted ($\le 80\ \mathrm{GiB}, \le 250\ \mathrm{ms}$); (3) 10-hour analysis (API allowed); and (4) edge short-command transcription ($\le 8\ \mathrm{GiB}$, text output only).

$$
\mathcal{F} = \left\{m \in \mathcal{M} \;\middle|\; V_m \le V_{\max} \land \mathrm{TTFA}_m \le L_{\max} \land H_m \ge H_{\min} \land \mathrm{Lic}_m \land \mathrm{Spk}_m\right\} \tag{S14-5}
$$

Here, $\mathcal{F}$ denotes the feasible set, $\mathcal{M}$ denotes candidates, $V_m, \mathrm{TTFA}_m, H_m$ denote model VRAM, latency, and duration cap, $V_{\max}, L_{\max}, H_{\min}$ denote workload limits, and $\mathrm{Lic}_m, \mathrm{Spk}_m$ denote license and speech-output gates.

<details>
<summary>Worked Solution and Numerical Verification</summary>

Filtering all constraints leaves one unique match per profile: (1) **`MiniCPM-o-4.5`**; (2) **`Qwen3-Omni-30B-A3B`**; (3) **`Qwen3.5-Omni-Flash-API`**; (4) **`Gemma-4-E4B`**. `Qwen2.5-Omni-3B` fails both its `650 ms` latency and non-commercial license constraints.

</details>

**Common Pitfall**: Selecting `Qwen2.5-Omni-3B` purely because it fits in VRAM overlooks its latency ceiling and licensing restrictions.

---

<a id="e14-06"></a>

### E14-06: MiniCPM-o 4.5 Config Audit for Streaming Chunks and Pooling

**Type and Difficulty**: Edge Configuration Audit · ★☆☆☆ (Tier 1) | **CLI**: `python3 scripts/omni_lab.py run V3-E14-06 --trace`

**Problem**: Parse `05_minicpm_o_4_5_config.json` to extract `audio_chunk_length`, `audio_pool_step`, audio encoder layer count, and Mel dimension, then compute audio tokens emitted per `1 s` slice.

$$
N_{\mathrm{tok/s}} = \frac{f_{\mathrm{mel}}}{2 \cdot s_{\mathrm{pool}}} \cdot T_{\mathrm{chunk}} = \frac{100}{2 \times 5} \times 1.0 = 10 \tag{S14-6}
$$

Here, $N_{\mathrm{tok/s}}$ denotes audio tokens per slice, $f_{\mathrm{mel}} = 100\ \mathrm{Hz}$ is the Mel frame rate, $s_{\mathrm{pool}} = 5$ is the pooling stride, and $T_{\mathrm{chunk}} = 1.0\ \mathrm{s}$ is the slice duration.

<details>
<summary>Worked Solution and Numerical Verification</summary>

Specimen `#05` specifies a `24`-layer, `80`-Mel encoder. Combining the front-end `2×` convolution stride with `5×` pooling emits exactly **`10 tok/s`** into the backbone.

</details>

**Common Pitfall**: Omitting the stride-2 second convolution in the Whisper front end erroneously doubles the calculated rate to `20 tok/s`.

---

<a id="e14-07"></a>

### E14-07: Phi-4-Multimodal Large-Vocabulary Edge VRAM Ledger

**Type and Difficulty**: Edge Memory Budgeting · ★☆☆☆ (Tier 1) | **CLI**: `python3 scripts/omni_lab.py run V3-E14-07 --trace`

**Problem**: Parse `06_phi4_multimodal_config.json` and compute token embedding parameters (in `M`) plus BF16 static memory (in `MiB`) from `vocab_size` and `hidden_size`.

$$
N_{\mathrm{emb}} = V d, \qquad M_{\mathrm{emb}}^{\mathrm{BF16}} = \frac{2 V d}{2^{20}}\ \mathrm{MiB} \tag{S14-7}
$$

Here, $N_{\mathrm{emb}}$ denotes embedding parameter count, $M_{\mathrm{emb}}^{\mathrm{BF16}}$ denotes BF16 static memory, $V = 200{,}064$ is vocabulary size, and $d = 3{,}072$ is hidden dimension at `2 B` per parameter.

<details>
<summary>Worked Solution and Numerical Verification</summary>

The embedding table holds **`614.5966 M`** parameters and occupies **`1,172.25 MiB`** (~`1.14 GiB`) in BF16, illustrating why large edge vocabularies benefit from sharding or host-RAM offloading.

</details>

**Common Pitfall**: Dividing by decimal `10^6` instead of binary `2^20` when converting bytes to `MiB` introduces a `4.86%` systematic error.

---

<a id="e14-08"></a>

### E14-08: Config Diff: Voxtral-Mini 3B Offline vs. 4B Realtime

**Type and Difficulty**: Configuration Cross-Check · ★★☆☆ (Tier 2) | **CLI**: `python3 scripts/omni_lab.py run V3-E14-08 --trace`

**Problem**: Compare `07_voxtral_mini_3b_2507_config.json` and `18_voxtral_mini_4b_realtime_2602_config.json` across text depth, audio attention heads, text vocabulary parity, and newly introduced realtime delay fields.

$$
\Delta_{\mathrm{vox}} = \bigl(L_{\mathrm{txt}},\ H_{\mathrm{aud}},\ d_{\mathrm{delay}}\bigr)_{\mathrm{4B\text{-}RT}} - \bigl(L_{\mathrm{txt}},\ H_{\mathrm{aud}},\ 0\bigr)_{\mathrm{3B\text{-}Off}} \tag{S14-8}
$$

Here, $\Delta_{\mathrm{vox}}$ denotes the structural diff from offline to realtime, $L_{\mathrm{txt}}$ denotes text layer depth, $H_{\mathrm{aud}}$ denotes audio attention heads, and $d_{\mathrm{delay}}$ denotes the explicit streaming delay control.

<details>
<summary>Worked Solution and Numerical Verification</summary>

The 4B realtime edition trims text depth from **`30`** to **`26`** layers for faster decoding, expands audio heads from **`20`** to **`32`** for richer streaming encoding, and adds **`default_num_delay_tokens = 6`** while keeping the text vocabulary and tokenizer identical.

</details>

**Common Pitfall**: Assuming a 4B model must be deeper than a 3B model overlooks the realtime redesign that trades depth for width plus an explicit delay buffer.

---

<a id="e14-09"></a>

### E14-09: Edge 3B, 4B, and 8B INT4 vs. BF16 Weight Footprint and Bandwidth Decode Ceilings

**Type and Difficulty**: Roofline Bandwidth Accounting · ★★☆☆ (Tier 2) | **CLI**: `python3 scripts/omni_lab.py run V3-E14-09 --trace`

**Problem**: On `100 GB/s` edge memory bandwidth (`2.0 B/param` for BF16, `0.55 B/param` for INT4 with group scales; CLI prices decimal `10^9 B`), compute weight footprints and single-stream decode ceilings (`tok/s`) for `3B`, `4B`, and `8B` models, then judge whether `8B` INT4 fits inside `8 GiB` edge RAM.

$$
M_{\mathrm{wt}} = N_{\mathrm{param}} b_{\mathrm{eff}}, \qquad \mathrm{TPS}_{\max} = \frac{\mathrm{BW}}{M_{\mathrm{wt}}} \tag{S14-9}
$$

Here, $M_{\mathrm{wt}}$ denotes weight footprint, $\mathrm{TPS}_{\max}$ denotes the single-stream memory-bandwidth ceiling, $N_{\mathrm{param}}$ denotes parameter count, $b_{\mathrm{eff}} \in \{2.0, 0.55\}\ \mathrm{B}$ denotes effective bytes per parameter, and $\mathrm{BW} = 100\ \mathrm{GB/s}$ is memory bandwidth.

<details>
<summary>Worked Solution and Numerical Verification</summary>

| Scale | BF16 (`10^9 B`) | BF16 Ceiling (tok/s) | INT4 (`10^9 B`) | INT4 Ceiling (tok/s) |
| :--- | :---: | :---: | :---: | :---: |
| `3B` | `6.00` (`5.59 GiB`) | `16.67` | `1.65` (`1.54 GiB`) | `60.61` |
| `4B` | `8.00` (`7.45 GiB`) | `12.50` | `2.20` (`2.05 GiB`) | `45.45` |
| `8B` | `16.00` (`14.90 GiB`) | `6.25` | `4.40` (`4.10 GiB`) | `22.73` |

At `4.10 GiB < 8 GiB`, `8B` INT4 fits cleanly on an edge device with generous headroom for KV caches and audio front ends.

</details>

**Common Pitfall**: Pricing INT4 at a bare `0.50 B/param` omits group scale and zero-point metadata, which adds roughly `+10%` footprint.

---

<a id="e14-10"></a>

### E14-10: MoLoRA Modality-Isolated Low-Rank Adapters and Zero Text Drift Verification

**Type and Difficulty**: Forward Gating Verification · ★★★☆ (Tier 3) | **CLI**: `python3 scripts/omni_lab.py run V3-E14-10 --trace`

**Problem**: In a MoLoRA layer ($d = 8, r = 2$, scale `1.0`) with a frozen base, set gate $g = 0$ on text tokens and $g = 1$ on audio tokens. Verify maximum text output drift and audio adaptation delta.

$$
\mathbf{y}_i = \mathbf{x}_i \mathbf{W}_{\mathrm{base}}^\top + g_i \frac{\alpha}{r}\,\mathbf{x}_i \mathbf{A}_{\mathrm{aud}}^\top \mathbf{B}_{\mathrm{aud}}^\top \tag{S14-10}
$$

Here, $\mathbf{x}_i$ and $\mathbf{y}_i$ denote token $i$'s input and output vectors, $\mathbf{W}_{\mathrm{base}}$ denotes frozen base weights, $\mathbf{A}_{\mathrm{aud}}, \mathbf{B}_{\mathrm{aud}}$ denote audio low-rank matrices, $\alpha$ and $r$ denote LoRA scaling numerator and rank ($\alpha/r = 1.0$), and $g_i \in \{0, 1\}$ is the per-token modality gate.

<details>
<summary>Worked Solution and Numerical Verification</summary>

Measured maximum text-branch output drift is strictly **`0.0`** (zero speech tax), while the audio branch applies an active delta of **`1.099702`**.

</details>

**Common Pitfall**: Using a batch-level scalar gate instead of a per-token mask in mixed multimodal batches leaks audio LoRA updates onto co-batched text prompts.

---

<a id="e14-11"></a>

### E14-11: Decoupled `head_dim=128` GQA KV Ledger (10-Minute Pure Audio vs. Video)

**Type and Difficulty**: Memory Capacity Modeling · ★★★★ (Tier 4) | **CLI**: `python3 scripts/omni_lab.py run V3-E14-11 --trace`

**Problem**: For a 48-layer, 4-KV-head backbone with explicit decoupled `head_dim = 128` (BF16), compute KV bytes per token, `10 min` pure-audio KV (`12.5 Hz`), and total KV plus inflation multiplier when adding `2 fps × 256` video.

$$
B_{\mathrm{tok}} = 2 L H_{\mathrm{kv}} d_{\mathrm{head}} b, \qquad M_{\mathrm{tot}} = \bigl(f_a D + f_v K_v D\bigr) B_{\mathrm{tok}} \tag{S14-11}
$$

Here, $B_{\mathrm{tok}}$ denotes KV bytes per token, $M_{\mathrm{tot}}$ denotes total KV VRAM, $L = 48, H_{\mathrm{kv}} = 4, d_{\mathrm{head}} = 128, b = 2\ \mathrm{B}$ define layer geometry and BF16 size, and $f_a = 12.5\ \mathrm{Hz}, f_v = 2\ \mathrm{fps}, K_v = 256, D = 600\ \mathrm{s}$ define stream rates and duration.

<details>
<summary>Worked Solution and Numerical Verification</summary>

Each token occupies **`98,304 B`** (`96 KiB`). Ten minutes of audio (`7,500` tokens) takes **`703.125 MiB`**, while adding `307,200` video tokens drives total KV to **`28.8116 GiB`**—a **`41.96×`** surge.

</details>

**Common Pitfall**: Ignoring an explicit `head_dim = 128` and computing `hidden_size / H_q = 64` cuts estimated KV memory in half.

---

## Supplementary Notes for End-of-Chapter Review Questions

<details>
<summary>Expand supplementary notes (parameter-sweep and standalone review hints)</summary>

- **`q-e14-01` (`MiniCPM-o 4.5` TDM per-second budget and lookahead)**: (1) Audio emits `100/(2×5) = 10 tok/s`; adding `1 Hz` vision (`query_num = 64`) totals **`74 tok/s`** of net media tokens per second (excluding a few control tokens). (2) Native `max_position_embeddings = 40,960` holds at most $40{,}960 / 74 \approx 553.5\ \mathrm{s} \approx \mathbf{9.23\ \mathrm{min}}$ of continuous audio-video. (3) Because `tts_config.s3_stream_prelook_size = 3` explicitly reads `3` future tokens ahead, Evaluation Red Line 3 bars labeling it "zero-lookahead strictly causal streaming."
- **`q-e14-02` (`Phi-4-Multimodal` LoRA scaling and two-stage isolation)**: `Phi-4`'s `speech_lora` sets $\alpha/r = 640/320 = \mathbf{2.0}$, which is **`8.0×`** larger than `AF3`'s `think/` LoRA at $16/64 = \mathbf{0.25}$. Freezing both the text base and $\text{LoRA}_A$ in Stage 1 while training only the causal Conformer and projector prevents early acoustic noise from warping a high-rank LoRA into a low-level filter; once features align with text space, Stage 2 freezes the encoder and trains $\text{LoRA}_A$ cleanly.
- **`q-e14-03` (`Voxtral` offline vs. realtime cross-check)**: (1) At `12.5 Hz`, `40 min` consumes `30,000 < 32,768` tokens (theoretical `32K` ceiling ~`43.7 min`, engineering budget ~**`40 min`** after prompts and output). (2) In the realtime edition, encoder `sliding_window = 750` frames (`50 Hz`) spans **`15.0 s`** of causal history; LM `sliding_window = 8192` (`12.5 Hz`) spans **`655.36 s`** (~`10.9 min`), capping BF16 LM KV at $2\times 26\times 8\times 128\times 2\ \mathrm{B}\times 8{,}192 = \mathbf{832.0\ \mathrm{MiB}}$ (`104 KiB/tok`). (3) At `80 ms` per step, lowering delay from `480 ms` to `240 ms` requires `num_delay_tokens = 240/80 = 3`.
- **`q-e14-04` (Three anti-speech-tax strategies compared)**: (1) Full fine-tuning (`LLaMA-Omni`) risks severe text forgetting, demands large labeled corpora, and overwrites legal or code skills despite a high cross-modal ceiling. (2) Frozen base + modality-exclusive `MoLoRA` (`Phi-4`) enforces strictly **`0%`** text forgetting with light adapter storage and moderate training cost, trading a small margin on deep cross-modal reasoning. (3) Frozen-base self-generated alignment (`DeSTA2.5-Audio`) avoids human voice-instruction labels and holds forgetting near `-3.57%`, bounded by the base model's own text generation quality.
- **`q-e14-05` (Smartphone `3 GiB NPU + 12 GiB RAM` partitioning)**: `6.25 tok/s` USM shrinks sequence length and KV bandwidth; `PLE` offloads large per-layer embedding tables to `12 GiB` host CPU RAM, freeing `3 GiB` NPU memory for active matrix compute; `MatFormer` nests narrow, medium, and wide subnetworks inside one checkpoint so `15 min` thermal throttling can drop to a narrower width instantaneously without reloading weights or duplicating flash storage.
- **`q-e14-06` (Three-project selection and guardrails)**: (1) Financial compliance QA (`24 GiB`, `35 min`, JSON, zero commercial risk): choose **`Voxtral-Mini-3B`** (Apache-2.0, `40 min` window, native JSON) with chunk validation and rule-based auditing (understanding edition only; avoid the NC TTS edition). (2) Translator earbuds (`< 3 GiB`, `< 100 ms`): choose **`LFM3-Audio-2B`** (causal `50 ms` TTFT) or lightweight `Gemma 3n/4`, auditing `LFM Open License v1.0` revenue clauses and keeping vocoding layers in FP16/BF16. (3) In-cabin multimodal assistant: choose **`MiniCPM-o 4.5`** (`10 Hz + 1 Hz` TDM full-duplex) paired with AEC echo cancellation, dialect fine-tuning, and barge-in threshold calibration.

</details>
