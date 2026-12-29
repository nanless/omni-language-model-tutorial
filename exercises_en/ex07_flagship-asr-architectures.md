# Companion Workbook · Chapter 7 · Flagship ASR Architectures and Frontier Evolution

🌐 [简体中文](../exercises/ex07_flagship-asr-architectures.md) ｜ **English**

> This standalone solutions workbook (Volume VII) accompanies [Chapter 7 · Flagship ASR Architectures and Frontier Evolution](../chapters_en/07_flagship-asr-architectures.md). It covers all **12 zero-GPU exercises** (`E07-01`–`E07-12`), with every numerical check verified offline in pure NumPy against repository configuration specimens.

## Quick Reference for All 12 Exercises

| Exercise | Tier | CLI Spec ID | Core Concept |
| :---: | :---: | :--- | :--- |
| [`E07-01`](#e07-01) | T1 | `E04-10` | Streaming chunk stutter sanitization and reduplication allowlist |
| [`E07-02`](#e07-02) | T2 | `E04-11` | Semantics-aware ITN positive and negative guardrails |
| [`E07-03`](#e07-03) | T3 | `E04-19` | Code-switching BPE fertility, CMI, and frame-level LAL flip |
| [`E07-04`](#e07-04) | T3 | `E04-20` | Bilingual MER versus whitespace-WER distortion audit |
| [`E07-05`](#e07-05) | T1 | `V3-E07-05` | `Whisper-large-v3-turbo` 32/4-layer asymmetry check |
| [`E07-06`](#e07-06) | T1 | `V3-E07-06` | `Parakeet-TDT-0.6B-v3` duration set and frame skipping |
| [`E07-07`](#e07-07) | T2 | `V3-E07-07` | `Qwen3-ASR-1.7B` AuT encoder and Thinker GQA ratio |
| [`E07-08`](#e07-08) | T2 | `V3-E07-08` | `Voxtral-Mini-4B-Realtime` streaming delay accounting |
| [`E07-09`](#e07-09) | T2 | `V3-E07-09` | `SenseVoice-Small` and four-paradigm specimen comparison |
| [`E07-10`](#e07-10) | T3 | `V3-E07-10` | `Voxtral-Realtime` three-tier delay-step mapping |
| [`E07-11`](#e07-11) | T3 | `V3-E07-11` | Single-step NAR parallel decoding versus AR scaling |
| [`E07-12`](#e07-12) | T4 | `V3-E07-12` | Three-axis Pareto frontier across 10 flagship ASR systems |

### Bidirectional Map: End-of-Chapter Questions and Workbook CLI Solutions

| Chapter Question | Core Topic in Chapter 7 | Mapped CLI Solution | Coverage Note |
| :--- | :--- | :--- | :--- |
| [`q-e07-01`](../chapters_en/07_flagship-asr-architectures.md#q-e07-01) | `24 s` speech: Whisper fixed window vs. Parakeet attention area | See supplementary notes below | Standalone arithmetic (related to [`E07-05`](#e07-05), [`E07-06`](#e07-06)) |
| [`q-e07-02`](../chapters_en/07_flagship-asr-architectures.md#q-e07-02) | Reverse-engineering `Voxtral-Realtime` frame rate, delay, and KV span | [`E07-08`](#e07-08), [`E07-10`](#e07-10) | Notes below add `sliding_window` spans (`15.0 s / 655.36 s`) |
| [`q-e07-03`](../chapters_en/07_flagship-asr-architectures.md#q-e07-03) | Whisper three-gate anti-hallucination boundary via Eq. `(7-2)` | See supplementary notes below | Standalone decision-branch audit and mechanism |
| [`q-e07-04`](../chapters_en/07_flagship-asr-architectures.md#q-e07-04) | Physical $U \le T$ limit for large-vocabulary TurboCTC | [`E07-11`](#e07-11) | Notes below verify `4.5` words/s over `10 s` (char vs. BPE) |
| [`q-e07-05`](../chapters_en/07_flagship-asr-architectures.md#q-e07-05) | Cross-protocol WER audit and license compliance check | See supplementary notes below | Standalone error triage (related to [`E07-07`](#e07-07), [`E07-09`](#e07-09)) |
| [`q-e07-06`](../chapters_en/07_flagship-asr-architectures.md#q-e07-06) | Dual-scenario design: `20,000` h English QA and multilingual live captions | See supplementary notes below | Standalone architecture blueprint (related to [`E07-12`](#e07-12)) |

---

<a id="e07-01"></a>

### E07-01: Streaming Chunk-Boundary Stutter Sanitizer and Reduplication Allowlist

**Type**: T1 Warm-Up · Exact Algorithm | **CLI**: `python3 scripts/omni_lab.py run E04-10 --trace`

**Problem**: Given an allowlist of legal Mandarin reduplicated syllables (`xiang` "think", `kan` "look", `ba` "dad", `ma` "mom", `man` "slow", `xie` "thanks", and peers) that clamps allowlisted runs to length `2` and all other consecutive repeats to length `1`, sanitize the chunk-stuttered Mandarin sentence in `E04-10` containing triple `wo`, double `cha`, double `dian`, and triple `kan` alongside six legal reduplications. Report the cleaned output and exact counts.

<details><summary>Worked Solution and Numerical Verification</summary>

Collapsing non-allowlisted repeats maps triple `wo` to single `wo`, double `cha` to single `cha`, and double `dian` to single `dian`, while clamping triple `kan` down to legal double `kankan` and leaving the remaining five valid reduplications untouched. The sanitized utterance preserves **`6`** legal reduplications (`xiangxiang`, `kankan`, `baba`, `mama`, `manman`, `xiexie`) and removes **`4`** chunk-boundary stutters cleanly.

</details>

**Common Pitfall**: Global single-character deduplication strips legitimate reduplications such as *baba* ("dad"), *manman* ("slowly"), and *xiexie* ("thanks"). Streaming sanitizers must pair an explicit allowlist with a run-length cap of `2`.

---

<a id="e07-02"></a>

### E07-02: Post-ASR Semantics-Aware Inverse Text Normalization (`REQUIRE-ITN` vs. `FORBID-ITN`)

**Type**: T2 Derivation · Mechanism Simulation | **CLI**: `python3 scripts/omni_lab.py run E04-11 --trace`

**Problem**: Evaluate semantics-guarded ITN against a naive global number converter on the two benchmark utterances in `E04-11`, which span `4` `REQUIRE-ITN` spans (calendar date, clock time, currency amount, percentage) and `3` `FORBID-ITN` lexicalized numeric idioms ("three to five people", "wholeheartedly", and "just in case"). Compare accuracy on both subsets.

<details><summary>Worked Solution and Numerical Verification</summary>

Semantics-guarded ITN formats the date (`2026-12-07`), clock time (`3:30 PM`), currency (`350`), and percentage (`12.5%`) while preserving all three idiomatic expressions intact, scoring **`100.0%`** on both `REQUIRE-ITN` (`4/4`) and `FORBID-ITN` (`3/3`). By contrast, the naive global converter over-normalizes every numeric idiom, collapsing `FORBID-ITN` accuracy to **`0.0%`** with **`3`** destructive rewrites.

</details>

**Common Pitfall**: Ignoring `FORBID-ITN` protection turns approximate expressions like "three to five people" into the literal numeral `"35 people"`, distorting customer-service meaning.

---

<a id="e07-03"></a>

### E07-03: Code-Switching BPE Fertility Inflation, CMI, and Frame-Level LAL Margin Flip

**Type**: T3 Experiment · Mechanism Simulation | **CLI**: `python3 scripts/omni_lab.py run E04-19 --trace`

**Problem**: A `4.0 s`, 12-word spoken segment yields `50` encoder frames at `12.5 Hz`, with subword fertility $\Phi = 1.25, 1.95, 3.80$ for English, Mandarin–English, and Yorùbá respectively. (1) Compute Yorùbá's fertility inflation factor relative to English, all three audio-to-text ratios $R_{\mathrm{a/t}}$, and the `CMI` of a mixed utterance with `5` Mandarin words and `3` English words. (2) For embedded word `"sync"` with acoustic log-likelihood `-1.2` versus homophone `-2.6` (shallow-fusion weight $\gamma = 0.65$), compare the net score margin under a monolingual Mandarin prior (`-5.4` vs. `-1.4`) against frame-level LAL (`-2.1` vs. `-2.4`).

$$
\mathrm{CMI} = 100\left(1 - \frac{\max_j n_j}{N_{\mathrm{tok}}}\right), \qquad R_{\mathrm{a/t}} = \frac{T_{\mathrm{enc}}}{N_{\mathrm{word}}\,\Phi}, \qquad \Delta S = (\ell_{\mathrm{ac}}^{+}-\ell_{\mathrm{ac}}^{-}) + \gamma(\ell_{\mathrm{lm}}^{+}-\ell_{\mathrm{lm}}^{-}) \tag{S7-1}
$$

Here, $n_j$ denotes the word count of language $j$, $N_{\mathrm{tok}}$ is the total word count, $T_{\mathrm{enc}}$ is the encoder frame count, $N_{\mathrm{word}}$ is the spoken word count, $\Phi$ is subword fertility, $\ell_{\mathrm{ac}}$ and $\ell_{\mathrm{lm}}$ denote acoustic and language log-likelihoods, and $\gamma$ is the shallow-fusion weight.

<details><summary>Worked Solution and Numerical Verification</summary>

1. Yorùbá fertility inflates by $3.80 / 1.25 = \mathbf{3.04\times}$ over English. Expected subword counts are `15.0 / 23.4 / 45.6`, giving audio-to-text ratios of **`3.3333 / 2.1368 / 1.0965`**. For 5 Mandarin and 3 English words, $\mathrm{CMI} = 100 \times (1 - 5/8) = \mathbf{37.5\%}$.
2. The acoustic advantage is `+1.400`. The monolingual Mandarin prior penalizes `"sync"` by `0.65 × (-4.0) = -2.600`, pulling the net margin down to **`-1.200`** (emitting the wrong homophone). Frame-level LAL contributes `0.65 × (+0.3) = +0.195`, flipping the net margin positive to **`+1.595`** (a **`+2.795`** swing).

</details>

**Common Pitfall**: Under an English-dominant BPE vocabulary, low-resource languages suffer more than 3× fertility inflation. Once $R_{\mathrm{a/t}}$ approaches `1.0`, low-frame-rate CTC encoders hit the physical $U \le T$ alignment ceiling.

---

<a id="e07-04"></a>

### E07-04: Bilingual Mixed Error Rate (MER) Versus Whitespace-WER Distortion Audit

**Type**: T3 Experiment · Exact Algorithm | **CLI**: `python3 scripts/omni_lab.py run E04-20 --trace`

**Problem**: Compare standard Mixed Error Rate (MER, counting unspaced Mandarin characters individually and English tokens by word) against naive whitespace-tokenized WER on the bilingual reference `"qing-bang-wo review zhe-fen latency bao-gao"` (`7` unspaced Mandarin characters + `2` English words) versus hypothesis `"qing-bang-wo-rui-wei-zhe-fen latency bao-gao"` (where `"review"` is transcribed as two unspaced homophone characters `rui-wei`).

$$
\mathrm{MER} = \frac{S_{\mathrm{mix}} + D_{\mathrm{mix}} + I_{\mathrm{mix}}}{N_{\mathrm{zh\_char}} + N_{\mathrm{en\_word}}} \tag{S7-2}
$$

Here, $S_{\mathrm{mix}}$, $D_{\mathrm{mix}}$, and $I_{\mathrm{mix}}$ denote mixed-unit substitutions, deletions, and insertions, while $N_{\mathrm{zh\_char}}$ and $N_{\mathrm{en\_word}}$ represent reference Mandarin character and English word counts.

<details><summary>Worked Solution and Numerical Verification</summary>

Standard MER segments the reference into `9` units (`7` characters + `2` words). Mapping `review → rui + wei` incurs `1` substitution and `1` insertion, yielding **`MER = 2/9 = 22.22%`**. Naive whitespace splitting partitions the reference into `5` space-delimited chunks while fusing the first three chunks of the hypothesis into one unbroken span (`1` substitution + `2` deletions), inflating the score to **`WER = 3/5 = 60.00%`**—a **`2.70×`** distortion.

</details>

**Common Pitfall**: Evaluating intra-sentential Chinese–English speech with whitespace WER merges neighboring Mandarin spans whenever a single English word turns into a homophone, exaggerating one local error by nearly 3×.

---

<a id="e07-05"></a>

### E07-05: `Whisper-large-v3-turbo` 32/4-Layer Asymmetric Specimen Audit

**Type**: T1 Warm-Up · Config Specimen Audit | **CLI**: `python3 scripts/omni_lab.py run V3-E07-05 --trace`

**Problem**: Inspect [`03_whisper_large_v3_turbo_config.json`](../assets/configs/specimens/03_whisper_large_v3_turbo_config.json) for encoder layers, decoder layers, `d_model`, Mel bins, and vocabulary size, then compute the decoder compression ratio relative to `Whisper-large-v3` (32 decoder layers).

$$
R_{\mathrm{dec}} = \frac{L_{\mathrm{dec}}^{\mathrm{v3}}}{L_{\mathrm{dec}}^{\mathrm{turbo}}} \tag{S7-3}
$$

Here, $L_{\mathrm{dec}}^{\mathrm{v3}}$ and $L_{\mathrm{dec}}^{\mathrm{turbo}}$ denote decoder layer counts for the full and distilled models, and $R_{\mathrm{dec}}$ is the compression ratio.

<details><summary>Worked Solution and Numerical Verification</summary>

The specimen records `encoder_layers = 32`, `decoder_layers = 4`, `d_model = 1280`, `num_mel_bins = 128`, and `vocab_size = 51866`. The decoder compression ratio is $R_{\mathrm{dec}} = 32 / 4 = \mathbf{8.0\times}$. Keeping all 32 encoder layers preserves acoustic robustness while pruning 8× of autoregressive decoder depth sharply relieves memory-bandwidth bottlenecks.

</details>

**Common Pitfall**: `Whisper-large-v3-turbo` remains an offline AED model with a fixed `30 s` (`1,500`-frame) input window, so it still requires `zlib`, `avg_lp`, and `no_speech` anti-hallucination guardrails.

---

<a id="e07-06"></a>

### E07-06: `Parakeet-TDT-0.6B-v3` Duration Set and Frame-Skipping Verification

**Type**: T1 Warm-Up · Config Specimen Audit | **CLI**: `python3 scripts/omni_lab.py run V3-E07-06 --trace`

**Problem**: Verify the `durations` set, maximum duration skip, vocabulary size, encoder depth, Mel feature dimension, and zero-duration emission legality inside [`04_parakeet_tdt_0_6b_v3_config.json`](../assets/configs/specimens/04_parakeet_tdt_0_6b_v3_config.json).

<details><summary>Worked Solution and Numerical Verification</summary>

Direct parsing returns `durations = [0, 1, 2, 3, 4]`, `max_duration_skip = 4` (jumping up to `320 ms` in one step at `8×` subsampling and `80 ms`/frame), `vocab_size = 8193`, `encoder_layers = 24`, `num_mel_bins = 128`, and `has_zero_duration_for_nonblank = True` (non-blank symbols may emit with $d = 0$ on the same frame, whereas blank transitions strictly require $d \ge 1$).

</details>

**Common Pitfall**: Failing to mask $d = 0$ for blank emissions in a custom TDT decoder stalls the time pointer and triggers an infinite decoding loop.

---

<a id="e07-07"></a>

### E07-07: `Qwen3-ASR-1.7B` AuT Encoder and Thinker GQA Specimen Verification

**Type**: T2 Derivation · Config Specimen Audit | **CLI**: `python3 scripts/omni_lab.py run V3-E07-07 --trace`

**Problem**: Inspect [`16_qwen3_asr_1_7b_config.json`](../assets/configs/specimens/16_qwen3_asr_1_7b_config.json) to extract the AuT audio encoder depth and dimensions, Thinker LLM depth and vocabulary size, declared language count, and grouped-query attention ratio $G_{\mathrm{GQA}} = n_h / n_{\mathrm{kv}}$.

<details><summary>Worked Solution and Numerical Verification</summary>

AuT encoder: `audio_encoder_layers = 24`, `audio_d_model = 1024`, `num_mel_bins = 128`, and `audio_output_dim = 2048`. Thinker backbone: `llm_layers = 28`, `llm_hidden_size = 2048`, `vocab_size = 151936`, and `llm_gqa_ratio = 2`, with **`30`** declared supported languages.

</details>

**Common Pitfall**: Never subtract published WER numbers directly between `Qwen3-ASR-1.7B` (`7-Set` protocol) and `Parakeet-TDT-0.6B-v3` (`8-Set` or `9-Set` protocols) without aligning datasets and normalizers first.

---

<a id="e07-08"></a>

### E07-08: `Voxtral-Mini-4B-Realtime` Streaming Delay Token Accounting

**Type**: T2 Derivation · Config Specimen Audit | **CLI**: `python3 scripts/omni_lab.py run V3-E07-08 --trace`

**Problem**: From [`18_voxtral_mini_4b_realtime_2602_config.json`](../assets/configs/specimens/18_voxtral_mini_4b_realtime_2602_config.json), use `audio_length_per_tok`, `downsample_factor`, and `default_num_delay_tokens` to derive physical duration per audio token, post-projector frame rate, and default streaming latency.

$$
T_{\mathrm{tok}} = 10.0 \cdot L_{\mathrm{tok}}, \qquad f_r = \frac{1000}{T_{\mathrm{tok}}}, \qquad \Delta t_{\mathrm{delay}} = N_{\mathrm{delay}}\,T_{\mathrm{tok}} \tag{S7-4}
$$

Here, $L_{\mathrm{tok}}$ denotes `audio_length_per_tok` (multiples of `10 ms` Mel frames), $T_{\mathrm{tok}}$ is physical duration per audio token (`ms`), $f_r$ is the audio token rate (`Hz`), and $N_{\mathrm{delay}}$ is the default delay token count.

<details><summary>Worked Solution and Numerical Verification</summary>

The config specifies `audio_length_per_tok = 8`, `downsample_factor = 4`, and `default_num_delay_tokens = 6`. Substituting into Eq. `(S7-4)` yields $T_{\mathrm{tok}} = \mathbf{80.0\ \mathrm{ms}}$, token rate $f_r = \mathbf{12.5\ \mathrm{Hz}}$, and default streaming delay $\Delta t_{\mathrm{delay}} = 6 \times 80.0 = \mathbf{480.0\ \mathrm{ms}}$.

</details>

**Common Pitfall**: Do not mistake the projector's `downsample_factor = 4` for the total stride; combining it with the `2×` convolutional stem gives `8×` total downsampling (`80 ms` per audio token).

---

<a id="e07-09"></a>

### E07-09: `SenseVoice-Small` and Four-Paradigm ASR Specimen Comparison

**Type**: T2 Derivation · Cross-Paradigm Comparison | **CLI**: `python3 scripts/omni_lab.py run V3-E07-09 --trace`

**Problem**: Jointly inspect `09_sensevoice_small_config.yaml` and the three JSON specimens above to summarize encoder topology, Mel-bin consistency, and vocabulary span across all four ASR paradigms.

<details><summary>Worked Solution and Numerical Verification</summary>

| Model | Paradigm | Encoder / Front End | Vocabulary |
| :--- | :---: | :--- | :---: |
| `SenseVoice-Small` | `nar_ctc` | SANM `50` blocks + `20` `tp_blocks` | Standalone multitask |
| `Whisper-v3-turbo` | `aed` | `32/4` layers / `128-Mel` | `51,866` |
| `Parakeet-TDT-0.6B` | `tdt` | `24`-layer FastConformer / `128-Mel` | `8,193` |
| `Qwen3-ASR-1.7B` | `llm_asr` | `24` AuT + `28` Thinker / `128-Mel` | `151,936` |

All three JSON specimens consistently use **`128-Mel`** (`all_json_specimens_128mel = True`), while vocabulary size spans nearly two orders of magnitude from `8,193` to `151,936`.

</details>

**Common Pitfall**: Expanding the vocabulary from `8K` to `152K` significantly increases embedding and LM-head memory; on-device sizing budgets must include vocabulary layers explicitly.

---

<a id="e07-10"></a>

### E07-10: `Voxtral-Realtime` Delay-Conditioned Step Mapping (`240 / 480 / 960 ms`)

**Type**: T3 Experiment · Delay Conditioning | **CLI**: `python3 scripts/omni_lab.py run V3-E07-10 --trace`

**Problem**: Given `step_ms = 80.0 ms`, map target latencies `240 / 480 / 960 ms` to integer delay steps and compute the cosine similarity between the `240 ms` and `480 ms` sinusoidal delay embeddings of dimension `d_emb = 8`.

$$
\tau_{\mathrm{delay}} = \frac{\Delta t_{\mathrm{delay}}}{T_{\mathrm{tok}}}, \qquad \mathbf{e}(\tau) = \left[\sin(\tau\omega_0),\dots,\sin(\tau\omega_3),\cos(\tau\omega_0),\dots,\cos(\tau\omega_3)\right]^\top \tag{S7-5}
$$

Here, $\tau_{\mathrm{delay}}$ denotes the delay step count, $\omega_j = 10000^{-2j/8}$ represents the sinusoidal frequency basis, and $\mathbf{e}(\tau)$ is the delay-conditioning vector.

<details><summary>Worked Solution and Numerical Verification</summary>

The three target latencies map cleanly to `delay_token_steps = [3, 6, 12]`. Cosine similarity between the `240 ms` (3-step) and `480 ms` (6-step) sinusoidal vectors is **`0.491222`** (`< 0.99`, `distinct_delay_embeddings = True`), confirming that a single checkpoint reliably separates distinct lookahead budgets.

</details>

**Common Pitfall**: Streaming latency targets must be integer multiples of `80 ms` and stay synchronized with the runtime conditioning vector; otherwise internal lookahead expectations drift out of phase with the audio buffer.

---

<a id="e07-11"></a>

### E07-11: Single-Step Parallel NAR Decoding Versus Autoregressive Length Scaling

**Type**: T3 Experiment · Latency Accounting | **CLI**: `python3 scripts/omni_lab.py run V3-E07-11 --trace`

**Problem**: Let fixed encoder latency be $t_{\mathrm{enc}} = 18.0\ \mathrm{ms}$ and single-step decoder latency be $t_{\mathrm{step}} = 6.0\ \mathrm{ms}$. For output lengths $L \in \{10, 30, 60\}$, compute end-to-end latency and speedup of pure single-step NAR decoding versus $L$-step AR decoding.

$$
t_{\mathrm{NAR}} = t_{\mathrm{enc}} + t_{\mathrm{step}}, \qquad t_{\mathrm{AR}}(L) = t_{\mathrm{enc}} + L\,t_{\mathrm{step}}, \qquad S(L) = \frac{t_{\mathrm{AR}}(L)}{t_{\mathrm{NAR}}} \tag{S7-6}
$$

Here, $t_{\mathrm{enc}}$ denotes encoder compute time, $t_{\mathrm{step}}$ is per-step decoder latency, $L$ is output token count, and $S(L)$ represents end-to-end speedup.

<details><summary>Worked Solution and Numerical Verification</summary>

NAR latency stays constant at **`24.0 ms`**. AR latency grows across `L = 10 / 30 / 60` to **`78.0 / 198.0 / 378.0 ms`**, yielding end-to-end speedups of **`3.25× / 8.25× / 15.75×`**. Linking back to `q-e07-04`, single-pass TurboCTC on a `12.5 Hz` pyramid relies on large BPE vocabularies (`16,384` units) to preserve $U \le T$; character vocabularies exceed the frame budget.

</details>

**Common Pitfall**: By Amdahl's law, fixed encoder overhead $t_{\mathrm{enc}}$ caps real end-to-end speedup at `15.75×` for `L = 60` rather than the naive `60×` ratio of decoder steps.

---

<a id="e07-12"></a>

### E07-12: Three-Axis Pareto Frontier Extraction Across 10 Flagship ASR Systems

**Type**: T4 System · Multi-Objective Selection | **CLI**: `python3 scripts/omni_lab.py run V3-E07-12 --trace`

**Problem**: Given the 10 ASR candidate profiles `(WER%, latency ms, VRAM)` in the runner (where lower is better on all three axes), partition the set into the non-dominated Pareto frontier and strictly dominated candidates.

$$
A \prec B \iff \left(w_A \le w_B \land l_A \le l_B \land m_A \le m_B\right) \land \left(w_A < w_B \lor l_A < l_B \lor m_A < m_B\right) \tag{S7-7}
$$

Here, $w$, $l$, and $m$ denote WER, inference latency, and memory footprint, and $A \prec B$ indicates that candidate $A$ strictly dominates candidate $B$.

<details><summary>Worked Solution and Numerical Verification</summary>

Non-dominated **Pareto frontier (5 models)**: `sensevoice_small`, `parakeet_tdt_0_6b`, `fastconformer_ctc`, `qwen3_asr_1_7b`, and `canary_1b`. **Strictly dominated (5 models)**: `whisper_v3_turbo`, `voxtral_4b_rt`, `whisper_large_v3`, `dominated_legacy_a`, and `dominated_legacy_b`.

</details>

**Common Pitfall**: A static three-axis frontier omits strict causality, dynamic hotword biasing, and licensing constraints; always apply hard deployment filters before ranking on the Pareto curve.

---

## Supplementary Notes on End-of-Chapter Questions

This section completes exact hand derivations and compliance checks for the 6 questions in [Chapter 7 §7.7](../chapters_en/07_flagship-asr-architectures.md#sec-7-7) that are standalone or extend the CLI parameters.

- **[`q-e07-01`](../chapters_en/07_flagship-asr-architectures.md#q-e07-01) (`24 s` Speech: Whisper Fixed Window vs. Parakeet-TDT Attention Area)**:
  <details><summary>Expand Supplementary Solution and Arithmetic</summary>

  A `10 ms` hop yields `100 Hz` Mel frames. `Whisper-large-v3` zero-pads the clip to `30 s` (`3,000` frames) and subsamples `2×` to $T_{\mathrm{enc}} = \mathbf{1{,}500}$. `Parakeet-TDT-0.6B-v3` processes the true `24 s` length (`2,400` frames) with `8×` subsampling to $T_{\mathrm{enc}} = \mathbf{300}$. The ratio of single-layer global self-attention matrix entries is $(1{,}500 / 300)^2 = \mathbf{25.0\times}$.

  </details>

- **[`q-e07-02`](../chapters_en/07_flagship-asr-architectures.md#q-e07-02) (`Voxtral-Mini-4B-Realtime` Rolling KV-Cache Span Check)**:
  <details><summary>Expand Supplementary Solution and Arithmetic</summary>

  From `18_voxtral_mini_4b_realtime_2602_config.json`, we read three pairs of rates and spans. (1) After the `2×` stem convolution, the encoder runs at **`50.0 Hz`** (`20 ms`/frame), and after `downsample_factor = 4` the projector emits **`12.5 Hz`** (`80 ms`/token). (2) Default `default_num_delay_tokens = 6` equals **`480.0 ms`**, while `240 ms` and `960 ms` map to $\tau_{\mathrm{delay}} = \mathbf{3}$ and **`12`** steps. (3) The audio encoder `sliding_window = 750` covers $750 / 50 = \mathbf{15.0\ \mathrm{s}}$ of acoustic history, whereas the language backbone `sliding_window = 8,192` (`32/8` GQA heads) spans up to $8{,}192 / 12.5 = \mathbf{655.36\ \mathrm{s}}$ (`~10.9 min`) of pure audio tokens before sharing space with generated text tokens.

  </details>

- **[`q-e07-03`](../chapters_en/07_flagship-asr-architectures.md#q-e07-03) (Whisper Three-Gate Anti-Hallucination Decision)**:
  <details><summary>Expand Supplementary Solution and Arithmetic</summary>

  The compression ratio is $\mathrm{CR}_{\mathrm{zlib}} = 360 / 120 = \mathbf{3.0} > 2.4$, while $p_{\mathrm{no\_speech}} = 0.15 \le 0.6$ and $\mathrm{avg\_lp} = -0.65 \ge -1.0$. Plugging into Eq. `(7-2)` skips the silence branch and triggers the second branch **`fallback-temp`**, rerunning decoding along the temperature schedule. Hitting `skip-silence` stops temperature fallback because the window is confirmed non-speech, avoiding wasted compute and high-temperature hallucinations on silence. Conversely, phrase looping often happens over faint noise or music where initial `<|nospeech|>` probability stays low and the decoder assigns high confidence ($\mathrm{avg\_lp}$) to its own loop, making $\mathrm{CR}_{\mathrm{zlib}} > 2.4$ indispensable.

  </details>

- **[`q-e07-04`](../chapters_en/07_flagship-asr-architectures.md#q-e07-04) (Physical $U \le T$ Limit of Large-Vocabulary TurboCTC)**:
  <details><summary>Expand Supplementary Solution and Arithmetic</summary>

  A `10 s` segment at `12.5 Hz` provides only $T = \mathbf{125}$ encoder frames, while `4.5` words/s produces `45` spoken words. A character vocabulary requires $45 \times 5.5 = \mathbf{247.5}$ frames (`~248 > 125`), violating $U \le T$ and making legal CTC alignment physically impossible. Switching to a `16,384`-unit BPE vocabulary drops demand to $45 \times 1.15 = \mathbf{51.75}$ frames (`~52 <= 125`), leaving more than 2× frame headroom for separator blanks and fast speech bursts.

  </details>

- **[`q-e07-05`](../chapters_en/07_flagship-asr-architectures.md#q-e07-05) (Cross-Protocol WER Audit and License Compliance Correction)**:
  <details><summary>Expand Supplementary Solution</summary>

  1. **Protocol-mixing error**: `5.59%` is `Qwen3-ASR-1.7B`'s Mid-2026 7-Set score, whereas `6.95%` is `Parakeet-TDT-0.6B-v3`'s H200 9-Set score; subtracting them is invalid. **Accurate replacement**: Under the unified H200 9-Set protocol, `Qwen3-ASR-1.7B` (`6.15%` WER) leads `Parakeet-TDT-0.6B-v3` (`6.95%` WER) by `0.80` percentage points (or `5.75%` vs. `6.38%`, a `0.63 pp` lead, on the unified 7 public sets).
  2. **License error**: `SenseVoice` pairs MIT code with a FunASR weight license, and `Nemotron-3.5-Transcribe-30B-A4B` uses `OpenMDW-1.1`; neither is pure `Apache-2.0`. **Accurate replacement**: Commercial on-premises deployment requires legal review against the respective weight licenses (FunASR and `OpenMDW-1.1`) rather than treating either model as unrestricted Apache-2.0.

  </details>

- **[`q-e07-06`](../chapters_en/07_flagship-asr-architectures.md#q-e07-06) (Dual-Scenario Private ASR Architecture Blueprint)**:
  <details><summary>Expand Supplementary Solution</summary>

  - **Scenario A (`20,000` h/day offline English contact-center QA)**: Primary choice is **`Parakeet-TDT-0.6B-v3`** (`14,320×` H200 throughput, native punctuation and word timestamps, `CC-BY-4.0`) or **`Granite-Speech-5.0-470M-TurboCTC`** (`21,435×` single-pass zero-hallucination throughput paired with a lightweight punctuation post-processor). Required front end: polyphase anti-aliased `8 kHz -> 16 kHz` resampling plus batched `FSMN-VAD / FireRedVAD` segmentation. Falsifiable failure boundary: if direct evaluation on real `8 kHz` narrowband calls degrades WER by more than `3 pp` over wideband speech due to missing fricatives, telephony-domain fine-tuning is mandatory.
  - **Scenario B (Live Mandarin–English, Cantonese, and Sichuanese captions with `80` dynamic hotwords)**: Primary choice is **`Qwen3-ASR-1.7B`** (chunked streaming with prompt-injected `80` hotwords, native Mandarin and 22-dialect coverage, `< 600 ms` first-token latency) or **`FireRedASR2S` streaming path + `G14` TCPGen hotword biasing**. Required front end: `FireRedVAD` (mVAD filtering livestream singing/BGM), LCP commit stabilizer, and semantics-aware ITN. Falsifiable failure boundary: on a blind test set mixing `80` product hotwords with near-homophone common words, if false-hijack rate on ordinary words exceeds `1%`, tighten the `<OOB>` escape gate or lower biasing weight.

  </details>
