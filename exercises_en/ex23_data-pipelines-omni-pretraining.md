# Companion Solutions · Chapter 23 · Dual-Track Audio Data Curation and Omni-Modal Pretraining

🌐 [简体中文](../exercises/ex23_data-pipelines-omni-pretraining.md) ｜ **English**

> This companion workbook belongs to Volume VII and collects pure step-by-step solutions for [Chapter 23](../chapters_en/23_data-pipelines-omni-pretraining.md). It covers all **11** zero-GPU exercises (`E23-01`–`E23-11`) and maps item-by-item to the chapter-end prompts [`q-e23-01`](../chapters_en/23_data-pipelines-omni-pretraining.md#q-e23-01)–[`q-e23-08`](../chapters_en/23_data-pipelines-omni-pretraining.md#q-e23-08), with distributed-training prompts detailed in the closing notes. Unified reproduction entry point: `python3 scripts/omni_lab.py run <CLI_ID> --trace`.

| ID | Difficulty and Type | CLI ID | Chapter Prompt | Core Skill |
|---|---|---|---|---|
| [`E23-01`](#e23-01) | T1 · Hand-Calc + Verify | `E11-01` | [`q-e23-01`](../chapters_en/23_data-pipelines-omni-pretraining.md#q-e23-01) | Information density, scaling laws, and SALAD forward KL |
| [`E23-02`](#e23-02) | T2 · Hand-Calc + Stub | `E11-02` | [`q-e23-02`](../chapters_en/23_data-pipelines-omni-pretraining.md#q-e23-02) | Emilia `S1–S6` curation funnel and DNSMOS false drops |
| [`E23-03`](#e23-03) | T2 · Hand-Calc + Stub | `E11-03` | [`q-e23-03`](../chapters_en/23_data-pipelines-omni-pretraining.md#q-e23-03) | 4-gram Jaccard similarity and MinHash LSH collisions |
| [`E23-04`](#e23-04) | T2 · Hand-Calc + Verify | `E11-04` | [`q-e23-03`](../chapters_en/23_data-pipelines-omni-pretraining.md#q-e23-03) | Six-source four-layer licensing and voiceprint decontamination |
| [`E23-05`](#e23-05) | T3 · Zero-GPU Sim | `E11-05` | — | Synchformer five-lag audio-visual alignment and ITU window |
| [`E23-06`](#e23-06) | T3 · Hand-Calc + Stub | `E11-06` | [`q-e23-04`](../chapters_en/23_data-pipelines-omni-pretraining.md#q-e23-04) | Ten-generation recursive synthetic model collapse |
| [`E23-07`](#e23-07) | T3 · Hand-Calc + Verify | `E11-07` | [`q-e23-01`](../chapters_en/23_data-pipelines-omni-pretraining.md#q-e23-01), [`q-e23-05`](../chapters_en/23_data-pipelines-omni-pretraining.md#q-e23-05) | Four-modality loss reweighting, temperature mix, and replay knee |
| [`E23-08`](#e23-08) | T4 · Hand-Calc + Verify | `E11-08` | [`q-e23-06`](../chapters_en/23_data-pipelines-omni-pretraining.md#q-e23-06) | ARIA adaptive interleaving and WebDataset I/O throughput |
| [`E23-09`](#e23-09) | T3 · V3 Kernel | `V3-E23-09` | [`q-e23-06`](../chapters_en/23_data-pipelines-omni-pretraining.md#q-e23-06) | `G33` `cu_seqlens` block-diagonal mask and zero leakage |
| [`E23-10`](#e23-10) | T3 · V3 Kernel | `V3-E23-10` | [`q-e23-05`](../chapters_en/23_data-pipelines-omni-pretraining.md#q-e23-05), [`q-e23-06`](../chapters_en/23_data-pipelines-omni-pretraining.md#q-e23-06) | 3D TMRoPE boundary reset, replay steady state, and separability |
| [`E23-11`](#e23-11) | T2 · V3 Specimen Audit | `V3-E23-11` | [`q-e23-02`](../chapters_en/23_data-pipelines-omni-pretraining.md#q-e23-02), [`q-e23-06`](../chapters_en/23_data-pipelines-omni-pretraining.md#q-e23-06) | Dual-track curation thresholds and `SPEC-10` packing audit |

<a id="e23-01"></a>

### E23-01 · Speech Information Density, Scaling-Law Budgets, and SALAD Forward KL

`[T1 Warm-Up · Hand-Calc and Verify]` | `python3 scripts/omni_lab.py run E11-01 --trace`

**Problem**: Take 1,000 hours of speech (`3.5 tok/s` text, $H_{\mathrm{text}} = 30.0\ \mathrm{bit/s}$) as baseline. Using [§23.1](../chapters_en/23_data-pipelines-omni-pretraining.md#sec-23-1) Eq. `(23-1)`, compare compute multipliers across `12.5 Hz` single-codebook ($V = 2048$), `12.5 Hz` 8-codebook Mimi, and `50 Hz` 8-codebook RVQ ($V = 1024$). Then compare optimal text-only vs. speech-only loss at $C = 10^{21}\ \mathrm{FLOPs}$ and verify SALAD batch gradients.

$$
R_{\mathrm{aud}} = Q_{\mathrm{eff}}\, f_r \log_2 V, \qquad \eta_{\mathrm{sem}} = \frac{H_{\mathrm{text}}}{R_{\mathrm{aud}}} \tag{S23-1}
$$

Here, $Q_{\mathrm{eff}}$ denotes effective codebook count, $f_r$ denotes token frame rate, $V$ denotes codebook vocabulary size, and $\eta_{\mathrm{sem}}$ denotes semantic bit efficiency.

<details><summary>Detailed Solution and Numerical Verification</summary>

1. One thousand hours produce `12.60M` text tokens. The `12.5 Hz` single codebook uses `45.00M` tokens (`4.5833×`), Mimi uses `360.00M` tokens (**`36.6667×`**), and `50 Hz` 8-codebook RVQ uses `1,440.00M` tokens (**`133.3333×`**, a **`29.09×`** compression gap).
2. Text-only scaling reaches $N^* = \mathbf{1.8242\ \mathrm{B}}$, $D^* = \mathbf{91.3634\ \mathrm{B}}$, and $L^* = \mathbf{2.32888}$, while `50 Hz` audio stalls at **`3.04426`** under the same compute. SALAD reports forward KL **`0.17932`**, CE **`1.17729`**, total loss **`0.47364`**, and finite-difference error **`1.556e-12`**.

</details>

**Common Pitfall**: Omitting the $Q_{\mathrm{eff}}$ factor in multi-codebook bitrate formulas severely underestimates the compute tax of high-rate audio tokenizers.

<a id="e23-02"></a>

### E23-02 · 10-Clip Emilia `S1–S6` Curation Funnel and DNSMOS Drop Error

`[T2 Derivation · Hand-Calc and Stub]` | `python3 scripts/omni_lab.py run E11-02 --trace` | Stub: `check E11-02`

**Problem**: Run the `S1–S6` funnel over ten in-the-wild clips (`180.0 s` total) and compute retention, precision, and recall at $\tau_{\mathrm{dns}} = 3.0$. Apply Eq. `(23-2)` to find false-drop probability for true quality $q = 3.20$ ($\sigma_q = 0.18$) at thresholds `3.0` and `3.5`. Finally, project net yield from `500,000 h` through six stage pass rates `(0.95, 0.97, 0.76, 0.75, 0.78, 0.88)`.

$$
P_{\mathrm{drop}}(q, \tau_{\mathrm{dns}}) = 1 - \Phi\!\left(\frac{q - \tau_{\mathrm{dns}}}{\sigma_q}\right) \tag{S23-2}
$$

Here, $q$ denotes true perceptual quality, $\tau_{\mathrm{dns}}$ denotes the proxy score threshold, $\sigma_q$ denotes proxy scoring noise standard deviation, and $\Phi(\cdot)$ denotes the standard normal CDF.

<details><summary>Detailed Solution and Numerical Verification</summary>

1. At $\tau_{\mathrm{dns}} = 3.0$, duration shrinks from `180.0` to `65.0 s` (**`36.1111%`** retention), with precision, recall, and F1 all at **`1.0000`**.
2. Sweeping `2.0 / 2.5 / 3.0 / 3.5 / 4.0`, a clip with $q = 3.20$ suffers **`13.33%`** false drop at `3.0`, surging to **`95.22%`** at `3.5`. Five hundred thousand raw hours yield **`180,267.52 h`** of clean speech.

</details>

**Common Pitfall**: Applying the Track-S clean-speech funnel directly to Track-T understanding corpora deletes sirens, acoustics, and overlapped multi-talker speech that understanding models must hear.

<a id="e23-03"></a>

### E23-03 · Audio-Token 4-Gram Jaccard Similarity and MinHash LSH

`[T2 Derivation · Hand-Calc and Stub]` | `python3 scripts/omni_lab.py run E11-03 --trace` | Stub: `check E11-03`

**Problem**: Compute 4-gram Jaccard similarities among $A = (12,45,7,99,3,18,42,7,55,11)$, $B = (12,45,7,99,3,18,42,7,55,88)$, and $C = (91,4,62,18,42,7,55,33,8,19)$. Using Eq. `(23-3)`, compare Config A ($b = 16, r = 8$) and Config B ($b = 32, r = 4$) collision probabilities at $s \in \{0.85, 0.80, 0.75, 0.30\}$.

$$
P_{\mathrm{hit}}(s; b, r) = 1 - (1 - s^r)^b, \qquad s^* \approx (1 / b)^{1 / r} \tag{S23-3}
$$

Here, $s$ denotes 4-gram Jaccard similarity, $b$ denotes band count, $r$ denotes rows per band, and $s^*$ denotes the recall inflection threshold.

<details><summary>Detailed Solution and Numerical Verification</summary>

1. Exact Jaccard similarities are $s(A, B) = 6 / 8 = \mathbf{0.750000}$ and $s(A, C) = 1 / 13 = \mathbf{0.076923}$, while 128-permutation MinHash estimates $\hat{J}(A, B) = \mathbf{0.7578}$.
2. Config A places its inflection at **`0.707107`** with hit rates **`99.3842% / 94.7049% / 81.5070% / 0.1049%`**. Config B lowers the inflection to **`0.420448`**, but false collisions at $s = 0.30$ jump to **`22.9145%`**.

</details>

**Common Pitfall**: Shrinking $r$ alone inflates false collisions on unrelated clips by more than two hundred times, causing widespread accidental deletion.

<a id="e23-04"></a>

### E23-04 · Six-Source Four-Layer License Contagion and Decontamination Audit

`[T2 Derivation · Hand-Calc and Verify]` | `python3 scripts/omni_lab.py run E11-04 --trace`

**Problem**: Audit four-layer license retention across six sources totaling `128,522.3 h`: LibriSpeech `960 h`, Emilia `101,654 h`, WenetSpeech `10,000 h`, GigaSpeech `10,000 h`, AudioSet `5,800 h`, and FSD50K `108.3 h` (`78%` clean). Then run two-stage LSH plus `0.75` speaker-cosine decontamination on six candidate clips.

<details><summary>Detailed Solution and Numerical Verification</summary>

1. Naive pooling fails (`naive_mix_commercial_safe = False`), leaving only `960.0 + 84.474 =` **`1,044.474 h`** (`0.8127%`) clean. In the extended five-source `741,000 h` ledger, clean retention reaches **`96,034 h`** (`12.96%`).
2. Benchmark leakage drops from `2/6 = 33.33%` raw to **`1/5 = 20.00%`** with LSH alone, and reaches **`0.00%`** once speaker-embedding exclusion is layered on top.

</details>

**Common Pitfall**: Text and acoustic 4-grams cannot catch the same speaker reading a new transcript across train and test splits; speaker-cluster disjointness is mandatory.

<a id="e23-05"></a>

### E23-05 · Synchformer Five-Lag Audio-Visual Alignment and ITU Sync Window

`[T3 Experiment · Zero-GPU Sim]` | `python3 scripts/omni_lab.py run E11-05 --trace`

**Problem**: Following Eq. `(23-4)`, construct five `25 fps` frontal videos with lags $\tau_{\mathrm{lag}} \in \{-240, -120, 0, +80, +200\}\ \mathrm{ms}$ plus one off-screen voice-over. Gate clips using the ITU-R BT.1359 window `[-125, +45] ms` and `SyncMargin >= 0.20`, then verify routing outcomes.

<details><summary>Detailed Solution and Numerical Verification</summary>

All five lag offsets recover with `100%` accuracy (minimum margin **`0.8986`**), and only `0 ms` and `+80 ms` enter the audio-visual pool (`n_passed = 2`). The off-screen voice-over peaks at `0.026` with **`SyncMargin = 0.0205 < 0.20`** and routes cleanly to **`ROUTE_AUDIO_ONLY`**.

</details>

**Common Pitfall**: Human perception tolerates audio lag and audio lead asymmetrically, so sync gates should never use a symmetric tolerance window.

<a id="e23-06"></a>

### E23-06 · Ten-Generation Recursive Synthetic Collapse and Steady State

`[T3 Experiment · Hand-Calc and Stub]` | `python3 scripts/omni_lab.py run E11-06 --trace` | Stub: `check E11-06`

**Problem**: Using Eq. `(23-5)` with $\sigma_0^2 = 1.0$, $\gamma_{\mathrm{dec}} = 0.85$, and $n_{\mathrm{eff}} = 100$, track ten generations and fixed-point variances across real-data anchor fractions $\rho_{\mathrm{real}} \in \{0, 0.25, 0.50\}$. Also verify Generation 8 and the $\rho_{\mathrm{real}} = 0.30$ steady state under $\alpha_{\mathrm{eff}} = 0.82$.

$$
\alpha_{\mathrm{eff}} = \gamma_{\mathrm{dec}}\!\left(1 - \frac{1}{n_{\mathrm{eff}}}\right), \qquad \sigma_\infty^2 = \frac{\rho_{\mathrm{real}}\,\sigma_0^2}{1 - (1 - \rho_{\mathrm{real}})\,\alpha_{\mathrm{eff}}} \tag{S23-4}
$$

Here, $\alpha_{\mathrm{eff}}$ denotes single-generation effective variance retention, $\rho_{\mathrm{real}}$ denotes the human-recorded anchor share, and $\sigma_\infty^2$ denotes long-run steady-state variance.

<details><summary>Detailed Solution and Numerical Verification</summary>

1. Single-generation retention is $\alpha_{\mathrm{eff}} = \mathbf{0.8415}$. At $\rho = 0$, Generation 10 drops to **`0.178050`** (steady state **`0.0`**). At $\rho = 0.25$, Generation 10 holds **`0.680968`** (steady state **`0.677736`**). At $\rho = 0.50$, Generation 10 holds **`0.863209`** (steady state **`0.863185`**).
2. At $\alpha_{\mathrm{eff}} = 0.82$, pure synthetic training falls to **`20.4414%`** by Generation 8, whereas anchoring at $\rho = 0.30$ restores steady-state variance to **`70.4225%`**.

</details>

**Common Pitfall**: Scaling synthetic volume without reserving a fixed share of fresh human recordings still collapses prosodic diversity across recursive generations.

<a id="e23-07"></a>

### E23-07 · Four-Modality Loss Reweighting, Temperature Mixing, and Replay Knee

`[T3 Experiment · Hand-Calc and Verify]` | `python3 scripts/omni_lab.py run E11-07 --trace`

**Problem**: Apply [§23.2](../chapters_en/23_data-pipelines-omni-pretraining.md#sec-23-2) Eqs. `(23-6)` and `(23-8)`–`(23-10)` to check: (1) text-plus-audio gradient share for `35/0/125/5120` and `40/125/2560` batches at $\gamma = 0, 0.5, 1.0$; (2) the optimal text-replay knee $\rho_{\mathrm{txt}}^*$; (3) scarce-dialect upsampling multipliers across five domains `[50%, 25%, 15%, 8%, 2%]` at $T_{\mathrm{mix}} = 2, 3$.

<details><summary>Detailed Solution and Numerical Verification</summary>

1. After dropping the absent `img` modality in `35/0/125/5120`, setting $\gamma = 0.5$ raises text-plus-audio share from `3.03%` to **`19.29%`**. On `40/125/2560`, it climbs from `6.06%` to **`25.70%`** (**`4.2451×`** amplification).
2. At $\rho_{\mathrm{txt}} = 0$, text accuracy collapses to **`34.35%`**, whereas `0.50` reaches harmonic mean **`70.69%`**. The optimum sits at $\rho_{\mathrm{txt}}^* = \mathbf{0.55}$ (peak **`70.86%`**, MoLoRA drift `0.0`). The `2%` dialect scales by **`3.50× / 5.11×`** at $T_{\mathrm{mix}} = 2 / 3$.

</details>

**Common Pitfall**: Filter out zero-count modalities before applying $N_m^{-\gamma}$, or $0^{-\gamma}$ triggers a singularity.

<a id="e23-08"></a>

### E23-08 · ARIA Adaptive Interleaving and WebDataset I/O Throughput Calculator

`[T4 System · Hand-Calc and Verify]` | `python3 scripts/omni_lab.py run E11-08 --trace`

**Problem**: Using Eqs. `(23-7)` and `(23-11)`, evaluate: (1) ARIA audio tokens per chunk at $f_r = 12.5\ \mathrm{Hz}$, $n_{\mathrm{txt}} = 4$, `[2.0, 6.0]`, and speaking rates `(5.0, 3.5, 1.5, 8.0)`; (2) POSIX vs. WebDataset throughput on `100,000` clips of `256 KiB`; (3) padding waste and speedup on 512 heavy-tailed clips under `varlen` packing.

<details><summary>Detailed Solution and Numerical Verification</summary>

1. ARIA allocates **`[10, 15, 24, 8]`** audio tokens (total length **`73`**), bounding peak lookahead wait to **`1,920.0 ms`**.
2. WebDataset cuts metadata IOPS by **`3,000×`**, lifting throughput from `250.00` to **`1,197.13 MiB/s`** (**`4.7885×`**). On 512 heavy-tailed clips, padding waste drops from **`69.35%`** to **`17.13%`** with 8 buckets and **`2.15%`** with `varlen` (**`6.57×`** speedup, `0.0` leakage).

</details>

**Common Pitfall**: Random POSIX reads over millions of tiny audio files hit the distributed filesystem metadata IOPS wall long before saturating GPU compute.

<a id="e23-09"></a>

### E23-09 · Variable-Length `cu_seqlens` Block-Diagonal Mask and Zero-Leakage Check

`[T3 Experiment · V3 Kernel Run]` | `python3 scripts/omni_lab.py run V3-E23-09 --trace`

**Problem**: Run [`g33_varlen_packing_tmrope_reset.py`](../codes/kernels/g33_varlen_packing_tmrope_reset.py) on `cu_seqlens = [0, 4, 10]` ([§23.3](../chapters_en/23_data-pipelines-omni-pretraining.md#sec-23-3) Eq. `23-12`) to verify valid causal pairs, blocked cross-sample leaks, packed-vs.-unpacked parity, unmasked contamination drift, and valid pairs for `[0, 3, 5, 9]`.

$$
N_{\mathrm{valid}} = \sum_{s=0}^{B-1} \frac{L_s(L_s + 1)}{2}, \qquad N_{\mathrm{leak}} = \frac{L_{\mathrm{tot}}(L_{\mathrm{tot}} + 1)}{2} - N_{\mathrm{valid}} \tag{S23-5}
$$

Here, $L_s$ denotes individual sample length, $L_{\mathrm{tot}}$ denotes total packed length, and $N_{\mathrm{valid}}$ and $N_{\mathrm{leak}}$ denote valid intra-sample pairs and blocked cross-sample leakage pairs, respectively.

<details><summary>Detailed Solution and Numerical Verification</summary>

1. Lengths `[4, 6]` contain $10 + 21 = \mathbf{31}$ valid pairs out of **`55`** global causal pairs, blocking **`24`** cross-sample leaks. Lengths `[3, 2, 4]` contain **`19`** valid pairs.
2. Packed and per-sample forward passes agree within $< 10^{-12}$ (`equivalence_passed = True`). Omitting the block-diagonal mask creates **`1.59171`** cross-sample contamination drift.

</details>

**Common Pitfall**: Concatenating clips without passing `cu_seqlens` allows timbre and background noise from earlier samples to bleed into adjacent packed utterances.

<a id="e23-10"></a>

### E23-10 · 3D TMRoPE Boundary Reset, Replay Steady State, and Synthetic Separability

`[T3 Experiment · V3 Kernel Run]` | `python3 scripts/omni_lab.py run V3-E23-10 --trace`

**Problem**: Following Eqs. `(23-9)` and `(23-13)`, verify: (1) sample-2 initial 3D TMRoPE coordinates on `cu_seqlens = [0, 4, 10]` with vs. without reset; (2) steady-state drift at $\rho_{\mathrm{txt}} = 0.5$ vs. `0.2` for $\eta_{\mathrm{aud}} = 0.2, \eta_{\mathrm{txt}} = 0.4$; (3) real-vs.-synthetic separability AUC and shortcut alarm status.

$$
\Delta_\infty(\rho_{\mathrm{txt}}) = \frac{\eta_{\mathrm{aud}}}{\eta_{\mathrm{txt}}} \cdot \frac{1 - \rho_{\mathrm{txt}}}{\rho_{\mathrm{txt}}} \tag{S23-6}
$$

Here, $\eta_{\mathrm{aud}}$ and $\eta_{\mathrm{txt}}$ denote audio drift and text correction rates, $\rho_{\mathrm{txt}}$ denotes pure-text replay ratio, and $\Delta_\infty$ denotes steady-state text drift.

<details><summary>Detailed Solution and Numerical Verification</summary>

1. With boundary reset enabled, sample 2 starts at exact **`[0, 0, 0]`**; omitting the reset drifts its origin to **`[1, 1, 1]`**.
2. Raising text replay cuts steady-state drift from `2.0000` to **`0.5000`** (**`4.0×`** reduction). Real-vs.-synthetic separability hits **`real_vs_synth_auc = 1.0000`**, triggering **`synthetic_shortcut_alarm = True`**.

</details>

**Common Pitfall**: Packed pretraining requires both mask isolation and position-ID reset; disabling either breaks 3D TMRoPE spatio-temporal relative distances.

<a id="e23-11"></a>

### E23-11 · Dual-Track Curation Thresholds and `SPEC-10` WebDataset Packing Audit

`[T2 Derivation · V3 Specimen Audit]` | `python3 scripts/omni_lab.py run V3-E23-11 --trace`

**Problem**: Audit [`10_wds_megatron_interleaved.jsonl`](../assets/annotations/specimens/10_wds_megatron_interleaved.jsonl) to verify audio duration vs. `12.5 Hz` placeholder counts, `24 kHz` music exemptions, Track-T overlap retentions, Megatron `cu_seqlens`, dual reset flags, and saved padding waste.

$$
N_{\mathrm{aud}} = \mathrm{round}(D_{\mathrm{sec}} \cdot f_r), \qquad W_{\mathrm{saved}} = \frac{N_{\mathrm{naive}} - L_{\mathrm{packed}}}{N_{\mathrm{naive}}} \times 100\% \tag{S23-7}
$$

Here, $D_{\mathrm{sec}}$ denotes clip duration in seconds, $f_r = 12.5\ \mathrm{Hz}$ denotes frame rate, $N_{\mathrm{naive}}$ denotes naive padded token count, and $L_{\mathrm{packed}}$ denotes variable-length packed total length.

<details><summary>Detailed Solution and Numerical Verification</summary>

1. The specimen holds **`4`** documents (`3` audio clips plus `1` text replay), where durations `4.8 / 9.6 / 12.0 s` match `60 / 120 / 150` placeholders exactly. It retains **`1`** music exemption and **`1`** overlapped clip at ratio `0.28`.
2. `cu_seqlens = [0, 104, 352, 544, 760]` passes with both reset flags `True`, saving **`23.39%`** padding waste relative to `992` naive padded tokens.

</details>

**Common Pitfall**: Even a single-frame mismatch between audio placeholder count and frame rate shifts every downstream 3D TMRoPE spatio-temporal coordinate in the clip.

---

## Supplementary Notes for Chapter-End Prompts

- **[`q-e23-05`](../chapters_en/23_data-pipelines-omni-pretraining.md#q-e23-05) (Multilingual Temperature Mixing and Replay ODE)**: Plugging four language sizes `[10000, 625, 16, 1]` into Eq. `(23-8)` yields proportions `[93.967%, 5.873%, 0.150%, 0.009%]` at $T_{\mathrm{mix}} = 1$, `[76.923%, 19.231%, 3.077%, 0.769%]` at $T_{\mathrm{mix}} = 2$, and `[55.556%, 27.778%, 11.111%, 5.556%]` (exact `10:5:2:1` ratio) at $T_{\mathrm{mix}} = 4$. With $\eta_{\mathrm{aud}} = 1.2$ and $\eta_{\mathrm{txt}} = 1.0$, enforcing $\Delta_\infty = 1.2(1 - \rho_{\mathrm{txt}})/\rho_{\mathrm{txt}} \le 1.5$ requires a minimum pure-text replay share of $\rho_{\mathrm{txt}} \ge \mathbf{44.44\%}$ (`4/9`).
- **[`q-e23-06`](../chapters_en/23_data-pipelines-omni-pretraining.md#q-e23-06) (`G33` `[3, 5, 4]` Packing Audit and `2×2` Video Reset Coordinates)**: Rectangular padding consumes `15` slots for `12` real tokens (**`20.0%`** waste). Valid block-diagonal causal pairs sum to $6 + 15 + 10 = \mathbf{31}$ against `78` global causal pairs, so omitting `cu_seqlens` leaks **`47`** cross-sample pairs. Matching [`g33_varlen_packing_tmrope_reset.py`](../codes/kernels/g33_varlen_packing_tmrope_reset.py) with `grid_hw = (2, 2)`, resetting sample 3 to $t_{\mathrm{cur}} = 0$ produces exact 3D coordinates **`[(0, 0, 0), (0, 0, 1), (0, 1, 0), (0, 1, 1)]`**.
- **[`q-e23-07`](../chapters_en/23_data-pipelines-omni-pretraining.md#q-e23-07) (`FSDP2` Memory Audit and `USP` Long-Audio Sharding)**: For a `30B` model on `8×A800-80GB`, Eq. `(23-14)` shows `ZeRO-2` per-GPU static model state is $2P + 14P/8 = 3.75P \approx \mathbf{104.77\ GiB}$, overflowing `80 GiB` VRAM, whereas full-shard `FSDP2` cuts static state to $16P/8 = 2P \approx \mathbf{55.88\ GiB}$. Training a `7B` long-audio model (`45,000` tokens, $n_{\mathrm{kv}} = 4$) across 2 nodes (`16×A800`) obeys $P_u \le n_{\mathrm{kv}} = 4$, so choose intra-node `P_u = 4` with inter-node `P_r = 2` (`SP = 8`, outer `N_dp = 2`) or `P_u = 4, P_r = 4` across all 16 GPUs. Ring stages must use Zig-Zag folded pairing so every rank processes identical causal tile counts without tail stragglers.
- **[`q-e23-08`](../chapters_en/23_data-pipelines-omni-pretraining.md#q-e23-08) (Multi-GPU Effective Batch Scaling and BF16 Gradient Underflow)**: Starting from single-GPU $B_{\mathrm{eff,base}} = 1 \times 2 \times 32 = 64$, scaling to `8×A800` at double effective batch `128` (`micro = 2`) gives $A_{\mathrm{accum}} = 128 / (8 \times 2) = \mathbf{8}$ via Eq. `(23-16)` and square-root learning rate $\eta_{\mathrm{new}} = 10^{-4}\sqrt{2} \approx \mathbf{1.414 \times 10^{-4}}$. Because BF16 has only 7 mantissa bits, half an `ulp` near weight magnitude `1.0` is roughly `0.0039`, so `lr = 1e-5` updates round straight to zero unless FP32 master weights and optimizer states are preserved.
