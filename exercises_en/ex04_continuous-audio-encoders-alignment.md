# Companion Solutions · Chapter 4 · Modern Continuous Audio Encoder Backbones and Cross-Modal Norm Calibration

🌐 [简体中文](../exercises/ex04_continuous-audio-encoders-alignment.md) ｜ **English**

> This standalone companion workbook (Volume VII) collects all **11** registered zero-GPU exercises (`E04-01`–`E04-11`) for [Chapter 4 · Modern Continuous Audio Encoder Backbones and Cross-Modal Norm Calibration](../chapters_en/04_continuous-audio-encoders-alignment.md). It verifies strided convolutional receptive fields, strict causal left padding, cross-modal adapter rates and future-leakage tests, Cache-Aware FastConformer dual ring-cache equivalence, Zipformer `BiasNorm`/`SwooshR` primitives, and three-generation AuT downsampling compute budgets. All numbered equations use the dedicated solution namespace `S4-k`.
>
> - **Back to main chapter**: [Chapter 4 · Modern Continuous Audio Encoder Backbones and Cross-Modal Norm Calibration](../chapters_en/04_continuous-audio-encoders-alignment.md)
> - **Batch verification command**: `python3 scripts/omni_lab.py run <cli_spec_id> --trace`

## Core Equations and Exercise Quick Reference

These 11 exercises follow four core threads: downsampling frame rates and strict causal boundaries, cross-modal adapter compression and zero initialization, streaming dual ring-cache equivalence, and Zipformer stability primitives alongside AuT quadratic compute scaling. We begin with the shared strict causal left-padding and waveform receptive-field conversion equations:

$$
p_L^{(l)} = (k_l - 1)\,d_l, \qquad p_R^{(l)} = 0, \qquad R_{\mathrm{wav}} = N_{\mathrm{win}} + (R_{\mathrm{mel}} - 1)\,H
\tag{S4-1}
$$

Here, $k_l$ and $d_l$ denote the kernel width and dilation of convolutional layer $l$, $p_L^{(l)}$ and $p_R^{(l)}$ denote left and right padding steps, $N_{\mathrm{win}}$ and $H$ denote the Mel STFT window length and hop size, and $R_{\mathrm{mel}}$ is the total Mel-axis temporal receptive field.

| Exercise | Tier and Type | Core Topic | CLI Replay ID |
|---|---|---|---|
| [`E04-01`](#e04-01) | `T2` Derivation · Compare | Whisper encoder vs. SenseVoice LFR rate and waveform field | `E02-06` |
| [`E04-02`](#e04-02) | `T2` Derivation · Compare | Qwen3-Omni AuT 2D downsampling vs. Voxtral causal stem | `E02-07` |
| [`E04-03`](#e04-03) | `T2` Derivation · Lab | Causal vs. centered padding spans and naive-pooling distortion | `E02-08` |
| [`E04-04`](#e04-04) | `T4` System · Lab | Frame-stacking MLP and strict causal strided Conv1D leak test | `E02-12` |
| [`E04-05`](#e04-05) | `T4` System · Budget | SALMONN-style windowed Q-Former compression and normalization | `E02-13` |
| [`E04-06`](#e04-06) | `T4` System · Lab | Gated cross-attention XATTN-Dense zero-init identity test | `E02-15` |
| [`E04-07`](#e04-07) | `T2` Derivation · Lab | Symmetric same-padded 1D Conv causing 7-sample future leakage | `E21-12` |
| [`E04-08`](#e04-08) | `T2` Derivation · Budget | Five in-repo audio adapter downsampling and token-rate audit | `V3-E04-08` |
| [`E04-09`](#e04-09) | `T3` Lab · Equivalence | Cache-Aware FastConformer chunk mask and ring-cache parity | `V3-E04-09` |
| [`E04-10`](#e04-10) | `T3` Lab · Derivation | Zipformer BiasNorm scale invariance and SwooshR gradient floor | `V3-E04-10` |
| [`E04-11`](#e04-11) | `T4` System · Budget | Three-generation AuT ladder and 30 s attention compression | `V3-E04-11` |

### Chapter-End Thought Exercises ↔ Companion CLI Solutions

| Chapter Prompt | Core Topic in Main Text | Matching CLI Solution | Coverage Note |
|---|---|---|---|
| [`q-e04-01`](../chapters_en/04_continuous-audio-encoders-alignment.md#q-e04-01) | AuT 4-stage receptive field and Whisper 30 s padding waste | [`E04-02`](#e04-02), [`E04-11`](#e04-11) | Also see Chapter 3 `E03-03`; end notes add `1.5 s / 6.0 s` waste |
| [`q-e04-02`](../chapters_en/04_continuous-audio-encoders-alignment.md#q-e04-02) | Conformer ConvMod six-step shapes and causal traps | End notes below | Standalone from CLI; six-step shapes and parameter count below |
| [`q-e04-03`](../chapters_en/04_continuous-audio-encoders-alignment.md#q-e04-03) | `G08` 24-layer lookahead inflation and dual ring-cache check | [`E04-09`](#e04-09) | End notes compute 24-layer algorithmic delay for $C_{\mathrm{right}} \in \{0, 1, 2\}$ |
| [`q-e04-04`](../chapters_en/04_continuous-audio-encoders-alignment.md#q-e04-04) | Zipformer BiasNorm energy retention and SwooshR asymptotes | [`E04-10`](#e04-10) | End notes compare 3-frame norms at $\mathbf{b}=[-2,-2]$ |
| [`q-e04-05`](../chapters_en/04_continuous-audio-encoders-alignment.md#q-e04-05) | AuT `10 min` block-diagonal pairs and 7-frame CIF trace | [`E04-11`](#e04-11) | Also see Chapter 5 `E05-04`; end notes trace `600 s` and 7 frames |
| [`q-e04-06`](../chapters_en/04_continuous-audio-encoders-alignment.md#q-e04-06) | Pre-RMSNorm residual norm calibration and inverse-gradient law | End notes below | Standalone from CLI; `20×` distortion math and 3-line code below |

---

<a id="e04-01"></a>

### E04-01: Whisper Encoder vs. SenseVoice LFR Front-End Frame Rates and Waveform Fields

- **Type / Difficulty**: Downsampling receptive-field derivation (`T2` Derivation)
- **Replay command**: `python3 scripts/omni_lab.py run E02-06 --trace`

**Problem**: Both encoders ingest `100 Hz`, `80`-dim Mel/Fbank frames ($f_s = 16\ \mathrm{kHz}, N_{\mathrm{win}}=400, H=160$). Whisper starts with two centered convolutions `[(3,1,1), (3,2,1)]`, while SenseVoice applies low-frame-rate stacking LFR ($m = 7, n = 6$). Compute each system's output frame rate, hop duration, raw-waveform receptive field, and LFR stacked channel dimension.

<details><summary>Show reference solution and numerical check</summary>

1. **Whisper two-layer stem**: Total stride $S_2 = 1 \times 2 = 2$ gives `50.0 Hz` output (`20.0 ms` hop). The Mel receptive field is $R_{\mathrm{mel}} = 1 + 2\times 1 + 2\times 1 = 5$ frames; Eq. `(S4-1)` converts this to $400 + (5 - 1)\times 160 = 1{,}040$ waveform samples (`65.0 ms`).
2. **SenseVoice LFR ($m=7, n=6$)**: Emitting one step every `6` frames gives $100 / 6 \approx 16.6667\ \mathrm{Hz}$ (`60.0 ms` hop). Stacking `7` consecutive frames yields $R_{\mathrm{mel}} = 7$, a waveform receptive field of $400 + 6 \times 160 = 1{,}360$ samples (`85.0 ms`), and an expanded channel width of $7 \times 80 = 560$.

</details>

> **Common pitfall**: LFR reaches `16.67 Hz` with zero extra parameters by stacking frames, but channel dimension grows linearly with stack width (`80 -> 560`), so the first linear projection must scale to match.

---

<a id="e04-02"></a>

### E04-02: Qwen3-Omni AuT 2D Downsampling vs. Voxtral Realtime Strict Causal Stem

- **Type / Difficulty**: Streaming front-end comparison (`T2` Derivation)
- **Replay command**: `python3 scripts/omni_lab.py run E02-07 --trace`

**Problem**: Both systems ingest `100 Hz` Mel frames and deliver `12.5 Hz` tokens to the LLM backbone. Qwen3-Omni AuT uses `3` centered `Conv2D(k=(3,3), s=(2,2))` layers; Voxtral Realtime uses `2` strict causal convolutions `[(3,1,1), (3,2,1)]` to `50 Hz`, `32` causal sliding-window attention layers, and a `4×` output frame stack to `12.5 Hz`. Compute their Mel fields, local waveform fields, and convolutional lookahead delays.

<details><summary>Show reference solution and numerical check</summary>

1. **Qwen3-Omni AuT (3 centered 2D convolutions)**: Total stride $S_3 = 2^3 = 8 \Rightarrow 12.5\ \mathrm{Hz}$. Both time and frequency Mel receptive fields equal $1 + 2(1 + 2 + 4) = 15$, yielding a raw-waveform field of $400 + 14 \times 160 = 2{,}640$ samples (`165.0 ms`).
2. **Voxtral Realtime (strict causal stem plus exit stack)**: Two causal stem layers drop the rate to `50 Hz` with $R_{\mathrm{mel}} = 5$ frames (`1,040` samples / `65.0 ms`). Because right padding is zero, convolutional lookahead is strictly `0.0 ms`; downstream causal attention plus `4×` exit stacking still hits `12.5 Hz` (`80.0 ms` step).

</details>

> **Common pitfall**: Reaching the same `12.5 Hz` interface rate via an upfront `8×` centered stem versus a `2×` strict causal stem plus exit stacking yields completely different streaming latency—centered stems always peek ahead, whereas left-padded stems have zero conv lookahead.

---

<a id="e04-03"></a>

### E04-03: Causal vs. Centered Padding Spans and Naive Temporal Mean-Pooling Distortion

- **Type / Difficulty**: Padding-span derivation and spectral distortion lab (`T2` Derivation)
- **Replay command**: `python3 scripts/omni_lab.py run E02-08 --trace`

**Problem**: (1) For a three-layer chain `[(3,2,1)] × 3` ($S_3 = 8, R_3 = 15$), compute the closed input interval and right-lookahead frame count accessed by output index $t = 2$ under strict causal versus centered padding. (2) On an `80`-frame vowel magnitude spectrogram, apply naive block mean pooling down to `50 Hz` and `12.5 Hz` and upsample back, computing the relative Frobenius magnitude error.

$$
\mathcal{I}(t) = \bigl[t\,S_3 - P_3,\; t\,S_3 - P_3 + R_3 - 1\bigr]
\tag{S4-2}
$$

Here, $S_3 = 8$ denotes total stride, $R_3 = 15$ denotes total receptive field, and $P_3$ denotes cumulative input-equivalent left padding.

<details><summary>Show reference solution and numerical check</summary>

1. **Input-span and lookahead derivation**: Let $P_3$ be the effective total left padding reflected to the input layer; output step $t$ reads the closed input interval in Eq. `(S4-2)`:
    - **Strict causal ($P_3 = 14$)**: $t = 2$ spans `[2, 16]`, aligning its right edge with $tS_3 = 16$ for strictly `0` frames of right lookahead.
    - **Centered ($P_3 = 7$)**: $t = 2$ spans `[9, 23]`, peeking `7` future frames past index `16`.
2. **Naive mean-pooling distortion**: Unlearned block averaging followed by repeat upsampling yields a relative Frobenius error of `0.1196` at `50 Hz`, jumping to `0.3570` at `12.5 Hz` as rapid consonant transitions blur away.

</details>

> **Common pitfall**: Centered padding lookahead across strided stacks grows geometrically with incoming stride (`1 + 2 + 4 = 7` frames, not `1` frame). Likewise, naive average pooling smears transients and cannot substitute for learned strided convolutions or frame stacking.

---

<a id="e04-04"></a>

### E04-04: Frame-Stacking MLP and Strict Causal Strided Conv1D Future-Leakage Test

- **Type / Difficulty**: Causality verification lab (`T4` System)
- **Replay command**: `python3 scripts/omni_lab.py run E02-12 --trace`

**Problem**: Given input shape `(B=2, T'=100, d_a=16)`, target width $d_{\mathrm{llm}} = 24$, and downsampling factor $r = 4$, compute output shapes for a frame-stacking MLP and a strict causal `Conv1D(k=5, r=4, p_L=4, p_R=0)`. Inject a massive `+10.0` step perturbation for $t \ge 41$, measure maximum change over the first `11` output steps (`0–10`), and find the output shape after appending `1` trailing flush-zero frame.

<details><summary>Show reference solution and numerical check</summary>

1. **Shapes and causal boundary**: With $T' = 100$ and stride $r = 4$, both adapters output $100 / 4 = 25$ steps, giving shape `(2, 25, 24)`. Under strict causal padding ($k=5, p_L=4, p_R=0$), output index `10` accesses input indices up to $10 \times 4 = 40$.
2. **Leakage and end-of-stream flush check**: Perturbing all frames $t \ge 41$ by `+10.0` changes the first `11` output steps (`0–10`) by exactly `0.0` (zero future leakage). Appending `1` right-side zero frame to flush the stream tail extends output shape to `(2, 26, 24)`.

</details>

> **Common pitfall**: Never trust code inspection alone to certify causality. Always run a perturbation probe that mutates $t > t_0$ and asserts strictly `0.0` delta for all outputs at $t \le t_0$.

---

<a id="e04-05"></a>

### E04-05: SALMONN-Style Windowed Q-Former Compression Ratio and Attention Normalization

- **Type / Difficulty**: Compression adapter verification (`T4` System)
- **Replay command**: `python3 scripts/omni_lab.py run E02-13 --trace`

**Problem**: Given a single utterance feature map (`T' = 102, d_a = 16`), build a windowed Q-Former with window size $W = 17$, $N_q = 1$ query per window, query width $d_q = 12$, and output dimension $d_{\mathrm{llm}} = 24$. Compute output tensor shape, temporal compression factor, and cross-attention weight sum in window `0`.

<details><summary>Show reference solution and numerical check</summary>

1. **Window partitioning and compression**: Non-overlapping windows give $M_w = 102 / 17 = 6$ segments. Emitting $N_q = 1$ projected `24`-dim vector per window produces shape `(1, 6, 24)` and a `17.0×` temporal compression ratio (`50 Hz` down to ~`2.94 Hz`).
2. **Attention normalization check**: Each query applies Softmax cross-attention across its `17` local keys; window `0` weights sum to exactly `1.0`.

</details>

> **Common pitfall**: Windowed Q-Formers save huge KV-cache VRAM on long audio, but compressing ~`0.34 s` of speech into one query vector blurs fine frame-level timestamp alignment.

---

<a id="e04-06"></a>

### E04-06: Gated Cross-Attention XATTN-Dense Zero-Initialization Identity Check

- **Type / Difficulty**: Cross-modal fusion verification (`T4` System)
- **Replay command**: `python3 scripts/omni_lab.py run E02-15 --trace`

**Problem**: Given text hidden states `(1, 8, 16)` and audio context `(1, 25, 16)` fused via $\mathbf{h}' = \mathbf{h} + \tanh(\gamma)\,\operatorname{CrossAttn}(\mathbf{h}, \mathbf{a})$, evaluate the maximum absolute deviation from raw text hidden states at $\gamma = 0.0$ versus $\gamma = 0.8$, plus the cross-attention matrix shape.

<details><summary>Show reference solution and numerical check</summary>

1. **Zero-init identity guard**: Setting the learnable scalar gate $\gamma = 0.0$ gives $\tanh(0) = 0$, silencing the cross-modal branch at step 0. Maximum absolute change from the original text states is strictly `0.0`, preserving frozen LLM language ability.
2. **Active-gate verification**: At $\gamma = 0.8$, $\tanh(0.8) \approx 0.6640$, producing a maximum hidden-state shift of `0.43639`. Attending `8` text queries over `25` audio keys produces cross-attention matrix shape `(8, 25)`.

</details>

> **Common pitfall**: Injecting audio features without zero-gated initialization or residual norm calibration floods the frozen LLM's shallow residual stream with random noise at the start of training.

---

<a id="e04-07"></a>

### E04-07: Symmetric Same-Padded 1D Convolution Causing 7-Sample Future Leakage

- **Type / Difficulty**: Causality counterexample derivation and lab (`T2` Derivation)
- **Replay command**: `python3 scripts/omni_lab.py run E21-12 --trace`

**Problem**: Stack three dilated 1D convolutions with `(kernel, dilation)` pairs `(3, 1)`, `(3, 2)`, and `(3, 4)` on a length-`40` standard-normal sequence (seed `2026`) with zero-mean, std `0.5` kernels. Inject a `+5.0` impulse at $t_0 + 1$ (or a `+5.0` step for all $t > t_0$, where $t_0 = 20$), and compare contaminated history positions and peak leakage between symmetric `same` padding and strict causal left padding.

$$
L_{\mathrm{right}} = \frac{(3-1)\cdot 1}{2} + \frac{(3-1)\cdot 2}{2} + \frac{(3-1)\cdot 4}{2} = 1 + 2 + 4 = 7
\tag{S4-3}
$$

Here, the three summands correspond to the right half-kernel spans at dilations $d_l \in \{1, 2, 4\}$.

<details><summary>Show reference solution and numerical check</summary>

1. **Symmetric right-lookahead sum**: Each symmetric `same`-padded layer reads $(k_l - 1)d_l / 2$ future steps, so total right lookahead accumulates to `7` steps per Eq. `(S4-3)`.
2. **Peak leakage comparison**:
    - **Symmetric `same` padding**: a single impulse corrupts `7` past indices ($t \le 20$) with peak error `1.410685`; a sustained step corrupts the same `7` indices with peak leakage `5.450844`.
    - **Strict causal left padding (Eq. `S4-1`)**: padding `(k_l - 1)d_l` on the left and `0` on the right yields strictly `0.0` history leakage under both impulse and step perturbations.

</details>

> **Common pitfall**: Writing `padding="same"` in a streaming encoder or causal vocoder hides silent future leakage—offline metrics look artificially strong while chunked online inference collapses.

---

<a id="e04-08"></a>

### E04-08: Five In-Repo Audio Adapter Downsampling and Token-Rate Audit

- **Type / Difficulty**: Real config-file audit (`T2` Derivation)
- **Replay command**: `python3 scripts/omni_lab.py run V3-E04-08 --trace`

**Problem**: Inspect five real flagship configurations in the repository (`Qwen3-Omni AuT`, `MiniCPM-o 4.5`, `Voxtral-4B-Realtime`, `Audio Flamingo 3`, and `Qwen3-ASR-1.7B`). Starting from `100 Hz` Log-Mel input, verify each model's encoder width $d_{\mathrm{audio}}$, LLM hidden size $d_{\mathrm{llm}}$, total downsampling ratio, and output audio token rate (`Hz`).

<details><summary>Show reference solution and numerical check</summary>

| Flagship Config Specimen | $d_{\mathrm{audio}}$ | $d_{\mathrm{llm}}$ | Total Downsampling | Output Rate (`Hz`) |
|---|---|---|---|---|
| `Qwen3-Omni AuT` | `1,280` | `2,048` | `8×` | `12.5` |
| `MiniCPM-o 4.5` (`2×` + `pool_step=5`) | `1,024` | `4,096` | `10×` | `10.0` |
| `Voxtral-4B-Realtime` (`len_per_tok=8`) | `1,280` | `3,072` | `8×` | `12.5` |
| `Audio Flamingo 3` | `1,280` | `3,584` | `4×` | `25.0` |
| `Qwen3-ASR-1.7B` | `1,024` | `2,048` | `8×` | `12.5` |

All five systems compress `100 Hz` Mel streams into the `10.0–25.0 Hz` sweet spot: speech understanding and full-duplex systems cluster at `10.0–12.5 Hz`, while fine-grained general-audio reasoner Audio Flamingo 3 keeps `25.0 Hz` temporal resolution.

</details>

> **Common pitfall**: When comparing context cost across multimodal models, never stop at raw Mel frame rate—always verify the full product of stem conv stride and adapter pooling or stacking stride from the real config.

---

<a id="e04-09"></a>

### E04-09: Cache-Aware FastConformer Chunk Causal Mask and Dual Ring-Cache Parity

- **Type / Difficulty**: Streaming attention equivalence test (`T3` Lab)
- **Replay command**: `python3 scripts/omni_lab.py run V3-E04-09 --trace`

**Problem**: On `codes/kernels/g08_cache_aware_chunk_attn.py` with sequence length $T = 6$, main chunk $C_{\mathrm{chunk}} = 2$, left context $C_{\mathrm{left}} = 2$, and right lookahead $C_{\mathrm{right}} = 0$, compute the chunk-causal mask density and compare masked full-sequence forward outputs against streaming dual ring-cache outputs (KV cache capacity `2`). Also check parity on the $T = 29$ demo at $C_{\mathrm{right}} = 0$ and $C_{\mathrm{right}} = 2$.

<details><summary>Show reference solution and numerical check</summary>

1. **Mask density calculation**: $T = 6$ splits into `3` chunks `[0,1]`, `[2,3]`, and `[4,5]`:
    - Chunk 0 (`2` rows) attends only to its own `2` columns: $2 \times 2 = 4$ active entries.
    - Chunk 1 (`2` rows) attends to `2` cached left columns plus `2` local columns: $2 \times 4 = 8$ active entries.
    - Chunk 2 (`2` rows) attends to `2` cached left columns plus `2` local columns: $2 \times 4 = 8$ active entries.
   Total allowed pairs equal $4 + 8 + 8 = 20$ out of $6 \times 6 = 36$, giving density $20 / 36 \approx 0.555556$ (`55.56%`).
2. **Train-inference parity verification**:
    - For `T=6, CM=2, CL=2, CR=0`, the ring buffer holds exactly `2` KV steps, and streaming versus full-masked outputs match to $< 10^{-12}$ (at `float64` machine precision).
    - On the `T=29` standard demo, parity error stays $< 10^{-12}$ for both $C_{\mathrm{right}} = 0$ and $C_{\mathrm{right}} = 2$ (provided lookahead frames are never committed into the historical KV ring buffer).

</details>

> **Common pitfall**: When $C_{\mathrm{right}} > 0$, right-lookahead frames must participate only in the current chunk's attention and never be written into the persistent KV ring cache; premature commitment corrupts every later chunk and breaks train-inference parity.

---

<a id="e04-10"></a>

### E04-10: Zipformer BiasNorm Scale Invariance and SwooshR Non-Zero Negative Gradient

- **Type / Difficulty**: Normalization and activation derivation (`T3` Lab)
- **Replay command**: `python3 scripts/omni_lab.py run V3-E04-10 --trace`

**Problem**: Using Zipformer's `BiasNorm` and `SwooshR` definitions, evaluate `BiasNorm` at $\mathbf{x}_0 = [2, 2]^\top, \mathbf{b}_0 = [1, 1]^\top, \gamma = 0$ and test joint scale invariance when $(\mathbf{x}_0, \mathbf{b}_0)$ are scaled by `5×`. Then verify $\operatorname{SwooshR}(0) = 0$ and compute its negative-axis asymptotic slope as $x \to -\infty$ (checked numerically at $x = -20$).

$$
\operatorname{BiasNorm}(\mathbf{x}) = \mathbf{x} \cdot \frac{\exp(\gamma)}{\sqrt{\frac{1}{D}\sum_{i=1}^{D}(x_i - b_i)^2}}, \qquad
\operatorname{SwooshR}(x) = \ln(1 + e^{x-1}) - 0.08 x - \ln(1 + e^{-1})
\tag{S4-4}
$$

Here, $\mathbf{b} \in \mathbb{R}^D$ denotes the learnable channel bias, $\gamma$ is the log-scale parameter, and $\ln(1 + e^{-1}) \approx 0.313262$ pins the origin to zero.

<details><summary>Show reference solution and numerical check</summary>

1. **Definitions and derivative**: Differentiating `SwooshR` in Eq. `(S4-4)` yields $\operatorname{SwooshR}'(x) = \sigma(x - 1) - 0.08$.
2. **Exact numerical verification**:
    - **BiasNorm**: $\mathbf{x}_0 - \mathbf{b}_0 = [1, 1]^\top$ has RMS `1.0`, so output is `[2.0, 2.0]`. Scaling both $\mathbf{x}$ and $\mathbf{b}$ by `5×` cancels the factor of `5` in numerator and denominator with `0.0` error, whereas holding $\mathbf{b}$ fixed keeps quiet silence frames from being blown up to vowel magnitude.
    - **SwooshR**: $\operatorname{SwooshR}(0) = 0.0$ identically. As $x \to -\infty$, $\sigma(x - 1) \to 0$, so the slope converges to `-0.08` (confirmed by central difference at $x = -20$), preventing dead ReLU units.

</details>

> **Common pitfall**: With a learned bias $\mathbf{b}$, `BiasNorm` preserves relative energy contrast between silence and loud vowels that plain RMSNorm destroys, while `SwooshR`'s `-0.08` negative slope keeps gradients alive throughout deep stacks.

---

<a id="e04-11"></a>

### E04-11: Three-Generation AuT Downsampling Ladder (`25 / 12.5 / 6.25 Hz`) and Attention Compression

- **Type / Difficulty**: Long-sequence compute accounting (`T4` System)
- **Replay command**: `python3 scripts/omni_lab.py run V3-E04-11 --trace`

**Problem**: A `30.0 s` speech clip yields `3,000` frames at `100 Hz`. Compute audio token counts across three AuT generations—Gen 1 (`4×` to `25.0 Hz`), Gen 2 Qwen3 AuT (`8×` to `12.5 Hz`), and Gen 3 Qwen3.5 AuT (`16×` to `6.25 Hz`)—and compute the quadratic self-attention matrix reduction ratios when moving to `6.25 Hz` from `12.5 Hz` and from `25.0 Hz`.

$$
T_{\mathrm{tok}} = \left\lfloor \frac{f_{\mathrm{mel}}}{S}\,T_{\mathrm{dur}} \right\rfloor, \qquad
\eta_{\mathrm{attn}}(S_1 \to S_2) = \left(\frac{T_{\mathrm{tok},1}}{T_{\mathrm{tok},2}}\right)^2
\tag{S4-5}
$$

Here, $f_{\mathrm{mel}} = 100\ \mathrm{Hz}$ denotes the input Mel rate, $S \in \{4, 8, 16\}$ is the total downsampling stride, and $T_{\mathrm{dur}} = 30.0\ \mathrm{s}$ is utterance duration.

<details><summary>Show reference solution and numerical check</summary>

1. **Token count and quadratic compression ratio**: Substitute each downsampling stride into Eq. `(S4-5)`.
2. **Exact numerical check**:
    - `25.0 Hz` tier: `750` tokens.
    - `12.5 Hz` tier (Qwen3 AuT): `375` tokens.
    - `6.25 Hz` tier (Qwen3.5 AuT): $\lfloor 30 \times 6.25 \rfloor = 187$ tokens.
    - **Quadratic attention compression**: `12.5 Hz -> 6.25 Hz` yields $(375/187)^2 = 4.021419\times$ (ideal `4×`); `25.0 Hz -> 6.25 Hz` yields $(750/187)^2 = 16.085676\times$ (ideal `16×`).

</details>

> **Common pitfall**: Halving the token rate down to `6.25 Hz` cuts linear projections and KV cache by `2×`, and shrinks quadratic self-attention pairs by more than `4×`, unlocking long-form audio-visual context windows.

---

## Chapter-End Thought-Exercise Notes

This section completes the standalone and extended-parameter prompts from [Chapter 4 Exercises](../chapters_en/04_continuous-audio-encoders-alignment.md#q-e04-01).

- **[`q-e04-01`](../chapters_en/04_continuous-audio-encoders-alignment.md#q-e04-01) (AuT Four-Stage Conv and Whisper `1.5 s / 6.0 s` Padding Waste)**:
  <details><summary>Show supplementary notes and arithmetic</summary>

  1. **AuT four-stage stem**: Four `(k=3, s=2, d=1)` layers produce stride $S_4 = 16$ (`6.25 Hz`), Mel receptive field $R_{\mathrm{mel}} = 1 + 2(1+2+4+8) = 31$ frames, waveform field $400 + 30\times 160 = 5{,}200$ samples (`325.0 ms`), and centered right lookahead `1 + 2 + 4 + 8 = 15` frames (`150 ms`).
  2. **Whisper `30 s` fixed-window waste**: A `1.5 s` clip uses `5.0%` of the window, wasting `1 - 1.5/30 = 95.00%` of linear compute and `1 - (1.5/30)^2 = 99.75%` of quadratic attention pairs. A `6.0 s` clip wastes `80.00%` linearly and `96.00%` quadratically.

  </details>

- **[`q-e04-02`](../chapters_en/04_continuous-audio-encoders-alignment.md#q-e04-02) (Conformer `ConvMod` Six-Step Shapes, Parameter Count, and Causal Refactor)**:
  <details><summary>Show supplementary notes and arithmetic</summary>

  Tracking `(B=4, T=125, D=512)` through Eq. `(4-5)`: `(1) LayerNorm -> (4, 125, 512)` (`2D = 1,024` params); `(2) PWConv1D_{D->2D} -> (4, 125, 1024)` (`525,312` params with bias); `(3) GLU -> (4, 125, 512)` (`0` params); `(4) DWConv1D_{K_c=9} -> (4, 125, 512)` (`9 × 512 + 512 = 5,120` params with bias); `(5) Norm + SiLU -> (4, 125, 512)` (`1,024` params); `(6) PWConv1D_{D->D} + Dropout -> (4, 125, 512)` (`262,656` params with bias), totaling ~`0.795 M` parameters. Making `ConvMod` streaming-causal requires left padding `8` and right padding `0` on `K_c = 9` (eliminating `4` future frames of leakage) and replacing `BatchNorm` with `LayerNorm` so batch statistics never leak future frames.

  </details>

- **[`q-e04-03`](../chapters_en/04_continuous-audio-encoders-alignment.md#q-e04-03) (`24`-Layer FastConformer Lookahead Inflation and Premature KV Commit Bug)**:
  <details><summary>Show supplementary notes and arithmetic</summary>

  Applying Eq. `(4-7)`, $T_{\mathrm{algo}} = (C_{\mathrm{chunk}} + N_{\mathrm{lyr}} C_{\mathrm{right}})\Delta t$, with $N_{\mathrm{lyr}} = 24, C_{\mathrm{chunk}} = 4, \Delta t = 80\ \mathrm{ms}$ locks delay at **`320 ms`** for $C_{\mathrm{right}} = 0$, inflates to $(4 + 24)\times 80 = \mathbf{2{,}240\ \mathrm{ms}}$ for $C_{\mathrm{right}} = 1$, and explodes to $(4 + 48)\times 80 = \mathbf{4{,}160\ \mathrm{ms}}$ for $C_{\mathrm{right}} = 2$. At non-divisible length `T = 37`, dual ring-cache parity holds to $< 10^{-12}$; erroneously committing right-lookahead frames into the KV cache feeds stale, context-truncated keys to every subsequent chunk and immediately breaks parity.

  </details>

- **[`q-e04-04`](../chapters_en/04_continuous-audio-encoders-alignment.md#q-e04-04) (`BiasNorm` Energy Contrast and `SwooshR` Dual Asymptotic Slopes)**:
  <details><summary>Show supplementary notes and arithmetic</summary>

  With $\mathbf{b} = [-2, -2]$ and $\gamma = 0$, standard `RMSNorm` maps all three frames onto `[1, 1]` (Euclidean norm `1.4142`), erasing silence-versus-vowel contrast. `BiasNorm` maps silence `[0.004, 0.004]` to `[0.0020, 0.0020]` (norm `0.0028`), soft speech `[1, 1]` to `[0.3333, 0.3333]` (norm `0.4714`), and loud vowels `[4, 4]` to `[0.6667, 0.6667]` (norm `0.9428`), faithfully preserving loudness hierarchy. Differentiating `SwooshR` gives $\sigma(x - 1) - 0.08$, approaching `-0.08` as $x \to -\infty$ and `1 - 0.08 = +0.92` as $x \to +\infty$.

  </details>

- **[`q-e04-05`](../chapters_en/04_continuous-audio-encoders-alignment.md#q-e04-05) (`10 min` AuT Block-Diagonal Pairs and 7-Frame CIF Water-Level Trace)**:
  <details><summary>Show supplementary notes and arithmetic</summary>

  1. **Block-diagonal attention pairs**: `600 s × 6.25 Hz = 3,750` steps. Full bidirectional self-attention takes $3{,}750^2 = \mathbf{14{,}062{,}500}$ pairs. At $W = 8\ \mathrm{s}$, `75` blocks of `50` steps take $75 \times 50^2 = \mathbf{187{,}500}$ pairs (`75×` cut); at $W = 1\ \mathrm{s}$, `600` blocks of ~`6.25` steps take ~**`23,438`** pairs (`600×` cut).
  2. **7-frame CIF trace (threshold `10`)**: Weights `[2, 5, 4, 1, 6, 4, 3]` sum to `25`. Running accumulator: `2 -> 7 -> 11` (fires at `t=2`, carryover `1`) `-> 2 -> 8 -> 12` (fires at `t=5`, carryover `2`) `-> 5`. Two tokens fire with residual `5`, conserving $2\times 10 + 5 = 25$ exactly.

  </details>

- **[`q-e04-06`](../chapters_en/04_continuous-audio-encoders-alignment.md#q-e04-06) (Pre-RMSNorm `20×` Norm Distortion and Calibration Snippet)**:
  <details><summary>Show supplementary notes and arithmetic</summary>

  1. **Dual distortion**: An adapter output RMS of `0.70` is exactly **`20×`** the text embedding RMS $\sigma_{\mathrm{txt}} = 0.035$. By Eqs. `(4-17)` and `(4-18)`, shallow sublayer updates shrink to `1/20 = 5%` of the residual stream (rigid passthrough), while the $\operatorname{RMSNorm}$ Jacobian norm scales inversely with input RMS, attenuating adapter gradients by **`20×`**. The true root cause is residual-stream scale mismatch and the inverse-gradient law, not Softmax overflow (modern kernels subtract the max logit).
  2. **Three-line calibration initialization**:
     ```python
     self.calib_norm = nn.RMSNorm(d_llm, elementwise_affine=False)
     self.calib_scale = nn.Parameter(torch.tensor(0.035))  # initialize to empirical sigma_txt
     z_audio = self.calib_norm(proj_out) * self.calib_scale
     ```

  </details>
