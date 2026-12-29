# Companion Solutions · Chapter 1 · Problem Definition, Rate Mismatch, Cascade Bottlenecks, and Six Omni-Modal Paradigms

🌐 [简体中文](../exercises/ex01_problem-definition.md) ｜ **English**

> This standalone companion workbook (Volume VII) collects all **10** registered zero-GPU exercises (`E01-01`–`E01-10`) for [Chapter 1 · Problem Definition, Rate Mismatch, Cascade Bottlenecks, and Six Omni-Modal Paradigms](../chapters_en/01_problem-definition.md). It covers system-class boundaries, the modality rate ladder, discrete bitrate compression, quadratic attention scaling, GQA KV-cache budgets, six architectural paradigms, hop-normalized RTF traps, causal lookahead latency, and end-to-end V2V latency waterfalls. All numbered equations use the dedicated solution namespace `S1-k` so they never collide with chapter equation numbers.
>
> - **Back to main chapter**: [Chapter 1 · Problem Definition, Rate Mismatch, Cascade Bottlenecks, and Six Omni-Modal Paradigms](../chapters_en/01_problem-definition.md) | **Vol. 7 Index**: [Standalone Solutions Index](README.md)
> - **Run chapter verifier**: `.venv/bin/python scripts/omni_lab.py run ch01 --list` (step-by-step trace: `.venv/bin/python scripts/omni_lab.py run E01-08 --trace`)
> - **Check student stubs**: `.venv/bin/python scripts/omni_lab.py check ch01` (covers `E01-02` and `E01-04`)

## Core Equations and Exercise Quick Reference

These 10 exercises follow four computational threads: system-class contracts, sequence-rate and bitrate compression, quadratic attention and KV-cache memory walls, and real-time hop-normalized RTF plus end-to-end V2V waterfalls. We begin with the shared sequence-length and multi-codebook layout relations used across the rate-ladder problems:

$$
T_{\mathrm{aud}} = \lfloor f_r D \rfloor, \qquad
N_{\mathrm{flat}} = T_{\mathrm{aud}} \cdot Q, \qquad
N_{\mathrm{delay}} = T_{\mathrm{aud}} + Q - 1
\tag{S1-1}
$$

Here, $f_r$ denotes the frame or sample rate in $\mathrm{Hz}$, $D$ denotes audio duration in seconds, $Q$ is the number of parallel codebook layers, $T_{\mathrm{aud}}$ is the parallel temporal step count, $N_{\mathrm{flat}}$ is the fully flattened sequence length, and $N_{\mathrm{delay}}$ is the delay-pattern step count.

| Exercise | Tier and Type | Core Topic | Chapter Section | CLI Replay ID | Student Check |
|---|---|---|---|---|---|
| [`E01-01`](#e01-01) | `T1` Warm-up · Classify | Strict boundary classification across five audio and omni systems | [§1.1.1](../chapters_en/01_problem-definition.md#sec-1-1-1) | `E01-01` | — |
| [`E01-02`](#e01-02) | `T1` Warm-up · Budget | Audio-to-text modality rate ladder (60 seconds and 10 minutes) | [§1.2.1](../chapters_en/01_problem-definition.md#sec-1-2-1) | `E01-02` | `omni_lab.py check E01-02` |
| [`E01-03`](#e01-03) | `T2` Derivation · Budget | Multi-codebook sequence expansion and 128k context horizon | [§1.2.1](../chapters_en/01_problem-definition.md#sec-1-2-1) | `E01-03` | — |
| [`E01-04`](#e01-04) | `T2` Derivation · Budget | Quadratic self-attention compute explosion and squared savings | [§1.2.3](../chapters_en/01_problem-definition.md#sec-1-2-3) | `E01-04` | `omni_lab.py check E01-04` |
| [`E01-05`](#e01-05) | `T1` Warm-up · Budget | 2025–2026 discrete audio tokenizer bitrates and PCM compression | [§1.2.2](../chapters_en/01_problem-definition.md#sec-1-2-2) | `E01-05` | — |
| [`E01-06`](#e01-06) | `T2` Derivation · Budget | Long-context GQA KV-cache memory budget in binary units | [§1.2.3](../chapters_en/01_problem-definition.md#sec-1-2-3) | `E01-06` | — |
| [`E01-07`](#e01-07) | `T3` Lab · Comparison | Six-paradigm 10-minute step budgets and cold-start TTFA ranges | [§1.3.2](../chapters_en/01_problem-definition.md#sec-1-3-2) | `E01-07` | — |
| [`E01-08`](#e01-08) | `T3` Lab · Diagnostics | Hop-normalized RTF and the analysis-window length trap | [§1.4.1](../chapters_en/01_problem-definition.md#sec-1-4-1) | `E01-08` | — |
| [`E01-09`](#e01-09) | `T3` Lab · Budget | Algorithmic latency and TTFA for strict causality vs. 3-frame lookahead | [§1.4.1](../chapters_en/01_problem-definition.md#sec-1-4-1) | `E01-09` | — |
| [`E01-10`](#e01-10) | `T3` Lab · Budget | Cascaded vs. native full-duplex V2V latency and endpoint sensitivity | [§1.4.2](../chapters_en/01_problem-definition.md#sec-1-4-2) | `E01-10` | — |

### Chapter-End Core Prompts and Companion Solutions

| Chapter Prompt | Core Topic in Main Text | Matching Solution | Routing Note |
|---|---|---|---|
| [`q-e01-01`](../chapters_en/01_problem-definition.md#q-e01-01) | Rate ladder (`60 s` and `600 s`) | [`E01-02`](#e01-02) | Full derivation and check in this workbook, with student stub |
| [`q-e01-02`](../chapters_en/01_problem-definition.md#q-e01-02) | GQA KV-cache budget and `24 GiB` endurance | [`E01-06`](#e01-06) | Exact binary-unit (`KiB/MiB/GiB`) ledger in this workbook |
| [`q-e01-03`](../chapters_en/01_problem-definition.md#q-e01-03) | Hop-normalized RTF, window trap, and alternating queue | [`E01-08`](#e01-08) | Includes `60 s` backlog and 6-step queue recurrence |
| [`q-e01-04`](../chapters_en/01_problem-definition.md#q-e01-04) | Cascaded vs. native full-duplex V2V waterfall | [`E01-10`](#e01-10) | Includes speedup factor and `650 ms` endpoint share |
| [`q-e01-05`](../chapters_en/01_problem-definition.md#q-e01-05) | DPI sarcasm channel and `81.13%` text loss | [`ex11 · E11-01`](ex11_paralinguistics-emotion-asa.md#e11-01) | Hosted in Chapter 11 paralinguistics alongside Voice Tax [`E11-02`](ex11_paralinguistics-emotion-asa.md#e11-02) |

---

<a id="e01-01"></a>

### E01-01: Strict Boundary Classification Across Five Audio and Omni Systems

- **Type / Difficulty**: Conceptual classification (`T1` Warm-up)
- **Replay command**: `.venv/bin/python scripts/omni_lab.py run E01-01 --trace`

**Problem**: Using the modality-domain contracts in [§1.1.1](../chapters_en/01_problem-definition.md#sec-1-1-1) and the L0–L3 duplex hierarchy in [§1.1.2](../chapters_en/01_problem-definition.md#sec-1-1-2), classify five systems. (1) An offline QA model accepting environmental sounds plus text and outputting text. (2) An offline continuation model accepting raw spoken waveforms and outputting raw spoken waveforms. (3) A single dialogue model tracking continuous bidirectional speech on one fixed frame clock while emitting text and speech together. (4) A model taking text, audio, image, and video inputs, emitting synchronized text and speech, and carrying an L1 duplex head. (5) A bidirectional speech service paired with external L0 VAD and a flight-rebooking API callback.

<details><summary>Show reference solution and classification rationale</summary>

1. **Three-step boundary check**: Verify in order whether acoustic scope extends beyond pure speech $\mathcal{S}$ to general audio $\mathcal{A}$, whether vision $\mathcal{I}/\mathcal{V}$ or built-in L0–L3 dual-stream control is present, and whether closed-loop external tools $\mathcal{U}_{\mathrm{tool}}$ mutate real-world state.
2. **Classification of all five systems**:
    - (1) **ALM**: Accepts general environmental acoustics $\mathcal{A}$ alongside text and outputs text offline, without duplex control or external tool execution.
    - (2) **SLM**: Operates strictly within the pure speech domain $\mathcal{S}$ for both input and output, with no visual inputs or live duplex clock.
    - (3) **SDM (Full-Duplex L2)**: Tracks both user and system channels synchronously on a single fixed frame clock inside one model while generating text and speech.
    - (4) **OLM**: Ingests text, audio, image, and video natively while emitting synchronized multimodal streams with an L1 duplex head.
    - (5) **Voice Agent**: Even with an external L0 VAD front end, executing a flight-rebooking API callback introduces closed-loop external state mutation, placing the service in the Voice Agent class.

</details>

> **Common pitfall**: Do not equate every voice chatbot with a Voice Agent, nor conflate speech-only SLMs with general-audio ALMs. Turning off external tool execution in system (5) immediately drops its classification back to SDM.

---

<a id="e01-02"></a>

### E01-02: Audio-to-Text Modality Rate Ladder (60 Seconds and 10 Minutes)

- **Type / Difficulty**: Rate accounting and stub check (`T1` Warm-up)
- **Replay command**: `.venv/bin/python scripts/omni_lab.py run E01-02 --trace` | **Student check**: `.venv/bin/python scripts/omni_lab.py check E01-02`

**Problem**: Taking natural spoken text at `4 tok/s` as baseline, apply Eq. `(S1-1)` (chapter Eq. `1-1`) to compute unit counts for $D = 60\ \mathrm{s}$ and $D = 600\ \mathrm{s}$ (10 minutes) across six representations: `24 kHz` raw PCM, `100 Hz` log-Mel spectrograms, `50 Hz` self-supervised features, flattened `75 Hz × 8` EnCodec, `12.5 Hz × 8` Mimi (keeping temporal steps separate from flattened totals), and text tokens. Then calculate the multiples relative to text for `24 kHz` PCM, flattened EnCodec, and Mimi temporal steps.

<details><summary>Show reference solution and numerical check</summary>

1. **Unit counts for `60 s`**: Substituting into $T_{\mathrm{aud}} = \lfloor f_r D \rfloor$ and $N_{\mathrm{flat}} = T_{\mathrm{aud}} \cdot Q$ gives `1,440,000` samples for `24 kHz` PCM, `6,000` frames for `100 Hz` Mel, `3,000` frames for `50 Hz` SSL, `75 × 60 × 8 = 36,000` tokens for flattened EnCodec, `12.5 × 60 = 750` temporal steps (`6,000` flattened tokens) for Mimi, and `4 × 60 = 240` tokens for text.
2. **Unit counts for `600 s` (10 minutes)**: Scaling duration by 10 scales every entry linearly to `14,400,000`, `60,000`, `30,000`, `360,000`, `7,500` (`60,000` flattened), and `2,400`.
3. **Multiples relative to text**: Each multiple depends only on the per-second rate ratio $f_r Q / 4$ (independent of $D$), giving **`6,000.0×`** for `24 kHz` PCM, **`150.0×`** for flattened EnCodec, and **`3.125×`** for Mimi temporal steps.

</details>

> **Common pitfall**: Always separate parallel backbone temporal steps (`12.5 Hz` for Mimi) from flattened total tokens (`100 tok/s`). Flattening all 8 codebooks makes `75 Hz` EnCodec six times longer than a `100 Hz` Mel spectrogram.

---

<a id="e01-03"></a>

### E01-03: Multi-Codebook Sequence Expansion and the 128k Context Horizon

- **Type / Difficulty**: Sequence layout derivation and context budget (`T2` Derivation)
- **Replay command**: `.venv/bin/python scripts/omni_lab.py run E01-03 --trace`

**Problem**: Consider EnCodec ($f_r = 75\ \mathrm{Hz}, Q = 8$) and Mimi ($f_r = 12.5\ \mathrm{Hz}, Q = 8$). Using Eq. `(S1-1)` (chapter Eqs. `1-1` and `1-2`), compute EnCodec flattened token counts and delay-pattern steps, along with Mimi flattened token counts and parallel temporal steps, at `60 s`, `600 s`, and `3,600 s` (1 hour). Then calculate the maximum continuous audio minutes fitting inside a binary `128k` (`131,072`-token) context window for flattened EnCodec versus Mimi temporal steps.

<details><summary>Show reference solution and numerical check</summary>

1. **Sequence lengths across three durations**:
    - **EnCodec**: Flattened lengths $N_{\mathrm{flat}} = 600 D$ are **`36,000`**, **`360,000`**, and **`2,160,000`** tokens; delay-pattern steps $N_{\mathrm{delay}} = 75 D + 7$ are **`4,507`**, **`45,007`**, and **`270,007`** steps.
    - **Mimi**: Flattened lengths $N_{\mathrm{flat}} = 100 D$ are **`6,000`**, **`60,000`**, and **`360,000`** tokens; parallel temporal steps $T_{\mathrm{aud}} = 12.5 D$ are **`750`**, **`7,500`**, and **`45,000`** steps.
2. **Binary `128k` (`131,072`) horizon**: Flattened EnCodec consumes `36,000` tokens per minute, capping out at $131{,}072 / 36{,}000 \approx \mathbf{3.6409}$ minutes. Mimi temporal steps consume only `750` steps per minute, reaching $131{,}072 / 750 \approx \mathbf{174.7627}$ minutes (about `2.91` hours).

</details>

> **Common pitfall**: Verify the binary `131,072`-token convention before dividing, and note that a delay pattern adds only a constant $Q - 1 = 7$ steps rather than multiplying the sequence by $Q$.

---

<a id="e01-04"></a>

### E01-04: Quadratic Self-Attention Compute Explosion and Squared Frame-Rate Savings

- **Type / Difficulty**: Compute scaling derivation and stub check (`T2` Derivation)
- **Replay command**: `.venv/bin/python scripts/omni_lab.py run E01-04 --trace` | **Student check**: `.venv/bin/python scripts/omni_lab.py check E01-04`

**Problem**: For 10 minutes ($D = 600\ \mathrm{s}$) of audio with hidden dimension $d_{\mathrm{model}} = 4{,}096$, compute sequence length $N$, attention pair count $N^2$, and single-layer core attention compute $C_{\mathrm{attn}}$ (in `GFLOPs`) for `100 Hz` Mel, `50 Hz` SSL, `12.5 Hz` Mimi, and `4 tok/s` text. Verify the squared compute reduction ratios relative to `100 Hz`.

$$
C_{\mathrm{attn}} = 4 N^2 d_{\mathrm{model}}, \qquad
\frac{C_{\mathrm{attn}}(f_{r,1})}{C_{\mathrm{attn}}(f_{r,2})} = \left(\frac{f_{r,1}}{f_{r,2}}\right)^2
\tag{S1-2}
$$

Here, $N = \lfloor f_r D \rfloor$ is the backbone sequence length, $d_{\mathrm{model}}$ is the model hidden dimension, the factor `4` accounts for both $QK^\top$ scoring and $AV$ value aggregation at `2 FLOPs` per multiply-accumulate, and $f_{r,1}, f_{r,2}$ denote the two frame rates being compared.

<details><summary>Show reference solution and numerical check</summary>

1. **Sequence lengths and single-layer core compute**: With $d_{\mathrm{model}} = 4{,}096$ and $4 d_{\mathrm{model}} = 16{,}384$, dividing by $10^9$ converts raw FLOPs to `GFLOPs`:
    - `100 Hz` Mel: $N = 60{,}000$, $N^2 = 3.6 \times 10^9$, $C_{\mathrm{attn}} = \mathbf{58,982.4\ \mathrm{GFLOPs}}$.
    - `50 Hz` SSL: $N = 30{,}000$, $N^2 = 9.0 \times 10^8$, $C_{\mathrm{attn}} = \mathbf{14,745.6\ \mathrm{GFLOPs}}$.
    - `12.5 Hz` Mimi: $N = 7{,}500$, $N^2 = 5.625 \times 10^7$, $C_{\mathrm{attn}} = \mathbf{921.6\ \mathrm{GFLOPs}}$.
    - `4 tok/s` text: $N = 2{,}400$, $N^2 = 5.76 \times 10^6$, $C_{\mathrm{attn}} = \mathbf{94.3718\ \mathrm{GFLOPs}}$ (about `94.37 GFLOPs`).
2. **Squared reduction ratios**: Lowering the rate from `100 Hz` to `50 Hz`, `12.5 Hz`, and `4 tok/s` shrinks sequence length by `2×`, `8×`, and `25×`, which cuts quadratic attention compute by **`4.0×`**, **`64.0×`**, and **`625.0×`**.

</details>

> **Common pitfall**: Core attention involves two matrix multiplications ($QK^\top$ and $AV$) at two FLOPs per multiply-add, so the prefactor is `4` rather than `2`. Cutting frame rate by `8×` delivers a full `64×` quadratic compute saving.

---

<a id="e01-05"></a>

### E01-05: 2025–2026 Discrete Audio Tokenizer Bitrates and 24 kHz PCM Compression Ratios

- **Type / Difficulty**: Information-theoretic bitrate accounting (`T1` Warm-up)
- **Replay command**: `.venv/bin/python scripts/omni_lab.py run E01-05 --trace`

**Problem**: Calculate exact decimal bitrates (`bps`) and compression ratios relative to `24 kHz / 16-bit` mono PCM (`384,000 bps`) for three discrete audio tokenizers: (1) **MOSS-Audio-Tokenizer 16-codebook tier** ($f_r = 12.5\ \mathrm{Hz}, Q = 16, V_q = 1{,}024$); (2) **WavTokenizer single-codebook tier** ($f_r = 40\ \mathrm{Hz}, Q = 1, V_1 = 4{,}096$); and (3) **DualCodec 6-codebook asymmetric tier** ($f_r = 12.5\ \mathrm{Hz}, V_1 = 16{,}384$, layers `2..6` at $V_q = 1{,}024$). Then compare 60-second temporal step counts between WavTokenizer and DualCodec.

$$
R = f_r \sum_{q=1}^{Q} \log_2 V_q \quad [\mathrm{bps}], \qquad
\rho_{\mathrm{comp}} = \frac{f_s \cdot B_{\mathrm{bit}}}{R}
\tag{S1-3}
$$

Here, $V_q$ denotes the vocabulary size of codebook layer $q$, $R$ is the decimal bitrate in $\mathrm{bps}$, $f_s = 24{,}000\ \mathrm{Hz}$ and $B_{\mathrm{bit}} = 16\ \mathrm{bit}$ are the raw PCM sample rate and bit depth, and $\rho_{\mathrm{comp}}$ is the compression ratio.

<details><summary>Show reference solution and numerical check</summary>

1. **Bit depths, bitrates, and compression ratios**: Since $1{,}024 = 2^{10}$, $4{,}096 = 2^{12}$, and $16{,}384 = 2^{14}$, per-frame bit depths are `16 × 10 = 160 bit`, `12 bit`, and `14 + 5 × 10 = 64 bit`. Multiplying by $f_r$ and dividing into `384,000 bps` gives:
    - **MOSS-Audio-Tokenizer (16-cb)**: $R = 12.5 \times 160 = \mathbf{2,000.0\ \mathrm{bps}}$ (`2.0 kbps`), compression ratio $\rho_{\mathrm{comp}} = \mathbf{192.0\times}$.
    - **WavTokenizer (40 Hz single-cb)**: $R = 40 \times 12 = \mathbf{480.0\ \mathrm{bps}}$, compression ratio $\rho_{\mathrm{comp}} = \mathbf{800.0\times}$.
    - **DualCodec (12.5 Hz 6-cb)**: $R = 12.5 \times 64 = \mathbf{800.0\ \mathrm{bps}}$, compression ratio $\rho_{\mathrm{comp}} = \mathbf{480.0\times}$.
2. **60-second temporal step trade-off**: Although WavTokenizer achieves a lower bitrate, `60 s` requires `2,400` temporal steps versus `750` for DualCodec, so DualCodec cuts quadratic backbone attention by $(40 / 12.5)^2 = \mathbf{10.24\times}$.

</details>

> **Common pitfall**: Do not judge tokenizers by bitrate (`bps`) alone without checking backbone frame rate $f_r$. A high-frame-rate single-codebook tokenizer saves transmission bits yet inflates long-context attention and KV-cache cost quadratically.

---

<a id="e01-06"></a>

### E01-06: Long-Context GQA KV-Cache Memory Budget in Binary Units

- **Type / Difficulty**: Memory budget derivation (`T2` Derivation)
- **Replay command**: `.venv/bin/python scripts/omni_lab.py run E01-06 --trace`

**Problem**: Consider a grouped-query attention backbone with $L_{\mathrm{lyr}} = 32$ layers, $n_{\mathrm{kv}} = 8$ KV heads, head dimension $d_k = 128$, concurrency $B = 1$, and FP16 precision ($b_{\mathrm{elem}} = 2\ \mathrm{B}$). Using binary units (`KiB / MiB / GiB`, base `1,024`), compute three items: (1) per-token KV footprint; (2) 10-minute VRAM at `4 tok/s`, `12.5 Hz`, `50 Hz`, and `600 tok/s`, plus 1 hour at `12.5 Hz`; and (3) maximum continuous audio minutes fitting inside a pure `24 GiB` KV budget at `12.5 Hz` versus `600 tok/s`.

$$
\mathrm{VRAM}_{\mathrm{KV}} = 2 L_{\mathrm{lyr}} B n_{\mathrm{kv}} N d_k b_{\mathrm{elem}} \quad [\mathrm{bytes}]
\tag{S1-4}
$$

Here, $L_{\mathrm{lyr}}$ is the Transformer layer count, $B$ is concurrency, $n_{\mathrm{kv}}$ is the number of GQA key-value heads, $N$ is the cached token count, $d_k$ is the head dimension, $b_{\mathrm{elem}}$ is bytes per element, and the factor `2` stores both keys and values.

<details><summary>Show reference solution and numerical check</summary>

1. **Per-token KV cost**: Setting $N = 1$ yields $2 \times 32 \times 1 \times 8 \times 128 \times 2 = 131{,}072\ \mathrm{B} = \mathbf{128.0\ \mathrm{KiB/token}}$ (exactly `1 MiB` for every 8 steps).
2. **VRAM across durations and rates**:
    - 10 minutes at `4 tok/s` (`2,400` steps): `2,400 / 8 =` **`300.0 MiB`**.
    - 10 minutes at `12.5 Hz` (`7,500` steps): `7,500 / 8 =` **`937.5 MiB`**.
    - 10 minutes at `50 Hz` (`30,000` steps): `3,750 MiB / 1,024 =` **`3.6621 GiB`**.
    - 10 minutes at `600 tok/s` (`360,000` steps): `45,000 MiB / 1,024 =` **`43.9453 GiB`**.
    - 1 hour at `12.5 Hz` (`45,000` steps): `5,625 MiB / 1,024 =` **`5.4932 GiB`**.
3. **`24 GiB` pure-KV endurance**: Total capacity holds $24 \times 1{,}024 \times 8 = 196{,}608$ steps. At `12.5 Hz` (`750` steps/min), the budget lasts **`262.14` minutes**; at `600 tok/s` (`36,000` steps/min), it lasts only **`5.46` minutes**.

</details>

> **Common pitfall**: Always include the key-plus-value factor of `2` and convert strictly in base `1,024` (`MiB / GiB`). A single `24 GiB` GPU cannot hold even six minutes of flattened `600 tok/s` audio, explaining why streaming systems converge around low-frame-rate backbones.

---

<a id="e01-07"></a>

### E01-07: Six-Paradigm 10-Minute Step Budgets and Cold-Start TTFA Ranges

- **Type / Difficulty**: Architectural comparison (`T3` Lab)
- **Replay command**: `.venv/bin/python scripts/omni_lab.py run E01-07 --trace`

**Problem**: For 10 minutes ($600\ \mathrm{s}$) of continuous audio input, compare backbone step counts and typical cold-start time-to-first-audio (TTFA) ranges across Paradigm A (`4 tok/s` text entry) and Paradigms B–F (`12.5 Hz` backbone clock). Identify the two paradigms that stay below `250 ms` most reliably and explain why.

<details><summary>Show reference solution and numerical check</summary>

1. **10-minute step counts and cold-start TTFA ranges**:
    - **Paradigm A (Cascade)**: Consumes only **`2,400`** backbone steps, yet serial VAD, ASR, LLM, and TTS waiting places TTFA at **`700–1,500 ms`**.
    - **Paradigm B (Continuous encoder plus adapter)**: Takes **`7,500`** steps and emits text understanding outputs only (no audio TTFA).
    - **Paradigm C (Single-stream discrete interleaving)**: Takes **`7,500`** steps with typical TTFA around **`300–800 ms`**.
    - **Paradigm D (Temporal–depth full-duplex)**: Takes **`7,500`** steps with typical TTFA in **`160–250 ms`**.
    - **Paradigm E (Thinker–Talker dual-brain)**: Takes **`7,500`** steps with typical TTFA in **`210–250 ms`**.
    - **Paradigm F (Continuous latents and diffusion)**: Takes **`7,500`** steps with TTFA spanning **`150–1,000 ms`** depending on block size and denoising steps.
2. **Two reliable sub-`250 ms` paradigms**: **Paradigm D** eliminates full-utterance VAD pauses through a fixed dual-track clock, while **Paradigm E** pairs small-chunk streaming encoding with a lightweight concurrent Talker.

</details>

> **Common pitfall**: Fewest backbone steps does not imply fastest first audio. Paradigm A uses only `2,400` text steps yet trails all streaming native designs in response latency because it waits out serial endpointing and three chained engines.

---

<a id="e01-08"></a>

### E01-08: Hop-Normalized Real-Time Factor and the Analysis-Window Trap

- **Type / Difficulty**: Real-time diagnostics and queue recurrence (`T3` Lab)
- **Replay command**: `.venv/bin/python scripts/omni_lab.py run E01-08 --trace`

**Problem**: A streaming acoustic front end uses analysis window $D_{\mathrm{win}} = 25\ \mathrm{ms}$, frame hop $D_{\mathrm{hop}} = 10\ \mathrm{ms}$, and measured per-step compute $T_{\mathrm{proc}} = 12\ \mathrm{ms}$. Calculate three results: (1) true hop-normalized $\mathrm{RTF}_{\mathrm{true}}$ and $\mathrm{RTFx}$; (2) erroneous window-divided $\mathrm{RTF}_{\mathrm{fake}}$ and its understatement factor; and (3) queue backlog after `60 s` of continuous streaming. Finally, trace the first 6 queueing waits if per-frame compute alternates between `15 ms` and `4 ms` at `10 ms` arrival spacing.

$$
\mathrm{RTF}_{\mathrm{true}} = \frac{T_{\mathrm{proc}}}{D_{\mathrm{hop}}}, \qquad
\mathrm{RTFx} = \frac{1}{\mathrm{RTF}_{\mathrm{true}}}, \qquad
\Delta_{\mathrm{q}}(D) = D \cdot \max\!\left(0,\; \mathrm{RTF}_{\mathrm{true}} - 1\right)
\tag{S1-5}
$$

Here, $T_{\mathrm{proc}}$ is measured per-step compute time, $D_{\mathrm{hop}}$ is the newly emitted hop interval per step, $D_{\mathrm{win}}$ is the overlapping analysis window, $D$ is total streaming duration, and $\Delta_{\mathrm{q}}(D)$ is cumulative queue lag.

<details><summary>Show reference solution and numerical check</summary>

1. **True hop-normalized metric**: Eq. `(S1-5)` gives $\mathrm{RTF}_{\mathrm{true}} = 12 / 10 = \mathbf{1.20} > 1.0$ and $\mathrm{RTFx} = 10 / 12 \approx \mathbf{0.8333\times}$, meaning the front end **cannot run in real time**.
2. **Window-length trap**: Dividing by the analysis window produces a misleading $\mathrm{RTF}_{\mathrm{fake}} = 12 / 25 = \mathbf{0.48} < 1.0$, systematically understating true load by $D_{\mathrm{win}} / D_{\mathrm{hop}} = 25 / 10 = \mathbf{2.5\times}$.
3. **60-second backlog and alternating queue**: Continuous streaming over `60 s` builds $\Delta_{\mathrm{q}}(60) = 60 \times (1.20 - 1) = \mathbf{12.0\ \mathrm{s}}$ of lag. For alternating `15 / 4 ms` step times, iterating $Q_{i+1} = \max(0, Q_i + T_{\mathrm{proc},i} - 10)$ yields **`[0.0, 5.0, 0.0, 5.0, 0.0, 5.0] ms`**. Because average step compute is `9.5 ms <= 10 ms` (mean load `0.95 <= 1`), the queue oscillates within a bounded window instead of diverging.

</details>

> **Common pitfall**: Regardless of how widely analysis windows overlap, a new frame arrives every `10 ms`, so real-time feasibility always divides by $D_{\mathrm{hop}}$. Occasional frames above one hop stay bounded as long as amortized load stays at or below `1.0`.

---

<a id="e01-09"></a>

### E01-09: Algorithmic Latency and TTFA for Strict Causality vs. 3-Frame Lookahead

- **Type / Difficulty**: Causal latency accounting (`T3` Lab)
- **Replay command**: `.venv/bin/python scripts/omni_lab.py run E01-09 --trace`

**Problem**: A `12.5 Hz` streaming system runs at frame hop $D_{\mathrm{hop}} = 80\ \mathrm{ms}$, per-step compute $T_{\mathrm{proc}} = 35\ \mathrm{ms}$, and network plus jitter buffer $L_{\mathrm{net}} = 60\ \mathrm{ms}$. Compare algorithmic latency, total cold-start TTFA, and pure lookahead overhead between strict causality ($N_{\mathrm{look}} = 0$) and 3-frame right lookahead ($N_{\mathrm{look}} = 3$).

$$
L_{\mathrm{alg}} = (1 + N_{\mathrm{look}})\, D_{\mathrm{hop}}, \qquad
L_{\mathrm{TTFA}} = L_{\mathrm{alg}} + T_{\mathrm{proc}} + L_{\mathrm{net}}
\tag{S1-6}
$$

Here, $N_{\mathrm{look}}$ is the number of future lookahead frames, $D_{\mathrm{hop}}$ is the frame hop, $L_{\mathrm{alg}}$ is algorithmic buffering latency, $T_{\mathrm{proc}}$ is single-step inference time, $L_{\mathrm{net}}$ is network and jitter buffering, and $L_{\mathrm{TTFA}}$ is end-to-end time-to-first-audio.

<details><summary>Show reference solution and numerical check</summary>

1. **Strictly causal ($N_{\mathrm{look}} = 0$)**: The decoder still waits to collect the current frame, so $L_{\mathrm{alg}} = 1 \times 80 = \mathbf{80.0\ \mathrm{ms}}$ and total TTFA is $80 + 35 + 60 = \mathbf{175.0\ \mathrm{ms}}$.
2. **3-frame right lookahead ($N_{\mathrm{look}} = 3$)**: Waiting for the current frame plus three future frames raises $L_{\mathrm{alg}} = 4 \times 80 = \mathbf{320.0\ \mathrm{ms}}$ and pushes total TTFA to $320 + 35 + 60 = \mathbf{415.0\ \mathrm{ms}}$.
3. **Pure lookahead penalty**: Three lookahead frames add $3 \times 80 = \mathbf{240.0\ \mathrm{ms}}$ on their own, exceeding the entire strictly causal end-to-end latency and crossing the `200 ms` human turn-taking cadence.

</details>

> **Common pitfall**: The algorithmic delay multiplier is `1 + N_look`, never `N_look`. Every frame-based streaming system incurs at least one full hop of framing delay even at zero lookahead.

---

<a id="e01-10"></a>

### E01-10: Cascaded vs. Native Full-Duplex V2V Latency and Endpoint Sensitivity

- **Type / Difficulty**: End-to-end latency budgeting (`T3` Lab)
- **Replay command**: `.venv/bin/python scripts/omni_lab.py run E01-10 --trace`

**Problem**: Given typical stage budgets—cascaded VAD/EOT, ASR, LLM first token, TTS first packet, and network at `300 / 200 / 350 / 220 / 80 ms`, versus native full-duplex codec buffering, dual-stream inference, vocoder, and network at `80 / 100 / 60 / 80 ms`—use the `200 ms` human turn gap to compute both total V2V delays, speedup ratio, and excess over human cadence. Then recalculate the cascaded total and endpoint share when noisy acoustics push VAD/EOT wait up to `650 ms`.

$$
L_{\mathrm{V2V}}^{\mathrm{casc}} = L_{\mathrm{VAD/EOT}} + L_{\mathrm{ASR}} + L_{\mathrm{LLM}} + L_{\mathrm{TTS}} + L_{\mathrm{net}}
\tag{S1-7}
$$

Here, $L_{\mathrm{VAD/EOT}}$ is endpoint silence wait, $L_{\mathrm{ASR}}$ is streaming ASR tail latency, $L_{\mathrm{LLM}}$ is language-model time-to-first-token, $L_{\mathrm{TTS}}$ is first-packet synthesis latency, $L_{\mathrm{net}}$ is transport and jitter buffering, and $L_{\mathrm{V2V}}^{\mathrm{casc}}$ is total cascaded voice-to-voice delay.

<details><summary>Show reference solution and numerical check</summary>

1. **Baseline totals and speedup**:
    - Cascaded total: $300 + 200 + 350 + 220 + 80 = \mathbf{1,150.0\ \mathrm{ms}}$ (`950.0 ms` above the `200 ms` human cadence).
    - Native full-duplex total: $80 + 100 + 60 + 80 = \mathbf{320.0\ \mathrm{ms}}$ (`240 ms` on-server; only `120.0 ms` above human cadence).
    - End-to-end speedup ratio: $1{,}150 / 320 = \mathbf{3.5938\times}$.
2. **Endpoint wait sensitivity**: Raising VAD/EOT from `300 ms` to `650 ms` adds `+350 ms`, pushing the cascaded total to **`1,500.0 ms`**, with silence endpointing alone consuming $650 / 1{,}500 = \mathbf{43.33\%}$.

</details>

> **Common pitfall**: Cascade tuning often fixates on shaving milliseconds off LLM first-token latency while ignoring endpointing, which consumes more than two-fifths of total delay in noisy rooms. Approaching human `200 ms` pacing requires semantic turn projection or native full-duplex dual-track architectures.

---

> **Key Takeaways and Next-Step Navigation**
>
> 1. **Rate and memory walls anchor the `12.5 Hz` balance point**: Compressing frame rate by `8×` cuts quadratic attention compute by `64×` and KV-cache VRAM by `8×` (Eqs. `S1-2`, `S1-4`), making `12.5 Hz` (`80 ms`/step) the mainstream real-time operating point.
> 2. **Real-time feasibility tracks hop size, not window length**: Hop-normalized $\mathrm{RTF}_{\mathrm{true}}$ governs queue stability (Eq. `S1-5`), while strict causality and removing serial VAD waits pull end-to-end V2V latency from `1,150 ms` down to `320 ms` (Eqs. `S1-6`, `S1-7`).
> 3. **Paralinguistic sarcasm and Voice Tax companion routing**: The data-processing inequality sarcasm channel (`81.13%` text-only loss) and VERA Voice Tax workload-selection solutions live in [Chapter 11 Companion Workbook (`ex11_paralinguistics-emotion-asa.md` · `E11-01` / `E11-02`)](ex11_paralinguistics-emotion-asa.md#e11-01).
> - **Next chapter and index**: Continue to [Chapter 2 · Digital Audio Containers, Hardware Clock Drift, and Classical Acoustic Features](../chapters_en/02_audio-io-physics-classical-features.md) and [Companion Solutions `ex02`](ex02_audio-io-physics-classical-features.md), or return to the [Vol. 7 Standalone Solutions Index](README.md) and [16 System-Design Capstones](capstones.md).
