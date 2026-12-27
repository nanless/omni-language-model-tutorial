# Workbook: Chapter 1: Problem Definition, Rate Mismatch & Six Paradigms

🌐 [简体中文](../exercises/ex01_problem-definition.md) ｜ **English**

> This companion workbook collects all **12** zero-GPU exercises and progressive solutions (`E01-01–E01-12`) for [Chapter 1: Problem Definition, Rate Mismatch & Six Paradigms](../chapters_en/01_problem-definition.md) in Volume III alongside the main monograph.
>
> - **Back to chapter**: [Chapter 1: Problem Definition, Rate Mismatch & Six Paradigms](../chapters_en/01_problem-definition.md)
> - **Check student stubs**: `.venv/bin/python scripts/omni_lab.py check ch01`
> - **List chapter runners**: `.venv/bin/python scripts/omni_lab.py run ch01 --list`

---

### 1.5.2 12 Zero-GPU Exercises: 5 Core Must-Do + 7 Tiered Extensions (E01-01 to E01-12)

Work every problem on paper first, then cross-check with the zero-GPU deterministic runner below (append `--exercise E01-08 --trace` to inspect step-by-step arithmetic for any problem):

```bash
.venv/bin/python -m codes.chapters.ch01.chapter01_experiments --lang en
```

The main text lists the **5 core skeleton exercises** to complete on a first pass—covering the rate ladder, the primary KV-cache ledger, the primary RTF window-length trap, the V2V waterfall, and the DPI sarcasm bottleneck. All 7 remaining consolidation and selection exercises live inside the collapsible drawer immediately below, preserving all 12 anchors `E01-01` through `E01-12`.

<a id="e01-02"></a>

#### E01-02 (Core 1): Audio-to-Text Modality Rate Ladder (60 Seconds and 10 Minutes)

**Problem**: Taking natural spoken text at `4 tok/s` as baseline, apply Eq. `(1-1)` to compute unit counts over $D = 60\ \mathrm{s}$ and $D = 600\ \mathrm{s}$ (10 minutes) across six representations: `24 kHz` raw PCM, `100 Hz` Log-Mel, `50 Hz` self-supervised features, flattened `75 Hz × 8` EnCodec, `12.5 Hz × 8` Mimi (distinguishing temporal steps from flattened totals), and text tokens. Then compute the multiples relative to text for `24 kHz` PCM, flattened EnCodec, and Mimi temporal steps.

<details><summary>Hint</summary>

Compute all `60 s` entries first, then multiply by `10` for `600 s`. Multiples relative to text depend only on per-second rates $f_r Q / 4$ (independent of $D$); keep Mimi's temporal steps (`12.5 Hz`) separate from its flattened token count (`100 tok/s`).

</details>
<details><summary>Key Step</summary>

Substitute into $T_{\mathrm{aud}} = \lfloor f_r D \rfloor$ and $N_{\mathrm{flat}} = T_{\mathrm{aud}} \cdot Q$ for `60 s` and `600 s`, then divide each per-second rate by `4`.

</details>
<details><summary>Final Answer</summary>

- **`60 s` unit counts**: `24 kHz` PCM = `1,440,000` samples; `100 Hz` Mel = `6,000` frames; `50 Hz` SSL = `3,000` frames; flattened EnCodec = `36,000` tokens; Mimi = `750` temporal steps (`6,000` flattened tokens); text = `240` tokens.
- **`600 s` unit counts**: Multiply every entry by 10 to obtain `14,400,000`, `60,000`, `30,000`, `360,000`, `7,500` (`60,000` flattened), and `2,400`.
- **Multiples relative to text**: `24 kHz` PCM is **`6,000.0×`**, flattened EnCodec is **`150.0×`**, and Mimi backbone temporal steps shrink to **`3.125×`**.

</details>

<a id="e01-06"></a>

#### E01-06 (Core 2): Long-Context GQA Model KV-Cache Memory Budget

**Problem**: Consider a GQA backbone with $L_{\mathrm{lyr}} = 32$ layers, $H_{\mathrm{kv}} = 8$ KV heads, head dimension $d_h = 128$, concurrency $B = 1$, and FP16 precision ($b_{\mathrm{elem}} = 2\ \mathrm{B}$). Using binary units (`KiB / MiB / GiB`, base `1,024`) and Eq. `(1-5)`, compute three quantities: (1) per-token KV footprint. (2) 10-minute VRAM at `4 tok/s`, `12.5 Hz`, `50 Hz`, and `600 tok/s`, plus 1 hour at `12.5 Hz`. (3) Maximum continuous audio minutes fitting inside a pure `24 GiB` KV budget at `12.5 Hz` versus `600 tok/s`.

<details><summary>Hint</summary>

Confirm first that one step takes exactly `128 KiB = 1/8 MiB` (`1 MiB` every 8 steps). Remember the K+V factor of `2` and convert strictly in base `1,024` for `GiB`.

</details>
<details><summary>Key Step</summary>

Per-step bytes equal $2 \times 32 \times 1 \times 8 \times 128 \times 2 = 131{,}072\ \mathrm{B} = 128\ \mathrm{KiB}$. A pure `24 GiB` KV budget holds $24 \times 1{,}024^3 / 131{,}072 = 196{,}608$ steps; divide by per-minute steps to get duration in minutes.

</details>
<details><summary>Final Answer</summary>

- **(1) Per-token footprint**: **`128.0 KiB/token`** (`131,072 bytes`).
- **(2) VRAM across durations and rates**: For 10 minutes, `4 tok/s` takes **`300.0 MiB`**, `12.5 Hz` takes **`937.5 MiB`**, `50 Hz` takes **`3.6621 GiB`**, and `600 tok/s` takes **`43.9453 GiB`**; 1 hour at `12.5 Hz` takes **`5.4932 GiB`**.
- **(3) 24 GiB budget endurance**: `12.5 Hz` lasts **`262.14` minutes**, while `600 tok/s` lasts only **`5.46` minutes**.

</details>

<a id="e01-08"></a>

#### E01-08 (Core 3): Hop-Normalized RTF and the Analysis-Window Trap

**Problem**: A streaming acoustic front-end uses analysis window $T_{\mathrm{win}} = 25\ \mathrm{ms}$, frame hop $T_{\mathrm{hop}} = 10\ \mathrm{ms}$, and measured per-step compute $T_{\mathrm{proc}} = 12\ \mathrm{ms}$. Using Eqs. `(1-6)` and `(1-7)`, calculate: (1) true hop-normalized $\mathrm{RTF}_{\mathrm{true}}$ and $\mathrm{RTFx}$; (2) spurious window-normalized $\mathrm{RTF}_{\mathrm{fake}}$ and its underestimation multiple; (3) queue backlog after `60 s` of continuous streaming. Finally, verify the first 6 queueing waits if per-frame compute alternates between `15 ms` and `4 ms` at `10 ms` arrival spacing.

<details><summary>Hint</summary>

The conveyor belt drops a new frame every `10 ms` regardless of window overlap, so the denominator is always $T_{\mathrm{hop}}$. For alternating compute times, iterate $Q_{i+1} = \max(0, Q_i + T_{\mathrm{proc},i} - 10)$.

</details>
<details><summary>Key Step</summary>

Divide `12 ms` by `10 ms` and `25 ms` for true and spurious RTF, evaluate the ratio $25/10$, and compute the 60-second backlog $60 \times (1.20 - 1)$.

</details>
<details><summary>Final Answer</summary>

- **(1) True hop-normalized metric**: $\mathrm{RTF}_{\mathrm{true}} = \mathbf{1.20} > 1.0$, $\mathrm{RTFx} \approx \mathbf{0.8333\times}$; **not real-time**.
- **(2) Window-length trap**: Spurious $\mathrm{RTF}_{\mathrm{fake}} = \mathbf{0.48} < 1.0$, systematically understating true load by **`2.5×`**.
- **(3) 60-second backlog and alternating queue**: 60 seconds of streaming builds **`12.0 s`** of lag; alternating `15 / 4 ms` step times produce wait sequence **`[0.0, 5.0, 0.0, 5.0, 0.0, 5.0] ms`** (mean load `0.95 <= 1`, non-divergent).

</details>

<a id="e01-10"></a>

#### E01-10 (Core 4): Cascaded vs. Native Full-Duplex V2V Latency and Endpoint Sensitivity

**Problem**: Given typical end-to-end stage budgets—cascaded VAD/EOT, ASR, LLM TTFT, TTS first packet, and network at `300 / 200 / 350 / 220 / 80 ms`, versus native full-duplex codec buffering, dual-stream inference, vocoder, and network at `80 / 100 / 60 / 80 ms`—use the `200 ms` human turn gap and Eq. `(1-9)` to compute both V2V totals, speedup ratio, and excess over human pacing. Then recalculate the cascaded total and endpoint share when VAD/EOT increases conservatively to `650 ms`.

<details><summary>Hint</summary>

Sum serial stages directly and subtract `200 ms` for excess over human pacing. Raising VAD/EOT from `300` to `650 ms` adds exactly `+350 ms` to the cascaded total.

</details>
<details><summary>Key Step</summary>

Sum the 5 cascaded stages and 4 native stages, take their ratio, then replace VAD/EOT with `650 ms` and evaluate $650 / 1{,}500$.

</details>
<details><summary>Final Answer</summary>

- **Baseline totals and speedup**: Cascade totals **`1,150.0 ms`** (`950.0 ms` above human cadence), native full-duplex totals **`320.0 ms`** (only `120.0 ms` above), achieving a **`3.5938×`** end-to-end speedup.
- **Endpoint wait sensitivity**: Raising VAD/EOT to `650 ms` pushes the cascade to **`1,500.0 ms`**, with endpointing alone consuming **`43.33%`**.

</details>

<a id="e01-11"></a>

#### E01-11 (Core 5): Data Processing Inequality and Sarcastic Information Loss in Plain Text

**Problem**: In §1.4.3's intent channel, $W \sim \mathrm{Bernoulli}(0.5)$, independent sarcasm flag $S \sim \mathrm{Bernoulli}(p_{\mathrm{irony}})$, and true intent $Y = W \oplus S$ ($H(Y) = 1.0\ \mathrm{bit}$). Full speech $X = (W, A)$ flips $S$ with probability $\epsilon_a$, whereas cascaded transcript $\hat{W}$ drops $A$ and flips $W$ with WER $\epsilon_w$. Using Eq. `(1-10)`, verify: (1) $I(Y;X)$, $I(Y;\hat{W})$, and loss ratio at $p_{\mathrm{irony}} = 0.25$ with noiseless `0% WER`; (2) $I(Y;\hat{W})$ at $p_{\mathrm{irony}} = 0.50$; (3) whether $I(Y;\hat{W}) \le I(Y;X)$ still holds at $\epsilon_a = 0.10,\ \epsilon_w = 0.05$ ($p_{\mathrm{irony}} = 0.25$).

<details><summary>Hint</summary>

In part (3), because the prior $p_{\mathrm{irony}} = 0.25$ is asymmetric, acoustic conditional entropy is not $H_2(0.10)$. First compute marginals $P(A=1)=0.30$ and $P(A=0)=0.70$, then average the two Bayes posterior entropies for $H(S \mid A)$.

</details>
<details><summary>Key Step</summary>

Apply binary entropy $H_2(q) = -q\log_2 q - (1-q)\log_2(1-q)$ and $I(Y;\cdot) = 1 - H(Y \mid \cdot)$: in part (3), the plain-text combined flip rate is `0.275`, and acoustic posteriors are `0.75` and `1/28`.

</details>
<details><summary>Final Answer</summary>

- **(1) Noiseless `0% WER` ($p_{\mathrm{irony}}=0.25$)**: $I(Y;X) = \mathbf{1.0\ \mathrm{bit}}$ and $I(Y;\hat{W}) \approx \mathbf{0.188722\ \mathrm{bit}}$, an irreversible loss of **`0.811278 bit`** (**`81.13%`**).
- **(2) Maximal sarcasm ambiguity ($p_{\mathrm{irony}}=0.50$)**: $I(Y;\hat{W}) = \mathbf{0.0\ \mathrm{bit}}$; perfect transcription yields zero intent signal.
- **(3) Noisy channel check**: $I(Y;\hat{W}) \approx \mathbf{0.151452\ \mathrm{bit}}$ and $I(Y;X) \approx \mathbf{0.601017\ \mathrm{bit}}$; all three regimes strictly obey $I(Y;\hat{W}) \le I(Y;X)$.

</details>

<details><summary>Extended Exercises: 7 Tiered Consolidation and Selection Problems (E01-01, 03, 04, 05, 07, 09, 12)</summary>

<a id="e01-01"></a>

#### E01-01: Strict Boundary Classification Across Five Speech and Omni Systems

**Problem**: Using §1.1's input-output domain contracts and L0–L3 duplex tiers, classify five systems. (1) Environmental sound plus text in, offline text QA out. (2) Pure spoken waveform in, offline spoken continuation out. (3) Continuous bidirectional speech tracked on one fixed frame clock inside a single model outputting text and speech. (4) Text, audio, image, and video in with synchronized text and speech out plus an L1 duplex head. (5) Bidirectional speech paired with external L0 VAD and a flight-rebooking API callback.

<details><summary>Hint and Key Step</summary>

Check three tests in sequence: whether acoustics extend beyond speech $\mathcal{S}$ to general audio $\mathcal{A}$, whether vision $\mathcal{I}/\mathcal{V}$ or L0–L3 synchronous dual-stream control is present, and whether closed-loop external tools $\mathcal{U}_{\mathrm{tool}}$ mutate state.

</details>
<details><summary>Final Answer</summary>

(1) **ALM**; (2) **SLM**; (3) **SDM (Full-Duplex L2)**; (4) **OLM**; (5) **Voice Agent**.

</details>

<a id="e01-03"></a>

#### E01-03: Multi-Codebook Sequence Expansion and the 128k Context Horizon

**Problem**: Consider EnCodec ($f_r = 75\ \mathrm{Hz}, Q = 8$) and Mimi ($f_r = 12.5\ \mathrm{Hz}, Q = 8$). Using Eqs. `(1-1)` and `(1-2)`, compute EnCodec flattened lengths and delay-pattern steps, plus Mimi flattened lengths and parallel temporal steps, at `60 s`, `600 s`, and `3,600 s` (1 hour). Then find the maximum continuous audio minutes fitting inside a binary `128k` (`131,072`-token) window for flattened EnCodec versus Mimi temporal steps.

<details><summary>Hint and Key Step</summary>

Multiply by $Q$ for flattening, add $Q - 1 = 7$ for delay pattern, and take $f_r D$ for parallel temporal steps. Divide `131,072` by per-minute steps (`36,000` vs. `750`) for horizon minutes.

</details>
<details><summary>Final Answer</summary>

- **EnCodec**: Flattened totals are `36,000`, `360,000`, and `2,160,000` tokens; delay steps are `4,507`, `45,007`, and `270,007`.
- **Mimi**: Flattened totals are `6,000`, `60,000`, and `360,000` tokens; parallel temporal steps are `750`, `7,500`, and `45,000`.
- **128k horizon**: Flattened EnCodec caps at **`3.6409` minutes**, whereas Mimi temporal steps reach **`174.7627` minutes** (about `2.91` hours).

</details>

<a id="e01-04"></a>

#### E01-04: Quadratic Self-Attention Compute Explosion and Squared Rate Reduction

**Problem**: For 10 minutes ($D = 600\ \mathrm{s}$) of audio with $d_{\mathrm{model}} = 4{,}096$, apply Eq. `(1-4)` to compute sequence length $N$, pair count $N^2$, and single-layer core attention compute $4 N^2 d_{\mathrm{model}}$ (in `GFLOPs`) for `100 Hz` Mel, `50 Hz` SSL, `12.5 Hz` Mimi, and `4 tok/s` text, and verify the squared reduction ratios from `100 Hz`.

<details><summary>Hint and Key Step</summary>

First compute $N = 600 f_r$. Remember the single-layer attention prefactor is `4` ($2 N^2 d_{\mathrm{model}}$ for scoring plus $2 N^2 d_{\mathrm{model}}$ for value weighting), and check reduction factors via $(f_{r,1}/f_{r,2})^2$.

</details>
<details><summary>Final Answer</summary>

- **`100 Hz` and `50 Hz`**: `100 Hz` gives $N=60{,}000$, $N^2=3.6\times 10^9$, and **`58,982.4 GFLOPs`**; `50 Hz` gives $N=30{,}000$, $N^2=9.0\times 10^8$, and **`14,745.6 GFLOPs`**.
- **`12.5 Hz` and `4 tok/s`**: `12.5 Hz` gives $N=7{,}500$, $N^2=5.625 \times 10^7$, and **`921.6 GFLOPs`**; text gives $N=2{,}400$, $N^2=5.76 \times 10^6$, and **`94.37 GFLOPs`**.
- **Squared reduction ratios**: Compressing from `100 Hz` Mel to `50 / 12.5 / 4 Hz` cuts attention compute by **`4.0×`**, **`64.0×`**, and **`625.0×`**.

</details>

<a id="e01-05"></a>

#### E01-05: 2025–2026 Discrete Audio Tokenizer Bitrates and 24 kHz PCM Compression Ratios

**Problem**: Using Eq. `(1-3)`, calculate exact decimal bitrates (`bps`) and compression ratios relative to `24 kHz / 16-bit` mono PCM (`384,000 bps`) for three 2025–2026 discrete tokenizers: (1) **MOSS-Audio-Tokenizer 16-codebook tier** ($f_r = 12.5\ \mathrm{Hz}, Q = 16, V_q = 1{,}024$); (2) **WavTokenizer single-codebook tier** ($f_r = 40\ \mathrm{Hz}, Q = 1, V_1 = 4{,}096$); (3) **DualCodec 6-codebook asymmetric tier** ($f_r = 12.5\ \mathrm{Hz}, V_1 = 16{,}384$, layers `2..6` with $V_q = 1{,}024$). Then compare 60-second temporal step counts between WavTokenizer and DualCodec.

<details><summary>Hint and Key Step</summary>

Convert codebook sizes to bit widths: $1{,}024 = 2^{10}$, $4{,}096 = 2^{12}$, and $16{,}384 = 2^{14}$. Per-frame bit depths are `160`, `12`, and `14 + 5×10 = 64 bit`; multiply by $f_r$ and divide into `384,000`.

</details>
<details><summary>Final Answer</summary>

- **MOSS-Audio-Tokenizer (16-cb)**: **`2,000.0 bps`** (`2.0 kbps`), compression ratio **`192.0×`**.
- **WavTokenizer (40 Hz single-cb)**: **`480.0 bps`**, compression ratio **`800.0×`**.
- **DualCodec (12.5 Hz 6-cb)**: **`800.0 bps`**, compression ratio **`480.0×`**.
- **60-second step trade-off**: WavTokenizer needs `2,400` steps versus `750` for DualCodec, cutting quadratic attention by $(40/12.5)^2 = \mathbf{10.24\times}$.

</details>

<a id="e01-07"></a>

#### E01-07: Six-Paradigm 10-Minute Step Budgets and First-Audio Latency Comparison

**Problem**: For 10 minutes ($600\ \mathrm{s}$) of continuous audio, compare backbone step counts and typical cold-start TTFA ranges across Paradigm A (`4 tok/s` text entry) and Paradigms B–F (`12.5 Hz` backbone step clock). Identify the two paradigms that most reliably stay under `250 ms` and explain why.

<details><summary>Hint and Key Step</summary>

Compute backbone steps (`2,400` vs. `7,500`), without confusing fewest steps with fastest first audio. Check §1.3.2 for the two paradigms that eliminate end-of-utterance silence pauses.

</details>
<details><summary>Final Answer</summary>

- **Paradigm A**: Enters the backbone at only `2,400` steps, yet serial waiting puts TTFA at **`700–1,500 ms`**.
- **Paradigms B, C, and F**: All take `7,500` steps; Paradigm B emits text only, Paradigm C spans **`300–800 ms`**, and Paradigm F spans **`150–1,000 ms`**.
- **Two reliable sub-`250 ms` paradigms**: **Paradigm D** (`160–250 ms`, fixed-clock dual tracks eliminate VAD pauses) and **Paradigm E** (`210–250 ms`, small-chunk streaming encoding paired with a lightweight Talker).

</details>

<a id="e01-09"></a>

#### E01-09: Algorithmic Latency and TTFA for Strictly Causal vs. 3-Frame Lookahead

**Problem**: A `12.5 Hz` streaming system has hop $T_{\mathrm{hop}} = 80\ \mathrm{ms}$, per-step compute $T_{\mathrm{proc}} = 35\ \mathrm{ms}$, and network plus jitter buffer $L_{\mathrm{net}} = 60\ \mathrm{ms}$. Using Eq. `(1-8)`, compare algorithmic latency, total TTFA, and pure lookahead overhead between strict causality ($N_{\mathrm{look}} = 0$) and 3-frame lookahead ($N_{\mathrm{look}} = 3$).

<details><summary>Hint and Key Step</summary>

Even strict causality waits for the current 1 frame ($1 \times 80\ \mathrm{ms}$); 3-frame lookahead waits 4 frames in total, with pure overhead equal to $3 T_{\mathrm{hop}}$.

</details>
<details><summary>Final Answer</summary>

- **Strictly causal ($N_{\mathrm{look}} = 0$)**: Algorithmic latency **`80.0 ms`**, total TTFA **`175.0 ms`**.
- **3-frame right lookahead ($N_{\mathrm{look}} = 3$)**: Algorithmic latency **`320.0 ms`**, total TTFA **`415.0 ms`**.
- **Pure lookahead penalty**: Three lookahead frames add **`240.0 ms`** alone—more than the entire strictly causal end-to-end latency.

</details>

<a id="e01-12"></a>

#### E01-12: Quantifying the "Voice Tax" and Paradigm Selection for Three Workloads

**Problem**: On VERA (`arXiv:2509.26542`) competition math, plain-text accuracy reaches `74.8%`, native voice falls to `6.1%`, and the low-latency streaming plateau sits near `10.0%`. Using §1.4.4's metrics, calculate absolute drop, reasoning retention, and relative Voice Tax; then recommend a paradigm and justification for (a) regulated banking Q&A, (b) ultra-low-latency empathetic companionship, and (c) an on-device live audiovisual assistant.

<details><summary>Hint and Key Step</summary>

Keep absolute drop (`pp`), retention $A_{\mathrm{voice}}/A_{\mathrm{text}}$, and relative Voice Tax $1 - A_{\mathrm{voice}}/A_{\mathrm{text}}$ distinct. For workload selection, anchor on each scenario's single non-negotiable constraint.

</details>
<details><summary>Final Answer</summary>

- **Voice Tax metrics**: Absolute drop **`68.7 pp`**, reasoning retention **`8.16%`** (`6.1 / 74.8`), and relative Voice Tax **`91.84%`**; against the `10.0%` plateau, the absolute drop remains **`64.8 pp`**.
- **Three workload recommendations**: (a) **Regulated banking Q&A** selects **Paradigm A (cascade) or frozen-backbone Paradigm E** (zero Voice Tax and full text audit trail); (b) **Ultra-low-latency empathetic chat** selects **Paradigm D (Moshi-class temporal-depth full-duplex)** (`200 ms`-class pacing and natural barge-in); (c) **On-device live audiovisual assistant** selects **Paradigm E (MiniCPM-o 4.5-class edge TDM Thinker–Talker)** (audiovisual sync and reasoning retention within tight VRAM).

</details>

</details>

---

> **If You Remember Only 3 Things & Next Chapter Navigation**
>
> 1. **Rate & Memory Walls Lock the Frame-Rate Sweet Spot**: Compressing audio sequence rate by `10×` cuts self-attention compute by `100×` and KV-cache VRAM by `10×` (Eqs. `1-4`, `1-5`), making `12.5 Hz` (`80 ms`/step) the mainstream real-time streaming balance point.
> 2. **Real-Time Feasibility Tracks Hop Size, Not Window Length**: To test whether a system runs in real time, the denominator must be the newly emitted hop $T_{\mathrm{hop}}$ per step (Eqs. `1-6`, `1-7`); native full-duplex cuts serial waiting and pulls turn response from `1,150 ms` down to `320 ms`.
> 3. **The Core Dilemma of the Book (Sarcasm Distortion vs. Voice Tax)**: A text-only cascade permanently loses `81.13%` of speaker intent under 25% sarcasm (Eq. `1-10`), while naive native speech pays a steep Voice Tax on deep reasoning—motivating dual-brain decoupled paradigms such as Thinker–Talker.
>
> **Next Chapter Navigation**: If you jumped here straight after Gate 1A, loop back to **[Chapter 0 Gate 1B (§0.2)](../chapters_en/00_math-foundations.md#sec-0-2)** for time-frequency transforms, causal convolution, and attention first; then proceed to **[Chapter 2: Acoustic Front-Ends, Self-Supervised Encoders & Cross-Modal Projectors](../chapters_en/02_acoustic-frontends-ssl.md)** to trace how raw waveforms compress into continuous feature vectors.

---
